"""Adaptive spatial filtering and change-point tracking for online CHARTS beamforming.

Implements four building blocks validated on real CHARTS site data (corr_1212, corr_1213, corr_1113):
  - mvdr_by_input: noise-whitened MVDR w proportional to (F + L mu S)^-1 d, which converges to exact
    1/noise (1/SEFD) in RFI-free channels while keeping MVDR RFI nulling in dirty channels, with
    optional subspace protection (`protect`) for strong tracked sky sources at large N.
  - adaptive_wng_mvdr: Cox-Zeskind-Owen per-(channel, beam) adaptive diagonal loading via exact
    log-bisection on the excess noise penalty WNG_S(L) (and optional total WNG cap), plus an
    RFI-gated main-lobe / grating-lobe collision mask (rho^2 >= blank_rho2).
  - OperationalChangeTracker: strictly causal adaptive-forgetting covariance tracker triggered by
    operational beam-power excess or RFI-gated dominant-subspace rotation (invariant to the sample
    count K and to harmless sidereal sky drift).
  - coarse_projector: beam-independent coarse-channel matrix M = (F + L mu S)^-1 for online
    hot-reload in front of a direct static beamformer or an FFT beamformer.

Inputs that cannot be used in a channel (no valid noise or SEFD, or no power) get the weight 0 there,
and the channel is solved with the others: see usable_inputs. interp_sefd_freq gives a noise for the
channels that a SEFD file leaves out.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beamforming import positive_definite, reference_eigenvalue


def _hermitian(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + np.conj(np.swapaxes(M, -1, -2)))


def _check_loading(loading: float) -> float:
    loading = float(loading)
    if not (np.isfinite(loading) and loading >= 0.0):
        raise ValueError(f"loading must be finite and >= 0, got {loading}")
    return loading


def _check_beams(A: np.ndarray, F: np.ndarray) -> None:
    if A.ndim != 3 or A.shape[:2] != np.shape(F)[:2]:
        raise ValueError(f"A must have shape (chan, ant) or (chan, ant, beam) with (chan, ant) = "
                         f"{np.shape(F)[:2]}, got {A.shape}")


def _input_groups(used: np.ndarray):
    """Yield (channels, inputs) for each different set of used inputs; not for the empty set."""
    patterns, group = np.unique(used, axis=0, return_inverse=True)
    for i, pattern in enumerate(patterns):
        if pattern.any():
            yield np.flatnonzero(group.ravel() == i), np.flatnonzero(pattern)


def _spread_weights(W: np.ndarray, inputs: np.ndarray, n_ant: int) -> np.ndarray:
    """Weights (chan, len(inputs), beam) on n_ant inputs: 0 in the others, or NaN in all of them."""
    out = np.zeros((W.shape[0], n_ant, W.shape[2]), dtype=np.complex128)
    out[:, inputs] = W
    return np.where(np.all(np.isfinite(W), axis=1, keepdims=True), out, np.nan)


def usable_inputs(F: np.ndarray, noise: np.ndarray, dead_diag_frac: float | None = None) -> np.ndarray:
    """Inputs that have a weight in each channel: bool (chan, ant).

    An input is left out of a channel where its noise is not finite and > 0 (a SEFD file has 0 where
    it has no value), or where its power F_ii is exactly 0. `dead_diag_frac` also leaves out inputs
    that are almost dead: F_ii / noise_i below that fraction of the noise floor (median eigenvalue of
    the whitened covariance). That needs more than half of the inputs healthy. An input with NaN in F
    is not left out: the channel gives NaN, because the fault is before this step. Neither is one with
    F_ii < 0, which no power can have: it stays, and the solvers test the covariance with it.
    """
    F, noise = np.asarray(F), np.asarray(noise, dtype=float)
    if F.ndim != 3 or F.shape[1] != F.shape[2] or noise.shape != F.shape[:2]:
        raise ValueError(f"need F (chan, ant, ant) and noise (chan, ant), got {F.shape} and {noise.shape}")
    power = np.real(np.einsum("cii->ci", F))
    used = np.isfinite(noise) & (noise > 0.0) & (power != 0.0)
    if dead_diag_frac is None:
        return used
    if not 0.0 < dead_diag_frac < 1.0:
        raise ValueError(f"dead_diag_frac must be in (0, 1) or None, got {dead_diag_frac}")
    for ch, ant in list(_input_groups(used)):
        s, C, _, _, mu, valid = _whiten_and_protect(F[np.ix_(ch, ant, ant)], noise[np.ix_(ch, ant)])
        diag = np.real(np.einsum("cii->ci", C))
        dead = valid[:, None] & (diag >= 0.0) & (diag < dead_diag_frac * mu[:, None])
        used[np.ix_(ch, ant)] &= ~dead
    return used


def interp_sefd_freq(sefd: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """Fill the channels without a value (<= 0, NaN or Inf) of a SEFD or noise array (chan, ant).

    Linear in log(SEFD) against frequency, for each input alone, from its channels with a value; the
    ends keep the nearest value. Channels with a value do not change. An input without any value is
    returned as it is, so usable_inputs leaves it out. sefd may be (chan,) too; freqs in any order.

    The SEFD exporter writes 0 on purpose in channels with interference or without solved gains. The
    interpolated value is the thermal noise expected there. It does not say that the channel is clean:
    use it to whiten a spatial filter, not to give weight to those channels without one.
    """
    out = np.array(sefd, dtype=float)
    freqs = np.asarray(freqs, dtype=float)
    if out.ndim not in (1, 2) or freqs.shape != out.shape[:1] or not np.all(np.isfinite(freqs)):
        raise ValueError(f"need sefd (chan,) or (chan, ant) and finite freqs (chan,), got {out.shape} and {freqs.shape}")
    table = out[:, None] if out.ndim == 1 else out              # a view: filling it fills out
    order = np.argsort(freqs, kind="stable")
    for i in range(table.shape[1]):
        good = np.isfinite(table[:, i]) & (table[:, i] > 0.0)
        if good.any() and not good.all():
            known = order[good[order]]
            table[~good, i] = np.exp(np.interp(freqs[~good], freqs[known], np.log(table[known, i])))
    return out


def _whiten_and_protect(F: np.ndarray, noise: np.ndarray):
    """Return (s, C, ev, U, mu, valid_ch) for F (C, N, N) and noise (C, N)."""
    F = np.asarray(F, dtype=np.complex128)
    noise = np.asarray(noise, dtype=float)
    if F.ndim != 3 or F.shape[1] != F.shape[2] or F.shape[1] == 0:
        raise ValueError(f"F must have shape (chan, ant, ant), got {F.shape}")
    n_chan, n_ant, _ = F.shape
    if noise.shape != (n_chan, n_ant):
        raise ValueError(f"noise must have shape ({n_chan}, {n_ant}), got {noise.shape}")
    valid = (
        np.all(np.isfinite(F.reshape(n_chan, -1)), axis=1)
        & np.all(np.isfinite(noise) & (noise > 0.0), axis=1)
    )
    s = np.zeros_like(noise)
    s[valid] = 1.0 / np.sqrt(noise[valid])

    C = np.zeros_like(F)
    ev = np.zeros((n_chan, n_ant), dtype=float)
    U = np.zeros_like(F)
    mu = np.zeros(n_chan, dtype=float)

    if not np.any(valid):
        return s, C, ev, U, mu, valid

    Cv = _hermitian(s[valid, :, None] * F[valid] * s[valid, None, :])
    ev_v, U_v = np.linalg.eigh(Cv)
    mu_v = reference_eigenvalue(ev_v, "noise")
    C[valid] = Cv
    ev[valid] = ev_v
    U[valid] = U_v
    mu[valid] = mu_v
    valid &= mu > 0.0
    return s, C, ev, U, mu, valid


def _protected_gsc_weights(
    C: np.ndarray,
    A: np.ndarray,
    s: np.ndarray,
    mu: np.ndarray,
    protect: np.ndarray,
    loading: float,
    protect_rfi_ratio: float = 3.0,
) -> np.ndarray:
    """Subspace-restricted Generalized Sidelobe Canceller in whitened coordinates.

    For each channel, builds the orthogonal complement P_perp of the whitened protected
    steering subspace, extracts interference modes of P_perp C P_perp above
    `protect_rfi_ratio * mu`, and cancels off-beam RFI via loaded GSC from the 1/noise
    quiescent beam.

    Limit of the protection: a steering error leaves part of the source outside the protected
    subspace. With equal noise, N antennas, power per antenna SNR (over the noise) and phase
    errors of sigma rad, that part has an eigenvalue of about 1 + N SNR sigma^2 (times mu). Above
    `protect_rfi_ratio` it counts as interference and the source is nulled as without protection.
    """
    n_chan, n_ant, n_beam = A.shape
    P_in = protect

    out = np.full((n_chan, n_ant, n_beam), np.nan, dtype=np.complex128)
    eye = np.eye(n_ant, dtype=np.complex128)
    for ci in range(n_chan):
        if mu[ci] <= 0.0 or not np.all(np.isfinite(s[ci])):
            continue
        d_tilde = s[ci, :, None] * A[ci]                        # (N, B)
        # Quiescent 1/noise weights in whitened space: w0_tilde = d_tilde / ||d_tilde||^2
        dn2 = np.sum(np.abs(d_tilde) ** 2, axis=0, keepdims=True)
        w0 = np.where(dn2 > 0.0, d_tilde / dn2, np.nan)

        Sp = s[ci, :, None] * P_in[ci]
        if not np.all(np.isfinite(Sp)):
            continue
        # SVD, not QR without pivoting: a zero or repeated column must not hide the others
        Q, sv, _ = np.linalg.svd(Sp, full_matrices=False)
        Q = Q[:, sv > 1e-10 * np.max(sv, initial=0.0)]
        P_perp = eye - Q @ Q.conj().T

        C_perp = _hermitian(P_perp @ C[ci] @ P_perp)
        ev_p, U_p = np.linalg.eigh(C_perp)
        rfi_idx = np.flatnonzero(ev_p > float(protect_rfi_ratio) * mu[ci])
        if rfi_idx.size > 0:
            Ur = U_p[:, rfi_idx]                                # (N, K), orthogonal to protect
            Cr = _hermitian(Ur.conj().T @ C[ci] @ Ur) + (float(loading) * mu[ci]) * np.eye(rfi_idx.size)
            rhs = Ur.conj().T @ C[ci] @ w0                      # (K, B)
            w_tilde = w0 - Ur @ np.linalg.solve(Cr, rhs)
        else:
            w_tilde = w0
        X = s[ci, :, None] * w_tilde
        out[ci] = _normalize_weights(X[None], A[ci][None])[0]
    return out


def _normalize_weights(X: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Enforce distortionless unit response w^H a = 1 along axis 1 (antennas)."""
    denom = np.sum(A.conj() * X, axis=1, keepdims=True)
    ok = np.isfinite(denom) & (np.abs(denom) > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ok, X / denom, np.nan)


def white_noise_gain(W: np.ndarray, A: np.ndarray, used: np.ndarray | None = None) -> np.ndarray:
    """Standard element WNG = (||a||^2 ||w||^2) / |w^H a|^2, linear (>= 1), shape (chan, beam).

    W and A are (chan, ant, beam), or (chan, ant) for one beam, which gives (chan,).
    The reference is the DFT beam of every input of A. With `used` (chan, ant) it is the DFT beam of
    those inputs only: without it, m of N inputs in use add 10 log10(N / m) dB.
    """
    a2 = np.abs(A) ** 2
    if used is not None:
        a2 = a2 * (used if a2.ndim == 2 else used[:, :, None])
    num = np.sum(a2, axis=1) * np.sum(np.abs(W) ** 2, axis=1)
    den = np.abs(np.sum(A.conj() * W, axis=1)) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / den, np.nan)


def mvdr_by_input(
    F: np.ndarray,
    A: np.ndarray,
    noise: np.ndarray,
    loading: float = 1.0,
    protect: np.ndarray | None = None,
    protect_rfi_ratio: float = 3.0,
    dead_diag_frac: float | None = None,
) -> np.ndarray:
    """Noise-whitened MVDR weights w (chan, ant, beam) with w^H a = 1.

    Equivalent to w proportional to (F + loading * mu * S)^-1 d, where S = diag(noise) and
    mu = median(eig(S^-1/2 F S^-1/2)). When `protect` is given, uses a subspace-restricted
    Generalized Sidelobe Canceller so protected sky sources do not self-null while off-beam
    RFI above `protect_rfi_ratio * mu` is still nulled (the limit of this protection is in
    `_protected_gsc_weights`). Returns NaN where F + loading * mu * S is not positive definite, with
    `protect` or without it, and in channels where `protect` is not finite. Inputs without a valid noise or without power get the weight 0 (usable_inputs).
    """
    loading = _check_loading(loading)
    A_arr = np.asarray(A, dtype=np.complex128)
    squeeze = A_arr.ndim == 2
    if squeeze:
        A_arr = A_arr[:, :, None]
    _check_beams(A_arr, F)
    if protect is not None:
        protect = np.asarray(protect, dtype=np.complex128)
        if protect.ndim == 2:
            protect = protect[:, :, None]
        if protect.ndim != 3 or protect.shape[:2] != A_arr.shape[:2]:
            raise ValueError(f"protect must have shape {A_arr.shape[:2]} or {A_arr.shape[:2]} + (P,), "
                             f"got {protect.shape}")
        if not protect_rfi_ratio > 0.0:
            raise ValueError(f"protect_rfi_ratio must be > 0, got {protect_rfi_ratio}")
    used = usable_inputs(F, noise, dead_diag_frac)
    if not used.all():
        F, noise, out = np.asarray(F), np.asarray(noise), np.full(A_arr.shape, np.nan, dtype=np.complex128)
        for ch, ant in _input_groups(used):
            W = mvdr_by_input(F[np.ix_(ch, ant, ant)], A_arr[np.ix_(ch, ant)], noise[np.ix_(ch, ant)], loading,
                              None if protect is None else protect[np.ix_(ch, ant)], protect_rfi_ratio)
            out[ch] = _spread_weights(W, ant, A_arr.shape[1])
        return out[:, :, 0] if squeeze else out
    s, C, ev, U, mu, valid = _whiten_and_protect(F, noise)
    out = np.full(A_arr.shape, np.nan, dtype=np.complex128)
    delta = loading * mu
    ok = valid & positive_definite(ev, delta)
    if protect is not None:
        if np.any(ok):
            out[ok] = _protected_gsc_weights(
                C[ok], A_arr[ok], s[ok], mu[ok], protect[ok], loading=loading,
                protect_rfi_ratio=protect_rfi_ratio,
            )
        return out[:, :, 0] if squeeze else out
    if np.any(ok):
        d_tilde = s[ok, :, None] * A_arr[ok]
        v = np.einsum("cji,cjb->cib", U[ok].conj(), d_tilde)
        y = v / (ev[ok, :, None] + delta[ok, None, None])
        X = s[ok, :, None] * np.einsum("cij,cjb->cib", U[ok], y)
        out[ok] = _normalize_weights(X, A_arr[ok])
    return out[:, :, 0] if squeeze else out


def coarse_projector(
    F: np.ndarray,
    noise: np.ndarray,
    loading: float = 1.0,
    unit_clean: bool = True,
    dead_diag_frac: float | None = None,
) -> np.ndarray:
    """Beam-independent coarse-channel matrix M (chan, ant, ant) for online hot-reload.

    M = (F + loading * mu * S)^-1, optionally scaled by (1 + loading) * median(noise) when
    unit_clean=True so clean equal-noise channels approach the identity matrix. Applying
    w_b = M a_b / (a_b^H M a_b) reproduces mvdr_by_input for every beam simultaneously. The rows and
    columns of the inputs that are left out (usable_inputs) are 0.
    """
    loading = _check_loading(loading)
    used = usable_inputs(F, noise, dead_diag_frac)
    if not used.all():
        F, noise = np.asarray(F), np.asarray(noise)
        M = np.full(F.shape, np.nan, dtype=np.complex128)
        for ch, ant in _input_groups(used):
            sub = coarse_projector(F[np.ix_(ch, ant, ant)], noise[np.ix_(ch, ant)], loading, unit_clean)
            full = np.zeros((ch.size,) + F.shape[1:], dtype=np.complex128)
            full[np.ix_(np.arange(ch.size), ant, ant)] = sub
            M[ch] = np.where(np.all(np.isfinite(sub), axis=(1, 2), keepdims=True), full, np.nan)
        return M
    s, _, ev, U, mu, valid = _whiten_and_protect(F, noise)
    n_chan, n_ant = s.shape
    M = np.full((n_chan, n_ant, n_ant), np.nan, dtype=np.complex128)
    delta = loading * mu
    ok = valid & positive_definite(ev, delta)
    if np.any(ok):
        inv_lam = 1.0 / (ev[ok] + delta[ok, None])
        C_inv = (U[ok] * inv_lam[:, None, :]) @ np.conj(np.swapaxes(U[ok], -1, -2))
        Mv = s[ok, :, None] * C_inv * s[ok, None, :]
        if unit_clean:
            scale = (1.0 + loading) * np.median(np.asarray(noise, dtype=float)[ok], axis=1)
            Mv = Mv * scale[:, None, None]
        M[ok] = _hermitian(Mv)
    return M


@dataclass
class AdaptiveWngResult:
    """Outputs of adaptive_wng_mvdr."""

    weights: np.ndarray       # (chan, ant, beam) complex128, w^H a = 1 (NaN if singular)
    loading: np.ndarray       # (chan, beam) float64 chosen loading L per (chan, beam)
    rho2: np.ndarray          # (chan, beam) float64 overlap with dominant whitened eigenmode
    rfi_ratio: np.ndarray     # (chan,) float64 lambda_max / mu per channel
    blank_mask: np.ndarray    # (chan, beam) bool True where RFI hits main/grating lobe
    cap_total_met: np.ndarray  # (chan, beam) bool: finite weights within cap_total_db (or no cap set)
    used: np.ndarray          # (chan, ant) bool: inputs with a weight (usable_inputs)


def adaptive_wng_mvdr(
    F: np.ndarray,
    A: np.ndarray,
    noise: np.ndarray,
    cap_excess_db: float | None = 1.0,
    cap_total_db: float | None = None,
    blank_rho2: float | None = 0.5,
    rfi_ratio_min: float = 3.0,
    l_min: float = 0.05,
    l_max: float = 100.0,
    n_iter: int = 24,
    dead_diag_frac: float | None = None,
) -> AdaptiveWngResult:
    """Noise-whitened MVDR with Cox-Zeskind-Owen adaptive loading and main-lobe collision mask.

    Chooses the smallest loading L >= l_min per (channel, beam) satisfying:
      - excess noise penalty WNG_S(L) <= 10^(cap_excess_db / 10) (exact log-bisection), and
      - standard element WNG(L) <= 10^(cap_total_db / 10) when cap_total_db is set and can be met.
    The weights by the noise alone (L -> infinity) already have a WNG above 0 dB when the inputs are
    unequal. Where that WNG is not below cap_total_db, no loading meets the cap, so only
    cap_excess_db applies there and `cap_total_met` is False.
    Also flags `(rfi_ratio >= rfi_ratio_min) & (rho2 >= blank_rho2)` in `blank_mask` where an
    interferer collides with the beam main lobe or a grating lobe. Inputs without a valid noise or
    without power get the weight 0, and the WNG is that of the others (`used` in the result).
    """
    for name, cap in (("cap_excess_db", cap_excess_db), ("cap_total_db", cap_total_db)):
        if cap is not None and not float(cap) >= 0.0:
            raise ValueError(f"{name} must be >= 0 or None, got {cap}")
    if not (0.0 < l_min <= l_max < np.inf) or n_iter < 1:
        raise ValueError(f"need 0 < l_min <= l_max < inf and n_iter >= 1, got {l_min}, {l_max}, {n_iter}")
    if np.isnan(rfi_ratio_min) or (blank_rho2 is not None and np.isnan(blank_rho2)):
        raise ValueError(f"rfi_ratio_min and blank_rho2 must not be NaN, got {rfi_ratio_min} and {blank_rho2}")
    A_arr = np.asarray(A, dtype=np.complex128)
    if A_arr.ndim == 2:
        A_arr = A_arr[:, :, None]
    _check_beams(A_arr, F)
    n_chan, _, n_beam = A_arr.shape
    weights = np.full(A_arr.shape, np.nan, dtype=np.complex128)
    L_out = np.full((n_chan, n_beam), np.nan, dtype=float)
    rho2_out = np.full((n_chan, n_beam), np.nan, dtype=float)
    rfi_ratio = np.full(n_chan, np.nan, dtype=float)
    blank_mask = np.zeros((n_chan, n_beam), dtype=bool)
    cap_total_met = np.zeros((n_chan, n_beam), dtype=bool)
    used = usable_inputs(F, noise, dead_diag_frac)
    result = AdaptiveWngResult(weights, L_out, rho2_out, rfi_ratio, blank_mask, cap_total_met, used)
    if not used.all():
        F, noise = np.asarray(F), np.asarray(noise)
        for ch, ant in _input_groups(used):
            part = adaptive_wng_mvdr(F[np.ix_(ch, ant, ant)], A_arr[np.ix_(ch, ant)], noise[np.ix_(ch, ant)],
                                     cap_excess_db, cap_total_db, blank_rho2, rfi_ratio_min, l_min, l_max, n_iter)
            weights[ch] = _spread_weights(part.weights, ant, A_arr.shape[1])
            for name in ("loading", "rho2", "rfi_ratio", "blank_mask", "cap_total_met"):
                getattr(result, name)[ch] = getattr(part, name)
        return result

    s, _, ev, U, mu, valid = _whiten_and_protect(F, noise)
    valid &= positive_definite(ev, float(l_min) * mu)
    if not np.any(valid):
        return result

    ev_v = ev[valid]                                            # may be < 0, but ev + l_min mu > 0
    U_v = U[valid]
    mu_v = mu[valid]
    s_v = s[valid]
    A_v = A_arr[valid]
    n_v = ev_v.shape[0]

    rfi_v = ev_v[:, -1] / mu_v
    rfi_ratio[valid] = rfi_v

    d_tilde = s_v[:, :, None] * A_v
    v = np.einsum("cji,cjb->cib", U_v.conj(), d_tilde)
    p = np.abs(v) ** 2
    norm_d2 = np.sum(p, axis=1)                                 # (n_v, n_beam)
    rho2_v = np.where(norm_d2 > 0.0, p[:, -1, :] / norm_d2, 0.0)
    rho2_out[valid] = rho2_v

    if blank_rho2 is not None:
        blank_mask[valid] = (rfi_v[:, None] >= float(rfi_ratio_min)) & (rho2_v >= float(blank_rho2))

    def wng_excess(L_mat: np.ndarray) -> np.ndarray:
        delta = (L_mat * mu_v[:, None])[:, None, :]
        denom = ev_v[:, :, None] + delta
        with np.errstate(divide="ignore", invalid="ignore"):
            inv1 = np.sum(p / denom, axis=1)
            inv2 = np.sum(p / (denom ** 2), axis=1)
            return norm_d2 * inv2 / (inv1 ** 2)

    L_v = np.full((n_v, n_beam), float(l_min), dtype=float)
    # Dynamic upper bound per channel ensures even +30 dB interferers reach the 1/noise asymptote
    l_hi = np.broadcast_to(np.maximum(float(l_max), 100.0 * rfi_v)[:, None], (n_v, n_beam)).copy()

    if cap_excess_db is not None:
        cap_lin = 10.0 ** (float(cap_excess_db) / 10.0)
        lo = np.full((n_v, n_beam), np.log(l_min), dtype=float)
        hi = np.log(l_hi)
        need = wng_excess(L_v) > cap_lin
        at_max = need & (wng_excess(l_hi) > cap_lin)
        active = need & ~at_max
        for _ in range(n_iter):
            mid = 0.5 * (lo + hi)
            over = wng_excess(np.exp(mid)) > cap_lin
            lo = np.where(active & over, mid, lo)
            hi = np.where(active & ~over, mid, hi)
        L_v = np.where(active, np.exp(hi), np.where(at_max, l_hi, l_min))

    def build_weights(L_mat: np.ndarray) -> np.ndarray:
        delta = (L_mat * mu_v[:, None])[:, None, :]
        y = v / (ev_v[:, :, None] + delta)
        X = s_v[:, :, None] * np.einsum("cij,cjb->cib", U_v, y)
        return _normalize_weights(X, A_v)

    W_v = build_weights(L_v)

    if cap_total_db is not None:
        cap_tot = 10.0 ** (float(cap_total_db) / 10.0)
        w0 = white_noise_gain(W_v, A_v)
        w_noise = white_noise_gain((s_v ** 2)[:, :, None] * A_v, A_v)   # limit of a large loading
        bad = np.isfinite(w0) & (w0 > cap_tot) & (w_noise < cap_tot)
        if np.any(bad):
            ch_idx = np.flatnonzero(np.any(bad, axis=1))
            # 40 steps from L to l_hi of each (channel, beam), so that no channel depends on the others
            L_c, hi_c = L_v[ch_idx], l_hi[ch_idx]
            best_L = L_c.copy()
            for u in np.linspace(0.0, 1.0, 40)[1:]:
                cand_L = L_c * (hi_c / L_c) ** u
                delta = (cand_L * mu_v[ch_idx, None])[:, None, :]
                y = v[ch_idx] / (ev_v[ch_idx, :, None] + delta)
                Xc = s_v[ch_idx, :, None] * np.einsum("cij,cjb->cib", U_v[ch_idx], y)
                wc = white_noise_gain(Xc, A_v[ch_idx])
                fix = bad[ch_idx] & np.isfinite(wc) & (wc <= cap_tot)
                best_L = np.where(fix, cand_L, best_L)
                bad[ch_idx] &= ~fix
            best_L = np.where(bad[ch_idx], l_hi[ch_idx], best_L)
            L_v[ch_idx] = best_L
            W_v = build_weights(L_v)

    weights[valid] = W_v
    L_out[valid] = L_v
    wng = white_noise_gain(W_v, A_v)
    cap_total_met[valid] = np.isfinite(wng) & (cap_total_db is None or wng <= cap_tot * (1.0 + 1e-9))
    return result


class OperationalChangeTracker:
    """Strictly causal adaptive-forgetting covariance tracker for jumping RFI.

    Maintains a per-channel exponential moving average F_hat (rate `alpha`). Instead of
    triggering on K-scaled statistical non-stationarity (which fires on harmless sidereal
    sky drift when K ~ 3e6 samples/frame), it resets F_hat[c] = R_new[c] only when:
      1. Operational beam-power excess: max_b (w_b^H R_new w_b) / (w_b^H F_hat w_b) > 10^(excess_db/10)
         (requires passing the current weights W of shape (C, N, B)), OR
      2. RFI-gated dominant-subspace rotation: sin^2(theta) = 1 - |u1_new^H u1_old|^2 > angle_thresh
         in channels where lambda_max / mu > rfi_ratio_min (clean channels never trigger).

    A channel with NaN or Inf, with a negative power, or without power in any input in use (those with
    a valid noise, or all of them without `noise`), has no data in that frame: it keeps
    its state and is not a reset. `stale_frames` (C,) counts the frames since the last one with
    data, so that the caller can see an old state. A channel without data so far has a NaN state,
    and starts at its first frame with data.
    """

    def __init__(
        self,
        alpha: float = 1.0 / 30.0,
        excess_db: float | None = 1.0,
        angle_thresh: float | None = 0.25,
        rfi_ratio_min: float = 4.0,
        rfi_gate_excess: bool = True,
        noise: np.ndarray | None = None,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        if excess_db is not None and not excess_db >= 0.0:
            raise ValueError(f"excess_db must be >= 0 or None, got {excess_db}")
        if angle_thresh is not None and not 0.0 <= angle_thresh <= 1.0:
            raise ValueError(f"angle_thresh must be in [0, 1] or None, got {angle_thresh}")
        if np.isnan(rfi_ratio_min):
            raise ValueError("rfi_ratio_min must not be NaN")
        self.alpha = float(alpha)
        self.excess_lin = None if excess_db is None else 10.0 ** (float(excess_db) / 10.0)
        self.angle_thresh = None if angle_thresh is None else float(angle_thresh)
        self.rfi_ratio_min = float(rfi_ratio_min)
        self.rfi_gate_excess = bool(rfi_gate_excess)
        self.noise = None if noise is None else np.asarray(noise, dtype=float)
        self.state: np.ndarray | None = None
        self.stale_frames: np.ndarray | None = None
        self._u1_state: np.ndarray | None = None

    def _dominant_mode(self, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (u1 (C, N), rfi_ratio (C,)) in whitened coordinates if noise is given.

        Inputs without power or without a valid noise do not count for the noise floor mu. A
        channel with NaN or Inf gives zeros.
        """
        n_chan, n_ant = R.shape[:2]
        u1, ratio = np.zeros((n_chan, n_ant), dtype=np.complex128), np.zeros(n_chan)
        ok = np.all(np.isfinite(R.reshape(n_chan, -1)), axis=1)
        if not np.any(ok):
            return u1, ratio
        C_mat = _hermitian(R[ok])
        live = np.real(np.einsum("cii->ci", C_mat)) > 0.0
        if self.noise is not None:
            noise = self.noise[ok]
            good = np.isfinite(noise) & (noise > 0.0)
            s = np.zeros_like(noise)
            s[good] = 1.0 / np.sqrt(noise[good])
            C_mat = _hermitian(s[:, :, None] * C_mat * s[:, None, :])
            live &= good
        ev, U = np.linalg.eigh(C_mat)
        ev = np.maximum(ev, 0.0)
        m = live.sum(axis=1)                                    # the other n_ant - m eigenvalues are 0
        mu = np.zeros(ev.shape[0])
        for k in np.unique(m[m > 0]):
            mu[m == k] = reference_eigenvalue(ev[m == k, n_ant - k:], "noise")
        u1[ok] = U[:, :, -1]
        ratio[ok] = np.where(mu > 0.0, ev[:, -1] / np.where(mu > 0.0, mu, 1.0), 0.0)
        return u1, ratio

    def update(
        self,
        R_new: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ingest one new frame R_new (C, N, N) and return (updated_state, reset_mask (C,))."""
        R = np.asarray(R_new, dtype=np.complex128)
        if R.ndim != 3 or R.shape[1] != R.shape[2]:
            raise ValueError(f"R_new must have shape (chan, ant, ant), got {R.shape}")
        if self.state is not None and R.shape != self.state.shape:
            raise ValueError(f"R_new has shape {R.shape}, the state has {self.state.shape}")
        if self.noise is not None and self.noise.shape != R.shape[:2]:
            raise ValueError(f"noise must have shape {R.shape[:2]}, got {self.noise.shape}")
        n_chan = R.shape[0]
        power = np.real(np.einsum("cii->ci", R))
        if self.noise is not None:
            power = np.where(np.isfinite(self.noise) & (self.noise > 0.0), power, 0.0)
        fresh = (np.all(np.isfinite(R.reshape(n_chan, -1)), axis=1)
                 & np.all(power >= 0.0, axis=1) & np.any(power > 0.0, axis=1))
        R = _hermitian(np.where(fresh[:, None, None], R, 0.0))
        if self.state is None:
            self.state = np.full(R.shape, np.nan, dtype=np.complex128)
            self.stale_frames = np.zeros(n_chan, dtype=int)
        self.stale_frames = np.where(fresh, 0, self.stale_frames + 1)
        started = np.all(np.isfinite(self.state.reshape(n_chan, -1)), axis=1)
        both = fresh & started

        reset = np.zeros(n_chan, dtype=bool)
        use_excess = self.excess_lin is not None and weights is not None
        need_dom = (self.angle_thresh is not None) or (use_excess and self.rfi_gate_excess)
        if np.any(both) and need_dom:
            u1_new, rfi_new = self._dominant_mode(R)

        if np.any(both) and use_excess:
            W = np.asarray(weights, dtype=np.complex128)
            if W.ndim == 2:
                W = W[:, :, None]
            if W.shape[:2] != R.shape[:2]:
                raise ValueError(f"weights must have shape {R.shape[:2]} + (beam,), got {W.shape}")
            p_new = np.real(np.einsum("cib,cij,cjb->cb", W.conj(), R, W))
            p_old = np.real(np.einsum("cib,cij,cjb->cb", W.conj(), self.state, W))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where((p_old > 0.0) & np.isfinite(p_new), p_new / p_old, 1.0)
            ex_trig = np.max(ratio, axis=1) > self.excess_lin
            if self.rfi_gate_excess:
                ex_trig &= rfi_new >= self.rfi_ratio_min
            reset |= ex_trig

        if np.any(both) and self.angle_thresh is not None:
            assert self._u1_state is not None
            sin2 = 1.0 - np.abs(np.sum(u1_new.conj() * self._u1_state, axis=1)) ** 2
            reset |= (rfi_new >= self.rfi_ratio_min) & (sin2 > self.angle_thresh)
        reset &= both

        next_state = self.state.copy()
        next_state[both] = (1.0 - self.alpha) * self.state[both] + self.alpha * R[both]
        take = reset | (fresh & ~started)
        next_state[take] = R[take]
        self.state = next_state
        if self.angle_thresh is not None:
            self._u1_state, _ = self._dominant_mode(self.state)
        return self.state.copy(), reset
