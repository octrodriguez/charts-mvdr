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
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .beamforming import positive_definite, reference_eigenvalue


def _hermitian(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + np.conj(np.swapaxes(M, -1, -2)))


def _whiten_and_protect(F: np.ndarray, noise: np.ndarray):
    """Return (s, C, ev, U, mu, valid_ch) for F (C, N, N) and noise (C, N)."""
    F = np.asarray(F, dtype=np.complex128)
    noise = np.asarray(noise, dtype=float)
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
    `protect_rfi_ratio * mu` (so protected sky sources and their small steering errors
    never enter the canceller), and cancels off-beam RFI via loaded GSC from the 1/noise
    quiescent beam.
    """
    n_chan, n_ant, n_beam = A.shape
    P_in = np.asarray(protect, dtype=np.complex128)
    if P_in.ndim == 2:
        P_in = P_in[:, :, None]
    if P_in.shape[:2] != (n_chan, n_ant):
        raise ValueError(f"protect must have shape ({n_chan}, {n_ant}, P), got {P_in.shape}")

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
        Q, R_qr = np.linalg.qr(Sp, mode="reduced")
        diag_r = np.abs(np.diag(R_qr))
        keep = diag_r > 1e-10 * np.max(diag_r, initial=0.0)
        if np.any(keep):
            Q = Q[:, keep]
            P_perp = eye - Q @ Q.conj().T
        else:
            P_perp = eye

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


def white_noise_gain(W: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Standard element WNG = (||a||^2 ||w||^2) / |w^H a|^2, linear (>= 1), shape (chan, beam)."""
    num = np.sum(np.abs(A) ** 2, axis=1) * np.sum(np.abs(W) ** 2, axis=1)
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
) -> np.ndarray:
    """Noise-whitened MVDR weights w (chan, ant, beam) with w^H a = 1.

    Equivalent to w proportional to (F + loading * mu * S)^-1 d, where S = diag(noise) and
    mu = median(eig(S^-1/2 F S^-1/2)). When `protect` is given, uses a subspace-restricted
    Generalized Sidelobe Canceller so protected sky sources do not self-null while off-beam
    RFI above `protect_rfi_ratio * mu` is still nulled. Returns NaN in singular channels.
    """
    A_arr = np.asarray(A, dtype=np.complex128)
    squeeze = A_arr.ndim == 2
    if squeeze:
        A_arr = A_arr[:, :, None]
    s, C, ev, U, mu, valid = _whiten_and_protect(F, noise)
    out = np.full(A_arr.shape, np.nan, dtype=np.complex128)
    if protect is not None:
        if np.any(valid):
            out[valid] = _protected_gsc_weights(
                C[valid], A_arr[valid], s[valid], mu[valid],
                np.asarray(protect)[valid], loading=loading,
                protect_rfi_ratio=protect_rfi_ratio,
            )
        return out[:, :, 0] if squeeze else out
    delta = float(loading) * mu
    ok = valid & positive_definite(ev, delta)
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
) -> np.ndarray:
    """Beam-independent coarse-channel matrix M (chan, ant, ant) for online hot-reload.

    M = (F + loading * mu * S)^-1, optionally scaled by (1 + loading) * median(noise) when
    unit_clean=True so clean equal-noise channels approach the identity matrix. Applying
    w_b = M a_b / (a_b^H M a_b) reproduces mvdr_by_input for every beam simultaneously.
    """
    s, _, ev, U, mu, valid = _whiten_and_protect(F, noise)
    n_chan, n_ant, _ = F.shape
    M = np.full((n_chan, n_ant, n_ant), np.nan, dtype=np.complex128)
    delta = float(loading) * mu
    ok = valid & positive_definite(ev, delta)
    if np.any(ok):
        inv_lam = 1.0 / (ev[ok] + delta[ok, None])
        C_inv = (U[ok] * inv_lam[:, None, :]) @ np.conj(np.swapaxes(U[ok], -1, -2))
        Mv = s[ok, :, None] * C_inv * s[ok, None, :]
        if unit_clean:
            scale = (1.0 + float(loading)) * np.median(noise[ok], axis=1)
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


def adaptive_wng_mvdr(
    F: np.ndarray,
    A: np.ndarray,
    noise: np.ndarray,
    cap_excess_db: float | None = 1.0,
    cap_total_db: float | None = 3.0,
    blank_rho2: float | None = 0.5,
    rfi_ratio_min: float = 3.0,
    l_min: float = 0.05,
    l_max: float = 100.0,
    n_iter: int = 24,
) -> AdaptiveWngResult:
    """Noise-whitened MVDR with Cox-Zeskind-Owen adaptive loading and main-lobe collision mask.

    Chooses the smallest loading L >= l_min per (channel, beam) satisfying:
      - excess noise penalty WNG_S(L) <= 10^(cap_excess_db / 10) (exact log-bisection), and
      - standard element WNG(L) <= 10^(cap_total_db / 10) when cap_total_db is set.
    Also flags `(rfi_ratio >= rfi_ratio_min) & (rho2 >= blank_rho2)` in `blank_mask` where an
    interferer collides with the beam main lobe or a grating lobe.
    """
    A_arr = np.asarray(A, dtype=np.complex128)
    if A_arr.ndim == 2:
        A_arr = A_arr[:, :, None]
    n_chan, _, n_beam = A_arr.shape

    s, _, ev, U, mu, valid = _whiten_and_protect(F, noise)
    weights = np.full(A_arr.shape, np.nan, dtype=np.complex128)
    L_out = np.full((n_chan, n_beam), np.nan, dtype=float)
    rho2_out = np.full((n_chan, n_beam), np.nan, dtype=float)
    rfi_ratio = np.full(n_chan, np.nan, dtype=float)
    blank_mask = np.zeros((n_chan, n_beam), dtype=bool)

    if not np.any(valid):
        return AdaptiveWngResult(weights, L_out, rho2_out, rfi_ratio, blank_mask)

    ev_v = np.maximum(ev[valid], 0.0)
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
        bad = np.isfinite(w0) & (w0 > cap_tot)
        if np.any(bad):
            ch_idx = np.flatnonzero(np.any(bad, axis=1))
            grid = np.geomspace(l_min, float(np.max(l_hi[ch_idx])), 40)
            best_L = L_v[ch_idx].copy()
            for lg in grid:
                cand_L = np.maximum(L_v[ch_idx], lg)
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
    return AdaptiveWngResult(weights, L_out, rho2_out, rfi_ratio, blank_mask)


class OperationalChangeTracker:
    """Strictly causal adaptive-forgetting covariance tracker for jumping RFI.

    Maintains a per-channel exponential moving average F_hat (rate `alpha`). Instead of
    triggering on K-scaled statistical non-stationarity (which fires on harmless sidereal
    sky drift when K ~ 3e6 samples/frame), it resets F_hat[c] = R_new[c] only when:
      1. Operational beam-power excess: max_b (w_b^H R_new w_b) / (w_b^H F_hat w_b) > 10^(excess_db/10)
         (requires passing the current weights W of shape (C, N, B)), OR
      2. RFI-gated dominant-subspace rotation: sin^2(theta) = 1 - |u1_new^H u1_old|^2 > angle_thresh
         in channels where lambda_max / mu > rfi_ratio_min (clean channels never trigger).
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
        self.alpha = float(alpha)
        self.excess_lin = None if excess_db is None else 10.0 ** (float(excess_db) / 10.0)
        self.angle_thresh = None if angle_thresh is None else float(angle_thresh)
        self.rfi_ratio_min = float(rfi_ratio_min)
        self.rfi_gate_excess = bool(rfi_gate_excess)
        self.noise = None if noise is None else np.asarray(noise, dtype=float)
        self.state: np.ndarray | None = None
        self._u1_state: np.ndarray | None = None

    def _dominant_mode(self, R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (u1 (C, N), rfi_ratio (C,)) in whitened coordinates if noise is given."""
        C_mat = _hermitian(R)
        if self.noise is not None:
            s = np.where(self.noise > 0.0, 1.0 / np.sqrt(np.maximum(self.noise, 1e-30)), 0.0)
            C_mat = _hermitian(s[:, :, None] * C_mat * s[:, None, :])
        ev, U = np.linalg.eigh(C_mat)
        mu = reference_eigenvalue(np.maximum(ev, 0.0), "noise")
        ratio = np.where(mu > 0.0, ev[:, -1] / np.where(mu > 0.0, mu, 1.0), 0.0)
        return U[:, :, -1], ratio

    def update(
        self,
        R_new: np.ndarray,
        weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ingest one new frame R_new (C, N, N) and return (updated_state, reset_mask (C,))."""
        R = _hermitian(np.asarray(R_new, dtype=np.complex128))
        n_chan = R.shape[0]
        if self.state is None:
            self.state = R.copy()
            if self.angle_thresh is not None:
                self._u1_state, _ = self._dominant_mode(self.state)
            return self.state.copy(), np.zeros(n_chan, dtype=bool)

        reset = np.zeros(n_chan, dtype=bool)
        need_dom = (self.angle_thresh is not None) or (self.excess_lin is not None and self.rfi_gate_excess)
        u1_new, rfi_new = self._dominant_mode(R) if need_dom else (None, None)

        if self.excess_lin is not None and weights is not None:
            W = np.asarray(weights, dtype=np.complex128)
            if W.ndim == 2:
                W = W[:, :, None]
            p_new = np.real(np.einsum("cib,cij,cjb->cb", W.conj(), R, W))
            p_old = np.real(np.einsum("cib,cij,cjb->cb", W.conj(), self.state, W))
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where((p_old > 0.0) & np.isfinite(p_new), p_new / p_old, 1.0)
            ex_trig = np.max(ratio, axis=1) > self.excess_lin
            if self.rfi_gate_excess:
                assert rfi_new is not None
                ex_trig &= rfi_new >= self.rfi_ratio_min
            reset |= ex_trig

        if self.angle_thresh is not None:
            assert u1_new is not None and rfi_new is not None and self._u1_state is not None
            sin2 = 1.0 - np.abs(np.sum(u1_new.conj() * self._u1_state, axis=1)) ** 2
            reset |= (rfi_new >= self.rfi_ratio_min) & (sin2 > self.angle_thresh)

        next_state = (1.0 - self.alpha) * self.state + self.alpha * R
        if np.any(reset):
            next_state[reset] = R[reset]
        self.state = next_state
        if self.angle_thresh is not None:
            self._u1_state, _ = self._dominant_mode(self.state)
        return self.state.copy(), reset
