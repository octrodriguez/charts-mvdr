"""NumPy reference of the Kotekan KLT slow path (chartsKltSpatialFilter) and of the tracker's KLT
weights (cudaDirectBeamTracker).

Port of KltSpatialFilterEngine::solve_from_accumulated at kotekan_charts_next e93cf5c (the engine
is unchanged since cb82968; kotekan#71 only conjugates the unpacked product):

    E = https://github.com/charts-experiment/kotekan/blob/e93cf5c3270663f29992fc06448428823c60cdf4
    E/lib/utils/chartsKltSpatialFilter.cpp#L474-L865       solve_from_accumulated
    E/lib/utils/chartsKltSpatialFilter.cpp#L79-L109        unpack_astron_scaled
    E/lib/utils/chartsKltSpatialFilter.cpp#L294-L400       complex_qr_full
    E/lib/cuda/cudaDirectBeamTracker.cu#L293-L440          apply_klt_spatial_filter_weights_kernel
    https://github.com/charts-experiment/kotekan/blob/1144fe3b53cb7d19c7ba0184f613be49abdc7722
    /lib/utils/chartsKltSpatialFilter.cpp#L79-L110          unpack with -Im (kotekan#71)

Per channel with enough valid samples (all matrices in correlator element order):

1. R = S / n_valid from the stored lower block triangle, mirrored to a Hermitian matrix (L79).
   e93cf5c uses the stored product S as is; kotekan#71 uses R = conj(S), which is the covariance
   of the CHARTS voltage v for F-engine bytes (``conjugate_stored``).
2. Elements: unmasked, auto power > 1e-12, and a finite non-zero gain when gains are given
   (v_obs = g v). F_cal = G^-1 R G^-H, symmetrized, diagonal clipped at 0 (L557, L588).
3. C = D^-1 F_cal D^-1 with D = sqrt(diag F_cal): total-power normalization (L606).
4. Protected directions s_q (unit vectors (l, m, n)): columns D^-1 a(s_q), a = exp(-j k p.s),
   Householder QR with rank tolerance 1e-10 max(1, ||.||_F) and at most min(p, n // 2) columns;
   Q_prot (n x r) spans them and B (n x (n - r)) is its orthonormal complement (L294, L621).
5. R_perp = B^H C B, eigenvalues in descending order, lambda_med their median (L652, L686). The
   channel is active when lambda_1 / lambda_med > rfi_threshold; it nulls its first mode and
   adds modes while lambda_m > mode_threshold lambda_med, up to max_null_modes and n - r - 1
   (L691).
6. eps = loading lambda_med and K = I / (lambda_med + eps) + sum over the remaining modes of
   (1 / (lambda_m + eps) - 1 / (lambda_med + eps)) u_m u_m^H with u = B V (L706, L726).
7. Each interference mode gives r_m = sqrt(delta_m) u_m + Q_prot Q_prot^H C u_m / sqrt(delta_m)
   (protected part clipped at 10 sqrt(delta_m)), delta_m = max(lambda_m - lambda_med,
   1e-12 lambda_med), and the Sherman-Morrison downdate K <- K - K r r^H K / (1/gamma + r^H K r)
   with 1/gamma = 1e-4 (hard nulls) or 1 (L753).
8. K_cal = (lambda_med + eps) D^-1 K D^-1, zero outside the selected elements (L833). Kotekan
   stores it in float32; this module keeps float64.

The tracker beam is y = sum_e w_e x_e with DAS weights w = t exp(+j k p.d) c and, on an active
channel, KLT weights w = conj(b) c, b = |s|^2 K s / (s^H K s), s = t exp(-j k p.d) (t the taper,
c the calibration correctors), unless the white-noise gain |s|^2 |K s|^2 / |s^H K s|^2 exceeds
max_wng_db (the DAS weights are kept). The weights assume x = v (kotekan#71: the tracker decodes
the real part from the low nibble, x = j v for F-engine bytes); with x = conj(v) (e93cf5c) the
operator built from S and the voltages share a domain, but the protected and look directions
are mirrored.

The Sun ephemeris, celestial protected sources and the fast/slow bridge are not ported: pass
every protected direction explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SPEED_OF_LIGHT = 299792458.0


@dataclass
class KltParams:
    """KltSpatialFilterParams defaults (chartsKltSpatialFilter.hpp) that the slow path uses."""

    block_size: int = 2
    samples_per_frame: float = 15360.0
    protect: bool = True                 # False: KLT_ONLY (no protected subspace)
    whiten_background: bool = True       # False: OSP_ONLY (no background whitening)
    hard_null_rfi_modes: bool = True
    rfi_eigenvalue_ratio_threshold: float = 10.0
    mode_eigenvalue_ratio_threshold: float = 6.0
    max_null_modes: int = 4
    diagonal_loading: float = 0.05
    max_wng_db: float = 6.0
    min_valid_sample_fraction: float = 0.10


@dataclass
class ChannelSolution:
    """Slow-path result for one channel (elements in correlator order)."""

    K: np.ndarray            # (N, N) complex operator, zero outside `elements`
    active: bool
    nulled_modes: int
    eig_ratio: float
    elements: np.ndarray     # selected element indices
    protected_rank: int


def vis_ints_per_freq(n_elem: int, block_size: int = 2) -> int:
    """int64 values per channel in the stored lower block triangle."""
    n_rec = n_elem // block_size
    return n_rec * (n_rec + 1) // 2 * block_size * block_size * 2


def pack_astron(S: np.ndarray, block_size: int = 2) -> np.ndarray:
    """Lower block triangle of S (n, n) as the correlator stores it (int64, rounded)."""
    n = S.shape[-1]
    out = np.zeros(vis_ints_per_freq(n, block_size), dtype=np.int64)
    n_rec = n // block_size
    for ry in range(n_rec):
        for rx in range(ry + 1):
            blk = ry * (ry + 1) // 2 + rx
            for py in range(block_size):
                for px in range(block_size):
                    idx = ((blk * block_size + py) * block_size + px) * 2
                    v = S[ry * block_size + py, rx * block_size + px]
                    out[idx] = np.int64(np.round(v.real))
                    out[idx + 1] = np.int64(np.round(v.imag))
    return out


def unpack_astron(vis: np.ndarray, n_elem: int, block_size: int = 2, scale: float = 1.0,
                  conjugate_stored: bool = True) -> np.ndarray:
    """Hermitian (n, n) matrix from one channel of stored sums (unpack_astron_scaled).

    Stored blocks are read as written (both halves of the diagonal blocks); the other upper
    entries are the conjugates of the lower ones. conjugate_stored=True negates the imaginary
    part (kotekan#71), False reads the stored product as is (e93cf5c).
    """
    vis = np.asarray(vis)
    full = np.zeros((n_elem, n_elem), dtype=complex)
    stored = np.zeros((n_elem, n_elem), dtype=bool)
    sign = -1.0 if conjugate_stored else 1.0
    n_rec = n_elem // block_size
    for ry in range(n_rec):
        for rx in range(ry + 1):
            blk = ry * (ry + 1) // 2 + rx
            for py in range(block_size):
                for px in range(block_size):
                    idx = ((blk * block_size + py) * block_size + px) * 2
                    ey, ex = ry * block_size + py, rx * block_size + px
                    full[ey, ex] = complex(float(vis[idx]), sign * float(vis[idx + 1])) * scale
                    stored[ey, ex] = True
    missing = ~stored
    full[missing] = np.conj(full.T[missing])
    return full


def _householder_qr(S_hat: np.ndarray, rank_tol: float = 1.0e-10):
    """complex_qr_full: (Q_prot (n, r), B (n, n - r)) for the columns of S_hat (n, p)."""
    n, p = S_hat.shape
    Q = np.eye(n, dtype=complex)
    if p == 0:
        return Q[:, :0], Q
    W = S_hat.astype(complex).copy()
    cutoff = rank_tol * max(1.0, float(np.sqrt(np.sum(np.abs(W) ** 2))))
    max_rank = max(0, min(p, n // 2))
    r = 0
    for col in range(p):
        if r >= max_rank:
            break
        x = W[r:, col]
        col_norm = float(np.sqrt(np.sum(np.abs(x) ** 2)))
        if not np.isfinite(col_norm) or col_norm <= cutoff:
            continue
        x0 = x[0]
        phase = x0 / abs(x0) if abs(x0) > 0.0 else 1.0 + 0.0j
        v = x.copy()
        v[0] = x0 + phase * col_norm          # x0 - alpha, alpha = -phase |x|
        vnorm2 = float(np.sum(np.abs(v) ** 2))
        if vnorm2 <= 0.0:
            continue
        v /= np.sqrt(vnorm2)
        W[r:, col:] -= 2.0 * np.outer(v, v.conj() @ W[r:, col:])
        Q[:, r:] -= 2.0 * np.outer(Q[:, r:] @ v, v.conj())
        r += 1
    return Q[:, :r].copy(), Q[:, r:].copy()


def steering(pos: np.ndarray, lmn, freq_hz: float) -> np.ndarray:
    """exp(-j k p.s) for element positions pos (N, 3) in metres and unit vectors lmn (..., 3)."""
    k = 2.0 * np.pi * freq_hz / SPEED_OF_LIGHT
    return np.exp(-1j * k * (np.asarray(lmn, dtype=float) @ np.asarray(pos, dtype=float).T))


def solve_channel(R: np.ndarray, pos: np.ndarray, freq_hz: float, params: KltParams | None = None,
                  gains: np.ndarray | None = None, mask: np.ndarray | None = None,
                  protected_lmn=()) -> ChannelSolution:
    """Slow-path operator of one channel from its covariance R (N, N) (steps 2-8).

    gains: (N,) voltage gains (v_obs = g v) or None; mask: (N,) bool or None (all elements);
    protected_lmn: unit vectors (l, m, n) of the protected directions.
    """
    p = params or KltParams()
    R = np.asarray(R, dtype=complex)
    N = R.shape[0]
    K_full = np.zeros((N, N), dtype=complex)
    auto = R.diagonal().real
    keep = np.isfinite(auto) & (auto > 1.0e-12)
    if mask is not None:
        keep &= np.asarray(mask, dtype=bool)
    inv_g = np.ones(N, dtype=complex)
    if gains is not None:
        g = np.asarray(gains, dtype=complex)
        ag = np.abs(g)
        good = np.isfinite(g.real) & np.isfinite(g.imag) & np.isfinite(ag) & (ag > 1.0e-30)
        keep &= good
        inv_g = np.where(good, 1.0 / np.where(good, g, 1.0), 0.0)
    idx = np.flatnonzero(keep)
    n = idx.size
    empty = ChannelSolution(K_full, False, 0, 1.0, idx, 0)
    if n < 4:
        return empty

    sub = R[np.ix_(idx, idx)] * inv_g[idx][:, None] * np.conj(inv_g[idx])[None, :]
    F = 0.5 * (sub + sub.conj().T)
    np.fill_diagonal(F, np.maximum(0.0, sub.diagonal().real))
    d_inv = 1.0 / np.sqrt(np.maximum(F.diagonal().real, 1.0e-12))
    C = F * d_inv[:, None] * d_inv[None, :]

    prot = [np.asarray(s, dtype=float) for s in protected_lmn
            if s[2] > 0.0 and s[0] * s[0] + s[1] * s[1] <= 1.0001] if p.protect else []
    if prot:
        S_hat = steering(pos[idx], np.array(prot), freq_hz).T * d_inv[:, None]
        Q_prot, B = _householder_qr(S_hat)
    else:
        Q_prot, B = np.zeros((n, 0), dtype=complex), np.eye(n, dtype=complex)
    r = Q_prot.shape[1]
    n_comp = n - r
    if n_comp < 2:
        return ChannelSolution(K_full, False, 0, 1.0, idx, r)

    R_perp = C if r == 0 else B.conj().T @ C @ B
    ev, V = np.linalg.eigh(R_perp)
    ev, V = ev[::-1], V[:, ::-1]
    lam_med = max(float(np.median(ev)), 1.0e-12)
    eig_ratio = float(ev[0] / lam_med)
    if eig_ratio <= p.rfi_eigenvalue_ratio_threshold:
        return ChannelSolution(K_full, False, 0, eig_ratio, idx, r)

    max_k = max(1, min(p.max_null_modes, n_comp - 1))
    k_null = 1
    for m in range(1, max_k):
        if ev[m] > p.mode_eigenvalue_ratio_threshold * lam_med:
            k_null += 1
        else:
            break

    eps = max(p.diagonal_loading, 1.0e-6) * lam_med
    prot_weight = 1.0 / (lam_med + eps)
    U = V if r == 0 else B @ V
    K = prot_weight * np.eye(n, dtype=complex)
    if p.whiten_background:
        w = 1.0 / (np.maximum(ev[k_null:], 0.0) + eps) - prot_weight
        w = np.where(np.abs(w) <= 1.0e-18, 0.0, w)
        Ub = U[:, k_null:]
        K = K + (Ub * w[None, :]) @ Ub.conj().T
        np.fill_diagonal(K, K.diagonal().real)

    inv_gamma = 1.0e-4 if (not p.whiten_background or p.hard_null_rfi_modes) else 1.0
    for m in range(k_null):
        delta = max(ev[m] - lam_med, 1.0e-12 * lam_med)
        sq = np.sqrt(delta)
        u = U[:, m]
        r_m = sq * u
        if r > 0:
            q = Q_prot @ (Q_prot.conj().T @ (C @ u)) / sq
            q_norm = float(np.sqrt(np.sum(np.abs(q) ** 2)))
            if q_norm > 10.0 * sq:
                q *= 10.0 * sq / q_norm
            r_m = r_m + q
        z = K @ r_m
        denom = inv_gamma + float(np.real(np.vdot(r_m, z)))
        if np.isfinite(denom) and denom > 1.0e-18:
            K = K - np.outer(z, z.conj()) / denom
            np.fill_diagonal(K, np.maximum(0.0, K.diagonal().real))

    K_cal = (lam_med + eps) * K * d_inv[:, None] * d_inv[None, :]
    upper = np.triu(K_cal, 1)
    K_cal = upper + upper.conj().T + np.diag(K_cal.diagonal().real)
    K_full[np.ix_(idx, idx)] = K_cal
    return ChannelSolution(K_full, True, k_null, eig_ratio, idx, r)


def solve_from_accumulated(vis_sum: np.ndarray, valid_samples, n_frames: int, pos: np.ndarray,
                           freqs_hz, params: KltParams | None = None, gains=None, mask=None,
                           protected_lmn=(), conjugate_stored: bool = True):
    """Slow path over all channels of accumulated sums vis_sum (F, ints_per_freq).

    valid_samples: (F,) valid samples per channel; gains: (F, N) or None. Returns
    (K (F, N, N), active (F,), nulled_modes (F,), eig_ratio (F,)). Channels with fewer valid
    samples than max(N, min_valid_sample_fraction n_frames samples_per_frame) are skipped.
    """
    p = params or KltParams()
    if n_frames <= 0:
        raise ValueError("n_frames must be positive")
    freqs = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
    F, N = freqs.size, np.asarray(pos).shape[0]
    vis_sum = np.asarray(vis_sum).reshape(F, -1)
    nominal = n_frames * max(1.0, p.samples_per_frame)
    min_valid = max(float(N), p.min_valid_sample_fraction * nominal)
    K = np.zeros((F, N, N), dtype=complex)
    active = np.zeros(F, dtype=bool)
    modes = np.zeros(F, dtype=int)
    ratio = np.ones(F)
    for f in range(F):
        nv = float(valid_samples[f]) if f < len(valid_samples) else nominal
        if nv < min_valid:
            continue
        R = unpack_astron(vis_sum[f], N, p.block_size, 1.0 / nv, conjugate_stored)
        sol = solve_channel(R, pos, freqs[f], p, None if gains is None else gains[f], mask,
                            protected_lmn)
        K[f], active[f], modes[f], ratio[f] = sol.K, sol.active, sol.nulled_modes, sol.eig_ratio
    return K, active, modes, ratio


def das_weights(pos: np.ndarray, look_lmn, freq_hz: float, taper=None, correctors=None):
    """Tracker DAS weights w = t exp(+j k p.d) c (the beam is y = sum_e w_e x_e)."""
    t = np.ones(len(pos)) if taper is None else np.asarray(taper, dtype=float)
    c = 1.0 if correctors is None else np.asarray(correctors)
    return t * np.conj(steering(pos, look_lmn, freq_hz)) * c


def klt_weights(K: np.ndarray, pos: np.ndarray, look_lmn, freq_hz: float, taper=None,
                correctors=None, max_wng_db: float = 6.0):
    """Tracker KLT weights conj(b) c for one channel; returns (w, wng, applied).

    When the white-noise gain test fails the tracker keeps the DAS weights: w is then
    das_weights(...) and applied is False.
    """
    t = np.ones(len(pos)) if taper is None else np.asarray(taper, dtype=float)
    s = t * steering(pos, look_lmn, freq_hz)
    u = K @ s
    sn = float(np.sum(np.abs(s) ** 2))
    d = np.vdot(s, u)
    un = float(np.sum(np.abs(u) ** 2))
    d2 = abs(d) ** 2
    wng = sn * un / d2 if d2 > 0.0 else np.inf
    ok = sn > 0.0 and d.real > 1.0e-12 and d2 > 1.0e-24 and np.isfinite(wng)
    ok = ok and wng <= 10.0 ** (max(0.0, max_wng_db) / 10.0)
    if not ok:
        return das_weights(pos, look_lmn, freq_hz, taper, correctors), wng, False
    c = 1.0 if correctors is None else np.asarray(correctors)
    return np.conj(sn * u / d) * c, wng, True


def cosine_pedestal_taper(pos: np.ndarray, pedestal: float = 0.25) -> np.ndarray:
    """Tracker default taper (taper_type cosine_pedestal), separable over the bounding box,
    normalized to sum t^2 = 1."""
    pos = np.asarray(pos, dtype=float)
    p = min(max(pedestal, 0.05), 1.0)

    def w1(u):
        a = np.minimum(1.0, np.abs(u))
        return p + (1.0 - p) * 0.5 * (1.0 + np.cos(np.pi * a))

    out = np.ones(len(pos))
    for axis in (0, 1):
        lo, hi = pos[:, axis].min(), pos[:, axis].max()
        c, half = 0.5 * (lo + hi), max(1e-6, 0.5 * (hi - lo))
        out *= w1((pos[:, axis] - c) / half)
    return out / np.sqrt(np.sum(out ** 2))
