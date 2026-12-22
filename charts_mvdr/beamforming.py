"""Steering vectors and beamformer weights (DFT and MVDR).

Sign convention (matches the Kotekan test_charts generator and the NumPy
correlator, R_ij = sum_t v_i v_j^*): a plane wave from direction cosines
(l, m) arrives at antenna n with voltage proportional to

    a_n(l, m) = exp(-j 2 pi f (l x_n + m y_n) / c).

Real CHARTS cubes are handled in the version-1 convention of charts_mvdr.real_io
(charts-utils before gains format 2; newer cubes are conjugated on load), which
follows the opposite sign. That charts-utils modelled the raw phase of
V_ab = x_a x_b^* as -2 pi f (tau_a - tau_b) with tau_n = -s.r_n / c
(cal.coordinates.geometric_visibility_phase), i.e. x_n ~ exp(+j 2 pi f s.r_n / c):
the antenna closer to the source receives the wavefront first. That model fits
the real fringes (11_fringe_coherence.py: coherence at +B, not -B), and the DFT
power towards the Sun confirms it (17_real_nulling.py --sign auto, corr_1027).
Real frames therefore need conjugated steering vectors (sign = -1 in
tracking.run_tracking); for a single east-west row this is indistinguishable
from a sign error in x, so the positions file must be right first.
"""
from __future__ import annotations

import numpy as np

C_LIGHT = 299_792_458.0  # m/s


def steering_vectors(l, m, freq_hz: float, pos_x, pos_y) -> np.ndarray:
    """Steering vectors for one or many directions; shape (n_dir, n_ant)."""
    l = np.atleast_1d(np.asarray(l, dtype=float))
    m = np.atleast_1d(np.asarray(m, dtype=float))
    x = np.asarray(pos_x, dtype=float)
    y = np.asarray(pos_y, dtype=float)
    delay = (l[:, None] * x[None, :] + m[:, None] * y[None, :]) / C_LIGHT
    return np.exp(-2j * np.pi * freq_hz * delay)


def grating_lobes(l0: float, m0: float, freq_hz: float, dx: float, dy: float,
                  max_order: int = 3) -> list:
    """Visible grating lobes of a beam steered to (l0, m0) on a rectangular grid.

    On a grid with spacings dx, dy the steering vector is periodic in l with
    period c / (f dx) and in m with period c / (f dy), so directions
    (l0 + p c / (f dx), m0 + q c / (f dy)) with integers (p, q) != (0, 0) have
    exactly the same steering vector as (l0, m0). An interferer there cannot be
    nulled without nulling the look direction. Only lobes inside the visible
    region l^2 + m^2 < 1 are returned, as (p, q, l, m) tuples ordered by (p, q).
    """
    pl, pm = C_LIGHT / (freq_hz * dx), C_LIGHT / (freq_hz * dy)
    lobes = []
    for p in range(-max_order, max_order + 1):
        for q in range(-max_order, max_order + 1):
            if p == 0 and q == 0:
                continue
            l, m = l0 + p * pl, m0 + q * pm
            if l * l + m * m < 1.0:
                lobes.append((p, q, float(l), float(m)))
    return lobes


def regular_grid_spacing(pos_x, pos_y, rtol: float = 1e-3):
    """Spacings (dx, dy) if the antennas lie on a rectangular grid, else None.

    The spacing along each axis is the smallest nonzero difference between
    distinct coordinates; the layout counts as a grid when every coordinate is
    an integer multiple of it (within rtol of the spacing) from the minimum.
    Used to decide whether grating lobes (grating_lobes) are well defined.
    """
    out = []
    for c in (np.asarray(pos_x, dtype=float), np.asarray(pos_y, dtype=float)):
        u = np.unique(np.round(c, 9))
        if u.size < 2:
            return None
        step = float(np.min(np.diff(u)))
        k = (c - c.min()) / step
        if np.max(np.abs(k - np.rint(k))) > rtol:
            return None
        out.append(step)
    return tuple(out)


def beam_response(w: np.ndarray, l, m, freq_hz: float, pos_x, pos_y) -> np.ndarray:
    """Power response |w^H a(l, m)|^2 of one beamformer towards many directions.

    For weights with unit gain towards the look direction (w^H d = 1, as DFT and
    MVDR weights from dft_weights / mvdr_weights) the response is 1 there, so
    10 log10 of it is the beam pattern in dB relative to the look direction.
    Returns an array with one value per direction.
    """
    A = steering_vectors(l, m, freq_hz, pos_x, pos_y)
    return np.abs(A.conj() @ np.asarray(w)) ** 2


def dft_weights(A: np.ndarray) -> np.ndarray:
    """DFT (conventional) weights w = a / N for each steering vector in A (n_dir, n_ant)."""
    A = np.atleast_2d(A)
    return A / A.shape[1]


LOADING_REFS = ("trace", "noise", "min", "absolute")


def noise_floor(R: np.ndarray) -> float:
    """Noise power per element estimated as the median eigenvalue of R.

    Robust as long as the number of sources is well below N/2 (checks #3, #7):
    source eigenvalues sit above the median and do not move it.
    """
    return float(np.median(np.linalg.eigvalsh(R)))


def _rounding(ev: np.ndarray) -> float:
    """Relative rounding level of the eigenvalues ev (..., n) of a matrix.

    NumPy always computes them in double precision: n eps. For a complex64 matrix (float32
    eigenvalues) the rounding of the matrix itself is larger: one eps of single precision.
    """
    return max(ev.shape[-1] * np.finfo(np.float64).eps, float(np.finfo(ev.dtype).eps))


def reference_eigenvalue(ev: np.ndarray, which: str) -> np.ndarray:
    """Eigenvalue that scales the loading: smallest ("min") or median ("noise", "median").

    ev: eigenvalues in ascending order (..., n). The result is 0 where that eigenvalue is only
    rounding noise. In a singular matrix the smallest eigenvalue is such noise, of either sign,
    and times a large loading it would look like a real loading.
    """
    ref = ev[..., 0] if which == "min" else np.median(ev, axis=-1)
    return np.where(ref > _rounding(ev) * ev[..., -1], ref, 0.0)


def positive_definite(ev: np.ndarray, delta) -> np.ndarray:
    """True where F + delta I is positive definite to working precision.

    ev: eigenvalues of F in ascending order (..., n); delta: loading per matrix (...). It is
    False for fewer samples than elements, an element with only zeros or two equal elements,
    when the loading adds nothing. MVDR has no answer there, so the functions of this package
    return NaN. An F that is a difference of cumulative sums (cadence, nulling) has more
    rounding than this, so two equal elements can still pass there.
    """
    return ev[..., 0] + delta > _rounding(ev) * (ev[..., -1] + delta)


def loading_delta(R: np.ndarray, loading: float, loading_ref: str, ev=None) -> float:
    """Diagonal loading delta = loading x the reference of mvdr_weights (same rule as the
    Kotekan chartsMVDRBeams stage). ev: eigenvalues of R in ascending order, if known."""
    if loading_ref == "trace":
        return loading * float(np.real(np.trace(R))) / R.shape[0]
    if loading_ref in ("noise", "min"):
        if not loading:
            return 0.0
        ev = np.linalg.eigvalsh(R) if ev is None else ev
        return loading * float(reference_eigenvalue(ev, loading_ref))
    if loading_ref == "absolute":
        return loading
    raise ValueError(f"loading_ref must be one of {LOADING_REFS}, got {loading_ref!r}")


def mvdr_weights(R: np.ndarray, A: np.ndarray, loading: float = 0.0,
                 loading_ref: str = "trace") -> np.ndarray:
    """MVDR weights w = (R + delta I)^-1 a / (a^H (R + delta I)^-1 a) per steering vector.

    The loading delta is ``loading`` times a reference set by ``loading_ref``:
      "trace"     mean eigenvalue trace(R)/N (default, backward compatible). It
                  grows with interference power, so a fixed fraction does not
                  give a fixed loading relative to the noise.
      "noise"     noise floor (median eigenvalue, see noise_floor). Recommended:
                  robust loading needs sigma_n^2 << delta << N * INR * sigma_n^2.
                  In the 03_validate_mvdr sweep (N = 64, INR = 20 dB, K = 1536),
                  10-1000 sigma_n^2 stayed within 0.5 dB of the optimum for
                  steering phase errors up to 5 deg rms (30-1000 for 15 deg).
      "min"       smallest eigenvalue of R: for small arrays, where interference lifts
                  the median.
      "absolute"  delta = loading, in the units of R.
    Returns an array with the same shape as A (n_dir, n_ant), NaN where R + delta I is not
    positive definite (see positive_definite).
    """
    A = np.atleast_2d(A)
    N = R.shape[0]
    none = np.full(A.shape, np.nan, dtype=np.complex128)
    if not np.isfinite(R).all():                          # eigvalsh would raise
        return none
    ev = np.linalg.eigvalsh(R)
    delta = loading_delta(R, loading, loading_ref, ev)
    if not positive_definite(ev, delta):
        return none
    Rl = R + delta * np.eye(N)
    X = np.linalg.solve(Rl, A.T)                          # (n_ant, n_dir) = R^-1 a
    denom = np.einsum("in,in->n", A.T.conj(), X)          # a^H R^-1 a
    return (X / denom).T


def beam_power(R: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Output power w^H R w for each weight vector in W (n_dir, n_ant)."""
    W = np.atleast_2d(W)
    return np.real(np.einsum("ni,ij,nj->n", W.conj(), R, W))


def lm_grid(n: int = 201, extent: float = 1.0):
    """Square (l, m) grid restricted to the visible region l^2 + m^2 < 1.

    Returns flattened l, m of the visible points and the boolean mask that maps
    them back onto the n x n grid.
    """
    ax = np.linspace(-extent, extent, n)
    L, M = np.meshgrid(ax, ax)
    mask = L ** 2 + M ** 2 < 1.0
    return L[mask], M[mask], mask


def refine_peak(fn, l0: float, m0: float, step: float, n: int = 7, n_iter: int = 5):
    """Maximize fn(l, m) near (l0, m0) with successively finer local grids.

    fn takes arrays of l and m and returns one value per direction. Each
    iteration evaluates an n x n grid spanning +-step around the current best
    point (visible region only) and shrinks step to the grid spacing, so the
    final resolution is step * (2 / (n - 1)) ** n_iter. Starting from a coarse
    image peak, step should be the coarse grid spacing.
    """
    l, m = float(l0), float(m0)
    for _ in range(n_iter):
        ax = np.linspace(-step, step, n)
        L, M = np.meshgrid(l + ax, m + ax)
        L, M = L.ravel(), M.ravel()
        vis = L ** 2 + M ** 2 < 1.0
        k = int(np.argmax(fn(L[vis], M[vis])))
        l, m = float(L[vis][k]), float(M[vis][k])
        step = 2.0 * step / (n - 1)
    return l, m


def fit_source_powers(R: np.ndarray, A: np.ndarray, fixed: dict | None = None):
    """Least-squares powers of sources with known steering vectors.

    Fits the off-diagonal entries of R with sum_k p_k a_k a_k^H, A of shape
    (n_src, N). The diagonal is excluded, so per-antenna noise (and any
    uncorrelated quantization distortion) does not bias the powers. Sources
    that are missing from A, move during the integration or have steering
    errors bias the fit; power_budget reports what the model leaves unexplained.

    fixed maps source indices to known powers: those terms are subtracted from
    R and only the others are fitted. Needed when steering vectors are (nearly)
    collinear, e.g. an interferer at a grating lobe of the look direction,
    where the joint fit cannot split the power between them.

    Returns (p, noise): p (n_src,) powers in the units of R, and noise (N,) the
    per-antenna remainder diag(R) - sum_k p_k |a_kn|^2.
    """
    A = np.atleast_2d(A)
    N = R.shape[0]
    fixed = dict(fixed or {})
    p = np.zeros(A.shape[0])
    Rf = np.array(R, dtype=complex)
    for k, pk in fixed.items():
        p[k] = pk
        Rf = Rf - pk * np.outer(A[k], A[k].conj())
    free = [k for k in range(A.shape[0]) if k not in fixed]
    if free:
        off = ~np.eye(N, dtype=bool)
        T = np.stack([np.outer(A[k], A[k].conj())[off] for k in free], axis=1)
        T_ri = np.concatenate([T.real, T.imag])
        b_ri = np.concatenate([Rf[off].real, Rf[off].imag])
        p[free] = np.linalg.lstsq(T_ri, b_ri, rcond=None)[0]
    noise = np.real(np.diag(R)) - (np.abs(A) ** 2 * p[:, None]).sum(axis=0)
    return p, noise


def power_budget(R: np.ndarray, w: np.ndarray, A: np.ndarray, p: np.ndarray,
                 noise: np.ndarray) -> dict:
    """Split the output power w^H R w of one beamformer with a source model.

    A (n_src, N) and p (n_src,) are the modelled sources and noise (N,) the
    per-antenna noise, e.g. from fit_source_powers. Returns
      total     w^H R w
      noise     sum_n |w_n|^2 noise_n (white-noise term, uses the measured
                per-antenna noise rather than a single floor)
      source    p_k |w^H a_k|^2 for each source (n_src,)
      residual  total - noise - sum(source): power the model does not explain
      wng       N ||w||^2, white-noise gain relative to the DFT (1 for w = a / N)
    """
    A = np.atleast_2d(A)
    total = float(np.real(np.vdot(w, R @ w)))
    noise_term = float(np.sum(np.abs(w) ** 2 * noise))
    source = np.asarray(p) * np.abs(A.conj() @ w) ** 2
    return {"total": total, "noise": noise_term, "source": source,
            "residual": total - noise_term - float(source.sum()),
            "wng": float(w.size * np.sum(np.abs(w) ** 2))}

