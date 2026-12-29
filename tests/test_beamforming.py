"""Tests for charts_mvdr.beamforming: MVDR diagonal loading references."""

import numpy as np
import pytest

from charts_mvdr import sim_cpu as sc
from charts_mvdr.beamforming import loading_delta, mvdr_weights, noise_floor, reference_eigenvalue
from charts_mvdr.nulling import mvdr_filter
from charts_mvdr.tracking import batched_mvdr

F0 = 344.1e6
SUN, RFI = (0.47, 0.48), (-0.830, -0.482)


def covariance(rfi_power, sigma=1.0):
    scn = sc.Scenario(freqs_hz=[F0], noise_sigma=sigma,
                      sources=[sc.Source(*SUN, power=1.0, name="sun"),
                               sc.Source(*RFI, power=rfi_power, name="rfi")])
    return sc.analytic_covariance(scn)[0], sc.steer(F0, *SUN, scn.positions)


def explicit(R, a, delta):
    Ri_a = np.linalg.solve(R + delta * np.eye(R.shape[0]), a)
    return Ri_a / np.vdot(a, Ri_a)


def test_noise_floor_is_sigma_n2_for_few_sources():
    R, _ = covariance(100.0, sigma=1.3)
    assert noise_floor(R) == pytest.approx(2 * 1.3**2)


@pytest.mark.parametrize("ref,delta_fn", [
    ("trace", lambda R: 0.1 * np.real(np.trace(R)) / R.shape[0]),
    ("noise", lambda R: 0.1 * noise_floor(R)),
    ("absolute", lambda R: 0.1),
])
def test_loading_references(ref, delta_fn):
    R, a = covariance(50.0)
    w = mvdr_weights(R, a, loading=0.1, loading_ref=ref)[0]
    np.testing.assert_allclose(w, explicit(R, a, delta_fn(R)), rtol=1e-10, atol=1e-12)


def test_default_is_backward_compatible():
    R, a = covariance(50.0)
    np.testing.assert_allclose(mvdr_weights(R, a, 0.05)[0],
                               mvdr_weights(R, a, 0.05, loading_ref="trace")[0])


def test_noise_reference_independent_of_interference_power():
    """Same loading in noise units gives the same delta whatever the INR;
    the trace reference scales with the interferer power."""
    deltas_noise, deltas_trace = [], []
    for p in (1.0, 100.0, 10000.0):
        R, _ = covariance(p)
        deltas_noise.append(10 * noise_floor(R))
        deltas_trace.append(10 * np.real(np.trace(R)) / R.shape[0])
    assert np.ptp(deltas_noise) < 1e-9
    assert deltas_trace[-1] / deltas_trace[0] > 1000


def test_noise_loading_keeps_null():
    R, a = covariance(1e4)                       # INR 37 dB per element
    w = mvdr_weights(R, a, loading=10, loading_ref="noise")[0]
    a_rfi = sc.steer(F0, *RFI, sc.grid_positions())
    assert 10 * np.log10(abs(np.vdot(w, a_rfi)) ** 2) < -40
    assert abs(np.vdot(w, a)) == pytest.approx(1.0)


def test_invalid_reference():
    R, a = covariance(1.0)
    with pytest.raises(ValueError):
        mvdr_weights(R, a, 0.1, loading_ref="median")


# --- look refinement and power budget ----------------------------------------

from charts_mvdr.beamforming import (beam_power, dft_weights, fit_source_powers,  # noqa: E402
                                     power_budget, refine_peak, steering_vectors)

LOOK_TRUE = (0.4677, 0.4801)


def scene(noise_per_ant=None, rfi_power=30.0):
    scn = sc.Scenario(freqs_hz=[F0], noise_sigma=1.7,
                      sources=[sc.Source(*LOOK_TRUE, power=0.45, name="sun"),
                               sc.Source(*RFI, power=rfi_power, name="rfi")])
    R = sc.analytic_covariance(scn)[0]
    if noise_per_ant is not None:
        R = R + np.diag(noise_per_ant)
    x, y = scn.positions[:, 0], scn.positions[:, 1]
    return R, x, y


def test_refine_peak_recovers_off_grid_source():
    # Clean channel, as in 05: in an RFI channel the DFT sidelobes of the
    # interferer shift the peak (by ~0.015 in l, m for this scene).
    R, x, y = scene(rfi_power=0.0)
    def dft_power(L, M):
        return beam_power(R, dft_weights(steering_vectors(L, M, F0, x, y)))
    l, m = refine_peak(dft_power, 0.4625, 0.475, step=0.0125)
    assert abs(l - LOOK_TRUE[0]) < 2e-4 and abs(m - LOOK_TRUE[1]) < 2e-4


def test_fit_source_powers_ignores_per_antenna_noise():
    extra = np.linspace(0.0, 3.0, 64)
    R, x, y = scene(noise_per_ant=extra)
    A = steering_vectors([LOOK_TRUE[0], RFI[0]], [LOOK_TRUE[1], RFI[1]], F0, x, y)
    p, noise = fit_source_powers(R, A)
    np.testing.assert_allclose(p, [0.45, 30.0], rtol=1e-9)
    np.testing.assert_allclose(noise, 2 * 1.7**2 + extra, rtol=1e-9)


@pytest.mark.parametrize("beam", ["dft", "mvdr"])
def test_power_budget_closes_with_exact_model(beam):
    R, x, y = scene(noise_per_ant=np.linspace(0.0, 3.0, 64))
    A = steering_vectors([LOOK_TRUE[0], RFI[0]], [LOOK_TRUE[1], RFI[1]], F0, x, y)
    d = A[:1]
    w = dft_weights(d)[0] if beam == "dft" else mvdr_weights(R, d)[0]
    p, noise = fit_source_powers(R, A)
    b = power_budget(R, w, A, p, noise)
    assert b["residual"] == pytest.approx(0.0, abs=1e-9)
    assert b["source"][0] == pytest.approx(0.45)          # distortionless: |w^H d| = 1
    assert b["wng"] >= 1.0 - 1e-12
    if beam == "mvdr":
        assert b["source"][1] < 1e-6 * b["source"][0]     # interferer nulled


# --- beam_response, regular_grid_spacing ------------------------------------

from charts_mvdr.beamforming import (beam_response, grating_lobes,  # noqa: E402
                                     regular_grid_spacing)


def _grid(nx=8, ny=8, d=0.6):
    k = np.arange(nx * ny)
    return (k % nx) * d, (k // nx) * d


def test_regular_grid_spacing():
    x, y = _grid(8, 4, 0.6)
    assert regular_grid_spacing(x, y) == pytest.approx((0.6, 0.6))
    x2 = x.copy(); x2[5] += 0.07
    assert regular_grid_spacing(x2, y) is None
    assert regular_grid_spacing(np.zeros(4), np.arange(4.0)) is None


def test_beam_response_dft_look_and_grating_lobe():
    x, y = _grid()
    f = 399e6
    d = steering_vectors(0.4677, 0.4801, f, x, y)
    w = dft_weights(d)[0]
    assert beam_response(w, 0.4677, 0.4801, f, x, y)[0] == pytest.approx(1.0)
    lobes = grating_lobes(0.4677, 0.4801, f, 0.6, 0.6)
    assert lobes
    for _, _, l, m in lobes:
        assert beam_response(w, l, m, f, x, y)[0] == pytest.approx(1.0, abs=1e-9)


def test_beam_response_mvdr_null_and_unit_gain():
    x, y = _grid()
    f = 350e6
    d = steering_vectors(0.2, 0.1, f, x, y)
    a = steering_vectors(-0.3, 0.4, f, x, y)
    R = np.eye(64) + 0.1 * np.outer(d[0], d[0].conj()) + 100.0 * np.outer(a[0], a[0].conj())
    w = mvdr_weights(R, d)[0]
    assert beam_response(w, 0.2, 0.1, f, x, y)[0] == pytest.approx(1.0)
    assert beam_response(w, -0.3, 0.4, f, x, y)[0] < 1e-4
    # vectorized over directions
    assert beam_response(w, [0.2, -0.3], [0.1, 0.4], f, x, y).shape == (2,)


def test_reference_eigenvalue_is_zero_for_rounding_noise():
    """n eps lambda_max = 40 eps here; the median is not touched."""
    eps = np.finfo(float).eps
    ev = np.array([[lo, 2.0, 3.0, 10.0] for lo in (1.0, 400 * eps, 20 * eps, -20 * eps, -1e-3)])
    np.testing.assert_array_equal(reference_eigenvalue(ev, "min"), [1.0, 400 * eps, 0, 0, 0])
    np.testing.assert_array_equal(reference_eigenvalue(ev, "median"), 2.5)
    # single precision: one eps (1.2e-7), whatever n is, because the solver works in double
    single = np.array([[lo] + 63 * [1.0] for lo in (1e-7, 1e-6)], dtype=np.float32)
    np.testing.assert_array_equal(reference_eigenvalue(single, "min"), single[:, 0] * [0, 1])
    assert loading_delta(np.diag([-1e-3, 2, 3, 10]), 50.0, "min") == 0


def draws(rng, n, kind, m=200):
    """m covariances (m, n, n) and steering vectors (m, n)."""
    K = max(1, n // 4) if kind == "few samples" else 3 * n
    x = rng.standard_normal((m, n, K)) + 1j * rng.standard_normal((m, n, K))
    if kind == "zero input":
        x[:, 1] = 0
    elif kind == "equal inputs":
        x[:, 1] = x[:, 0]
    return x @ np.conj(np.swapaxes(x, 1, 2)) / K, np.exp(1j * rng.uniform(0, 2 * np.pi, (m, n)))


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
@pytest.mark.parametrize("loading", [1.0, 10.0, 1000.0])
@pytest.mark.parametrize("n", [4, 16])
@pytest.mark.parametrize("kind", ["zero input", "equal inputs", "few samples"])
def test_singular_covariance_gives_nan(kind, n, loading, dtype):
    """The smallest eigenvalue of a singular covariance is rounding noise: no multiple of it may
    give weights. Many draws, because its sign is random. The median loading solves the first two
    kinds; with less than n / 2 samples the median is rounding noise too."""
    F, a = draws(np.random.default_rng(5), n, kind)
    F = F.astype(dtype)
    assert np.isnan(batched_mvdr(F, a, loading, "min")).all()
    assert np.isnan(mvdr_filter(F, loading, "min")).all()
    assert all(np.isnan(mvdr_weights(R, d, loading, "min")).all() for R, d in zip(F, a))
    w, Q = batched_mvdr(F, a, loading, "median"), mvdr_filter(F, loading, "median")
    one = np.array([mvdr_weights(R, d, loading, "noise")[0] for R, d in zip(F, a)])
    if kind == "few samples":
        assert np.isnan(w).all() and np.isnan(Q).all() and np.isnan(one).all()
    else:
        tol = 1e-3 if dtype == np.complex64 else 1e-9
        np.testing.assert_allclose(np.einsum("ci,ci->c", w.conj(), a), 1.0, atol=tol)
        np.testing.assert_allclose(one, w, atol=tol)
        assert np.isfinite(Q).all()


def test_singular_channel_does_not_touch_the_others():
    F, a = draws(np.random.default_rng(6), 8, "healthy", m=6)
    w, Q = batched_mvdr(F, a, 10.0, "min"), mvdr_filter(F, 10.0, "min")
    G = F.copy()
    G[[1, 4], 2] = G[[1, 4], :, 2] = 0
    keep = [0, 2, 3, 5]
    for new, old in ((batched_mvdr(G, a, 10.0, "min"), w), (mvdr_filter(G, 10.0, "min"), Q)):
        np.testing.assert_array_equal(new[keep], old[keep])
        assert np.isnan(new[[1, 4]]).all()


@pytest.mark.parametrize("ref", ["min", "median"])
def test_strong_interference_is_not_singular(ref):
    """64 inputs, 90 dB per input over the noise: lambda_max / lambda_min = 6e10."""
    s = np.exp(1j * np.random.default_rng(7).uniform(0, 2 * np.pi, 64))
    F = (np.eye(64) + 1e9 * np.outer(s, s.conj()))[None]
    a = np.ones((1, 64), dtype=complex)
    w = batched_mvdr(F, a, 1.0, ref)
    assert np.vdot(w[0], a[0]) == pytest.approx(1.0)
    assert 20 * np.log10(abs(np.vdot(w[0], s))) < -150
    assert np.isfinite(mvdr_filter(F, 1.0, ref)).all()


@pytest.mark.parametrize("loading, ref", [(0.0, "min"), (1.0, "min"), (10.0, "median")])
def test_healthy_single_precision_covariance_keeps_its_weights(loading, ref):
    """64 inputs, 36 dB per input over the noise, 72 samples: a condition number of about 80 dB
    is still far above the rounding of complex64, as in 03_validate_mvdr.py --sweep k."""
    rng = np.random.default_rng(8)
    n, K = 64, 72
    s = np.exp(1j * rng.uniform(0, 2 * np.pi, (6, n, 1)))
    x = rng.standard_normal((6, n, K)) + 1j * rng.standard_normal((6, n, K))
    x += 4.0 * s * (rng.standard_normal((6, 1, K)) + 1j * rng.standard_normal((6, 1, K)))
    x = x.astype(np.complex64)
    F = x @ np.conj(np.swapaxes(x, 1, 2)) / np.float32(K)
    a = np.exp(1j * rng.uniform(0, 2 * np.pi, (6, n)))
    assert F.dtype == np.complex64
    w, w64 = batched_mvdr(F, a, loading, ref), batched_mvdr(F.astype(complex), a, loading, ref)
    np.testing.assert_allclose(w, w64, atol=2e-3 * np.abs(w64).max())
    same = {"median": "noise", "min": "min"}[ref]
    one = [mvdr_weights(R, d, loading, same)[0] for R, d in zip(F, a)]
    np.testing.assert_allclose(one, w, atol=2e-3 * np.abs(w64).max())
    Q = mvdr_filter(F, loading, ref)
    assert np.isfinite(Q).all() and Q.dtype == np.complex64


def test_one_steering_vector_for_every_channel():
    F, a = draws(np.random.default_rng(9), 8, "healthy", m=5)
    each = np.repeat(a[:1], 5, axis=0)
    np.testing.assert_array_equal(batched_mvdr(F, a[:1], 1.0), batched_mvdr(F, each, 1.0))


def test_mvdr_weights_nan_input_gives_nan():
    R, a = covariance(50.0)
    R = R.copy()
    R[3, 3] = np.nan
    for ref in ("trace", "noise", "min", "absolute"):
        assert np.isnan(mvdr_weights(R, a, 0.1, ref)).all()


@pytest.mark.parametrize("loading", [0.0, 50.0])
def test_indefinite_matrix_gives_nan(loading):
    """A negative eigenvalue is not a noise floor: the "min" loading is 0 and there are no weights."""
    F, a = np.diag([-1e-3, 0.1, 1.0, 2.0]).astype(complex)[None], np.ones((1, 4), complex)
    assert np.isnan(batched_mvdr(F, a, loading, "min")).all()
    assert np.isnan(mvdr_filter(F, loading, "min")).all()
    assert np.isnan(mvdr_weights(F[0], a[0], loading, "min")).all()


@pytest.mark.parametrize("kind", ["zero input", "equal inputs", "few samples"])
def test_singular_covariance_without_loading_gives_nan(kind):
    """Without loading no reference helps."""
    F, a = draws(np.random.default_rng(10), 8, kind, m=50)
    for ref, one in (("min", "min"), ("median", "noise")):
        assert np.isnan(batched_mvdr(F, a, 0.0, ref)).all()
        assert np.isnan(mvdr_filter(F, 0.0, ref)).all()
        assert all(np.isnan(mvdr_weights(R, d, 0.0, one)).all() for R, d in zip(F, a))


@pytest.mark.parametrize("loading", [0.0, 1.0, 50.0, 1000.0])
@pytest.mark.parametrize("n", [4, 16])
@pytest.mark.parametrize("kind", ["zero input", "equal inputs"])
def test_singular_with_interference_and_gains_gives_nan(kind, n, loading):
    """20 dB of interference and unequal complex gains make the rounding noise of the smallest
    eigenvalue larger, and give it either sign."""
    rng = np.random.default_rng(11)
    m, K = 200, 4 * n
    x = rng.standard_normal((m, n, K)) + 1j * rng.standard_normal((m, n, K))
    x += 10 * np.exp(1j * rng.uniform(0, 2 * np.pi, (m, n, 1))) * (rng.standard_normal((m, 1, K))
                                                                  + 1j * rng.standard_normal((m, 1, K)))
    x[:, 1] = 0 if kind == "zero input" else x[:, 0]
    g = rng.uniform(0.3, 3.0, (m, n)) * np.exp(1j * rng.uniform(0, 2 * np.pi, (m, n)))
    F = g[:, :, None] * (x @ np.conj(np.swapaxes(x, 1, 2)) / K) * g.conj()[:, None, :]
    a = np.exp(1j * rng.uniform(0, 2 * np.pi, (m, n)))
    assert np.isnan(batched_mvdr(F, a, loading, "min")).all()
    assert np.isnan(mvdr_filter(F, loading, "min")).all()
    assert all(np.isnan(mvdr_weights(R, d, loading, "min")).all() for R, d in zip(F, a))


@pytest.mark.parametrize("ref", ["min", "median"])
@pytest.mark.parametrize("n", [4, 16])
def test_small_single_precision_arrays_with_interference_keep_their_weights(n, ref):
    """30 dB of interference in complex64: far above the rounding, so the weights are those of double."""
    rng = np.random.default_rng(12)
    x = rng.standard_normal((40, n, 4 * n)) + 1j * rng.standard_normal((40, n, 4 * n))
    s = np.exp(1j * rng.uniform(0, 2 * np.pi, (40, n, 1)))
    x += 10**1.5 * s * (rng.standard_normal((40, 1, 4 * n)) + 1j * rng.standard_normal((40, 1, 4 * n)))
    F, a = x @ np.conj(np.swapaxes(x, 1, 2)) / (4 * n), np.exp(1j * rng.uniform(0, 2 * np.pi, (40, n)))
    w = batched_mvdr(F, a, 1.0, ref)
    np.testing.assert_allclose(batched_mvdr(F.astype(np.complex64), a, 1.0, ref), w, atol=2e-3 * np.abs(w).max())
