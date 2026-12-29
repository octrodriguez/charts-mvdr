"""Tests for charts_mvdr.quantization and the Bussgang-based saturation check."""

import numpy as np
import pytest

from charts_mvdr import quantization as q
from charts_mvdr import sim_cpu as sc
from charts_mvdr.checks import Status, check_saturation


def gaussian_frame(sigma, K=1536, N=64, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(0, sigma, (K, N)) + 1j * rng.normal(0, sigma, (K, N))
    return sc.quantize_4bit(x.astype(np.complex64), "symmetric")


@pytest.mark.parametrize("sigma", [2.0, 3.5, 5.3, 8.0])
def test_sigma_from_rail_roundtrip(sigma):
    f = float(np.asarray(1 - q.erf(q.RAIL_START / (np.sqrt(2) * sigma))))
    assert q.sigma_from_rail(f) == pytest.approx(sigma, rel=1e-6)


@pytest.mark.parametrize("sigma", [1.0, 2.0, 4.0, 6.0])
def test_sigma_estimate_on_quantized_noise(sigma):
    V = gaussian_frame(sigma)
    comps = np.concatenate([V.real.ravel(), V.imag.ravel()])
    est = q.estimate_sigma_in(q.rail_fraction(V), np.std(comps))
    assert est == pytest.approx(sigma, rel=0.05)


def test_gain_monotonic_and_limits():
    g2 = q.bussgang_gain2(np.array([0.5, 2.0, 5.0, 20.0]))
    assert np.all(np.diff(g2) < 0)
    assert g2[0] == pytest.approx(1.0) and g2[-1] < 0.1
    assert q.loss_db(1.0) == pytest.approx(0.0)


@pytest.mark.parametrize("sigma,expected", [(2.0, Status.PASS), (3.6, Status.WARN),
                                            (5.3, Status.FAIL)])
def test_check_saturation_grades_by_loss(sigma, expected):
    res = check_saturation(gaussian_frame(sigma))
    assert res.status == expected, res.note


def test_fp16_weights_scale_and_rounding():
    """Scale 2^k: the smallest with s^2 >= max |w|^2. An exact power of 4 keeps s = |w|."""
    w = np.array([[4.0, 1.0], [4.1, 1.0], [0.0, 0.0], [3 + 4j, 1.0]])
    out, st = q.quantize_fp16_pow2(w)
    np.testing.assert_allclose(out, w, rtol=2.0**-11)
    assert st["zero_beam_channels"] == 1 and st["flushed"] == 0 and st["max_rel"] < 2.0**-11
    # scale 2 for a largest weight of 1.5, so the steps near 1 are 2^-10: half a step goes to the even one
    tie = 1 + 2.0**-11
    assert q.quantize_fp16_pow2(np.array([1.5, tie]))[0][1] == 1.0
    assert q.quantize_fp16_pow2(np.array([1.5, tie + 2.0**-12]))[0][1] == 1 + 2.0**-10


def test_fp16_weights_small_components():
    """After the scale: subnormal below 2^-14, and 0 at or below 2^-25."""
    out, st = q.quantize_fp16_pow2(np.array([1.0, 2.0**-15, 2.0**-25, 2.0**-24 * 1j]))
    np.testing.assert_array_equal(out, [1.0, 2.0**-15, 0.0, 2.0**-24 * 1j])
    assert st["subnormal"] == 2 and st["flushed"] == 1


def test_fp16_weights_axis_and_errors():
    rng = np.random.default_rng(1)
    w = rng.standard_normal((3, 5, 2)) + 1j * rng.standard_normal((3, 5, 2))
    np.testing.assert_array_equal(q.quantize_fp16_pow2(w, axis=1)[0],
                                  np.swapaxes(q.quantize_fp16_pow2(np.swapaxes(w, 1, 2))[0], 1, 2))
    big = 2.0**60                                               # every beam and channel has its own scale
    np.testing.assert_array_equal(q.quantize_fp16_pow2(w * big)[0], q.quantize_fp16_pow2(w)[0] * big)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError):
            q.quantize_fp16_pow2(np.array([1.0, bad]))
    with pytest.raises(ValueError):
        q.quantize_fp16_pow2(np.array([3e38 + 3e38j]))
