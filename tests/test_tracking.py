"""Tests of charts_mvdr.tracking and scripts/17_real_nulling.py on synthetic covariances."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from charts_mvdr import tracking
from charts_mvdr.beamforming import mvdr_weights, steering_vectors

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "17_real_nulling.py"
X = np.array([0.0, -0.6, -3.6, -4.2])
Y = np.zeros(4)
T, K = 60, 4000


def synthetic(freqs_mhz, rfi_chans, look_lm, gains, seed=0, p_src=10.0, p_rfi=1000.0, rfi_lm=(0.55, 0.0)):
    """Covariances (4, 4, n_chan, T) from voltages: look source + fixed interferer + noise."""
    rng = np.random.default_rng(seed)
    n_chan = len(freqs_mhz)
    vis = np.zeros((4, 4, n_chan, T), dtype=np.complex64)
    for c, f in enumerate(freqs_mhz * 1e6):
        ai = steering_vectors(*rfi_lm, f, X, Y)[0]
        for t in range(T):
            a = steering_vectors(look_lm[t, 0], look_lm[t, 1], f, X, Y)[0]
            s = np.sqrt(p_src / 2) * (rng.standard_normal(K) + 1j * rng.standard_normal(K))
            v = a[:, None] * s[None, :]
            if c in rfi_chans:
                q = np.sqrt(p_rfi / 2) * (rng.standard_normal(K) + 1j * rng.standard_normal(K))
                v = v + ai[:, None] * q[None, :]
            v = v + np.sqrt(0.5) * (rng.standard_normal((4, K)) + 1j * rng.standard_normal((4, K)))
            v = gains[c][:, None] * v
            vis[:, :, c, t] = v @ v.conj().T / K
    return vis


def setup(seed=1):
    rng = np.random.default_rng(seed)
    freqs = np.array([380.0, 385.0, 390.0, 395.0, 400.0, 405.0])
    tau = np.array([0.0, -5.6e-9, 0.1e-9, -2.1e-9])
    amp = np.array([1.0, 2.0, 0.5, 1.5])
    gains = amp[None, :] * np.exp(2j * np.pi * freqs[:, None] * 1e6 * tau[None, :])
    look = np.stack([np.linspace(0.20, 0.25, T), np.full(T, 0.3)], axis=1)
    return freqs, gains, look, rng


def test_batched_mvdr_matches_reference():
    rng = np.random.default_rng(2)
    F = np.empty((3, 4, 4), complex)
    a = np.exp(1j * rng.uniform(0, 2 * np.pi, (3, 4)))
    for c in range(3):
        M = rng.standard_normal((4, 6)) + 1j * rng.standard_normal((4, 6))
        F[c] = M @ M.conj().T
    w = tracking.batched_mvdr(F, a, 10.0)
    for c in range(3):
        ref = mvdr_weights(F[c], a[c][None], loading=10.0, loading_ref="noise")[0]
        assert np.allclose(w[c], ref)
    assert np.allclose(np.einsum("ci,ci->c", w.conj(), a), 1.0)


def test_tracking_nulls_rfi_and_keeps_look_source():
    freqs, gains, look, _ = setup()
    vis = synthetic(freqs, rfi_chans={4, 5}, look_lm=look, gains=gains)
    r = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, gains=gains, half_window=10, guard=1)
    p = 10 * np.log10(np.nanmedian(r["power"], axis=1))          # (2, n_chan) dB: dft, mvdr
    ratio = p[1] - p[0]
    assert np.all(np.abs(ratio[:4]) < 0.5)            # look source kept in clean channels
    assert np.all(p[0, 4:] > p[0, :4].max() + 3)      # DFT picks up the interferer
    assert np.all(np.abs(p[1, 4:] - p[1, :4].mean()) < 0.3)   # MVDR removes it completely
    assert np.all(np.nanmedian(r["wng"], axis=0) >= 1 - 1e-9)
    wrong = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, gains=gains, sign=-1)
    assert np.nanmedian(wrong["power"][0][:, :4]) < 0.5 * np.nanmedian(r["power"][0][:, :4])
    uncal = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, gains=None)
    assert np.nanmedian(uncal["power"][0][:, :4]) < np.nanmedian(r["power"][0][:, :4])


def test_interpolate_gains_linear_phase():
    freqs = np.linspace(300, 500, 201)
    g = (1 + 0.001 * freqs)[:, None] * np.exp(2j * np.pi * freqs[:, None] * 1e6 * np.array([[0.0, -5.6e-9]]))
    gap = g.copy()
    gap[60:100] = np.nan
    gap[:5, 1] = np.nan
    out, filled = tracking.interpolate_gains(gap, freqs)
    assert filled[60:100].all() and filled[:5, 1].all() and not filled[5:60].any()
    assert np.allclose(out[60:100], g[60:100], rtol=1e-9, atol=1e-9)
    with pytest.raises(ValueError):
        tracking.interpolate_gains(np.full((5, 1), np.nan + 0j), freqs[:5])


def test_interpolate_gains_edges():
    """Band edges outside the solved range keep the delay (patch 0026)."""
    freqs = 300.0 + 0.3 * np.arange(672)
    tau = np.array([[0.0, -5.7e-9]])
    g = np.exp(2j * np.pi * freqs[:, None] * 1e6 * tau)
    gap = g.copy()
    gap[freqs >= 448.0] = np.nan                     # flagged top of the band, as corr_1027
    gap[:10, 1] = np.nan                             # and the bottom edge for antenna 1
    top = freqs >= 448.0
    out, filled = tracking.interpolate_gains(gap, freqs)
    assert filled[top].all() and filled[:10, 1].all()
    assert np.max(np.abs(np.angle(out[top] / g[top]))) < 1e-6
    assert np.max(np.abs(np.angle(out[:10, 1] / g[:10, 1]))) < 1e-6
    near, _ = tracking.interpolate_gains(gap, freqs, edge="nearest")
    assert np.max(np.abs(np.angle(near[top, 1] / g[top, 1]))) > 1.5   # 2 pi tau df ~ 1.9 rad
    nan, fnan = tracking.interpolate_gains(gap, freqs, edge="nan")
    assert np.isnan(nan[top]).all() and not fnan[top].any()
    with pytest.raises(ValueError):
        tracking.interpolate_gains(gap, freqs, edge="cubic")


MHZ = 300.0 + 0.3 * np.arange(672)


def _worst_phase(out, truth, where):
    return np.degrees(np.max(np.abs(np.angle(out[where] / truth[where]))))


def _delayed(tau_ns, noise=0.0, seed=0):
    """Gains with a delay for each antenna, a slow amplitude, and noise relative to the gain."""
    tau, rng = np.atleast_1d(tau_ns) * 1e-3, np.random.default_rng(seed)
    truth = (1 + 0.001 * (MHZ - 300))[:, None] * np.exp(2j * np.pi * np.outer(MHZ, tau) + 0.7j)
    e = rng.standard_normal(truth.shape) + 1j * rng.standard_normal(truth.shape)
    return truth, truth * (1 + noise / np.sqrt(2) * e)


@pytest.mark.parametrize("abscissa", ["MHz", "channel"])
@pytest.mark.parametrize("noise", [0.0, 0.02])
@pytest.mark.parametrize("gap,taus", [((430, 478), (5, 12, 30, 150, -150)), ((357.5, 380), (30, -30, 150))])
def test_interpolate_gains_long_delays(gap, taus, noise, abscissa):
    """Gaps where the phase turns many times: the delay is taken out first (task T038)."""
    truth, g = _delayed(taus, noise)
    miss = (MHZ >= gap[0]) & (MHZ < gap[1])
    g[miss] = np.nan
    x = MHZ if abscissa == "MHz" else np.arange(672.0)
    out, filled = tracking.interpolate_gains(g, x)
    assert np.array_equal(filled, np.repeat(miss[:, None], len(taus), axis=1))
    assert np.array_equal(out[~miss], g[~miss])                       # solved channels: bit for bit
    assert _worst_phase(out, truth, miss) < (5 if noise else 1e-6)
    assert np.allclose(np.abs(out[miss]), np.abs(truth[miss]), rtol=0.1 if noise else 1e-9)
    old, _ = tracking.interpolate_gains_with_delay(g, x)              # the rule before, still in the stage
    assert _worst_phase(old[:, -1:], truth[:, -1:], miss) > 90


@pytest.mark.parametrize("noise", [0.0, 0.02])
def test_interpolate_gains_ten_solved_channels(noise):
    """Five channels at each side of 48 MHz are enough for 150 ns; the rest of the band is left as NaN."""
    truth, g = _delayed([12, 30, 150], noise, seed=1)
    inside = (MHZ > 430) & (MHZ < 478)
    side = np.flatnonzero(inside)[[0, -1]]
    solved = np.r_[side[0] - 5:side[0], side[1] + 1:side[1] + 6]
    g[np.setdiff1d(np.arange(672), solved)] = np.nan
    out, _ = tracking.interpolate_gains(g, MHZ, edge="nan")
    assert _worst_phase(out, truth, inside) < (5 if noise else 1e-6)


def test_interpolate_gains_few_solved_channels():
    """With 2 or 3 channels several delays fit, so none is taken out: the result of before."""
    for solved in ([400, 600], [100, 400, 600], [431, 432, 594]):
        for tau in (0.5, 5.0):
            _, g = _delayed([tau] * 100, 0.02, seed=2)            # 100 draws of the noise
            g[np.setdiff1d(np.arange(672), solved)] = np.nan
            out, filled = tracking.interpolate_gains(g, MHZ)
            old, _ = tracking.interpolate_gains_with_delay(g, MHZ)
            assert filled.sum() == 100 * (672 - len(solved))
            np.testing.assert_allclose(out, old, rtol=1e-9)


def test_interpolate_gains_solved_values_and_zeros():
    truth, g = _delayed([150, 30], 0.02)
    out, filled = tracking.interpolate_gains(g, MHZ)                  # nothing missing
    assert np.array_equal(out, g) and not filled.any()
    g[100:110, 0] = 0                                                 # a gain of 0 is a missing one
    out, filled = tracking.interpolate_gains(g, MHZ)
    assert filled[100:110, 0].all() and filled.sum() == 10
    assert _worst_phase(out, truth, filled) < 5 and np.array_equal(out[~filled], g[~filled])
    g[:, 1] = 0                                                       # an input with gain 0
    with pytest.raises(ValueError, match="antenna index 1"):
        tracking.interpolate_gains(g, MHZ)
    with pytest.raises(ValueError, match="increasing"):
        tracking.interpolate_gains(g[:, :1], MHZ[::-1])


def test_interpolate_gains_edges_long_delay():
    """The three modes of edge with 150 ns, and a gap inside at the same time."""
    truth, g = _delayed([150])
    lo, hi, mid = MHZ < 310, MHZ >= 478, (MHZ >= 400) & (MHZ < 448)
    g[lo | hi | mid] = np.nan
    out, filled = tracking.interpolate_gains(g, MHZ)
    assert filled[lo | hi | mid].all() and _worst_phase(out, truth, lo | hi | mid) < 1e-6
    first, last = np.flatnonzero(~lo)[0], np.flatnonzero(~hi)[-1]
    near, _ = tracking.interpolate_gains(g, MHZ, edge="nearest")
    assert np.allclose(near[lo], g[first]) and np.allclose(near[hi], g[last])
    assert _worst_phase(near, truth, mid) < 1e-6
    nan, filled = tracking.interpolate_gains(g, MHZ, edge="nan")
    assert np.isnan(nan[lo | hi]).all() and not filled[lo | hi].any()
    assert _worst_phase(nan, truth, mid) < 1e-6


def test_write_sidecar(tmp_path):
    p = tracking.write_sidecar(tmp_path / "gains_20261027T135000Z.npy", calibrator="sun", ref_ant=0,
                               antennas=[0, 5], notes="test")
    doc = json.loads(p.read_text())
    assert p.name == "gains_20261027T135000Z.json"
    assert doc["calibrator"] == "sun" and doc["valid_from_utc"] is None and doc["notes"] == "test"
    with pytest.raises(ValueError):
        tracking.write_sidecar(tmp_path / "g.npy", bogus=1)


def test_script_end_to_end(tmp_path):
    freqs, gains, _, _ = setup()
    look = np.tile([0.22, 0.3], (T, 1))
    vis = synthetic(freqs, rfi_chans={4, 5}, look_lm=look, gains=gains)
    vis5 = np.zeros((5, 5) + vis.shape[2:], dtype=vis.dtype)
    vis5[:4, :4] = vis                                 # a fifth antenna without gains
    np.savez(tmp_path / "vis.npz", vis=vis5, freqs=freqs, times=np.arange(T) * 41.0, ants=np.array([0, 5, 32, 37, 40]))
    g = gains.astype(np.complex64).copy()
    g[4:] = np.nan                                     # RFI channels flagged in the calibration
    np.save(tmp_path / "gains.npy", g)
    pos = np.zeros((64, 3))
    pos[[0, 5, 32, 37], 0] = X
    np.save(tmp_path / "pos.npy", pos)
    r = subprocess.run([sys.executable, str(SCRIPT), "--vis", str(tmp_path / "vis.npz"), "--gains", str(tmp_path / "gains.npy"),
                        "--gain-antennas", "0,5,32,37", "--gains-format", "1", "--positions", str(tmp_path / "pos.npy"), "--look", "0.22,0.3",
                        "--interp-gains", "--rfi", "398-410", "--clean", "378-397", "--out", str(tmp_path / "out")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "-> +1" in r.stdout
    z = np.load(tmp_path / "out" / "real_nulling.npz")
    assert z["interp"].tolist() == [False] * 4 + [True] * 2
    assert np.all(np.abs(z["ratio_db"][:4]) < 0.5) and np.all(z["ratio_db"][4:] < -3)
    pm = 10 * np.log10(np.nanmedian(z["power"][1], axis=0))
    assert np.all(np.abs(pm[4:] - pm[:4].mean()) < 0.3)  # interpolated gains: interferer removed
    assert (tmp_path / "out" / "real_nulling.png").exists()
    bad = subprocess.run([sys.executable, str(SCRIPT), "--vis", str(tmp_path / "vis.npz"), "--gains", str(tmp_path / "gains.npy"),
                          "--gains-format", "1", "--positions", str(tmp_path / "pos.npy"), "--out", str(tmp_path / "x")], capture_output=True, text=True)
    assert bad.returncode == 1 and "--gain-antennas" in bad.stderr


def test_loading_ref_min_restores_nulling():
    """With N = 4 and two strong interferers the median eigenvalue is not noise:
    loading relative to it collapses MVDR to DFT, loading relative to the minimum does not."""
    freqs, gains, look, _ = setup()
    vis = synthetic(freqs, rfi_chans={4, 5}, look_lm=look, gains=gains, p_rfi=1000.0)
    extra = synthetic(freqs, rfi_chans={4, 5}, look_lm=look, gains=gains, seed=9, p_src=0.0,
                      p_rfi=1000.0, rfi_lm=(-0.6, 0.0)) - synthetic(freqs, rfi_chans=set(), look_lm=look,
                                                                     gains=gains, seed=9, p_src=0.0)
    vis = vis + extra                                  # second interferer, noise counted once
    kw = dict(gains=gains, half_window=10, guard=1, loading=10.0)
    med = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, loading_ref="median", **kw)
    mn = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, loading_ref="min", **kw)
    r_med = np.nanmedian(10 * np.log10(med["power"][1] / med["power"][0]), axis=0)
    r_min = np.nanmedian(10 * np.log10(mn["power"][1] / mn["power"][0]), axis=0)
    assert np.all(r_min[4:] < r_med[4:] - 3)           # deeper rejection with min reference
    assert np.all(np.abs(r_min[:4]) < 0.5)             # look source still kept
    with pytest.raises(ValueError):
        tracking.batched_mvdr(np.eye(4)[None], np.ones((1, 4)), 1.0, loading_ref="trace")


def test_run_tracking_dead_input_gives_nan_with_min_loading():
    """An input with only zeros in one channel: no MVDR there, and the other channels do not change."""
    freqs, gains, look, _ = setup()
    vis = synthetic(freqs, rfi_chans={4, 5}, look_lm=look, gains=gains)
    kw = dict(gains=gains, half_window=10, guard=1, loading=10.0, loading_ref="min")
    healthy = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, **kw)
    vis[2, :, 3] = vis[:, 2, 3] = 0
    r = tracking.run_tracking(vis, freqs * 1e6, X, Y, look, **kw)
    rest = [0, 1, 2, 4, 5]
    assert np.isnan(r["power"][1][:, 3]).all() and np.isfinite(r["power"][0][:, 3]).all()
    np.testing.assert_array_equal(r["power"][:, :, rest], healthy["power"][:, :, rest])


def test_fig_real_nulling(tmp_path):
    tool = Path(__file__).resolve().parents[1] / "tools" / "fig_real_nulling.py"
    f = np.linspace(360, 430, 50)
    for name, depth in (("a", -1.0), ("b", -6.0)):
        np.savez(tmp_path / f"{name}.npz", freqs=f, ratio_db=np.where(f > 415, depth, 0.0),
                 wng_db=np.zeros(50), interp=f > 415)
    r = subprocess.run([sys.executable, str(tool), f"median={tmp_path / 'a.npz'}",
                        f"min={tmp_path / 'b.npz'}", "--rfi", "415-430", "--clean", "380-400",
                        "--out", str(tmp_path / "fig.png")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "fig.png").exists()
    lines = [ln for ln in r.stdout.splitlines() if "415-430 MHz" in ln]
    assert len(lines) == 2 and "-1.0 dB" in lines[0] and "-6.0 dB" in lines[1]
