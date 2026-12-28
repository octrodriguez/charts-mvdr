"""Tests of charts_mvdr.rfi_census and scripts/16_rfi_census.py on synthetic autocorrelations."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from charts_mvdr import rfi_census as rc

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "16_rfi_census.py"
F, T = 672, 200
PERSISTENT, INTERMITTENT, VARIABLE = 100, 300, 500


def synthetic_cube(seed=0, n_ant=3):
    rng = np.random.default_rng(seed)
    freqs = 300.0 + 0.3 * np.arange(F)
    band = 1.0 + 0.5 * np.sin(np.linspace(0, np.pi, F))
    vis = np.zeros((n_ant, n_ant, F, T), dtype=np.complex64)
    for a in range(n_ant):
        auto = band[:, None] * (1 + 0.01 * rng.standard_normal((F, T)))
        auto[PERSISTENT] *= 1.3
        on = rng.random(T) < 0.2
        auto[INTERMITTENT, on] *= 1.5
        auto[VARIABLE] *= 1 + 0.2 * rng.standard_normal(T)
        auto[:, 10] *= 0.3                     # heavy packet loss: invalid frame
        auto[:, 20] *= 0.8                     # mild packet loss: normalized away
        vis[a, a] = auto
    return vis, freqs


def test_normalize_frames_marks_packet_loss():
    vis, _ = synthetic_cube()
    a, valid = rc.normalize_frames(vis[0, 0].real)
    assert not valid[10] and valid[20] and valid.sum() == T - 1
    assert np.isnan(a[:, 10]).all()
    assert abs(np.nanmedian(a[:, 20]) - 1.0) < 1e-6


def test_per_block_normalization_detects_loss_in_one_block():
    rng = np.random.default_rng(2)
    auto = 1 + 0.01 * rng.standard_normal((F, T))
    auto[F // 2:] *= 1 - 0.1 * rng.random(T)       # mild time-variable loss in the upper block
    auto[F // 2:, 7] *= 0.3                         # heavy loss in the upper block of frame 7
    _, valid1 = rc.normalize_frames(auto, n_blocks=1)
    a2, valid2 = rc.normalize_frames(auto, n_blocks=2)
    assert valid1[7] and not valid2[7] and valid2.sum() == T - 1
    med = np.nanmedian(a2[F // 2:, valid2], axis=0)
    assert np.allclose(med, 1.0)                    # each block normalized to its own median
    with pytest.raises(ValueError):
        rc.normalize_frames(auto[:-1], n_blocks=2)


def test_running_median_matches_direct():
    x = np.random.default_rng(1).standard_normal((50, 7))
    rm = rc.running_median(x, 5)
    pad = np.pad(x, ((2, 2), (0, 0)), mode="reflect")
    direct = np.array([[np.median(pad[f:f + 5, t]) for t in range(7)] for f in range(50)])
    assert np.allclose(rm, direct)
    with pytest.raises(ValueError):
        rc.running_median(x, 4)


def test_classes_from_occupancy():
    vis, _ = synthetic_cube()
    a, valid = rc.normalize_frames(vis[0, 0].real)
    _, flags = rc.spectral_peaks(a, window=31, k=5.0)
    occ = rc.occupancy(flags, valid)
    cls = rc.classify(occ)
    assert rc.CLASSES[cls[PERSISTENT]] == "persistent"
    assert rc.CLASSES[cls[INTERMITTENT]] == "intermittent"
    assert np.mean(cls == 0) > 0.98            # few false positives at k = 5
    assert 0.1 < occ[INTERMITTENT] < 0.35


def test_array_class_and_cross_counts():
    cls = np.array([[3, 0, 2, 1], [3, 2, 0, 1], [0, 0, 2, 3]])
    assert rc.array_class(cls).tolist() == [3, 0, 2, 1]
    labels = np.array([["source", "none", "stationary", "none"],
                       ["source", "none", "stationary", "source"],
                       ["none", "source", "stationary", "source"]])
    maj = rc.fringe_majority(labels)
    assert maj.tolist() == ["source", "none", "stationary", "source"]
    tie = np.array([["source", "stationary"], ["stationary", "stationary"]])
    assert rc.fringe_majority(tie).tolist() == ["ambiguous", "stationary"]
    t = rc.cross_counts(rc.array_class(cls), maj, ["source", "stationary", "none"])
    assert t.sum() == 4 and t[3, 0] == 1 and t[2, 1] == 1 and t[0, 2] == 1 and t[1, 0] == 1


def load_script():
    spec = importlib.util.spec_from_file_location("rfi_census_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_cube_stride_and_chunks():
    mod = load_script()
    groups = list(range(23))
    calls = []

    def loader(g, ants, nf):
        calls.append(len(g))
        out = np.zeros((len(ants), len(ants), nf, len(g)), dtype=np.complex64)
        out[0, 0, 0] = g                       # frame index as a marker
        return out

    vis, t = mod.extract_cube(groups, np.arange(23) * 10.0, [0, 4], 3, loader, stride=4, chunk=2,
                              log=lambda m: None)
    assert vis.shape == (2, 2, 3, 6) and calls == [2, 2, 2]
    assert vis[0, 0, 0].real.tolist() == [0, 4, 8, 12, 16, 20]
    assert t.tolist() == [0, 40, 80, 120, 160, 200]


def test_extract_cube_max_ram_guardrail():
    mod = load_script()
    msgs = []
    calls = []

    def loader(g, ants, nf):
        calls.append(len(g))
        return np.zeros((len(ants), len(ants), nf, len(g)), dtype=np.complex64)

    with pytest.raises(MemoryError, match="--max-ram-gb"):
        mod.extract_cube(list(range(10000)), np.arange(10000) * 10.0, list(range(64)), 672,
                         loader, stride=1, log=msgs.append, max_ram_gb=16.0)
    assert calls == [] and any("GiB" in m for m in msgs)
    vis, _ = mod.extract_cube(list(range(4)), np.arange(4) * 10.0, [0, 1], 4, loader, stride=1,
                              log=lambda m: None, max_ram_gb=0.0)
    assert vis.shape == (2, 2, 4, 4) and calls == [4]


def run_census(tmp_path, extra):
    vis, freqs = synthetic_cube()
    np.savez(tmp_path / "vis.npz", vis=vis, times=np.arange(T) * 10.24, freqs=freqs, ants=np.array([0, 4, 5]))
    pairs = 3
    labels = np.full((pairs, F), "none", dtype="<U10")
    labels[:, PERSISTENT] = "stationary"
    labels[:, 200:260] = "source"
    np.savez(tmp_path / "fringe.npz", freqs=freqs, labels=labels)
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, str(SCRIPT), "census", "--vis", str(tmp_path / "vis.npz"),
                        "--fringe", str(tmp_path / "fringe.npz"), "--out", str(out)] + extra,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return np.load(out / "rfi_census.npz"), out, r.stdout


def test_census_end_to_end(tmp_path):
    z, out, stdout = run_census(tmp_path, ["--no-variability"])
    assert (out / "rfi_census.png").exists()
    names = list(z["fringe_names"])
    t = z["table"]
    assert t[3, names.index("stationary")] == 1              # persistent channel is stationary
    assert t.sum() == F
    assert z["array_cls"][INTERMITTENT] == 2
    assert "valid per antenna: 0: 199" in stdout
    assert z["flags"].shape == (3, F, T) and not z["flags"][:, :, 10].any()
    assert z["flags"][0, PERSISTENT].mean() > 0.9 and z["times"].shape == (T,)


def test_census_with_mad_rfi_zapper(tmp_path):
    pytest.importorskip("charts_utils.cal.algorithms")
    z, _, _ = run_census(tmp_path, ["--var-sigma", "3"])
    assert z["array_cls"][VARIABLE] >= 1
    assert np.mean(z["array_cls"] == 0) > 0.95


def fengine_coeffs(gains, offsets, n_bins=1024):
    """Flat coefficient array as the F-engine stores it: one band run per chain."""
    flat = np.zeros(len(offsets) * n_bins, dtype=np.int64)
    for c, off in enumerate(offsets):
        flat[c * n_bins + off:c * n_bins + off + gains.shape[1]] = gains[c]
    return flat


def test_split_fengine_coeffs():
    rng = np.random.default_rng(4)
    g = rng.integers(1, 900, size=(8, F))
    offsets = [1000, 856, 720, 592, 456, 320, 192, 48]
    flat = fengine_coeffs(g, offsets)
    out = rc.split_fengine_coeffs(flat, n_chan=F, flipped=())
    assert out.shape == (8, F) and np.array_equal(out, g)
    fl = rc.split_fengine_coeffs(flat, n_chan=F)                     # default: chains 1-3 reversed
    assert np.array_equal(fl[[0, 4, 5, 6, 7]], g[[0, 4, 5, 6, 7]])
    assert np.array_equal(fl[1:4], g[1:4, ::-1])
    bad = flat.copy()
    bad[1880 + 10] = 0                              # zero inside chain 1's band
    with pytest.raises(ValueError):
        rc.split_fengine_coeffs(bad, n_chan=F)


def test_split_fengine_coeffs_missing_chain():
    """A chain without coefficients must not shift the later chains (patch 0026)."""
    rng = np.random.default_rng(6)
    g = rng.integers(1, 900, size=(8, F))
    offsets = [1000, 856, 720, 592, 456, 320, 192, 48]
    flat = fengine_coeffs(g, offsets)
    starts = [c * 1024 + off for c, off in enumerate(offsets)]
    flat[starts[2]:starts[2] + F] = 0                # chain 2 unused
    with pytest.raises(ValueError, match="pass start_bins"):
        rc.split_fengine_coeffs(flat, n_chan=F)
    out = rc.split_fengine_coeffs(flat, n_chan=F, start_bins=starts)
    assert out.shape == (8, F) and np.isnan(out[2]).all()
    assert np.array_equal(out[3], g[3, ::-1]) and np.array_equal(out[4], g[4])
    with pytest.raises(ValueError, match="not in start_bins"):
        rc.split_fengine_coeffs(flat, n_chan=F, start_bins=starts[:2] + starts[3:-1])
    assert rc.split_fengine_coeffs(flat, n_chan=F, n_chains=None).shape == (7, F)


def test_fdm_start_bins_match_chain_bands():
    """Start bins from charts_constants.CHAIN_BANDS: 672-bin runs at the FDM plan offsets."""
    cc = pytest.importorskip("charts_constants")
    bins = rc.fdm_start_bins()
    assert bins == [1000, 1881, 2769, 3665, 4552, 5440, 6336, 7216]
    assert all(round((hi - lo) / rc.FFT_BIN_MHZ) == 672 for lo, hi in cc.CHAIN_BANDS)
    offsets = [b - c * 1024 for c, b in enumerate(bins)]          # layout used by fengine_coeffs
    g = np.random.default_rng(7).integers(1, 900, size=(8, F))
    out = rc.split_fengine_coeffs(fengine_coeffs(g, offsets), n_chan=F, start_bins=bins)
    assert np.array_equal(out[0], g[0]) and np.array_equal(out[1], g[1, ::-1])


def test_census_with_digital_gains(tmp_path):
    """Calibrated output is flat; the RFI is only in the gains. A / g^2 recovers it."""
    pytest.importorskip("charts_constants")          # the script reads CHAIN_BANDS
    rng = np.random.default_rng(5)
    freqs = 300.0 + 0.3 * np.arange(F)
    rfi = np.ones(F)
    rfi[400] = 30.0                                  # strong persistent emitter
    g = np.full((8, F), 500.0)
    g[0] = 500.0 / np.sqrt(rfi)                      # loop lowers the gain where the input is high
    g[5] = 250.0 / np.sqrt(rfi)
    vis = np.zeros((3, 3, F, T), dtype=np.complex64)
    for a in range(3):
        vis[a, a] = 1 + 0.01 * rng.standard_normal((F, T))   # flat calibrated output
    np.savez(tmp_path / "vis.npz", vis=vis, times=np.arange(T) * 10.24, freqs=freqs, ants=np.array([0, 5, 32]))
    g[1:4] = g[1:4, ::-1]                            # file holds the LO - IF chains reversed
    offsets = [b - c * 1024 for c, b in enumerate(rc.fdm_start_bins())]
    np.save(tmp_path / "coeffs.npy", fengine_coeffs(np.rint(g).astype(np.int64), offsets))
    base = [sys.executable, str(SCRIPT), "census", "--vis", str(tmp_path / "vis.npz"), "--no-variability"]
    r = subprocess.run(base + ["--out", str(tmp_path / "raw")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    raw = np.load(tmp_path / "raw" / "rfi_census.npz")
    assert raw["cls"][0, 400] == 0                   # invisible in the calibrated output
    r = subprocess.run(base + ["--out", str(tmp_path / "g"), "--gains", str(tmp_path / "coeffs.npy"),
                               "--gains-map", "0:0,5:5"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z = np.load(tmp_path / "g" / "rfi_census.npz")
    assert z["ants"].tolist() == [0, 5] and z["chains"].tolist() == [0, 5]
    assert (z["cls"][:, 400] == 3).all()
    r = subprocess.run(base + ["--out", str(tmp_path / "x"), "--gains", str(tmp_path / "coeffs.npy")],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "--gains-map" in r.stderr
