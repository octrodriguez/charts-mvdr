import numpy as np
import pytest

from charts_mvdr.beamforming import mvdr_weights, steering_vectors
from charts_mvdr.stage_reference import (StageConfig, correct_gains, load_gains, run_stage,
                                         window_indices)

F0 = 350e6
KS = 1536


def grid(n=4, d=0.6):
    iy, ix = np.divmod(np.arange(n * n), n)
    return -d * ix.astype(float), d * iy.astype(float)


def scene(n_frames=12, n_chan=2, burst_frame=None, rfi=100.0, sig=0.05, seed=0):
    """Expected covariances (times KS) of noise + RFI + optional burst in one frame."""
    x, y = grid()
    n = x.size
    a_r = steering_vectors(0.5, 0.2, F0, x, y)[0]
    a_s = steering_vectors(-0.1, 0.25, F0, x, y)[0]
    rng = np.random.default_rng(seed)
    noise_c = [np.diag(1.0 + 0.01 * rng.random(n)) for _ in range(n_chan)]
    S = np.empty((n_frames, n_chan, n, n), complex)
    for t in range(n_frames):
        for c in range(n_chan):
            noise = noise_c[c]
            R = noise + rfi * np.outer(a_r, a_r.conj())
            if t == burst_frame:
                R = R + sig * np.outer(a_s, a_s.conj())
            S[t, c] = R * KS
    return S, x, y


def cfg(x, y, **kw):
    kw.setdefault("half_window", 4)   # short synthetic streams (the default 40 needs >= 40 frames)
    return StageConfig(beams=[(-0.1, 0.25)], positions_x_m=x, positions_y_m=y,
                       samples_per_frame=KS, **kw)


def test_window_indices():
    assert window_indices(5, 20, 3, 1).tolist() == [2, 3, 7, 8]
    assert window_indices(0, 20, 3, 1).tolist() == [2, 3]
    assert window_indices(19, 20, 3, 0).tolist() == [16, 17, 18]
    with pytest.raises(ValueError):
        window_indices(5, 20, 2, 2)


def test_matches_mvdr_weights_on_stationary_data():
    S, x, y = scene(burst_frame=None)
    out = run_stage(S, [F0, F0], cfg(x, y, half_window=3, guard=1, min_frames=2))
    R = S[0, 0] / KS
    d = steering_vectors(-0.1, 0.25, F0, x, y)
    w = mvdr_weights(R, d, loading=10.0, loading_ref="noise")[0]
    np.testing.assert_allclose(out.weights[0][0, 0], w, rtol=1e-10, atol=1e-12)
    p = np.real(w.conj() @ R @ w)
    np.testing.assert_allclose(out.power[1, :, 0, 0], p, rtol=1e-10)
    assert out.update_frames == list(range(12))
    assert np.all(out.wng[0] >= 1.0 - 1e-12)


def test_burst_is_not_self_nulled_and_rfi_is_removed():
    sig = 0.05
    S, x, y = scene(burst_frame=6, sig=sig)
    out = run_stage(S, [F0, F0], cfg(x, y, half_window=4, guard=1))
    dft, mvdr = out.power[:, :, 0, 0]
    # distortionless: the burst adds its own power on top of the residual
    np.testing.assert_allclose(mvdr[6] - mvdr[5], sig, rtol=0.02)
    # the DFT background contains RFI leakage, the MVDR one is near the noise level
    assert mvdr[5] < 0.2 * dft[5]


def test_signal_in_window_would_reduce_burst():
    """Control: with guard 0 the burst frame is excluded only from itself; frames
    next to it see it in F, but the burst frame itself is still protected."""
    S, x, y = scene(burst_frame=6, sig=0.05)
    out = run_stage(S, [F0, F0], cfg(x, y, half_window=4, guard=0))
    mvdr = out.power[1, :, 0, 0]
    np.testing.assert_allclose(mvdr[6] - mvdr[3], 0.05, rtol=0.02)


def test_flags_before_first_update_and_update_every():
    S, x, y = scene(n_frames=12)
    out = run_stage(S, [F0, F0], cfg(x, y, half_window=4, guard=1, min_frames=5,
                                     update_every=4))
    # windows: t=0 -> {2,3,4}; t=1 -> {3,4,5}; t=2 -> {0,4,5,6}; t=3 -> {0,1,5,6,7}
    assert out.n_window.tolist()[:4] == [3, 3, 4, 5]
    assert np.isnan(out.power[1, :3]).all()
    assert np.isfinite(out.power[1, 3:]).all()
    assert out.update_frames[0] == 3
    assert out.update_frames[1:] == [4, 8]
    assert np.isfinite(out.power[0]).all()


@pytest.mark.parametrize("order", ["descending", "ascending"])
def test_gains_are_removed(order):
    from charts_mvdr.stage_reference import element_to_antenna

    S, x, y = scene()
    rng = np.random.default_rng(3)
    n = x.size
    g = (1 + 0.3 * rng.random((2, n))) * np.exp(1j * rng.uniform(-np.pi, np.pi, (2, n)))
    ge = g[:, element_to_antenna(n, order)]          # gain of each correlator element
    Sg = S * ge[None, :, :, None] * ge.conj()[None, :, None, :]
    ref = run_stage(S, [F0, F0], cfg(x, y))
    out = run_stage(Sg, [F0, F0], cfg(x, y, antenna_order=order), gains=g)
    np.testing.assert_allclose(out.power, ref.power, rtol=1e-9)
    # the wrong order does not remove them
    other = "ascending" if order == "descending" else "descending"
    bad = run_stage(Sg, [F0, F0], cfg(x, y, antenna_order=other), gains=g)
    assert not np.allclose(bad.power, ref.power, rtol=1e-3)


def test_element_to_antenna():
    from charts_mvdr.stage_reference import element_to_antenna

    assert element_to_antenna(4).tolist() == [3, 2, 1, 0]
    assert element_to_antenna(4, "ascending").tolist() == [0, 1, 2, 3]
    with pytest.raises(ValueError):
        element_to_antenna(4, "random")


def test_nan_gain_drops_antenna():
    S, x, y = scene()
    n = x.size
    g = np.ones((2, n), complex)
    g[0, 5] = np.nan                    # antenna 5 = element n - 1 - 5 (descending)
    e = n - 1 - 5
    out = run_stage(S, [F0, F0], cfg(x, y), gains=g)
    assert np.all(out.weights[0][0, :, e] == 0)
    keep = np.r_[0:e, e + 1:n]
    sub = run_stage(S[:, :, keep][:, :, :, keep], [F0, F0], cfg(x[keep], y[keep]))
    np.testing.assert_allclose(out.power[:, :, 0], sub.power[:, :, 0], rtol=1e-10)
    np.testing.assert_allclose(out.weights[0][0][:, keep], sub.weights[0][0], rtol=1e-10)
    np.testing.assert_allclose(out.wng[0][0], sub.wng[0][0], rtol=1e-10)


def test_correct_gains_convention():
    """Same convention as charts_utils apply_gains: V_cal = V / (g_i g_j*)."""
    g = np.array([2.0, 1j, 0.5 - 0.5j])
    R = np.arange(9).reshape(3, 3) + 1j
    np.testing.assert_allclose(correct_gains(R, g), R / np.outer(g, g.conj()))


def test_load_gains(tmp_path):
    g = (np.arange(12) + 1j).reshape(4, 3).astype(np.complex64)
    np.save(tmp_path / "g.npy", g)
    out = load_gains(tmp_path / "g.npy", channels=[1, 3], n_ant=3)
    assert out.dtype == np.complex128
    np.testing.assert_array_equal(out, g[[1, 3]])                     # format 2: as stored
    np.testing.assert_array_equal(load_gains(tmp_path / "g.npy", conjugate=True),
                                  np.conj(g))                         # format 1
    # rows read by a stage whose frame starts at channel 1 with 2 channels
    np.testing.assert_array_equal(load_gains(tmp_path / "g.npy", first_channel=1, num_freq=2),
                                  g[1:3])
    np.save(tmp_path / "t.npy", np.zeros((4, 3, 2), complex))
    with pytest.raises(ValueError):
        load_gains(tmp_path / "t.npy")
    with pytest.raises(ValueError):
        load_gains(tmp_path / "g.npy", n_ant=4)
    with pytest.raises(ValueError):
        load_gains(tmp_path / "g.npy", first_channel=3, num_freq=2)


def test_load_gains_antenna_subset(tmp_path):
    """A narrow file needs the antenna of each column (stage option gains_antennas)."""
    g = (np.arange(8) + 1j).reshape(2, 4).astype(np.complex64)
    np.save(tmp_path / "g.npy", g)
    with pytest.raises(ValueError):
        load_gains(tmp_path / "g.npy", n_ant=8)                       # no silent mapping
    out = load_gains(tmp_path / "g.npy", n_ant=8, antennas=[0, 1, 4, 5])
    np.testing.assert_array_equal(out[:, [0, 1, 4, 5]], g)
    assert np.all(out[:, [2, 3, 6, 7]] == 0)                          # no gain: dropped
    for bad in ([0, 1, 4], [0, 1, 1, 5], [0, 1, 4, 8]):
        with pytest.raises(ValueError):
            load_gains(tmp_path / "g.npy", n_ant=8, antennas=bad)


def test_interpolate_missing_gains(tmp_path):
    """Same rule as chartsMvdr::interpolate_missing_gains (tracking.interpolate_gains_with_delay):
    exact for a delay with linear amplitude inside the solved range, nearest amplitude and
    edge-delay phase outside; antennas with fewer than two solved channels unchanged."""
    from charts_mvdr.stage_reference import interpolate_missing_gains

    f = np.arange(64)
    truth = (2.0 + 0.01 * f) * np.exp(1j * (-2 * np.pi * f / 42.0 + 0.7))
    g = np.full((64, 3), np.nan, complex)
    miss = (f < 3) | (f > 58) | ((f >= 20) & (f < 37))
    g[~miss, 0] = truth[~miss]
    g[10, 2] = 1 + 1j
    out, n = interpolate_missing_gains(g)
    assert n == 3 + 5 + 17
    near = np.clip(f, 3, 58)
    np.testing.assert_allclose(np.angle(out[:, 0] / truth), 0, atol=1e-9)
    np.testing.assert_allclose(np.abs(out[:, 0]), np.abs(truth[near]), rtol=1e-12)
    assert np.isnan(out[:, 1]).all() and np.isnan(np.delete(out[:, 2], 10)).all()
    np.save(tmp_path / "g.npy", g.astype(np.complex64))
    np.testing.assert_allclose(load_gains(tmp_path / "g.npy", interpolate=True)[:, 0],
                               out[:, 0], rtol=1e-6)


def test_interpolate_missing_gains_keeps_the_delay_as_the_stage():
    """0.3 turns per channel and 3 missing channels: 1.2 turns across the gap, that the stage takes
    as 0.2. The middle channel is then half a turn away from the truth, which
    tracking.interpolate_gains finds. This module must not take that until the stage does."""
    from charts_mvdr import tracking
    from charts_mvdr.stage_reference import interpolate_missing_gains

    f = np.arange(20)
    truth = 2 * np.exp(2j * np.pi * 0.3 * f)[:, None]
    g = truth.copy()
    g[10:13] = np.nan
    out, n = interpolate_missing_gains(g)
    assert n == 3
    np.testing.assert_allclose(out[11], -truth[11], atol=1e-12)
    np.testing.assert_allclose(tracking.interpolate_gains(g, f)[0], truth, atol=1e-12)


@pytest.mark.parametrize("fmt", [1, 2])
def test_gains_convention_charts_utils_view(tmp_path, fmt):
    """A rank-1 solution of the charts-utils view of Kotekan frames corrects the voltages
    as stored for format 2 (V = conj(S) = v v^H, gain q for v_obs = q v) and only after
    conjugation for format 1 (V = S = x x^H with x = conj(v), gain conj(q))."""
    rng = np.random.default_rng(7)
    n, k = 4, 20000
    q = rng.uniform(0.5, 2.0, n) * np.exp(1j * rng.uniform(-np.pi, np.pi, n))
    s = (rng.standard_normal(k) + 1j * rng.standard_normal(k)) * 3.0      # source at zenith
    noise = rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))
    v = q[:, None] * (s[None, :] + noise)
    S = np.einsum("it,jt->ij", v.conj(), v) / k                            # Kotekan product
    V = np.conj(S) if fmt == 2 else S                                      # charts-utils view
    evals, evecs = np.linalg.eigh(V)
    g_file = evecs[:, -1] * np.sqrt(evals[-1])                             # rank-1 solution
    np.save(tmp_path / "g.npy", g_file[None, :].astype(np.complex64))
    R = np.einsum("it,jt->ij", v, v.conj()) / k                            # np_correlator
    off = ~np.eye(n, dtype=bool)
    good = correct_gains(R, load_gains(tmp_path / "g.npy", conjugate=(fmt == 1))[0])
    bad = correct_gains(R, load_gains(tmp_path / "g.npy", conjugate=(fmt == 2))[0])
    assert np.max(np.abs(np.angle(good[off]))) < 0.05
    assert np.max(np.abs(np.angle(bad[off]))) > 0.5


def test_loading_ref_min():
    """delta = loading x smallest eigenvalue of F: on F with eigenvalues {2, 3, 3, 6},
    min 1.5, noise (median) 1 and absolute 3 give the same weights."""
    F = np.zeros((4, 4), complex)
    F[:2, :2] = [[5, 1 + 1j], [1 - 1j, 4]]
    F[2, 2], F[3, 3] = 3, 2
    x, y = np.array([0, -0.6, 0, -0.6]), np.array([0, 0, 0.6, 0.6])
    S = np.repeat((F * KS)[None, None], 6, axis=0)
    outs = [run_stage(S, [F0], cfg(x, y, half_window=2, loading=ld, loading_ref=ref))
            for ld, ref in ((1.5, "min"), (1.0, "noise"), (3.0, "absolute"))]
    for o in outs[:2]:
        np.testing.assert_allclose(o.weights[0], outs[2].weights[0], rtol=1e-12)
    low = run_stage(S, [F0], cfg(x, y, half_window=2, loading=1.0, loading_ref="min"))
    assert not np.allclose(low.weights[0], outs[2].weights[0], rtol=1e-3)


def test_failed_channel_keeps_previous_weights():
    """A channel whose loaded F is not positive definite (all samples blanked, loading
    min) keeps its previous weights, none before its first success; the other channels
    are updated; an attempt in which every channel fails is not an update."""
    S, x, y = scene(n_frames=10, n_chan=2)
    Sb = S.copy()
    Sb[:5, 1] = 0                                     # channel 1 blanked in frames 0-4
    c = cfg(x, y, half_window=2, guard=1, min_frames=2, loading=1.0, loading_ref="min")
    out = run_stage(Sb, [F0, F0], c)
    ref = run_stage(S, [F0, F0], c)
    np.testing.assert_allclose(out.power[:, :, 0], ref.power[:, :, 0], rtol=1e-10)
    # window of t = {t - 2, t + 2}: first update at t = 2 ({0, 4}, both blanked: channel 1
    # fails, channel 0 is updated); from t = 3 the window holds an unblanked frame
    assert out.update_frames[0] == 2 and out.failed == [(2, 1)]
    assert np.isnan(out.power[1, :3, 1]).all()
    assert np.isfinite(out.power[1, 3:, 1]).all()
    assert np.isfinite(out.power[1, 2:, 0]).all()
    # blanked again later: channel 1 keeps the weights of the last good update
    Sc = S.copy()
    Sc[5:, 1] = 0
    late = run_stage(Sc, [F0, F0], c)
    i = late.update_frames.index(max(t for t, n in late.failed))
    np.testing.assert_array_equal(late.weights[i][1], late.weights[i - 1][1])
    # every channel blanked: no update at all, MVDR NaN everywhere
    none = run_stage(np.zeros_like(S), [F0, F0], c)
    assert none.update_frames == [] and np.isnan(none.power[1]).all()


@pytest.mark.parametrize("loading", [1.0, 10.0, 1000.0])
def test_input_that_stops_gives_no_weights_with_min_loading(loading):
    """Input 1 gives only zeros but keeps its gain: with loading_ref "min" no channel gets
    weights, instead of weights that sit on the dead input."""
    S, x, y = scene(n_frames=6, n_chan=2)
    S = S.copy()
    S[:, :, 1] = S[:, :, :, 1] = 0
    out = run_stage(S, [F0, F0], cfg(x, y, half_window=2, loading=loading, loading_ref="min"))
    assert out.update_frames == [] and np.isnan(out.power[1]).all()


@pytest.mark.parametrize("blank", [slice(0, 5), slice(5, None), slice(None)])
def test_stack_updates_equals_a_run_of_all_channels(blank):
    """Channel chunks with different update frames (channel 1 blanked early, late or always) give
    the updates of one run over every channel."""
    from charts_mvdr.stage_reference import stack_updates

    S, x, y = scene(n_frames=10, n_chan=2)
    S = S.copy()
    S[blank, 1] = 0
    c = cfg(x, y, half_window=2, guard=1, min_frames=2, loading=1.0, loading_ref="min")
    whole = run_stage(S, [F0, F0], c)
    parts = [run_stage(S[:, [i]], [F0], c) for i in (0, 1)]
    frames, weights, wng = stack_updates(parts, x.size)
    assert frames == whole.update_frames
    np.testing.assert_array_equal(weights, np.asarray(whole.weights))
    np.testing.assert_array_equal(wng, np.asarray(whole.wng))
    frames, weights, wng = stack_updates([run_stage(0 * S, [F0, F0], c)], x.size)
    assert frames == [] and weights.shape == (0, 2, 1, x.size) and wng.shape == (0, 2, 1)
    # a channel without any gain has no say in when there is an update
    g = np.ones((2, x.size), complex)
    g[0] = np.nan
    whole = run_stage(S, [F0, F0], c, gains=g)
    parts = [run_stage(S[:, [i]], [F0], c, gains=g[[i]]) for i in (0, 1)]
    frames, weights, wng = stack_updates(parts, x.size)
    assert frames == whole.update_frames
    np.testing.assert_array_equal(weights, np.asarray(whole.weights).reshape(weights.shape))


def test_load_correlation_stack_roundtrip(tmp_path):
    import importlib.util
    from pathlib import Path

    from charts_mvdr.stage_reference import load_correlation_stack

    spec = importlib.util.spec_from_file_location(
        "tdio", Path(__file__).with_name("test_data_io.py"))
    tdio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdio)
    rng = np.random.default_rng(1)
    Rs = []
    for k in range(3):
        V = rng.integers(-7, 8, (4, 3, 50)) + 1j * rng.integers(-7, 8, (4, 3, 50))
        R = np.einsum("fit,fjt->fij", V.transpose(1, 0, 2), V.transpose(1, 0, 2).conj())
        tdio.write_astron(tmp_path / f"corr_{k:07d}.bin", R)
        Rs.append(R)
    idx, stack = load_correlation_stack(tmp_path, num_freq=3, num_ant=4, channels=[2, 0])
    assert idx == [0, 1, 2]
    np.testing.assert_allclose(stack, np.stack(Rs)[:, [2, 0]])


def test_script_end_to_end(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    import h5py

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "tdio", Path(__file__).with_name("test_data_io.py"))
    tdio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdio)

    S, x, y = scene(n_frames=8, n_chan=3, burst_frame=4, sig=0.05)
    win, corr = tmp_path / "win", tmp_path / "corr"
    win.mkdir()
    corr.mkdir()
    with h5py.File(win / "w_meta.h5", "w") as f:
        f["antenna_pos_x_m"], f["antenna_pos_y_m"] = x, y
        f["frequencies_mhz"] = np.full(3, F0 / 1e6)
    for t in range(8):
        tdio.write_astron(corr / f"corr_{t:07d}.bin", S[t])
    out = tmp_path / "ref.npz"
    r = subprocess.run([sys.executable, str(root / "scripts" / "12_stage_reference.py"),
                        "--corr-dir", str(corr), "--window-dir", str(win),
                        "--num-freq", "3", "--num-ant", str(x.size), "--half-window", "3",
                        "--chunk", "2", "--beams", "-0.1", "0.25", "0.5", "0.2",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    z = np.load(out)
    assert z["power"].shape == (2, 8, 3, 2)
    assert z["weights"].shape == (8, 3, 2, x.size)
    # integer rounding in the dumps: compare with the in-memory reference loosely
    ref = run_stage(S, np.full(3, F0), cfg(x, y, half_window=3))
    np.testing.assert_allclose(z["power"][:, :, :, 0], ref.power[:, :, :, 0], rtol=1e-3)
    # the second beam looks at the interferer: MVDR keeps it (distortionless)
    assert np.all(z["power"][1, :, :, 1] > 50)


def _write_raw(path, payload: bytes, meta: bytes = b"m" * 21):
    with open(path, "wb") as f:
        np.uint32(len(meta)).tofile(f)
        f.write(meta)
        f.write(payload)


def _fake_kotekan_run(tmp_path, n_frames=8, perturb=0.0, dead=(), loading_ref="noise",
                      empty=(), gains=None):
    """Correlation dumps plus stage output files written from the reference itself. Antenna 1 has
    only zeros in the channels of dead; the channels of empty have no data."""
    import importlib.util
    from pathlib import Path

    import h5py

    spec = importlib.util.spec_from_file_location(
        "tdio", Path(__file__).with_name("test_data_io.py"))
    tdio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdio)
    S, x, y = scene(n_frames=n_frames, n_chan=3, burst_frame=4)
    S[:, list(empty)] = 0
    S[:, list(dead), 1] = 0
    S[:, list(dead), :, 1] = 0
    win, run = tmp_path / "win", tmp_path / "run"
    (run / "corr").mkdir(parents=True)
    (run / "mvdr").mkdir()
    win.mkdir()
    with h5py.File(win / "w_meta.h5", "w") as f:
        f["antenna_pos_x_m"], f["antenna_pos_y_m"] = x, y
        f["frequencies_mhz"] = np.full(3, F0 / 1e6)
    for t in range(n_frames):
        tdio.write_astron(run / "corr" / f"corr_{t:07d}.bin", S[t])
    beams = [(-0.1, 0.25), (0.5, 0.2)]
    from charts_mvdr.stage_reference import load_correlation_stack

    _, Sr = load_correlation_stack(run / "corr", 3, x.size)
    cfgr = StageConfig(beams=beams, positions_x_m=x, positions_y_m=y, samples_per_frame=KS,
                       half_window=3, loading_ref=loading_ref)
    ref = run_stage(Sr, np.full(3, F0), cfgr, gains=gains)
    for t in range(n_frames):
        p = ref.power[:, t].astype("<f4") * (1 + perturb)
        _write_raw(run / "mvdr" / f"mvdr_power_{t:07d}.bin", p.tobytes())
    for i, t in enumerate(ref.update_frames):
        hdr = np.array([t, ref.n_window[t]], "<i8").tobytes()
        w = ref.weights[i].astype("<c8").tobytes()
        g = ref.wng[i].astype("<f4").tobytes()
        _write_raw(run / "mvdr" / f"mvdr_weights_{i:07d}.bin", hdr + w + g)
    return run, win, ref, x.size


def test_read_stage_outputs(tmp_path):
    from charts_mvdr.stage_reference import read_stage_power, read_stage_weights

    run, _, ref, n = _fake_kotekan_run(tmp_path)
    P = read_stage_power(run / "mvdr", 3, 2)
    np.testing.assert_allclose(P, ref.power, rtol=1e-6)
    W = read_stage_weights(run / "mvdr", 3, 2, n)
    assert W["update_frames"].tolist() == ref.update_frames
    np.testing.assert_allclose(W["weights"], np.asarray(ref.weights), rtol=1e-6, atol=1e-9)
    with pytest.raises(ValueError):
        read_stage_power(run / "mvdr", 3, 3)


@pytest.mark.parametrize("perturb, code", [(0.0, 0), (1e-3, 1)])
def test_compare_script(tmp_path, perturb, code):
    import subprocess
    import sys
    from pathlib import Path

    run, win, _, n = _fake_kotekan_run(tmp_path, perturb=perturb)
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "13_compare_kotekan_mvdr.py"),
                        "--run-dir", str(run), "--window-dir", str(win), "--num-freq", "3",
                        "--num-ant", str(n), "--half-window", "3", "--chunk", "2",
                        "--beams", "-0.1", "0.25", "0.5", "0.2",
                        "--out", str(tmp_path / "st.npz")], capture_output=True, text=True)
    assert r.returncode == code, r.stdout + r.stderr
    assert ("MVDR STAGE MATCH" in r.stdout) == (code == 0)
    assert np.load(tmp_path / "st.npz")["power"].shape == (2, 8, 3, 2)


def _run_script(name, *args):
    import subprocess
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / name
    return subprocess.run([sys.executable, str(path), *map(str, args)],
                          capture_output=True, text=True)


@pytest.mark.parametrize("dead", [(1,), (0, 1, 2)])
def test_scripts_with_channels_that_never_get_weights(tmp_path, dead):
    """An input of only zeros and loading_ref "min", in one channel and in all of them."""
    run, win, ref, n = _fake_kotekan_run(tmp_path, dead=dead, loading_ref="min")
    out = tmp_path / "ref.npz"
    common = ["--window-dir", win, "--num-freq", 3, "--num-ant", n, "--half-window", 3,
              "--chunk", 1, "--beams", -0.1, 0.25, 0.5, 0.2, "--loading-ref", "min"]
    r = _run_script("12_stage_reference.py", "--corr-dir", run / "corr", "--out", out, *common)
    assert r.returncode == 0, r.stderr
    z = np.load(out)
    assert z["update_frames"].tolist() == ref.update_frames
    assert z["weights"].shape == (len(ref.update_frames), 3, 2, n)
    assert z["weights"].dtype == np.complex64
    assert np.isfinite(z["power"][0]).all()
    assert np.flatnonzero(np.isnan(z["power"][1]).all(axis=(0, 2))).tolist() == list(dead)
    r = _run_script("13_compare_kotekan_mvdr.py", "--run-dir", run, *common)
    assert r.returncode == 0 and "MVDR STAGE MATCH" in r.stdout, r.stdout + r.stderr


def test_compare_script_reports_weights_only_in_the_stage(tmp_path):
    """The stage gives weights to a singular channel; the reference ("min") does not."""
    run, win, _, n = _fake_kotekan_run(tmp_path, dead=(1,), loading_ref="noise")
    r = _run_script("13_compare_kotekan_mvdr.py", "--run-dir", run, "--window-dir", win,
                    "--num-freq", 3, "--num-ant", n, "--half-window", 3,
                    "--beams", -0.1, 0.25, 0.5, 0.2, "--loading-ref", "min")
    assert r.returncode == 1, r.stderr
    assert "weights only in the stage: 16 of 48" in r.stdout


@pytest.mark.parametrize("why", ["no gains", "no data"])
@pytest.mark.parametrize("ok", [True, False])
def test_compare_script_channel_with_nothing(tmp_path, why, ok):
    """Channel 1 has no gains (DFT power NaN) or no data (0): the stage must write the same."""
    empty = (1,) if why == "no data" else ()
    gains = np.ones((3, 16), complex)
    gains[1] = np.nan if why == "no gains" else 1
    np.save(tmp_path / "g.npy", gains)
    run, win, ref, n = _fake_kotekan_run(tmp_path, empty=empty, gains=gains)
    assert np.all(np.isnan(ref.power[0][:, 1]) if why == "no gains" else ref.power[0][:, 1] == 0)
    if not ok:
        for t in range(ref.power.shape[1]):
            p = ref.power[:, t].astype("<f4")
            p[0, 1] = 123.0
            _write_raw(run / "mvdr" / f"mvdr_power_{t:07d}.bin", p.tobytes())
    r = _run_script("13_compare_kotekan_mvdr.py", "--run-dir", run, "--window-dir", win,
                    "--num-freq", 3, "--num-ant", n, "--half-window", 3,
                    "--beams", -0.1, 0.25, 0.5, 0.2, "--gains", tmp_path / "g.npy")
    assert f"MVDR STAGE {'MATCH' if ok else 'MISMATCH'} " in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("wrong", ["weights", "wng"])
def test_compare_script_checks_weights_and_wng_apart(tmp_path, wrong):
    run, win, ref, n = _fake_kotekan_run(tmp_path)
    for i, t in enumerate(ref.update_frames):
        w = ref.weights[i].conj() if wrong == "weights" else ref.weights[i]
        g = 2 * ref.wng[i] if wrong == "wng" else ref.wng[i]
        _write_raw(run / "mvdr" / f"mvdr_weights_{i:07d}.bin",
                   np.array([t, ref.n_window[t]], "<i8").tobytes()
                   + w.astype("<c8").tobytes() + g.astype("<f4").tobytes())
    r = _run_script("13_compare_kotekan_mvdr.py", "--run-dir", run, "--window-dir", win,
                    "--num-freq", 3, "--num-ant", n, "--half-window", 3,
                    "--beams", -0.1, 0.25, 0.5, 0.2)
    assert r.returncode == 1 and "MISMATCH" in r.stdout, r.stdout + r.stderr


def test_default_window():
    c = StageConfig(beams=[(0, 0)], positions_x_m=np.zeros(2), positions_y_m=np.zeros(2),
                    samples_per_frame=1)
    assert (c.half_window, c.guard, c.min_frames, c.update_every) == (40, 1, 39, 1)


def test_beam_response_from_stage_weights(tmp_path):
    """07 --stage-npz maps the weights the stage applied (update in force at the frame)."""
    import subprocess
    import sys
    from pathlib import Path

    from charts_mvdr.beamforming import beam_response

    run, win, ref, n = _fake_kotekan_run(tmp_path)
    root = Path(__file__).resolve().parents[1]
    st = tmp_path / "st.npz"
    r = subprocess.run([sys.executable, str(root / "scripts" / "13_compare_kotekan_mvdr.py"),
                        "--run-dir", str(run), "--window-dir", str(win), "--num-freq", "3",
                        "--num-ant", str(n), "--half-window", "3", "--beams", "-0.1", "0.25",
                        "0.5", "0.2", "--out", str(st)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    out = tmp_path / "br"
    r = subprocess.run([sys.executable, str(root / "scripts" / "07_beam_response.py"),
                        "--corr-dir", str(run / "corr"), "--window-dir", str(win),
                        "--channels", "1", "--look", "-0.1", "0.25", "--stage-npz", str(st),
                        "--stage-frame", "5", "--grid", "41", "--interferer", "0.5", "0.2",
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    z = np.load(out / "beam_response.npz")
    assert [str(b) for b in z["beams"]] == ["DFT", "MVDR d=10 stage"]
    k = max(i for i, t in enumerate(ref.update_frames) if t <= 5)
    w = ref.weights[k][1, 0]
    x, y = _fake_positions()
    expect = 10 * np.log10(beam_response(w, 0.5, 0.2, F0, x, y)[0])
    np.testing.assert_allclose(z["ch1_MVDR_d10_stage_int_db"][0], expect, atol=1e-3)
    np.testing.assert_allclose(z["ch1_MVDR_d10_stage_wng_db"],
                               10 * np.log10(n * np.sum(np.abs(w) ** 2)), atol=1e-4)


def _fake_positions():
    return grid()


def test_compare_script_with_stage_gains_options(tmp_path):
    """13 reads gains as the stage does: a narrow format-1 file (gains_antennas,
    conjugate_gains) with a flagged channel (interpolate_gains), loading_ref min. The
    stage stand-in is the reference; dropping --conjugate-gains must give a mismatch."""
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    import h5py

    from charts_mvdr.stage_reference import element_to_antenna, load_correlation_stack

    spec = importlib.util.spec_from_file_location(
        "tdio", Path(__file__).with_name("test_data_io.py"))
    tdio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tdio)
    S, x, y = scene(n_frames=8, n_chan=3, burst_frame=4)
    n = x.size
    ants = list(range(12))                                   # inputs 12-15 have no solution
    rng = np.random.default_rng(5)
    g_v = np.ones((3, n), complex)
    g_v[:, ants] = (1 + 0.2 * rng.random((3, 12))) * np.exp(1j * rng.uniform(-1, 1, 12))
    ge = g_v[:, element_to_antenna(n)]
    Sg = np.rint(S * ge[None, :, :, None] * ge.conj()[None, :, None, :])
    g_file = np.conj(g_v[:, ants]).astype(np.complex64)      # format 1 holds conj(g_v)
    g_file[1] = np.nan                                       # flagged in the calibration
    np.save(tmp_path / "g.npy", g_file)

    win, run = tmp_path / "win", tmp_path / "run"
    (run / "corr").mkdir(parents=True)
    (run / "mvdr").mkdir()
    win.mkdir()
    with h5py.File(win / "w_meta.h5", "w") as f:
        f["antenna_pos_x_m"], f["antenna_pos_y_m"] = x, y
        f["frequencies_mhz"] = np.full(3, F0 / 1e6)
    for t in range(8):
        tdio.write_astron(run / "corr" / f"corr_{t:07d}.bin", Sg[t])
    beams = [(-0.1, 0.25), (0.5, 0.2)]
    gains = load_gains(tmp_path / "g.npy", n_ant=n, conjugate=True, antennas=ants,
                       num_freq=3, interpolate=True)
    assert np.isfinite(gains[:, ants]).all() and np.all(gains[:, 12:] == 0)
    _, Sr = load_correlation_stack(run / "corr", 3, n)
    c = StageConfig(beams=beams, positions_x_m=x, positions_y_m=y, samples_per_frame=KS,
                    half_window=3, loading=0.5, loading_ref="min")
    ref = run_stage(Sr, np.full(3, F0), c, gains=gains)
    for t in range(8):
        _write_raw(run / "mvdr" / f"mvdr_power_{t:07d}.bin", ref.power[:, t].astype("<f4").tobytes())
    for i, t in enumerate(ref.update_frames):
        hdr = np.array([t, ref.n_window[t]], "<i8").tobytes()
        _write_raw(run / "mvdr" / f"mvdr_weights_{i:07d}.bin",
                   hdr + ref.weights[i].astype("<c8").tobytes() + ref.wng[i].astype("<f4").tobytes())
    root = Path(__file__).resolve().parents[1]
    base = [sys.executable, str(root / "scripts" / "13_compare_kotekan_mvdr.py"),
            "--run-dir", str(run), "--window-dir", str(win), "--num-freq", "3",
            "--num-ant", str(n), "--half-window", "3", "--loading", "0.5", "--loading-ref",
            "min", "--beams", "-0.1", "0.25", "0.5", "0.2", "--gains", str(tmp_path / "g.npy"),
            "--gain-antennas", ",".join(map(str, ants)), "--interpolate-gains"]
    r = subprocess.run(base + ["--conjugate-gains"], capture_output=True, text=True)
    assert r.returncode == 0 and "MVDR STAGE MATCH" in r.stdout, r.stdout + r.stderr
    r = subprocess.run(base, capture_output=True, text=True)
    assert r.returncode == 1 and "MVDR STAGE MISMATCH" in r.stdout, r.stdout + r.stderr


def test_stack_updates_in_random_chunks():
    """Random frames without data, dead inputs, missing gains and sizes of the chunks: the chunks give
    the updates of one run over every channel."""
    from charts_mvdr.stage_reference import stack_updates

    rng, partial, none = np.random.default_rng(13), 0, 0
    for _ in range(80):
        T, C, N, K = int(rng.integers(3, 9)), int(rng.integers(1, 7)), 4, 64
        v = rng.standard_normal((T, C, N, K)) + 1j * rng.standard_normal((T, C, N, K))
        if rng.random() < 0.7:
            v[rng.random((T, C)) < rng.choice([0.2, 0.6, 0.9])] = 0
        if rng.random() < 0.5:
            v[:, rng.random(C) < 0.5, 1] = 0
        S, g = v @ np.conj(np.swapaxes(v, 2, 3)), None
        if rng.random() < 0.6:
            g = np.exp(1j * rng.uniform(0, 6, (C, N)))
            g[rng.random((C, N)) < 0.2] = np.nan
            g[rng.random(C) < 0.3] = 0
        c = StageConfig(beams=[(0.1, 0.2), (0, 0)], positions_x_m=rng.random(N), positions_y_m=rng.random(N),
                        samples_per_frame=K, half_window=int(rng.integers(1, 4)), guard=0, min_frames=1,
                        loading=float(rng.choice([0.0, 1.0, 10.0])), loading_ref=str(rng.choice(["min", "noise", "trace"])))
        f, q = rng.uniform(3e8, 5e8, C), int(rng.integers(1, C + 1))
        whole = run_stage(S, f, c, gains=g)
        parts = [run_stage(S[:, i:i + q], f[i:i + q], c, gains=None if g is None else g[i:i + q]) for i in range(0, C, q)]
        frames, weights, wng = stack_updates(parts, N)
        assert frames == whole.update_frames
        np.testing.assert_array_equal(weights, np.asarray(whole.weights).reshape(weights.shape))
        np.testing.assert_array_equal(wng, np.asarray(whole.wng).reshape(wng.shape))
        partial += len({tuple(o.update_frames) for o in parts}) > 1
        none += not frames
    assert partial >= 5 and none >= 1                           # the draws reach the hard cases


def test_input_that_stops_during_the_run_keeps_the_last_weights():
    """Input 1 is dead from frame 7. With loading_ref "min" the windows with only later frames are
    singular: the last good weights stay, and none sits on the dead input."""
    S, x, y = scene(n_frames=16, n_chan=2)
    S = S.copy()
    S[7:, :, 1] = S[7:, :, :, 1] = 0
    out = run_stage(S, [F0, F0], cfg(x, y, half_window=2, guard=1, min_frames=2, loading=1.0, loading_ref="min"))
    # the window of t is {t - 2, t + 2}: from t = 9 both frames are after the stop
    assert out.failed and min(t for t, _ in out.failed) == 9
    assert max(out.update_frames) < 9 and np.isfinite(out.power[1, 9:]).all()
