"""Online filter: the matrix against the MVDR solver and against the weights of the static beamformer of Kotekan."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from charts_mvdr import adaptive as ad
from charts_mvdr import online

SPEC = importlib.util.spec_from_file_location("online_filter", Path(__file__).parents[1] / "scripts" / "22_online_filter.py")
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)


def scene(rng, n_chan=6, n=11, inr=50.0):
    """x' = g s: gains, noise S, steering d and the covariance x' x'^H of one interferer (last two channels clean)."""
    g = rng.uniform(0.5, 2, (n_chan, n)) * np.exp(2j * np.pi * rng.random((n_chan, n)))
    S, d, j = rng.uniform(0.5, 4, (n_chan, n)), np.exp(2j * np.pi * rng.random((n_chan, n, 5))), np.exp(2j * np.pi * rng.random((n_chan, n)))
    F = np.einsum("ci,ij->cij", S, np.eye(n)) + inr * (np.arange(n_chan) < n_chan - 2)[:, None, None] * j[:, :, None] * j[:, None].conj()
    return g, S, d, F, g[:, :, None] * F * g[:, None].conj()


@pytest.mark.parametrize("base", ["inverse", "correction"])
def test_static_weights_times_matrix_are_the_mvdr_weights(base):
    rng = np.random.default_rng(1)
    g, S, d, F, Rx = scene(rng)
    C = 1 / g if base == "inverse" else 1 / (g * S)
    W0 = np.conj(C[:, :, None] * d.conj())                                  # build_beamformer_weights.py, x_bf = i conj(x')
    M, ok = online.filter_matrices(Rx.conj(), S * np.abs(g) ** 2, np.abs(g) ** 2, base)
    assert ok.all()
    W = np.swapaxes(np.swapaxes(W0, 1, 2) @ M, 1, 2)                        # W[b, e] = sum_k W0[b, k] M[k, e]
    x = np.einsum("cij,cjt->cit", np.linalg.cholesky(Rx), rng.standard_normal((6, 11, 40)) + 1j * rng.standard_normal((6, 11, 40)))
    y = np.einsum("ceb,cet->cbt", W, 1j * x.conj())                         # the kernel: no conjugate
    w = ad.mvdr_by_input(F, d, S)
    want = np.einsum("ceb,cet->cbt", w.conj(), x / g[:, :, None])
    ratio = np.abs(y) / np.abs(want)
    np.testing.assert_allclose(ratio, ratio[:, :, :1] * np.ones(40), rtol=1e-9)
    if base == "correction":
        np.testing.assert_allclose(M[-2:], np.tile(np.eye(11), (2, 1, 1)), atol=1e-12)


def test_channels_without_a_solution_keep_the_static_beam():
    rng = np.random.default_rng(2)
    g, S, _, _, Rx = scene(rng)
    N = S * np.abs(g) ** 2
    Rx[0], Rx[1, 2], Rx[1, :, 2], Rx[2, 0, 1] = 0, 0, 0, np.nan
    N[3] = np.nan
    M, ok = online.filter_matrices(Rx.conj(), N, np.abs(g) ** 2, "correction")
    assert ok.tolist() == [False] * 4 + [True] * 2
    np.testing.assert_allclose(M[:4], np.tile(np.eye(11), (4, 1, 1)), atol=1e-12)


def test_noise_tracker_moving_source_reset_and_dead_channel():
    rng = np.random.default_rng(3)
    N = rng.uniform(0.5, 4, (4, 11))
    t = online.NoiseTracker()

    def frame(level):
        R = np.einsum("ci,ij->cij", N, np.eye(11)).astype(complex)
        j = np.exp(2j * np.pi * rng.random((4, 11)))
        R = level * (R + 30 * j[:, :, None] * j[:, None].conj())
        R[1] = 0
        return R
    for _ in range(30):
        got = t.update(frame(1.0))
    assert np.isnan(got[1]).all() and t.resets == 0
    np.testing.assert_allclose(got[[0, 2, 3]], N[[0, 2, 3]], rtol=0.02)
    got = t.update(frame(2.0))
    assert t.resets == 1
    np.testing.assert_allclose(got[[0, 2, 3]], 2 * N[[0, 2, 3]], rtol=0.02)


def test_kotekan_order_and_files(tmp_path):
    M = np.arange(2 * 9).reshape(2, 3, 3) + 1j
    K = online.to_kotekan(M, [0, 5, 32])
    assert K.dtype == np.complex64 and K[1, 63, 58] == M[1, 0, 1] and K[1, 31, 63] == M[1, 2, 0] and np.count_nonzero(K) == 18
    p = online.write_filter(tmp_path, 1, K, {"frame": 7})
    side = json.loads(p.with_suffix(".json").read_text())
    np.testing.assert_array_equal(np.load(p), K)
    assert side["frame"] == 7 and side["shard"] == 1 and sorted(x.name for x in tmp_path.iterdir()) == ["filter_shard1.json", "filter_shard1.npy"]
    with pytest.raises(ValueError):
        online.write_filter(tmp_path, 1, K * np.nan, {})


def test_newest_waits_for_complete_files(tmp_path):
    def put(block, k, size):
        (tmp_path / f"x_corr_freq_{block}_{k:07d}.bin").write_bytes(b"0" * size)
    put(0, 1, 8), put(1, 1, 8)
    assert script.newest(tmp_path) is None                                  # nothing to compare the size with
    put(0, 2, 8), put(1, 2, 4)
    assert script.newest(tmp_path)[0] == 1                                  # 2 is still being written
    put(1, 2, 8)
    assert script.newest(tmp_path)[0] == 2 and script.newest(tmp_path, 2) is None
    put(0, 3, 8), put(1, 3, 8)
    assert script.newest(tmp_path, 0, in_order=True)[0] == 1 and script.newest(tmp_path, 1, in_order=True)[0] == 2


def test_loop_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(5)
    ants, n = [0, 1, 2, 3, 4, 5, 6, 8, 9, 12, 13], 11
    pos = np.zeros((64, 2))
    pos[ants] = [(i * 0.6, 0) for i in range(7)] + [(i * 0.6, 0.6) for i in range(4)]
    f = 300 + 0.3 * np.arange(672)
    g = rng.uniform(0.5, 2, (672, n)) * np.exp(2j * np.pi * rng.random((672, n)))
    S = rng.uniform(0.5, 4, n)
    dirty = (f > 414) & (f < 430)
    np.save(tmp_path / "pos.npy", pos)
    np.savez(tmp_path / "g.npz", gains=np.conj(g), antennas=ants, format_version=2)
    a = np.stack([script.steering_vectors(np.array([0.5]), np.array([0.2]), x * 1e6, pos[ants, 0], pos[ants, 1]).conj()[0] for x in f])

    def fake(paths, antennas, n_chan):
        k = 3_072_000
        z = (rng.standard_normal((672, n, n)) + 1j * rng.standard_normal((672, n, n))) / np.sqrt(2 * k)
        F = np.diag(S) + 40 * dirty[:, None, None] * a[:, :, None] * a[:, None].conj()
        L = np.linalg.cholesky(F)
        F = L @ (np.eye(n) + z + z.conj().swapaxes(1, 2)) @ L.conj().swapaxes(1, 2)
        R = k * g[:, :, None] * F * g[:, None].conj()
        R[7] = 0
        return R, 1.8e9 + 10.24 * int(Path(paths[0]).stem.split("_")[-1])
    monkeypatch.setattr(script, "read_frame", fake)
    calls = iter(range(1, 6))
    monkeypatch.setattr(script, "newest", lambda folder, after, in_order: (k := next(calls), [f"x_corr_freq_0_{k}.bin", ""]))
    for base in ("inverse", "correction"):
        calls = iter(range(1, 6))
        out = tmp_path / base
        assert script.main(["--input", "x", "--gains", str(tmp_path / "g.npz"), "--positions", str(tmp_path / "pos.npy"),
                            "--out", str(out), "--frames", "5", "--base", base]) == 0
        x = np.fromfile(next(out.glob("excess_*.f32")), np.float32).reshape(5, -1)[:, 2:].reshape(5, 3, 672)
        assert np.isnan(x[0, 1]).all() and np.isnan(x[:, 0, 7]).all()
        assert np.median(x[-1, 0, dirty]) > 8 and np.median(x[-1, 1, dirty]) < 0.5
        assert abs(np.nanmedian(x[-1, 1, ~dirty])) < 0.1
        assert np.load(out / "filter_shard1.npy").shape == (336, 64, 64)
    script.main(["--out", str(out), "--plot", next(out.glob("excess_*.f32")).stem[7:]])
    assert next(out.glob("*.png")).stat().st_size > 10_000
