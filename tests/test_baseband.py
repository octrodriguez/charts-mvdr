"""Raw baseband dumps: headers, and covariances against the same samples in NumPy (gap, lost packets, dead input, dead channel)."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from charts_mvdr import baseband as bb
from charts_mvdr import real_io

SPEC = importlib.util.spec_from_file_location("baseband_covariances", Path(__file__).parents[1] / "scripts" / "23_baseband_covariances.py")
script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(script)

T0_US = 1_800_000_000_000_000
INPUTS = [4, 7, 9, 12]                              # input 12 never has signal
DEAD_CHANNEL = 335


def write_file(path, spectra, valid, payload, n_inputs, first_channel=0, tail=b""):
    """payload(i): the bytes of frame i."""
    with path.open("wb") as f:
        for i, (s, v) in enumerate(zip(spectra, valid)):
            head = bb.HEADER.pack(1, first_channel, spectra[0], spectra[-1], T0_US, 0, 0, 0, s, v, 0, n_inputs, 0)
            f.write(head + payload(i))
        f.write(tail)


N, ROWS = 40, 8
HEADER_CASES = {
    "one recording": ([100 + 8 * i for i in range(N)], [8] * (N - 1) + [3], b"", "CONTINUOUS"),
    "one frame": ([100], [8], b"", "CONTINUOUS"),
    "windows": ([100 + 29 * i + i % 2 for i in range(N)], [8] * N, b"", "WINDOWS"),
    "one gap": ([100 + 8 * i + 50 * (i > 20) for i in range(N)], [8] * N, b"", "GAPS"),
    "recorded twice": ([100 + 8 * (i % 20) for i in range(N)], [8] * N, b"", "GAPS"),
    "cut": ([100 + 8 * i for i in range(N)], [8] * N, b"cut", "UNREADABLE"),
}


@pytest.mark.parametrize("name", HEADER_CASES)
def test_check_says_if_a_file_is_one_recording(name, tmp_path, capsys):
    spectra, valid, tail, want = HEADER_CASES[name]
    write_file(tmp_path / "baseband_1_0.data", spectra, valid, lambda i: bytes([7]) * (ROWS * 336 * 3), 3, tail=tail)
    status = script.main(["check", str(tmp_path)])
    assert capsys.readouterr().out.splitlines()[1].split()[0] == want
    assert status == (want == "UNREADABLE")


def test_check_of_a_file_without_a_header(tmp_path, capsys):
    (tmp_path / "baseband_1_0.data").write_bytes(b"short")
    assert script.main(["check", str(tmp_path)]) == 1 and "UNREADABLE" in capsys.readouterr().out


@pytest.fixture(scope="module")
def dispersed(tmp_path_factory):
    """Two files whose low channels start later; frame 5 is missing, 10 spectra are lost, one input and one channel are dead.
    x[channel, spectrum - 1000, input] holds the bytes."""
    folder, rows = tmp_path_factory.mktemp("dump"), 300
    rng = np.random.default_rng(3)
    x = rng.integers(0, 256, (bb.N_CHAN, 12 * rows, len(INPUTS)), dtype=np.uint8)
    x[:, 310:320], x[:, :, 3], x[DEAD_CHANNEL] = 0, 0, 0
    shift = (671 - np.arange(bb.N_CHAN)) // 100
    (folder / "antenna_selection.json").write_text(json.dumps({"selected_antennas": INPUTS}))
    (folder / "dispersion.json").write_text(json.dumps({"output_spectra_per_frame": rows, "channels": [
        {"freq_id": q, "start_spectrum": 1000 + int(s)} for q, s in enumerate(shift)]}))
    frames = [i for i in range(11) if i != 5]
    for f0 in (0, 336):
        def payload(i, f0=f0):
            k = frames[i]
            return np.stack([x[q, k * rows + shift[q]:(k + 1) * rows + shift[q]] for q in range(f0, f0 + 336)], axis=1).tobytes()
        write_file(folder / f"baseband_1_{f0}.data", [1000 + int(shift[f0]) + k * rows for k in frames], [rows] * len(frames),
                   payload, len(INPUTS), f0)
    return folder, x, shift, rows


def direct(x, q, a, b, columns):
    """Mean of v v^H of channel q for the spectra a .. b, without the samples that are 0 in every input. v = conj(x)."""
    every = x[q, a - 1000:b - 1000]
    raw = every[:, columns].astype(int)
    signed = lambda n: np.where(n > 7, n - 16, n)  # noqa: E731
    v = signed(raw >> 4) - 1j * signed(raw & 15)
    return v.T @ v.conj() / max(int(np.any(every != 0, axis=1).sum()), 1)


def test_blocks_take_the_same_spectra_in_every_channel(dispersed):
    folder, x, shift, rows = dispersed
    dump, channels, length = bb.Dump(folder), np.array([2, 300, DEAD_CHANNEL, 336, 600]), 100
    starts = dump.first + length * np.arange((dump.last - dump.first) // length)
    R = dump.covariances(channels, [9, 12, 4], starts, length, blocks_at_once=4)
    missing = 0
    for i, s in enumerate(starts):
        for j, q in enumerate(channels):
            row = s - shift[q] - 1000
            if q == DEAD_CHANNEL or 5 in (row // rows, (row + length - 1) // rows):
                assert np.isnan(R[i, j]).all()
                missing += q != DEAD_CHANNEL
                continue
            np.testing.assert_allclose(R[i, j], direct(x, q, s, s + length, [2, 3, 0]), rtol=1e-5, atol=1e-4)
            assert np.all(R[i, j][1] == 0) and np.all(R[i, j][:, 1] == 0)                 # the dead input
    assert missing >= 3 * (channels.size - 1)


def test_mean_covariance_uses_all_the_rows_of_the_chosen_frames(dispersed):
    folder, x, shift, rows = dispersed
    channels = np.array([2, DEAD_CHANNEL, 600])
    R, when = bb.Dump(folder).mean_covariance(channels, [9, 4], every=2)
    assert np.isnan(R[1]).all()
    for j in (0, 2):
        q = channels[j]
        parts = np.concatenate([x[q, k * rows + shift[q]:(k + 1) * rows + shift[q]] for k in (0, 2, 4, 7, 9)])[None]
        np.testing.assert_allclose(R[j], direct(parts, 0, 1000, 1000 + parts.shape[1], [2, 0]), rtol=1e-5, atol=1e-4)
    assert when == pytest.approx(T0_US / 1e6 + 5.5 * rows / bb.SPECTRA_PER_S, abs=1e-6)


def test_cubes_keep_the_blocks_when_one_channel_has_no_data(dispersed, tmp_path):
    folder, x, _, _ = dispersed
    f = bb.channel_mhz([300, DEAD_CHANNEL, 600])
    bands = ",".join(f"{a - 0.1:.1f}-{a + 0.1:.1f}" for a in f)
    args = ["--dump", str(folder), "--out", str(tmp_path / "c"), "--channels", bands, "--antennas", "9,4"]
    assert script.main(["blocks", *args, "--dense-ms", "0.4", "--sparse-ms", "0.2", "--sparse-every", "0.001"]) == 0
    dump, cube = bb.Dump(folder), real_io.read_cube(tmp_path / "c_dense.npz")
    np.testing.assert_allclose(cube["freqs"], f)
    assert cube["ants"] == [9, 4] and cube["convention"] == 2
    assert cube["vis"].shape[3] >= 20 and np.isnan(cube["vis"][:, :, 1]).all() and np.isfinite(cube["vis"][:, :, [0, 2]]).all()
    start = int(round((cube["times"][0] - dump.zero_unix) * bb.SPECTRA_PER_S)) - 60       # the time is the middle of the block
    assert start == dump.first
    np.testing.assert_allclose(cube["vis"][:, :, 2, 0], direct(x, 600, start, start + 120, [2, 0]).conj(), rtol=1e-5, atol=1e-4)
    assert real_io.read_cube(tmp_path / "c_sparse.npz")["vis"].shape[3] >= 5
    assert script.main(["mean", *args]) == 0
    assert np.isfinite(real_io.read_cube(tmp_path / "c_mean.npz")["vis"][:, :, 0]).all()
    only_dead = ["--dump", str(folder), "--out", str(tmp_path / "d"), "--channels", bands.split(",")[1]]
    assert script.main(["blocks", *only_dead]) == 1 and script.main(["mean", *only_dead]) == 1


def test_windows_joined_and_cut_into_frames():
    """Each row of the file belongs to one window, and the pieces give back its spectrum."""
    window, total, rows, period = 7573, 60 * 7573, 7680, 0.0894
    first = 5000 + np.rint(np.arange(60) * period * bb.SPECTRA_PER_S).astype(np.int64)
    every_row = first[np.arange(total) // window] + np.arange(total) % window
    dispersion = dict(mode="dispersed_periodic", window_spectra=window, capture_spectra=total, period_s=period)
    heads = every_row[::rows]
    start, frame, row, count = bb.pieces(heads, None, rows, dispersion)
    got = np.concatenate([np.arange(s, s + n) for s, n in zip(start, count)])
    np.testing.assert_array_equal(got, every_row)
    np.testing.assert_array_equal(frame * rows + row, np.append(0, np.cumsum(count)[:-1]))
    with pytest.raises(ValueError, match="do not follow"):
        bb.pieces(heads + 10 * (np.arange(heads.size) > 3), None, rows, dispersion)
    headers = [bb.Header(1, 0, 0, 0, T0_US, 0, 0, 0, int(s), min(rows, total - i * rows), 0, 3, 0) for i, s in enumerate(heads)]
    kind, text = bb.continuity(headers, rows, period, window)
    assert kind == "WINDOWS" and "the windows FOLLOW" in text[-1]
    assert "DO NOT FOLLOW" in bb.continuity(headers, rows, 1.01 * period, window)[1][-1]


def test_blocks_of_joined_windows_have_the_samples_of_their_spectra(tmp_path):
    """Windows of 130 spectra, one every 200, cut into frames of 100 rows: most frames hold two windows."""
    window, total, rows, length = 130, 10 * 130, 100, 40
    every_row = 1000 + np.arange(total) // window * 200 + np.arange(total) % window
    x = np.random.default_rng(8).integers(1, 256, (total, 336, 2), dtype=np.uint8)
    (tmp_path / "antenna_selection.json").write_text(json.dumps({"selected_antennas": [0, 1]}))
    (tmp_path / "dispersion.json").write_text(json.dumps(dict(
        mode="dispersed_periodic", window_spectra=window, capture_spectra=total, period_s=200 / bb.SPECTRA_PER_S,
        output_spectra_per_frame=rows, channels=[dict(freq_id=q, start_spectrum=1000) for q in range(336)])))
    write_file(tmp_path / "baseband_1_0.data", every_row[::rows], [rows] * (total // rows),
               lambda i: x[i * rows:(i + 1) * rows].tobytes(), 2)
    starts = 1000 + length * np.arange(10 * 200 // length - 1)
    R = bb.Dump(tmp_path).covariances([17], [0, 1], starts, length)[:, 0]
    for s, r in zip(starts, R):
        row = np.flatnonzero((every_row >= s) & (every_row < s + length))
        if row.size < length:
            assert np.isnan(r).all()
        else:
            np.testing.assert_allclose(r, direct(x[row].swapaxes(0, 1), 17, 1000, 1000 + length, [0, 1]), rtol=1e-5, atol=1e-4)
    assert 20 <= np.isfinite(R).all(axis=(1, 2)).sum() < starts.size


def test_a_zero_of_one_input_is_not_a_lost_packet(tmp_path):
    """Weak 4-bit inputs are often 0: with few inputs chosen, their power must not grow. One short capture, one frame."""
    rows, rng = 3000, np.random.default_rng(6)
    x = np.clip(np.rint(rng.normal(0, .6, (2, rows, 336, 12))), -7, 7).astype(int) & 15
    raw = (x[0] << 4 | x[1]).astype(np.uint8)
    raw[:, :, 11] = 0
    raw[2000:] = 0                                                                  # filled with zeros after 2000 valid rows
    (tmp_path / "antenna_selection.json").write_text(json.dumps({"selected_antennas": list(range(12))}))
    write_file(tmp_path / "baseband_1_0.data", [1000], [2000], lambda i: raw.tobytes(), 12)
    dump, power = bb.Dump(tmp_path), (np.abs(bb.VOLTAGE[raw[:2000, 7, 0]]) ** 2).mean()
    for inputs in ([0], [11], [0, 11]):
        for R in (dump.covariances([7], inputs, [1000], 2000)[0, 0], dump.mean_covariance([7], inputs)[0][0]):
            np.testing.assert_allclose(np.diag(R).real, [power if a == 0 else 0 for a in inputs], rtol=2e-3)


@pytest.mark.parametrize("n_chan", [336, 672])
def test_number_of_channels_of_a_short_capture_filled_with_zeros(n_chan, tmp_path):
    raw = np.zeros((100, n_chan, 2), dtype=np.uint8)
    raw[:40] = 0x11
    write_file(tmp_path / "baseband_1_0.data", [1000], [40], lambda i: raw.tobytes(), 2)
    assert bb.read_headers(tmp_path / "baseband_1_0.data")[:2] == (100, bb.HEADER.size + raw.size)


def test_broken_headers_are_not_a_short_capture(tmp_path):
    """8 frames of 100 rows and 2 inputs: 7 headers are 672 bytes, one row, so the size also fits one frame of 801 rows."""
    path = tmp_path / "baseband_1_0.data"
    write_file(path, [1000 + 100 * i for i in range(8)], [100] * 8, lambda i: bytes([7]) * (100 * 336 * 2), 2)
    raw, step = bytearray(path.read_bytes()), bb.HEADER.size + 100 * 336 * 2
    for i in range(1, 8):
        raw[i * step:i * step + bb.HEADER.size] = bytes([255]) * bb.HEADER.size
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="whole frames"):
        bb.read_headers(path)


def test_wrong_inputs_and_metadata_are_refused(dispersed, tmp_path):
    folder, *_ = dispersed
    with pytest.raises(ValueError, match="not in the dump"):
        bb.Dump(folder).covariances([5], [4, 99], [1000], 10)
    (tmp_path / "antenna_selection.json").write_text(json.dumps({"selected_antennas": [1, 2]}))
    with pytest.raises(FileNotFoundError):
        bb.Dump(tmp_path)
    (tmp_path / "baseband_1_0.data").write_bytes((folder / "baseband_1_0.data").read_bytes())
    with pytest.raises(ValueError, match="inputs"):
        bb.Dump(tmp_path)


def test_voltages_agree_with_charts_utils_in_a_continuous_dump(tmp_path):
    io = pytest.importorskip("charts_utils.core.io")
    if not hasattr(io, "RawBasebandReader"):
        pytest.skip("this charts-utils has no RawBasebandReader")
    rng, rows = np.random.default_rng(5), 300
    (tmp_path / "antenna_selection.json").write_text(json.dumps({"selected_antennas": [4, 7, 9]}))
    for f0 in (0, 336):
        with (tmp_path / f"baseband_1_{f0}.data").open("wb") as f:
            for k in range(4):
                f.write(bb.HEADER.pack(1, f0, 1000, 1000 + 4 * rows, T0_US, 0, 0, 0, 1000 + k * rows, rows, 0, 3, 0))
                f.write(rng.integers(0, 256, rows * 336 * 3, dtype=np.uint8).tobytes())
    with io.RawBasebandReader(tmp_path) as r:
        v = r.read(antennas=[9, 4], frequencies=[2, 600], time=slice(250, 450))           # (input, channel, time)
    R = bb.Dump(tmp_path).covariances([2, 600], [9, 4], [1250], 200)[0]
    np.testing.assert_allclose(R, np.einsum("act,bct->cab", v, v.conj()) / 200, rtol=1e-5, atol=1e-4)
