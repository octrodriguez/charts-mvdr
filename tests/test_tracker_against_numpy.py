"""tools/tracker_against_numpy.py with a stand-in tracker: it accepts the right beams and sees each kind of error."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

yaml = pytest.importorskip("yaml")
SPEC = importlib.util.spec_from_file_location("tracker_against_numpy", Path(__file__).parents[1] / "tools" / "tracker_against_numpy.py")
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)

NAMES = ["ref_fp32", "inverse_fp32", "phase_sefd_wmma", "inv_sefd_masked", "sefd_4col_rejected"]
# The part of Kotekan's test_charts/sim/tracker_gains.py that the tool uses.
GENERATOR = '''
import yaml
def create_tracker_gains_yaml(path, window_dir, window, out_dir, name, frames, beams, samples_per_data_set):
    path.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = dict(name="cudaDirectBeamTrackerCommand", beams=[list(b) for b in beams])
    path.write_text(yaml.safe_dump(dict(
        gpu=dict(commands=[dict(name="cudaInputData"), command]),
        baseband_reader=dict(base_dir=str(window_dir), file_name=window),
        tracker_dump=dict(base_dir=str(out_dir), file_name=name, exit_after_n_files=frames))))
    return path
'''


def stand_in(config, mirrored=False, conjugated=False, mask_after_sefd=False, idle_input_counts=False, warn=True):
    """Beams of one case, from the config and the files alone: raw order of the inputs, one loop over the channels."""
    cfg = yaml.safe_load(config.read_text())
    cmd, reader, dump = cfg["gpu"]["commands"][1], cfg["baseband_reader"], cfg["tracker_dump"]
    log = config.parent / "kotekan.log"
    ant = 63 - np.arange(64)                                                       # input at each place of the raw order
    x, y = -0.6 * (ant % 8), 0.6 * (ant // 8)
    on = ~np.isin(ant, cmd.get("bad_antennas", []))
    corr = np.ones((336, 64), complex)
    if "gains_file" in cmd:
        g = np.load(cmd["gains_file"])[:336][:, ant].astype(complex)
        good = np.isfinite(g) & (g != 0)
        corr = np.where(good, 1 / np.where(good, g, 1), 0)
        if cmd.get("gain_weight_mode") == "phase_only":
            corr = np.where(good, corr / np.abs(np.where(good, corr, 1)), 0)
        corr = corr.conj() if conjugated else corr
        on = on & (corr != 0).any(axis=0)
    text = ""
    if "sefd_weights_file" in cmd:
        sefd = np.load(cmd["sefd_weights_file"])
        if sefd.shape[1] != 64:
            log.write_text(f"ERROR SEFD file has {sefd.shape[1]} columns: expected 64\n")
            return
        if cmd["gain_weight_mode"] != "inverse" and warn:
            text = "optimal inverse-SEFD SNR weighting requires gain_weight_mode=inverse\n"
        with np.errstate(all="ignore"):
            inverse = 1 / sefd[:336][:, ant]
        inverse = np.where(np.isfinite(inverse) & (inverse > 0), inverse, 0)
        before = corr * (inverse > 0) * (on | mask_after_sefd)
        top = (inverse * (idle_input_counts | (before != 0))).max(axis=1, keepdims=True)
        after = before * inverse / np.where(top > 0, top, 1)
        level = np.sqrt((np.abs(before) ** 2).sum(1) / np.maximum((np.abs(after) ** 2).sum(1), 1e-300))
        corr = after * level[:, None]
    log.write_text(text)
    live = on & (corr != 0)
    taper = np.sqrt(1 / np.maximum(live.sum(axis=1), 1))[:, None] * live           # unit norm over the inputs in use
    k = 2 * np.pi * (300e6 + 0.3e6 * np.arange(336)) / 299792458.0
    for i in range(dump["exit_after_n_files"]):
        raw = np.fromfile(f"{reader['base_dir']}/{reader['file_name']}_{i:07d}.bin", np.uint8)[4:].reshape(-1, 336, 64)
        signed = lambda n: np.where(n > 7, n.astype(int) - 16, n)  # noqa: E731
        z = signed(raw & 15) + 1j * signed(raw >> 4)
        out = np.empty((raw.shape[0], 336, len(cmd["beams"])), np.complex64)
        for f in range(336):
            phase = np.exp(1j * (-1 if mirrored else 1) * k[f] * (np.outer(x, [b[0] for b in cmd["beams"]]) + np.outer(y, [b[1] for b in cmd["beams"]])))
            out[:, f] = z[:, f] @ (taper[f, :, None] * corr[f, :, None] * phase)
        with open(f"{dump['base_dir']}/{dump['file_name']}_{i:07d}.bin", "wb") as fh:
            fh.write(b"\0\0\0\0" + out.tobytes())


@pytest.fixture(scope="module")
def window(tmp_path_factory):
    folder = tmp_path_factory.mktemp("tracker")
    generator = folder / "kotekan" / "test_charts" / "sim" / "tracker_gains.py"
    generator.parent.mkdir(parents=True)
    generator.write_text(GENERATOR)
    cases, tool.CASES = tool.CASES, {n: tool.CASES[n] for n in NAMES}
    beams, tool.BEAMS = tool.BEAMS, tool.BEAMS[:3]
    out = folder / "out"
    assert tool.main(["prepare", "--src", str(folder / "kotekan"), "--out", str(out), "--frames", "1"]) == 0
    for n in NAMES:
        stand_in(out / n / "config.yaml")
    yield out
    tool.CASES, tool.BEAMS = cases, beams


def verdicts(out):
    """{case: last words of its line}, and the line that lists the differences."""
    lines = (out / "summary.txt").read_text().splitlines()
    first = {n: next(x for x in lines if x.startswith(n + " ")) for n in NAMES}
    return first, lines[-1]


def test_the_right_beams_match(window):
    tool.main(["compare", "--out", str(window)])
    first, last = verdicts(window)
    assert all(first[n].endswith("MATCH") for n in NAMES[:4]) and first[NAMES[4]].endswith("REJECTED as expected")
    assert "<-- CHECK" not in (window / "summary.txt").read_text()
    assert last == "TRACKER DIFFERENCES IN: rest"                                  # the hot reload needs Kotekan


@pytest.mark.parametrize("case,error,want", [
    ("inverse_fp32", dict(mirrored=True), "MISMATCH"),
    ("inverse_fp32", dict(conjugated=True), "MISMATCH"),
    ("inv_sefd_masked", dict(mask_after_sefd=True), "SAME SHAPE, OTHER SCALE"),
    ("inv_sefd_masked", dict(idle_input_counts=True), "SAME SHAPE, OTHER SCALE"),
    ("phase_sefd_wmma", dict(warn=False), "MATCH (warning missing)")])
def test_each_error_is_seen(window, case, error, want):
    try:
        stand_in(window / case / "config.yaml", **error)
        assert tool.main(["compare", "--out", str(window)]) == 1
        first, last = verdicts(window)
        assert first[case].endswith(want) and case in last
        assert all(first[n].endswith("MATCH") for n in NAMES[:4] if n != case)
    finally:
        stand_in(window / case / "config.yaml")
