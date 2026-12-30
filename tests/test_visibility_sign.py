"""Synthetic tests of scripts/24_visibility_sign.py: known sign in, known verdict out.

The layout, the site and the dates are made up.
"""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("visibility_sign", ROOT / "scripts" / "24_visibility_sign.py")
vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)

LAT, LON = 45.0, 0.0
SITE = ["--location", str(LAT), str(LON), "--flip-chains", "1,2,3"]
SLOTS = {**{i: i for i in range(8)}, 50: 18, 51: 19, 53: 21, 54: 22}
ANTS = [0, 1, 2, 3, 5, 6, 7, 50, 51, 53, 54]
ROT = np.deg2rad(5.0)
DEAD_INPUT, DEAD_CHANNEL = 2, 120      # 336.0 MHz, inside the fitted bands


@pytest.fixture(autouse=True)
def analytic_sun(monkeypatch):
    """The made-up site is not the one of charts_constants: always use the analytic ephemeris."""
    def missing(*a, **k):
        raise ImportError
    monkeypatch.setattr(vs.nulling, "sun_lm", missing)


def positions(mirror_rows=False):
    p = np.zeros((64, 3))
    for a, s in SLOTS.items():
        col, row = s % 8, s // 8
        if mirror_rows:
            col = 7 - col
        e, n = -0.6 * col, 0.6 * row
        p[a, :2] = e * np.cos(ROT) - n * np.sin(ROT), e * np.sin(ROT) + n * np.cos(ROT)
    return p


def synth(out, pos, sign, *extra, start="2030-03-20T09:00:00Z", cadence=720):
    vs.main(["synth", "--out", str(out), "--positions", str(pos), "--antennas", ",".join(map(str, ANTS)),
             "--start", start, "--n-frames", "30", "--cadence-s", str(cadence), "--sign", str(sign),
             *SITE, *extra])


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("sign")
    np.save(d / "pos.npy", positions())
    np.save(d / "pos_rowrev.npy", positions(mirror_rows=True))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(vs.nulling, "sun_lm", lambda *a, **k: (_ for _ in ()).throw(ImportError()))
        synth(d / "plus", d / "pos.npy", 1)
        synth(d / "minus", d / "pos.npy", -1, "--seed", "2")
        synth(d / "lsb", d / "pos.npy", 1, "--lsb-unconjugated", "--seed", "3")
    return d


def sky(run, pos, *extra, start="2030-03-20T00:00:00Z", stop="2030-03-21T00:00:00Z"):
    return vs.main(["sky", "--input", str(run), "--positions", str(pos), "--time-start", start,
                    "--time-stop", stop, "--stride", "1", *SITE, *extra])


@pytest.mark.parametrize("run, alpha, label", [("plus", 1, "H_A"), ("minus", -1, "H_B")])
def test_sky_recovers_the_sign(work, run, alpha, label):
    rows, overall = sky(work / run, work / "pos.npy")
    decided = [r for r in rows if r["verdict"] in ("+1", "-1")]
    assert len(decided) >= 40
    assert overall.startswith(label)
    # near 1 turn the time-demeaning biases |alpha| low by about 0.1; the verdict is not affected
    assert all(abs(r["alpha_hat"] - alpha) < 0.15 for r in decided)


@pytest.mark.parametrize("run, alpha, label", [("plus", 1, "H_A"), ("minus", -1, "H_B")])
def test_input_and_channel_without_power(work, tmp_path, run, alpha, label):
    """Autos and crosses of one input and of one channel set to zero in every frame."""
    out = tmp_path / "dead"
    out.mkdir()
    e = vs.element_of(DEAD_INPUT)
    for path in sorted((work / run).glob("*.bin")):
        block = int(vs.BLOCK_RE.match(path.name)["block"])
        S = np.conj(vs.read_astron_correlation(path, vs.N_FREQ_BLOCK, vs.N_ELEM))
        S[:, e, :] = S[:, :, e] = 0
        if block == 0:
            S[DEAD_CHANNEL] = 0
        head = path.read_bytes()[:4 + vs.META_SIZE_DEFAULT]
        (out / path.name).write_bytes(head + vs.pack_astron(S))
    full, _ = sky(work / run, work / "pos.npy")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        rows, overall = sky(out, work / "pos.npy", "--antennas", ",".join(map(str, ANTS)))
    assert overall.startswith(label)
    for old, new in zip(full, rows):
        if DEAD_INPUT in (new["a"], new["b"]):
            assert new["verdict"] == "dead"
            continue
        assert new["verdict"] == old["verdict"]
        assert abs(new["alpha_hat"] - old["alpha_hat"]) < 0.02
        assert all(np.isfinite(new[k]) for k in ("alpha_hat", "c_plus", "c_minus", "frac_plus",
                                                 "c_stationary", "turns"))
    R = vs.read_R(vs.list_frames(str(out))[0])
    assert np.isfinite(vs.coherence_map(R, ANTS, np.array([100, DEAD_CHANNEL])))


def test_compare_readers(work):
    """compare_readers on a V built from R, with and without conjugation."""
    R = vs.read_R(vs.list_frames(str(work / "plus"))[0])
    V = R[:, ::-1, ::-1]
    same, conj = vs.compare_readers(R, V, ANTS), vs.compare_readers(R, np.conj(V), ANTS)
    assert same["d_same"] == 0 and same["d_conj"] > 1e-2
    assert conj["d_conj"] == 0 and conj["d_same"] > 1e-2


def test_charts_utils_reader_reads_the_synthetic_files(work):
    pytest.importorskip("charts_utils.core.io")
    paths = vs.list_frames(str(work / "plus"))[0]
    r = vs.compare_readers(vs.read_R(paths), vs.read_V(paths), ANTS)
    assert min(r["d_same"], r["d_conj"]) < 1e-6 < 1e-2 < max(r["d_same"], r["d_conj"])


def test_mirrored_positions_flip(work):
    _, overall = sky(work / "plus", work / "pos.npy", "--mirror-positions")
    assert overall.startswith("H_B")


def test_row_reversed_element_map_flips_east_west_pairs(work):
    rows, _ = sky(work / "plus", work / "pos_rowrev.npy")
    same_row = [r for r in rows if (r["a"] < 8) == (r["b"] < 8) and r["verdict"] != "slow"]
    assert same_row and all(r["verdict"] == "-1" for r in same_row)


def test_unconjugated_lsb_pattern(work):
    rows, overall = sky(work / "lsb", work / "pos.npy")
    by = {}
    for r in rows:
        if r["verdict"] != "slow":
            by.setdefault(r["class"], []).append(r["verdict"])
    assert overall.startswith("MIXED")
    assert by["LL"] and all(v == "-1" for v in by["LL"])
    for cls in ("DU", "UU"):
        assert all(v == "+1" for v in by.get(cls, []))
    for cls in ("DL", "LU"):
        assert all(v == "?" for v in by.get(cls, []))


def test_transit_half_only(tmp_path):
    """Sun on one side of the meridian only."""
    np.save(tmp_path / "pos.npy", positions())
    synth(tmp_path / "run", tmp_path / "pos.npy", 1, start="2030-03-20T12:30:00Z", cadence=430)
    _, overall = sky(tmp_path / "run", tmp_path / "pos.npy")
    assert overall.startswith("H_A")
    _, mirrored = sky(tmp_path / "run", tmp_path / "pos.npy", "--mirror-positions")
    assert mirrored.startswith("H_B")


def test_analytic_sun_at_equinox_noon():
    """At the March equinox noon on the Greenwich meridian, latitude 45 N: the Sun is due south
    (within the equation of time) at altitude 90 - 45 deg."""
    t = np.array([vs.parse_utc("2030-03-20T12:07:00Z")])
    (l, m), = vs.sun_lm_analytic(t, LAT, LON)
    assert abs(l) < 0.02
    assert m == pytest.approx(-np.cos(np.deg2rad(45.0)), abs=0.01)
    lm = np.array([[l, m]])
    assert vs.sun_check(lm, lm) < 1e-5
    assert vs.sun_check(lm, lm * [1, -1]) > 30
