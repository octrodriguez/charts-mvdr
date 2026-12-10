"""Ground-truth tests of charts_mvdr.klt_reference (the Kotekan KLT slow path and tracker weights).

The sky is exact (noise-free covariances) on the default 8 x 8 grid at 0.6 m, element e at
antenna 63 - e. The correlator stores S = conj(R) for F-engine bytes; kotekan#71 reads
R = conj(S) and decodes the voltages as x = v, e93cf5c reads S and decodes x = conj(v).
"""
import numpy as np
import pytest

from charts_mvdr import klt_reference as kr
from charts_mvdr.nulling import whitened_projector

N = 64
FREQ = 350.0e6
N_SAMP = 614400.0
TARGET, SUN, RFI = (0.20, 0.10), (-0.25, 0.30), (0.35, -0.20)


def lmn(lm):
    x, y = lm
    return np.array([x, y, np.sqrt(1.0 - x * x - y * y)])


def grid():
    phys = N - 1 - np.arange(N)
    return np.stack([-0.6 * (phys % 8), 0.6 * (phys // 8), np.zeros(N)], axis=1)


POS = grid()


def a(lm):
    return kr.steering(POS, lmn(lm), FREQ)


def sky(sources, noise=2.88, gains=None):
    R = noise * np.eye(N, dtype=complex)
    for lm, p in sources:
        v = a(lm)
        R += p * np.outer(v, v.conj())
    if gains is not None:
        R = gains[:, None] * R * gains.conj()[None, :]
    return R


def stored(R):
    """One channel of correlator sums for covariance R: S = conj(R) n, lower block triangle."""
    return kr.pack_astron(np.conj(R) * N_SAMP)[None, :]


def solve(R, protected, conjugate_stored=True, params=None, gains=None):
    K, active, modes, ratio = kr.solve_from_accumulated(
        stored(R), [N_SAMP], 1, POS, [FREQ], params or kr.KltParams(samples_per_frame=N_SAMP),
        None if gains is None else gains[None, :], None, [lmn(d) for d in protected],
        conjugate_stored=conjugate_stored)
    return K[0], bool(active[0]), int(modes[0]), float(ratio[0])


def power(w, x):
    return abs(np.sum(w * x)) ** 2


def db(x, y):
    return 10.0 * np.log10(max(x, 1e-300) / max(y, 1e-300))


SCENE = [(TARGET, 0.5), (SUN, 1000.0), (RFI, 300.0)]


def test_pack_unpack_round_trip():
    rng = np.random.default_rng(3)
    A = rng.integers(-50, 50, (N, N)) + 1j * rng.integers(-50, 50, (N, N))
    S = A + A.conj().T
    vis = kr.pack_astron(S)
    assert vis.size == kr.vis_ints_per_freq(N)
    np.testing.assert_array_equal(kr.unpack_astron(vis, N, conjugate_stored=False), S)
    np.testing.assert_array_equal(kr.unpack_astron(vis, N, conjugate_stored=True), np.conj(S))


def test_unpack_keeps_both_halves_of_the_diagonal_blocks():
    S = np.zeros((4, 4), dtype=complex)
    S[1, 0], S[0, 1] = 3 + 4j, 5 - 6j            # both stored: diagonal block (0, 0)
    S[2, 0] = 7 + 8j                              # lower block (1, 0): (0, 2) is mirrored
    full = kr.unpack_astron(kr.pack_astron(S), 4, conjugate_stored=False)
    assert full[1, 0] == 3 + 4j and full[0, 1] == 5 - 6j
    assert full[0, 2] == 7 - 8j


@pytest.mark.parametrize("look", [SUN, (0.0, 0.0), TARGET])
def test_pr71_nulls_the_interferer_and_keeps_the_protected_source(look):
    """The beam's own source is protected as a tracked beam; the bright source as the Sun."""
    K, active, modes, _ = solve(sky([(look, 0.5), (SUN, 1000.0), (RFI, 300.0)]), [look, SUN])
    assert active and modes == 1
    w_das = kr.das_weights(POS, lmn(look), FREQ)
    w, wng, applied = kr.klt_weights(K, POS, lmn(look), FREQ)
    assert applied and wng < 1.1
    assert db(power(w, a(RFI)), power(w_das, a(RFI))) < -100.0
    assert abs(db(power(w, a(SUN)), power(w_das, a(SUN)))) < 0.25
    assert abs(db(power(w, a(look)), power(w_das, a(look)))) < 0.01


def test_pr71_beam_peaks_at_the_look_direction():
    w = kr.das_weights(POS, lmn(TARGET), FREQ)
    assert power(w, a(TARGET)) / N ** 2 == pytest.approx(1.0)
    mirror = (-TARGET[0], -TARGET[1])
    assert power(w, a(mirror)) / N ** 2 < 1e-3


def test_e93_convention_mirrors_the_protection_but_keeps_the_nulls():
    """K from the stored product as is and x = conj(v): consistent nulls, mirrored protection."""
    K, active, _, _ = solve(sky(SCENE), [SUN, SUN], conjugate_stored=False)
    assert active
    x = {name: np.conj(a(lm)) for name, lm in (("sun", SUN), ("rfi", RFI))}
    w_das = kr.das_weights(POS, lmn(SUN), FREQ)
    w, _, applied = kr.klt_weights(K, POS, lmn(SUN), FREQ)
    assert applied
    assert db(power(w, x["rfi"]), power(w_das, x["rfi"])) < -100.0
    assert db(power(w, x["sun"]), power(w_das, x["sun"])) < -60.0   # the tracked source is nulled
    assert power(w_das, x["sun"]) / N ** 2 < 0.05                    # and the DAS beam is mirrored


def test_e93_convention_at_zenith_keeps_the_target_but_removes_the_off_zenith_source():
    K, active, _, _ = solve(sky(SCENE), [(0.0, 0.0), SUN], conjugate_stored=False)
    assert active
    zen = (0.0, 0.0)
    w_das = kr.das_weights(POS, lmn(zen), FREQ)
    w, _, _ = kr.klt_weights(K, POS, lmn(zen), FREQ)
    assert abs(db(power(w, np.conj(a(zen))), power(w_das, np.conj(a(zen))))) < 0.01
    assert db(power(w, np.conj(a(RFI))), power(w_das, np.conj(a(RFI)))) < -100.0
    assert db(power(w, np.conj(a(SUN))), power(w_das, np.conj(a(SUN)))) < -60.0


def test_a_clean_channel_stays_inactive_and_the_tracker_keeps_das():
    K, active, modes, ratio = solve(sky([(TARGET, 0.5), (SUN, 1000.0)]), [TARGET, SUN])
    assert not active and modes == 0 and ratio < 10.0
    assert not np.any(K)
    w, _, applied = kr.klt_weights(K, POS, lmn(TARGET), FREQ)
    assert not applied
    np.testing.assert_allclose(w, kr.das_weights(POS, lmn(TARGET), FREQ))


def test_without_protection_an_off_beam_bright_source_is_nulled():
    """KLT_ONLY: the bright source in a sidelobe is taken for interference; the look direction
    itself is kept by the distortionless constraint."""
    K, active, _, _ = solve(sky(SCENE), [TARGET], params=kr.KltParams(samples_per_frame=N_SAMP,
                                                                      protect=False))
    assert active
    w_das = kr.das_weights(POS, lmn(TARGET), FREQ)
    w, _, applied = kr.klt_weights(K, POS, lmn(TARGET), FREQ)
    assert applied
    assert db(power(w, a(SUN)), power(w_das, a(SUN))) < -60.0
    assert abs(db(power(w, a(TARGET)), power(w_das, a(TARGET)))) < 0.01


@pytest.mark.parametrize("extra, max_modes, expected", [
    ([], 4, 1),
    ([((-0.40, -0.35), 300.0)], 4, 2),
    ([((-0.40, -0.35), 0.002)], 4, 1),
    ([((-0.40, -0.35), 300.0), ((0.05, 0.45), 300.0), ((-0.10, -0.45), 300.0),
      ((0.45, 0.30), 300.0), ((-0.45, 0.05), 300.0)], 4, 4),
])
def test_mode_count_and_cap(extra, max_modes, expected):
    params = kr.KltParams(samples_per_frame=N_SAMP, max_null_modes=max_modes)
    _, active, modes, _ = solve(sky(SCENE + extra), [TARGET, SUN], params=params)
    assert active and modes == expected


def test_too_few_valid_samples_skip_the_channel():
    K, active, _, _ = kr.solve_from_accumulated(stored(sky(SCENE)), [100], 1, POS, [FREQ],
                                                kr.KltParams(samples_per_frame=N_SAMP), None,
                                                None, [lmn(TARGET), lmn(SUN)])
    assert not active[0] and not np.any(K)


def test_gain_weighting_other_than_inverse_breaks_the_null():
    rng = np.random.default_rng(1)
    g = (1.0 + 0.3 * rng.uniform(-1, 1, N)) * np.exp(2j * np.pi * rng.random(N))
    K, active, _, _ = solve(sky(SCENE, gains=g), [TARGET, SUN], gains=g)
    assert active
    x_rfi = g * a(RFI)                                   # observed voltages, v_obs = g v
    c = {"inverse": 1.0 / g, "phase_only": np.conj(g) / np.abs(g), "matched": np.conj(g)}
    supp = {}
    for mode, cm in c.items():
        w_das = kr.das_weights(POS, lmn(TARGET), FREQ, correctors=cm)
        w, _, _ = kr.klt_weights(K, POS, lmn(TARGET), FREQ, correctors=cm)
        supp[mode] = db(power(w_das, x_rfi), power(w, x_rfi))
    assert supp["inverse"] > 100.0
    assert supp["phase_only"] < 20.0 and supp["matched"] < 20.0
    # 1/g in the KLT weights, the configured mode in the DAS weights: the null comes back
    w, _, _ = kr.klt_weights(K, POS, lmn(TARGET), FREQ, correctors=1.0 / g)
    w_das = kr.das_weights(POS, lmn(TARGET), FREQ, correctors=c["phase_only"])
    assert db(power(w_das, x_rfi), power(w, x_rfi)) > 100.0


def test_comparison_with_the_whitened_projector():
    """The projector removes the strongest modes whatever they are: the bright source first and,
    with one more mode, the look-direction source; the KLT keeps both and nulls the interferer.
    Same total-power whitening as the KLT (whiten="total")."""
    R = sky(SCENE)
    look = TARGET
    d = a(look)

    def proj_power(P, lm):
        return abs(np.vdot(d, P @ a(lm))) ** 2

    def das_power(lm):
        return abs(np.vdot(d, a(lm))) ** 2

    P1, k1 = whitened_projector(R, k=1, whiten="total")
    P2, k2 = whitened_projector(R, k=2, whiten="total")
    P3, k3 = whitened_projector(R, k=3, whiten="total")
    assert (k1, k2, k3) == (1, 2, 3)
    assert db(proj_power(P1, SUN), das_power(SUN)) < -30.0        # k = 1 takes the Sun ...
    assert abs(db(proj_power(P1, RFI), das_power(RFI))) < 0.5     # ... and leaves the interferer
    assert db(proj_power(P2, RFI), das_power(RFI)) < -40.0
    assert db(proj_power(P2, SUN), das_power(SUN)) < -40.0
    assert db(proj_power(P3, look), das_power(look)) < -100.0     # k = 3 takes the target too
    K, _, _, _ = solve(R, [look, SUN])
    w, _, _ = kr.klt_weights(K, POS, lmn(look), FREQ)
    w_das = kr.das_weights(POS, lmn(look), FREQ)
    assert db(power(w, a(RFI)), power(w_das, a(RFI))) < -100.0
    assert abs(db(power(w, a(SUN)), power(w_das, a(SUN)))) < 0.25


def test_klt_weights_fall_back_to_das_when_the_look_direction_is_nulled():
    d = a(TARGET)
    K = np.eye(N) - np.outer(d, d.conj()) / N
    w, _, applied = kr.klt_weights(K, POS, lmn(TARGET), FREQ)
    assert not applied
    np.testing.assert_allclose(w, kr.das_weights(POS, lmn(TARGET), FREQ))


def test_cosine_pedestal_taper():
    """Kotekan's evaluate_1d_taper: p + (1 - p) (1 + cos(pi |u|)) / 2 per axis, p = 0.25; on the
    8 x 8 grid the central elements sit at |u| = 1/7 and the corners at |u| = 1."""
    t = kr.cosine_pedestal_taper(POS)
    assert np.sum(t ** 2) == pytest.approx(1.0)

    def w1(u):
        return 0.25 + 0.75 * 0.5 * (1.0 + np.cos(np.pi * u))

    raw = t / t.max()
    assert raw.min() == pytest.approx((w1(1.0) / w1(1.0 / 7.0)) ** 2)
    assert np.sum(np.isclose(raw, 1.0)) == 4
    np.testing.assert_allclose(np.sort(raw), np.sort(raw[::-1]))
