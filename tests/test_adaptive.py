"""Tests of charts_mvdr.adaptive: noise-whitened MVDR, adaptive WNG, coarse projector, and change tracker."""
from __future__ import annotations

import numpy as np
import pytest

from charts_mvdr import adaptive as ad
from charts_mvdr.beamforming import steering_vectors


def _demo_geometry(n_chan: int = 16, n_ant: int = 11):
    pos = np.column_stack([(np.arange(n_ant) % 7) * 0.6, (np.arange(n_ant) // 7) * 0.6])
    freqs = np.linspace(350e6, 430e6, n_chan)
    noise = np.ones((n_chan, n_ant), dtype=float)
    noise[:, 0] = 0.5
    if n_ant > 7:
        noise[:, 7] = 5.5
    if n_ant > 10:
        noise[:, 10] = 3.3
    return pos, freqs, noise


def test_mvdr_by_input_clean_equals_inverse_noise():
    pos, freqs, noise = _demo_geometry()
    looks_l = np.array([-0.3, 0.0, 0.25])
    looks_m = np.array([0.1, 0.0, -0.2])
    A = np.stack([steering_vectors(looks_l, looks_m, f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])
    F = np.array([np.diag(noise[c]) for c in range(len(freqs))], dtype=np.complex128)

    W = ad.mvdr_by_input(F, A, noise, loading=1.0)
    W_ref = A / noise[:, :, None]
    W_ref = W_ref / np.sum(A.conj() * W_ref, axis=1, keepdims=True)
    assert np.allclose(W, W_ref, atol=1e-12)
    assert np.allclose(np.sum(A.conj() * W, axis=1), 1.0, atol=1e-12)


def test_mvdr_by_input_channel_without_power_or_noise_returns_nan():
    pos, freqs, noise = _demo_geometry(n_chan=4, n_ant=6)
    A = np.stack([steering_vectors([0.0], [0.0], f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])
    F = np.array([np.diag(noise[c]) for c in range(len(freqs))], dtype=np.complex128)
    F[1] = 0.0
    noise_bad = noise.copy()
    noise_bad[2] = 0.0                                          # a channel that the SEFD file leaves out

    W = ad.mvdr_by_input(F, A, noise_bad, loading=1.0)
    assert np.isfinite(W[0]).all() and np.isfinite(W[3]).all()
    assert np.isnan(W[1]).all() and np.isnan(W[2]).all()


def test_mvdr_by_input_protect_prevents_self_nulling():
    rng = np.random.default_rng(11)
    pos, freqs, noise = _demo_geometry(n_chan=12, n_ant=11)
    A = np.stack([steering_vectors([0.0], [0.0], f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])
    # Bright source in the look direction (SNR = 10/ant) with 5 deg calibration error + off-beam RFI
    a_src = A[:, :, 0] * np.exp(1j * np.radians(5.0) * rng.standard_normal((len(freqs), 11)))
    a_rfi = np.stack([steering_vectors(0.45, -0.35, f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs])
    F = np.array([
        np.diag(noise[c])
        + 10.0 * np.outer(a_src[c], a_src[c].conj())
        + 25.0 * np.outer(a_rfi[c], a_rfi[c].conj())
        for c in range(len(freqs))
    ])

    W_unprot = ad.mvdr_by_input(F, A, noise, loading=0.05)
    W_prot = ad.mvdr_by_input(F, A, noise, loading=0.05, protect=A)
    # Protected weights preserve the look-direction source much better while still nulling off-beam RFI
    src_unprot = np.median(np.abs(np.sum(W_unprot[:, :, 0].conj() * a_src, axis=1)) ** 2)
    src_prot = np.median(np.abs(np.sum(W_prot[:, :, 0].conj() * a_src, axis=1)) ** 2)
    rfi_prot = np.median(np.abs(np.sum(W_prot[:, :, 0].conj() * a_rfi, axis=1)) ** 2)
    assert src_prot > src_unprot * 2.0 and src_prot > 0.8
    assert rfi_prot < 1e-2


def test_coarse_projector_matches_mvdr_by_input_for_all_beams():
    pos, freqs, noise = _demo_geometry(n_chan=8, n_ant=11)
    looks_l = np.array([-0.4, -0.1, 0.2, 0.5])
    looks_m = np.array([0.2, -0.3, 0.1, -0.1])
    A = np.stack([steering_vectors(looks_l, looks_m, f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])
    a_rfi = np.stack([steering_vectors(0.35, 0.30, f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs])
    F = np.array([np.diag(noise[c]) + 15.0 * np.outer(a_rfi[c], a_rfi[c].conj()) for c in range(len(freqs))])

    M = ad.coarse_projector(F, noise, loading=1.0)
    W_direct = ad.mvdr_by_input(F, A, noise, loading=1.0)
    X_proj = M @ A
    W_proj = X_proj / np.sum(A.conj() * X_proj, axis=1, keepdims=True)
    assert np.allclose(W_proj, W_direct, atol=1e-12)


def test_adaptive_wng_mvdr_caps_and_blank_mask():
    pos, freqs, noise = _demo_geometry(n_chan=12, n_ant=11)
    rfi_lm = (0.30, 0.25)
    looks_l = np.array([-0.40, -0.10, 0.28, 0.30])
    looks_m = np.array([-0.30, 0.00, 0.24, 0.25])
    A = np.stack([steering_vectors(looks_l, looks_m, f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])
    a_rfi = np.stack([steering_vectors(rfi_lm[0], rfi_lm[1], f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs])
    F = np.array([np.diag(noise[c]) + 30.0 * np.outer(a_rfi[c], a_rfi[c].conj()) for c in range(len(freqs))])

    res = ad.adaptive_wng_mvdr(F, A, noise, cap_excess_db=0.6, cap_total_db=3.0, blank_rho2=0.5)
    assert np.allclose(np.sum(A.conj() * res.weights, axis=1), 1.0, atol=1e-10)
    w_tot_db = 10.0 * np.log10(ad.white_noise_gain(res.weights, A))
    base_db = 10.0 * np.log10(ad.white_noise_gain(A / noise[:, :, None], A))
    assert np.all(w_tot_db <= np.maximum(base_db, 3.0) + 0.05)
    # Far beam gets low loading and is not blanked; near-RFI beam (2) gets high loading; on-RFI beam (3) is blanked
    assert np.median(res.loading[:, 0]) < 0.2 and not np.any(res.blank_mask[:, 0])
    assert np.median(res.loading[:, 2]) > 2.0
    assert np.all(res.blank_mask[:, 3])

    # Clean channels must never trigger blank_mask regardless of rho2
    F_clean = np.array([np.diag(noise[c]) for c in range(len(freqs))], dtype=np.complex128)
    res_cln = ad.adaptive_wng_mvdr(F_clean, A, noise, blank_rho2=0.5)
    assert not np.any(res_cln.blank_mask)


def test_operational_change_tracker_ignores_sky_drift_and_catches_rfi_jump():
    pos, freqs, noise = _demo_geometry(n_chan=8, n_ant=6)
    A = np.stack([steering_vectors([0.0], [0.0], f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])

    # 1. Slow sidereal drift of a weak sky source (high K -> tiny thermal noise) must cause 0 resets
    tracker_clean = ad.OperationalChangeTracker(alpha=1.0 / 30.0, excess_db=1.0, angle_thresh=0.25,
                                                rfi_ratio_min=4.0, noise=noise)
    resets_clean = 0
    for t in range(40):
        l_sun = -0.2 + 0.004 * t
        a_sun = np.stack([steering_vectors(l_sun, 0.1, f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs])
        R_t = np.array([np.diag(noise[c]) + 0.15 * np.outer(a_sun[c], a_sun[c].conj()) for c in range(len(freqs))])
        w_prev = None if tracker_clean.state is None else ad.mvdr_by_input(tracker_clean.state, A, noise, loading=1.0)
        _, rst = tracker_clean.update(R_t, weights=w_prev)
        resets_clean += int(np.sum(rst))
    assert resets_clean == 0, f"expected 0 resets on slow clean sky drift, got {resets_clean}"

    # 2. Abrupt RFI jump from (0.4, 0.3) to (0.12, 0.08) must trigger 100% reset on the jump frame
    a1 = np.stack([steering_vectors(0.40, 0.30, f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs])
    a2 = np.stack([steering_vectors(0.12, 0.08, f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs])
    R1 = np.array([np.diag(noise[c]) + 15.0 * np.outer(a1[c], a1[c].conj()) for c in range(len(freqs))])
    R2 = np.array([np.diag(noise[c]) + 15.0 * np.outer(a2[c], a2[c].conj()) for c in range(len(freqs))])

    tracker = ad.OperationalChangeTracker(alpha=1.0 / 30.0, excess_db=1.0, angle_thresh=0.25,
                                          rfi_ratio_min=4.0, noise=noise)
    for _ in range(15):
        w_prev = None if tracker.state is None else ad.mvdr_by_input(tracker.state, A, noise, loading=1.0)
        _, rst = tracker.update(R1, weights=w_prev)
        assert not np.any(rst)
    w_before = ad.mvdr_by_input(tracker.state, A, noise, loading=1.0)
    state_after, rst_jump = tracker.update(R2, weights=w_before)
    assert np.all(rst_jump), "missed abrupt RFI jump"
    assert np.allclose(state_after, R2, atol=1e-12)


def _response_db(W, a):
    """|w^H a|^2 in dB for W (C, N, B) and a (C, N): shape (C, B)."""
    return 20.0 * np.log10(np.abs(np.einsum("cib,ci->cb", W.conj(), a)))


def _sources(freqs, pos, noise, looks):
    """Steering vectors (C, N) of the looks, and F = diag(noise) + sum of power a a^H."""
    a = [np.stack([steering_vectors(l, m, f, pos[:, 0], pos[:, 1]).conj()[0] for f in freqs]) for l, m, _ in looks]
    F = np.array([np.diag(x) for x in noise], dtype=np.complex128)
    for v, (_, _, power) in zip(a, looks):
        F += power * np.einsum("ci,cj->cij", v, v.conj())
    return a, F


@pytest.mark.parametrize("columns", ["sun", "zero sun", "sun sun", "sun zero other", "other other sun"])
def test_protect_with_zero_or_repeated_columns(columns):
    """A zero or repeated column of `protect` must not take the protection from the other columns."""
    pos, freqs, noise = _demo_geometry(n_chan=6)
    (sun, rfi, other), F = _sources(freqs, pos, noise, [(-0.38, 0.13, 8.0), (0.45, -0.35, 25.0), (0.1, 0.5, 0.0)])
    look = {"sun": sun, "zero": np.zeros_like(sun), "other": other}
    P = np.stack([look[c] for c in columns.split()], axis=2)
    A = np.stack([sun, _sources(freqs, pos, noise, [(-0.2, 0.1, 0.0)])[0][0]], axis=2)
    quiet = ad.mvdr_by_input(np.array([np.diag(x) for x in noise]), A, noise)
    W = ad.mvdr_by_input(F, A, noise, protect=P)
    # the source keeps its response in its own beam and in the sidelobe of the other one
    assert np.all(np.abs(_response_db(W, sun) - _response_db(quiet, sun)) < 1.0)
    assert np.all(_response_db(W, rfi) < -25.0)
    # a column that adds nothing takes no degree of freedom from the nulls
    different = np.stack([look[c] for c in dict.fromkeys(columns.split()) if c != "zero"], axis=2)
    np.testing.assert_allclose(W, ad.mvdr_by_input(F, A, noise, protect=different), rtol=1e-9)
    # without protection the sidelobe is nulled: the check above can fail
    assert np.all(_response_db(ad.mvdr_by_input(F, A, noise), sun)[:, 1] < _response_db(quiet, sun)[:, 1] - 10.0)


def test_protection_ends_when_the_steering_error_leaves_too_much_power():
    """The limit in the docstring: 1 + N SNR sigma^2 against protect_rfi_ratio = 3."""
    rng = np.random.default_rng(3)
    C, N, sigma = 20, 64, np.radians(10.0)
    a = np.exp(1j * rng.uniform(-np.pi, np.pi, (C, N)))
    true = a * np.exp(1j * sigma * rng.standard_normal((C, N)))
    loss = {}
    for level in (1.5, 6.0):
        snr = (level - 1.0) / (N * sigma**2)
        F = np.eye(N) + snr * np.einsum("ci,cj->cij", true, true.conj())
        W = ad.mvdr_by_input(F, a, np.ones((C, N)), protect=a)[:, :, None]
        loss[level] = np.median(_response_db(W, true) - _response_db(a[:, :, None] / N, true))
    assert abs(loss[1.5]) < 0.01 and loss[6.0] < -3.0


def test_protect_and_inputs_are_checked():
    pos, freqs, noise = _demo_geometry(n_chan=3)
    (sun,), F = _sources(freqs, pos, noise, [(0.1, 0.2, 1.0)])
    bad = sun.copy()
    bad[1, 4] = np.nan
    W = ad.mvdr_by_input(F, sun, noise, protect=bad)
    assert np.isnan(W[1]).all() and np.isfinite(W[[0, 2]]).all()
    for kw in (dict(protect=sun[:, :5]), dict(protect=sun, protect_rfi_ratio=0.0), dict(loading=-1.0),
               dict(loading=np.nan)):
        with pytest.raises(ValueError):
            ad.mvdr_by_input(F, sun, noise, **kw)
    for args in ((F[0], sun, noise), (F, sun[:2], noise), (F, sun, noise[:, :5])):
        with pytest.raises(ValueError):
            ad.mvdr_by_input(*args)
    for kw in (dict(cap_excess_db=-1.0), dict(cap_total_db=np.nan), dict(l_min=0.0), dict(l_min=2.0, l_max=1.0),
               dict(n_iter=0)):
        with pytest.raises(ValueError):
            ad.adaptive_wng_mvdr(F, sun, noise, **kw)


def test_total_cap_that_cannot_be_met_does_not_stop_the_nulling():
    """Very unequal inputs: the weights by the noise alone have a WNG over the cap. No loading meets
    it, so a large loading would only let the interference through."""
    pos, freqs, noise = _demo_geometry(n_chan=8)
    noise[:4, :7] = 30.0                                        # channels 0-3: the cap cannot be met
    (rfi,), F = _sources(freqs, pos, noise, [(0.45, -0.35, 40.0)])
    A = np.stack([_sources(freqs, pos, noise, [(l, m, 0.0)])[0][0] for l, m in ((0.0, 0.0), (-0.3, 0.2))], axis=2)
    quiet_db = 10 * np.log10(ad.white_noise_gain(A / noise[:, :, None], A))
    assert np.all(quiet_db[:4] > 3.0) and np.all(quiet_db[4:] < 3.0)
    capped = ad.adaptive_wng_mvdr(F, A, noise, cap_excess_db=2.0, cap_total_db=3.0)
    free = ad.adaptive_wng_mvdr(F, A, noise, cap_excess_db=2.0)
    np.testing.assert_array_equal(capped.weights[:4], free.weights[:4])
    assert np.all(_response_db(capped.weights, rfi) < -20.0)
    assert not capped.cap_total_met[:4].any() and capped.cap_total_met[4:].all() and free.cap_total_met.all()


def test_adaptive_loading_of_a_channel_does_not_depend_on_the_others():
    rng = np.random.default_rng(4)
    C, N, B = 24, 11, 6
    noise = np.exp(rng.normal(0.0, 0.3, (C, N)))
    F = np.array([np.diag(x) for x in noise], dtype=np.complex128)
    for _ in range(2):
        a = np.exp(1j * rng.uniform(0, 2 * np.pi, (C, N)))
        F += (10 ** rng.uniform(0, 2.5, C))[:, None, None] * np.einsum("ci,cj->cij", a, a.conj())
    A = np.exp(1j * rng.uniform(0, 2 * np.pi, (C, N, B)))
    kw = dict(cap_excess_db=2.0, cap_total_db=1.5)
    whole = ad.adaptive_wng_mvdr(F, A, noise, **kw)
    one = [ad.adaptive_wng_mvdr(F[[c]], A[[c]], noise[[c]], **kw) for c in range(C)]
    np.testing.assert_array_equal(whole.loading, np.concatenate([o.loading for o in one]))
    assert np.any(whole.loading > ad.adaptive_wng_mvdr(F, A, noise, cap_excess_db=2.0).loading)   # the cap acts


def test_adaptive_indefinite_channel_gives_nan():
    noise = np.ones((2, 4))
    F = np.array([np.diag([-0.5, 1.0, 1.0, 2.0]), np.eye(4)], dtype=np.complex128)
    r = ad.adaptive_wng_mvdr(F, np.ones((2, 4), complex), noise)
    assert np.isnan(r.weights[0]).all() and np.isfinite(r.weights[1]).all()
    assert r.cap_total_met.tolist() == [[False], [True]]


@pytest.mark.parametrize("bad", ["nan", "inf", "no power"])
@pytest.mark.parametrize("kw", [{}, dict(excess_db=None, angle_thresh=None)])
def test_tracker_ignores_channels_without_data(kw, bad):
    """One bad frame of a channel must not stop the tracker, stay in its state or touch the others."""
    pos, freqs, noise = _demo_geometry(n_chan=3)
    _, R = _sources(freqs, pos, noise, [(0.45, -0.35, 15.0)])
    hole = R.copy()
    hole[1] = {"nan": np.nan, "inf": np.inf, "no power": 0.0}[bad]
    trk, ref = ad.OperationalChangeTracker(noise=noise, **kw), ad.OperationalChangeTracker(noise=noise, **kw)
    trk.update(hole)                                            # bad in the first frame
    assert np.isnan(trk.state[1]).all() and trk.stale_frames.tolist() == [0, 1, 0]
    ref.update(R)
    state, reset = trk.update(R)
    np.testing.assert_allclose(state, ref.update(R)[0], rtol=1e-14)
    assert not reset.any() and not trk.stale_frames.any()
    for n in (1, 2):                                            # and later
        before = trk.state[1].copy()
        state, reset = trk.update(hole, weights=ad.mvdr_by_input(trk.state, np.ones((3, 11), complex), noise))
        np.testing.assert_array_equal(state[1], before)
        assert not reset.any() and trk.stale_frames.tolist() == [0, n, 0]


def test_tracker_sees_a_jump_when_most_inputs_are_not_in_use():
    """20 of 26 inputs without antenna: their zero eigenvalues are not the noise floor."""
    pos, freqs, noise = _demo_geometry(n_chan=4, n_ant=6)
    before, after = (_sources(freqs, pos, noise, [look])[1] for look in ((0.4, 0.3, 15.0), (0.12, 0.08, 15.0)))
    full = np.zeros((2, 4, 26, 26), complex)
    full[0, :, :6, :6], full[1, :, :6, :6] = before, after
    for n in (None, np.concatenate([noise, np.zeros((4, 20))], axis=1)):
        trk = ad.OperationalChangeTracker(noise=n)
        trk.update(full[0])
        assert not trk.update(full[0])[1].any()
        assert trk.update(full[1])[1].all()


def test_tracker_checks_its_arguments():
    for kw in (dict(alpha=0.0), dict(excess_db=-1.0), dict(angle_thresh=1.5)):
        with pytest.raises(ValueError):
            ad.OperationalChangeTracker(**kw)
    trk = ad.OperationalChangeTracker()
    trk.update(np.eye(4)[None])
    with pytest.raises(ValueError):
        trk.update(np.eye(5)[None])


def _scene_with_beams(n_chan=6, n_beam=4):
    pos, freqs, noise = _demo_geometry(n_chan=n_chan)
    _, F = _sources(freqs, pos, noise, [(0.45, -0.35, 25.0), (-0.38, 0.13, 0.5)])
    looks = np.random.default_rng(2).uniform(-0.5, 0.5, (n_beam, 2))
    A = np.stack([_sources(freqs, pos, noise, [(l, m, 0.0)])[0][0] for l, m in looks], axis=2)
    return F, A, noise


def _solvers(A):
    kw = dict(cap_excess_db=1.0, cap_total_db=2.5)
    return {
        "mvdr": lambda F, A, n: ad.mvdr_by_input(F, A, n),
        "protect": lambda F, A, n: ad.mvdr_by_input(F, A, n, protect=A[:, :, :1]),
        "adaptive": lambda F, A, n: ad.adaptive_wng_mvdr(F, A, n, **kw).weights,
        "projector": lambda F, A, n: ad.coarse_projector(F, n) @ A,
    }


@pytest.mark.parametrize("name", ["mvdr", "protect", "adaptive", "projector"])
@pytest.mark.parametrize("fault", ["no SEFD", "NaN SEFD", "no power", "no SEFD and NaN data"])
def test_input_left_out_equals_the_array_without_it(name, fault):
    """Weight 0 in the input, and in the others the weights of the array that does not have it. The
    channels where the input is good do not change by a single bit."""
    F, A, noise = _scene_with_beams()
    solve = _solvers(A)[name]
    whole = solve(F, A, noise)
    G, n = F.copy(), noise.copy()
    bad, i, rest = [1, 4], 3, [k for k in range(11) if k != 3]
    if fault == "no power":
        G[bad, i] = G[bad, :, i] = 0.0
    else:
        n[bad, i] = 0.0 if fault.startswith("no SEFD") else np.nan
    if fault.endswith("NaN data"):
        G[bad, i] = G[bad, :, i] = np.nan
    W = solve(G, A, n)
    np.testing.assert_array_equal(W[[0, 2, 3, 5]], whole[[0, 2, 3, 5]])
    assert np.all(W[bad, i] == 0.0)
    without = solve(F[np.ix_(bad, rest, rest)], A[np.ix_(bad, rest)], noise[np.ix_(bad, rest)])
    np.testing.assert_allclose(W[np.ix_(bad, rest)], without, rtol=1e-12)


def test_scores_do_not_change_when_an_input_is_left_out():
    """The report of a beam (WNG, overlap, loading, flags) is that of the inputs in use."""
    F, A, noise = _scene_with_beams()
    n, rest = noise.copy(), [k for k in range(11) if k != 3]
    n[:, 3] = 0.0
    kw = dict(cap_excess_db=1.0, cap_total_db=2.5)
    r = ad.adaptive_wng_mvdr(F, A, n, **kw)
    ref = ad.adaptive_wng_mvdr(F[np.ix_(range(6), rest, rest)], A[:, rest], noise[:, rest], **kw)
    for name in ("loading", "rho2", "rfi_ratio"):
        np.testing.assert_allclose(getattr(r, name), getattr(ref, name), rtol=1e-12)
    np.testing.assert_array_equal(r.blank_mask, ref.blank_mask)
    np.testing.assert_array_equal(r.cap_total_met, ref.cap_total_met)
    assert r.used.sum(axis=1).tolist() == 6 * [10] and not r.used[:, 3].any()
    wng = ad.white_noise_gain(ref.weights, A[:, rest])
    np.testing.assert_allclose(ad.white_noise_gain(r.weights, A, r.used), wng, rtol=1e-12)
    np.testing.assert_allclose(ad.white_noise_gain(r.weights, A), wng * 11 / 10, rtol=1e-12)


def test_almost_dead_input_needs_the_threshold():
    """Input 0 falls 30 dB. Without the threshold it looks very quiet and gets a large weight. A
    healthy noisy input next to strong interference is never taken for a dead one."""
    F, A, noise = _scene_with_beams()
    g = np.ones(11)
    g[0] = 10 ** (-30 / 20)
    G = g[:, None] * F * g
    share = [np.max(np.abs(W[:, 0]) / np.abs(W).sum(axis=1)) for W in
             (ad.mvdr_by_input(F, A, noise), ad.mvdr_by_input(G, A, noise), ad.mvdr_by_input(G, A, noise, dead_diag_frac=0.1))]
    assert share[1] > 1.5 * 1 / 11 and share[2] == 0.0
    assert ad.usable_inputs(G, noise, 0.1).sum(axis=1).tolist() == 6 * [10]
    noisy = noise.copy()
    noisy[:, 7] = 30.0
    strong = F + 1e4 * np.einsum("ci,cj->cij", A[:, :, 1], A[:, :, 1].conj())
    strong[:, 7, 7] += noisy[:, 7] - noise[:, 7]
    assert ad.usable_inputs(strong, noisy, 0.1).all()
    for bad in (0.0, 1.0, np.nan):
        with pytest.raises(ValueError):
            ad.usable_inputs(F, noise, bad)


def test_nan_in_a_used_input_gives_nan_in_every_input():
    F, A, noise = _scene_with_beams()
    noise[2, 5] = 0.0
    F[2, 3, 3] = np.nan
    r = ad.adaptive_wng_mvdr(F, A, noise)
    for W in (ad.mvdr_by_input(F, A, noise), r.weights, ad.coarse_projector(F, noise)):
        assert np.isnan(W[2]).all() and np.isfinite(W[[0, 1, 3, 4, 5]]).all()
    assert not r.blank_mask[2].any() and not r.cap_total_met[2].any()


def test_interp_sefd_freq():
    f = np.array([300.0, 310.0, 320.0, 330.0, 340.0])
    sefd = np.array([[0.0, 2.0, 0.0, 5.0], [1.0, np.nan, 0.0, 5.0], [0.0, -1.0, 0.0, 5.0],
                     [4.0, np.inf, 0.0, 5.0], [0.0, 32.0, 0.0, 5.0]])
    before = sefd.copy()
    out = ad.interp_sefd_freq(sefd, f)
    np.testing.assert_array_equal(sefd, before)                 # the argument does not change
    np.testing.assert_allclose(out[:, 0], [1, 1, 2, 4, 4])      # straight line in log, ends kept
    np.testing.assert_allclose(out[:, 1], [2, 4, 8, 16, 32])
    np.testing.assert_array_equal(out[:, 2], 0.0)               # no value at all: still left out
    np.testing.assert_array_equal(out[:, 3], 5.0)
    p = [3, 0, 4, 2, 1]                                         # any order of the channels
    np.testing.assert_allclose(ad.interp_sefd_freq(sefd[p], f[p]), out[p])
    np.testing.assert_allclose(ad.interp_sefd_freq(sefd[:, 0], f), out[:, 0])
    np.testing.assert_allclose(ad.interp_sefd_freq([0.0, 3.0], [1.0, 2.0]), 3.0)
    for args in ((sefd, f[:4]), (sefd, np.full(5, np.nan)), (sefd[None], f)):
        with pytest.raises(ValueError):
            ad.interp_sefd_freq(*args)


def test_white_noise_gain_of_one_beam_with_an_input_left_out():
    for n_chan in (1, 3):
        F, A = np.tile(np.eye(4, dtype=complex), (n_chan, 1, 1)), np.ones((n_chan, 4), dtype=complex)
        noise = np.ones((n_chan, 4))
        noise[:, 0] = 0.0
        W, used = ad.mvdr_by_input(F, A, noise), ad.usable_inputs(F, noise)
        one = ad.white_noise_gain(W, A, used)
        np.testing.assert_allclose(one, np.ones(n_chan))
        np.testing.assert_array_equal(one, ad.white_noise_gain(W[:, :, None], A[:, :, None], used)[:, 0])


@pytest.mark.parametrize("frac", [None, 0.1])
def test_negative_power_is_not_a_dead_input(frac):
    F, A, noise = np.diag([-0.5, 1.0, 1.0, 2.0]).astype(complex)[None], np.ones((1, 4, 1), dtype=complex), np.ones((1, 4))
    assert ad.usable_inputs(F, noise, frac).all()
    assert np.isnan(ad.mvdr_by_input(F, A, noise, 0.05, dead_diag_frac=frac)).all()
    assert np.isnan(ad.coarse_projector(F, noise, 0.05, dead_diag_frac=frac)).all()
    assert np.isnan(ad.adaptive_wng_mvdr(F, A, noise, dead_diag_frac=frac).weights).all()


def test_protect_gives_nan_where_the_loaded_covariance_is_not_positive_definite():
    A, noise = np.ones((2, 4, 1), dtype=complex), np.ones((2, 4))
    F = np.stack([np.diag([-10.0, 1.0, 1.0, 2.0]), np.diag([1.0, 1.0, 1.0, 2.0])]).astype(complex)
    W = ad.mvdr_by_input(F, A, noise, 1.0, protect=A)
    assert np.isnan(W[0]).all() and np.isfinite(W[1]).all()


def test_adaptive_loading_does_not_change_a_slightly_negative_eigenvalue():
    F, A, noise = np.diag([-0.04, 1.0, 1.0, 2.0]).astype(complex)[None], np.ones((1, 4, 1), dtype=complex), np.ones((1, 4))
    res = ad.adaptive_wng_mvdr(F, A, noise, cap_excess_db=None, l_min=0.05)
    np.testing.assert_allclose(res.weights, ad.mvdr_by_input(F, A, noise, 0.05), atol=1e-12)


@pytest.mark.parametrize("diag, noise", [
    ([1e-12j, 0, 0, 0], None), ([-1, -1, -1, -1], None), ([1, 1, 1, -1], None), ([0, 0, 0, 1], [[1.0, 1.0, 1.0, 0.0]]),
])
def test_tracker_ignores_frames_without_real_power_in_the_inputs_in_use(diag, noise):
    t = ad.OperationalChangeTracker(noise=None if noise is None else np.array(noise))
    before, _ = t.update(np.eye(4, dtype=complex)[None])
    after, reset = t.update(np.diag(np.array(diag, dtype=complex))[None])
    np.testing.assert_array_equal(after, before)
    assert t.stale_frames.tolist() == [1] and not reset.any()


def test_limits_that_are_not_numbers_are_refused():
    F, A, noise = np.eye(4, dtype=complex)[None], np.ones((1, 4, 1), dtype=complex), np.ones((1, 4))
    for kw in ({"l_max": np.inf}, {"l_min": np.inf, "l_max": np.inf}, {"rfi_ratio_min": np.nan}, {"blank_rho2": np.nan}):
        with pytest.raises(ValueError):
            ad.adaptive_wng_mvdr(F, A, noise, **kw)
    with pytest.raises(ValueError):
        ad.OperationalChangeTracker(rfi_ratio_min=np.nan)
