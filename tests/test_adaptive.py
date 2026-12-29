"""Tests of charts_mvdr.adaptive: noise-whitened MVDR, adaptive WNG, coarse projector, and change tracker."""
from __future__ import annotations

import numpy as np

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


def test_mvdr_by_input_singular_and_zero_noise_return_nan():
    pos, freqs, noise = _demo_geometry(n_chan=4, n_ant=6)
    A = np.stack([steering_vectors([0.0], [0.0], f, pos[:, 0], pos[:, 1]).conj().T for f in freqs])
    F = np.array([np.diag(noise[c]) for c in range(len(freqs))], dtype=np.complex128)
    F[1] = 0.0
    noise_bad = noise.copy()
    noise_bad[2, 3] = 0.0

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
