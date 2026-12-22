"""MVDR with a moving look direction on real covariance cubes, and gains helpers.

`run_tracking` applies the rules of the Kotekan stage (stage_reference.run_stage:
blind local window guard < |k - t| <= half_window, loading relative to the median
eigenvalue or, for small arrays, to the smallest one; gains corrected as G^-1 R G^-H) to a cube of measured covariances,
with one look direction per frame (a source that moves across the sky, such as
the Sun). For each frame and channel it returns the DFT and MVDR beam power and
the white-noise gain WNG = N ||w||^2 of the MVDR weights (0 dB for DFT).

`interpolate_gains` fills channels without a gain solution (flagged during
calibration) by linear interpolation of amplitude and unwrapped phase across
frequency, so that RFI channels, which are usually flagged in the calibration,
can still be beamformed with calibrated steering. Interpolated channels are
returned in a mask: results there depend on the gains being smooth.

`expand_gains` places the columns of a calibration solution (one per solved
antenna) at their logical inputs of a full-width array, NaN elsewhere: the
layout that the Kotekan gains loaders read without an antenna subset.

`write_sidecar` writes the JSON metadata next to a gains file
(charts_gains_format_spec.md, Sec. 1).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .beamforming import positive_definite, reference_eigenvalue, steering_vectors
from .stage_reference import window_indices

SIDECAR_KEYS = ("created_utc", "valid_from_utc", "valid_to_utc", "calibrator", "ref_ant",
                "antennas", "positions_file", "fengine_gains", "charts_utils_commit",
                "format_version")


EDGE_MODES = ("linear", "nearest", "nan")


def interpolate_gains(g, freqs, edge: str = "linear", n_edge: int = 20):
    """Fill NaN gains per antenna: linear in amplitude and in unwrapped phase.

    g: (n_freq, n_ant) complex with NaN where there is no solution; freqs
    increasing. Gaps between solved channels are interpolated. Channels outside
    the solved range (below the first or above the last solved channel) follow
    `edge`:
      "linear"   amplitude of the nearest solved channel, phase extrapolated with
                 the slope (delay) of a straight-line fit to the unwrapped phase of
                 the `n_edge` solved channels closest to that edge (default);
      "nearest"  amplitude and phase of the nearest solved channel (the behaviour
                 before patch 0026: wrong by 2 pi tau df for a relative delay tau);
      "nan"      left as NaN (not filled).
    Returns (filled gains, mask of filled channels (n_freq, n_ant)).
    """
    if edge not in EDGE_MODES:
        raise ValueError(f"edge must be one of {EDGE_MODES}, got {edge!r}")
    g = np.asarray(g, dtype=np.complex128)
    freqs = np.asarray(freqs, dtype=float)
    out = g.copy()
    filled = ~np.isfinite(g)
    for a in range(g.shape[1]):
        ok = np.isfinite(g[:, a]) & (g[:, a] != 0)
        if ok.sum() < 2:
            raise ValueError(f"antenna index {a}: fewer than 2 solved channels")
        fo, ph_ok = freqs[ok], np.unwrap(np.angle(g[ok, a]))
        amp = np.interp(freqs, fo, np.abs(g[ok, a]))
        ph = np.interp(freqs, fo, ph_ok)
        lo, hi = freqs < fo[0], freqs > fo[-1]
        if edge == "linear":
            k = min(max(int(n_edge), 2), fo.size)
            for side, sel in ((slice(0, k), lo), (slice(fo.size - k, fo.size), hi)):
                if sel.any():
                    slope, icpt = np.polyfit(fo[side], ph_ok[side], 1)
                    ph[sel] = icpt + slope * freqs[sel]
        fill = ~ok
        if edge == "nan":
            fill &= ~(lo | hi)
        out[fill, a] = (amp * np.exp(1j * ph))[fill]
        filled[:, a] = fill
    return out, filled


def expand_gains(g, columns, num_inputs: int):
    """Full-width gains (n_freq, num_inputs): column j of g goes to logical input columns[j].

    g: (n_freq, n_cols) complex, one column per solved antenna (cal_pipeline_gpu
    --save-avg-gains with --antennas); columns: the logical input of each column;
    num_inputs: signal inputs of the correlator (all of them, so that the file can be
    read by every consumer without an antenna subset). Inputs not in columns are NaN
    (no solution: the consumers drop them). Values are copied unchanged (same
    convention as the input file). Returns complex128.
    """
    g = np.asarray(g)
    if g.ndim != 2 or not np.iscomplexobj(g):
        raise ValueError(f"gains must be a complex (n_freq, n_cols) array, got {g.dtype} {g.shape}")
    columns = [int(c) for c in columns]
    if len(columns) != g.shape[1]:
        raise ValueError(f"{g.shape[1]} gain columns but {len(columns)} antennas given")
    if len(set(columns)) != len(columns):
        raise ValueError(f"repeated antennas in {columns}")
    if num_inputs < 1 or min(columns) < 0 or max(columns) >= num_inputs:
        raise ValueError(f"antennas {columns} outside [0, {num_inputs})")
    out = np.full((g.shape[0], int(num_inputs)), np.nan, dtype=np.complex128)
    out[:, columns] = g
    return out


LOADING_REFS = ("median", "min")


def batched_mvdr(F, a, loading: float, loading_ref: str = "median"):
    """MVDR weights for many channels: F (n_chan, n, n), a (n_chan, n) or (1, n).

    delta = loading x reference eigenvalue of F per channel:
      "median"  median eigenvalue, the noise floor when the sources are few
                compared with n / 2 (rule of the Kotekan stage, loading_ref "noise");
      "min"     smallest eigenvalue, for small arrays where interference lifts
                the median (with n = 4, two or more strong components already do).
    Returns w (n_chan, n) with w^H a = 1, NaN in a channel where F + delta I is not positive
    definite (see beamforming.positive_definite).
    """
    if loading_ref not in LOADING_REFS:
        raise ValueError(f"loading_ref must be one of {LOADING_REFS}, got {loading_ref!r}")
    n = F.shape[-1]
    ev = np.linalg.eigvalsh(F)
    delta = loading * reference_eigenvalue(ev, loading_ref)
    ok = positive_definite(ev, delta)
    a = np.broadcast_to(a, F.shape[:2])
    Rl = F[ok] + delta[ok, None, None] * np.eye(n)[None]
    X = np.linalg.solve(Rl, a[ok][..., None])[..., 0]
    denom = np.einsum("ci,ci->c", a[ok].conj(), X)
    w = np.full(a.shape, np.nan, dtype=np.result_type(X, np.complex128))
    w[ok] = X / denom[:, None]
    return w


def run_tracking(vis, freqs_hz, pos_x, pos_y, look_lm, gains=None, half_window: int = 10,
                 guard: int = 1, loading: float = 10.0, min_frames=None, sign: int = 1,
                 loading_ref: str = "median"):
    """DFT and MVDR beam power with one look direction per frame.

    vis: (n_ant, n_ant, n_chan, n_frames) covariances; look_lm: (n_frames, 2)
    direction cosines (east, north); gains: (n_chan, n_ant) or None, of the same
    convention as the cube (V_ab / (g_a conj(g_b))); channels with a non-finite
    gain in any antenna are skipped (NaN). sign = -1 uses conjugated steering
    vectors: the convention of real cubes and gains as returned by
    charts_mvdr.real_io (version 1: V = conj(v v^H); measured on corr_1027).
    loading_ref: see batched_mvdr.
    Returns dict with power (2, n_frames, n_chan)
    [dft, mvdr], wng (n_frames, n_chan) in linear units, n_window (n_frames,).
    """
    vis = np.asarray(vis)
    n_ant, _, n_chan, n_frames = vis.shape
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    look_lm = np.asarray(look_lm, dtype=float).reshape(n_frames, 2)
    if min_frames is None:
        min_frames = half_window - guard
    R = np.moveaxis(vis, (3, 2), (0, 1)).astype(np.complex128)       # (frame, chan, a, b)
    chans = np.arange(n_chan)
    if gains is not None:
        gains = np.asarray(gains, dtype=np.complex128)
        if gains.shape != (n_chan, n_ant):
            raise ValueError(f"gains must be ({n_chan}, {n_ant}); got {gains.shape}")
        ok = np.all(np.isfinite(gains) & (gains != 0), axis=1)
        chans = np.flatnonzero(ok)
        inv = np.zeros_like(gains)
        inv[ok] = 1.0 / gains[ok]
        R = inv[None, :, :, None] * R * inv.conj()[None, :, None, :]
    power = np.full((2, n_frames, n_chan), np.nan)
    wng = np.full((n_frames, n_chan), np.nan)
    n_window = np.zeros(n_frames, dtype=int)
    x, y = np.asarray(pos_x, float), np.asarray(pos_y, float)
    for t in range(n_frames):
        k = window_indices(t, n_frames, half_window, guard)
        n_window[t] = k.size
        A = np.stack([steering_vectors(look_lm[t, 0], look_lm[t, 1], f, x, y)[0] for f in freqs_hz[chans]])
        if sign < 0:
            A = A.conj()
        Rt = R[t, chans]
        wd = A / n_ant
        power[0, t, chans] = np.real(np.einsum("ci,cij,cj->c", wd.conj(), Rt, wd))
        if k.size < min_frames:
            continue
        F = R[k][:, chans].mean(axis=0)
        w = batched_mvdr(F, A, loading, loading_ref)
        power[1, t, chans] = np.real(np.einsum("ci,cij,cj->c", w.conj(), Rt, w))
        wng[t, chans] = n_ant * np.sum(np.abs(w) ** 2, axis=1)
    return {"power": power, "wng": wng, "n_window": n_window}


def write_sidecar(gains_path, **meta) -> Path:
    """Write <gains stem>.json with the spec keys (missing keys stored as null)."""
    path = Path(gains_path).with_suffix(".json")
    unknown = sorted(set(meta) - set(SIDECAR_KEYS) - {"notes"})
    if unknown:
        raise ValueError(f"unknown sidecar keys: {unknown}")
    doc = {k: meta.get(k) for k in SIDECAR_KEYS}
    if "notes" in meta:
        doc["notes"] = meta["notes"]
    path.write_text(json.dumps(doc, indent=2) + "\n")
    return path
