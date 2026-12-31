"""MVDR with a moving look direction on real covariance cubes, and gains helpers.

`run_tracking` applies the rules of the Kotekan stage (stage_reference.run_stage:
blind local window guard < |k - t| <= half_window, loading relative to the median
eigenvalue or, for small arrays, to the smallest one; gains corrected as G^-1 R G^-H) to a cube of measured covariances,
with one look direction per frame (a source that moves across the sky, such as
the Sun). For each frame and channel it returns the DFT and MVDR beam power and
the white-noise gain WNG = N ||w||^2 of the MVDR weights (0 dB for DFT).

`interpolate_gains` fills channels without a gain solution (flagged during
calibration) by linear interpolation of amplitude and unwrapped phase across
frequency, after taking out the delay of each antenna, so that RFI channels,
which are usually flagged in the calibration, can still be beamformed with
calibrated steering. Interpolated channels are returned in a mask: results there
depend on the gains being smooth.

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
from scipy.special import stdtrit

from .beamforming import positive_definite, reference_eigenvalue, steering_vectors
from .stage_reference import window_indices

SIDECAR_KEYS = ("created_utc", "valid_from_utc", "valid_to_utc", "calibrator", "ref_ant",
                "antennas", "positions_file", "fengine_gains", "charts_utils_commit",
                "format_version")


EDGE_MODES = ("linear", "nearest", "nan")


def _delay_grid(u, x, delays):
    """|sum_f u(f, a) exp(-2 pi i d x_f)| for each delay d (rows) and antenna a, in blocks of delays."""
    return np.concatenate([np.abs(np.exp(-2j * np.pi * np.outer(d, x)) @ u)
                           for d in np.array_split(delays, delays.size // 512 + 1)])


def gain_delays(g, freqs):
    """Delay of each antenna (n_ant,), in turns per unit of freqs (us if freqs is in MHz).

    It is the peak of the delay spectrum of the phases of the solved channels, searched over
    +-0.5 / (smallest channel spacing): beyond that the channels cannot tell two delays apart.
    Where more than one peak explains the phases (Student's t of 1e-4 against the best one, for
    the scatter that it leaves) the answer is 0: the channels do not say which delay it is. That
    happens with few solved channels (always with 2) and with evenly spaced ones.
    """
    g = np.asarray(g, dtype=np.complex128)
    x = np.asarray(freqs, dtype=float)
    x = x - x[0]
    spacing = np.diff(x)
    if not np.all(spacing > 0):
        raise ValueError("freqs must be increasing")
    ok = np.isfinite(g) & (g != 0)
    u = np.zeros_like(g)
    u[ok] = np.exp(1j * np.angle(g[ok]))
    step = 1 / (8 * x[-1])                                  # 8 points in the width of a peak
    m = int(np.ceil(0.5 / spacing.min() / step)) + 1        # one more, so that a peak at the end is a local maximum
    grid = step * np.arange(-m, m + 1)
    S = _delay_grid(u, x, grid)
    out = np.zeros(g.shape[1])
    for a in range(g.shape[1]):
        n = int(ok[:, a].sum())
        if n < 3:
            continue
        xa, ua, s = x[ok[:, a]], u[ok[:, a], a], S[:, a] / n
        same = 1 + stdtrit(n - 2, 1 - 0.5e-4) ** 2 / (n - 2)
        # the grid misses the top of a peak by 1 - cos(pi / 16) < 0.02 at most
        near = 1 - s[1:-1] <= (1 - s.max()) * same + 0.02
        peaks = grid[1:-1][near & (s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:])]

        def phases(d, xa=xa, ua=ua):
            """Phasors without the delays d, and 1 - |their mean|: half the variance of the phase left."""
            r = ua * np.exp(-2j * np.pi * np.outer(d, xa))
            return r, 1 - np.abs(r.mean(axis=1))

        xc = xa - xa.mean()
        r, left = phases(peaks)
        for _ in range(2):                                  # to the top of each peak: a straight line through that phase
            line = np.angle(r * r.mean(axis=1, keepdims=True).conj()) @ xc / (xc @ xc)
            moved = peaks + line / (2 * np.pi)
            new = phases(moved)[1]
            peaks, left = np.where(new < left, moved, peaks), np.minimum(new, left)
            r = phases(peaks)[0]
        peaks = peaks[left <= left.min() * same + 1e-12]
        out[a] = peaks[0] if peaks.size == 1 else 0
    return out


def interpolate_gains(g, freqs, edge: str = "linear", n_edge: int = 20):
    """Fill NaN gains per antenna: linear in amplitude and in unwrapped phase, without the delay.

    The delay of each antenna (gain_delays) is taken out before and put back after
    interpolate_gains_with_delay, which holds the arguments, the edges and the returned values.
    Without this step the phase turns more than half a turn inside a gap when
    delay x gap > 0.5 (10 ns in 48 MHz), and the unwrapping takes a wrong slope.
    Solved channels are returned unchanged. Where the solved channels do not single out one
    delay (gain_delays) the delay stays in, and a long one in a wide gap is still filled wrong.
    """
    g = np.asarray(g, dtype=np.complex128)
    freqs = np.asarray(freqs, dtype=float)
    ok = np.isfinite(g) & (g != 0)
    if ok.all() or (ok.sum(axis=0) < 2).any():              # nothing to fill, or the error of the rule below
        return interpolate_gains_with_delay(g, freqs, edge, n_edge)
    turn = np.exp(2j * np.pi * np.outer(freqs - freqs[0], gain_delays(g, freqs)))
    flat = g.copy()
    flat[ok] *= turn[ok].conj()
    flat, filled = interpolate_gains_with_delay(flat, freqs, edge, n_edge)
    if edge == "nearest":                                   # beyond the edges, the phase of the edge channel
        rows = np.arange(freqs.size)[:, None]
        turn = np.take_along_axis(turn, np.clip(rows, ok.argmax(axis=0), rows[-1] - ok[::-1].argmax(axis=0)), axis=0)
    out = g.copy()
    out[filled] = (flat * turn)[filled]
    return out, filled


def interpolate_gains_with_delay(g, freqs, edge: str = "linear", n_edge: int = 20):
    """The rule of chartsMvdr::interpolate_missing_gains in Kotekan: the delay stays in the phase.

    Right only while the phase changes by less than half a turn in each gap. Use
    interpolate_gains, except to reproduce the stage (stage_reference).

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
