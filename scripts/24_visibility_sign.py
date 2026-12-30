#!/usr/bin/env python3
"""
24_visibility_sign.py -- Sign (conjugation) of the GPU correlator products, tested on a Sun transit.

Domains:
  x'  F-engine voltage as the correlator decodes it (real = high nibble, imag = low nibble).
  S   stored product, S[Y, X] = sum_t x'_Y conj(x'_X) for elements Y >= X.
  R   charts_mvdr.data_io.read_astron_correlation: R = conj(S) = sum_t v v^H with v = conj(x'),
      in correlator ELEMENT order (element e holds logical input N - 1 - e).
  V   charts-utils readers, V_ab = x_a conj(x_b) in LOGICAL order (which x depends on the
      charts-utils version, see charts_mvdr.real_io).

Subcommands
  readers  One frame through both readers (needs charts-utils). H_A: R[N-1-a, N-1-b] = V[a, b];
           H_B: R[N-1-a, N-1-b] = conj(V[a, b]). Also checks where the signal is (descending vs
           ascending element map) from the coherence.
  sky      Fringe-rate sign of R on a Sun transit. Model R_ij ~ exp(-j alpha k s(t).(p_i - p_j)),
           p the ENU positions (east, north; west negative) of the logical inputs held by
           elements i, j. alpha is fitted per baseline on the time-demeaned series;
           H_A predicts alpha = +1 (x' ~ exp(+j k s.p)), H_B alpha = -1. Pairs are grouped by
           chain type (chain = input mod 8; D = chain 0, L = lower sideband, U = upper sideband).
  synth    Synthetic correlation run of known sign, in the correlator's file format,
           to test the two subcommands above.

The Sun direction comes from charts_mvdr.nulling.sun_lm when charts-utils and charts_constants
are installed, checked against the built-in low-precision ephemeris at --location; without them
the built-in ephemeris is used.

Usage:
    python 24_visibility_sign.py readers --input <run_dir> --antennas 0,1,2,3
    python 24_visibility_sign.py sky --input <run_dir> --positions <positions.npy> \\
        --location <lat_deg> <lon_deg> --flip-chains <list> \\
        --time-start 2030-01-01T12:00:00 --time-stop 2030-01-01T18:00:00
    python 24_visibility_sign.py synth --out <run_dir> --positions <positions.npy> \\
        --location <lat_deg> <lon_deg> --flip-chains <list> --antennas 0,1,2,3 \\
        --start 2030-01-01T12:00:00
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from charts_mvdr import nulling, real_io  # noqa: E402
from charts_mvdr.beamforming import C_LIGHT  # noqa: E402
from charts_mvdr.data_io import read_astron_correlation  # noqa: E402

N_ELEM = 64                 # correlator elements per frame
N_FREQ_BLOCK = 336          # channels per frequency block file
N_BLOCKS = 2
F0_MHZ, DF_MHZ = 300.0, 0.3
FRAME_S = 10.24             # integration of one production GPU frame
SAMPLES_PER_FRAME = 3_072_000
META_SIZE_DEFAULT = 3032    # chartsMetadata record size
BLOCK_RE = re.compile(r"^(?P<host>.+)_corr_freq_(?P<block>\d+)_(?P<frame>\d{7})\.bin$")


# ---------------------------------------------------------------------------
# Files and indices
# ---------------------------------------------------------------------------

def freqs_mhz():
    return F0_MHZ + DF_MHZ * np.arange(N_FREQ_BLOCK * N_BLOCKS)


def element_of(inp, n=N_ELEM):
    """Correlator element holding logical input inp (antenna_order: descending)."""
    return n - 1 - int(inp)


def parse_chains(spec):
    """Set of chain numbers from a comma list ('' = no lower-sideband chain)."""
    return {int(c) for c in spec.split(",") if c.strip()}


def chain_type(inp, flip):
    """D (chain 0, direct), L (lower sideband, chain in flip) or U (upper sideband); chain = input mod 8."""
    ch = int(inp) % 8
    return "D" if ch == 0 else ("L" if ch in flip else "U")


def list_frames(run_dir):
    """{frame index: (block-0 path, block-1 path)} for frames with both blocks of full size."""
    found = {}
    for p in glob.glob(os.path.join(run_dir, "*_corr_freq_*_*.bin")):
        m = BLOCK_RE.match(os.path.basename(p))
        if m:
            found.setdefault(int(m["frame"]), {})[int(m["block"])] = p
    frames = {k: (v[0], v[1]) for k, v in found.items() if 0 in v and 1 in v}
    if not frames:
        raise FileNotFoundError(f"no complete frames in {run_dir}")
    size = os.path.getsize(frames[min(frames)][0])
    return {k: v for k, v in sorted(frames.items())
            if os.path.getsize(v[0]) == size and os.path.getsize(v[1]) == size}


def frame_start_unix(path):
    """time0_fpga of the metadata prefix (last 8 bytes, microseconds), as charts-utils reads it."""
    with open(path, "rb") as f:
        meta_size = struct.unpack("<I", f.read(4))[0]
        meta = f.read(meta_size)
    return struct.unpack_from("<Q", meta, meta_size - 8)[0] * 1e-6


def read_R(paths, n_elem=N_ELEM):
    """R (672, n_elem, n_elem) from the two block files, charts-mvdr reader (conjugates S)."""
    return np.concatenate([read_astron_correlation(p, N_FREQ_BLOCK, n_elem) for p in paths], axis=0)


def read_V(paths, n_elem=N_ELEM):
    """V (672, n, n) Hermitian in logical order from the charts-utils readers."""
    from charts_utils.core.io import gpu_corr_to_visibilities, load_gpu_corr_frame
    vis = np.concatenate([gpu_corr_to_visibilities(
        load_gpu_corr_frame(p, N_FREQ_BLOCK, n_elem, frame_format="prefixed")) for p in paths], axis=0)
    rows, cols = np.triu_indices(n_elem)
    V = np.zeros((vis.shape[0], n_elem, n_elem), dtype=np.complex128)
    V[:, rows, cols] = vis
    V[:, cols, rows] = np.conj(vis)
    return V


def run_antennas(run_dir):
    files = sorted(glob.glob(os.path.join(run_dir, "run_metadata_*.json")))
    if not files:
        return None
    return [int(a) for a in json.load(open(files[-1])).get("signal_antennas", [])] or None


def parse_bands(spec):
    return [tuple(float(x) for x in b.split("-")) for b in spec.split(",")]


def band_channels(spec):
    f = freqs_mhz()
    sel = np.zeros(f.size, bool)
    for lo, hi in parse_bands(spec):
        sel |= (f >= lo) & (f <= hi)
    return np.flatnonzero(sel)


def parse_utc(s):
    t = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t.timestamp()


def utc(t):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_positions(path, mirror=False):
    p = np.load(path)
    if p.ndim != 2 or p.shape[0] < N_ELEM or p.shape[1] < 2:
        raise ValueError(f"{path}: positions must be (>= {N_ELEM}, 2 or 3) in logical order; got {p.shape}")
    p = np.asarray(p[:, :2], dtype=float)
    return -p if mirror else p


def sun_lm_analytic(times, lat_deg, lon_deg):
    """(n, 2) direction cosines (east, north) of the Sun from the low-precision formulae of the
    Astronomical Almanac (about 0.01 deg, 1950-2050): no ephemeris or IERS files. UT1 is taken as UTC."""
    n = np.asarray(times, dtype=float) / 86400.0 + 2440587.5 - 2451545.0     # days from J2000.0
    L = np.radians((280.460 + 0.9856474 * n) % 360.0)
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    ra = np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))
    dec = np.arcsin(np.sin(eps) * np.sin(lam))
    gmst = np.radians(((18.697374558 + 24.06570982441908 * n) % 24.0) * 15.0)
    h = gmst + np.radians(lon_deg) - ra                                       # hour angle
    phi = np.radians(lat_deg)
    alt = np.arcsin(np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.cos(h))
    az = np.arctan2(-np.cos(dec) * np.sin(h), np.sin(dec) * np.cos(phi) - np.cos(dec) * np.sin(phi) * np.cos(h))
    return np.stack([np.cos(alt) * np.sin(az), np.cos(alt) * np.cos(az)], axis=1)


def sun_check(lm_ref, lm):
    """Largest angle (deg) between two series of Sun directions (n, 2)."""
    def unit(x):
        return np.column_stack([x, np.sqrt(np.clip(1 - x[:, 0] ** 2 - x[:, 1] ** 2, 0, None))])

    cosang = np.clip(np.sum(unit(np.asarray(lm_ref)) * unit(np.asarray(lm)), axis=1), -1, 1)
    return float(np.degrees(np.max(np.arccos(cosang))))


def sun_direction(times, positions3, location):
    """(lm, difference in deg or None): the charts-utils direction and its distance to the
    analytic one at location, or the analytic one and None without charts-utils."""
    ref = sun_lm_analytic(times, location[0], location[1])
    try:
        lm = nulling.sun_lm(times, positions3)
    except ImportError:
        return ref, None
    return lm, sun_check(ref, lm)


def antennas_arg(args):
    ants = [int(a) for a in args.antennas.split(",")] if args.antennas else run_antennas(args.input)
    if not ants:
        raise SystemExit("no antennas: pass --antennas or a run with run_metadata signal_antennas")
    return ants


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------

def compare_readers(R, V, antennas, n_elem=N_ELEM):
    """Max |R[e_a, e_b] - V[a, b]| and |R - conj V| over cross pairs, relative to max |V|."""
    pairs = [(a, b) for i, a in enumerate(antennas) for b in antennas[i + 1:]]
    ra = np.stack([R[:, element_of(a, n_elem), element_of(b, n_elem)] for a, b in pairs])
    va = np.stack([V[:, a, b] for a, b in pairs])
    scale = float(np.max(np.abs(va)))
    return {
        "pairs": len(pairs),
        "scale": scale,
        "d_same": float(np.max(np.abs(ra - va)) / scale),
        "d_conj": float(np.max(np.abs(ra - np.conj(va))) / scale),
        "imag_frac": float(np.max(np.abs(va.imag)) / scale),
    }


def coherence_map(R, antennas, chans, descending=True, n_elem=N_ELEM):
    """Median |rho| over cross pairs with the descending (N-1-a) or ascending (a) element map."""
    el = [element_of(a, n_elem) if descending else int(a) for a in antennas]
    d = np.real(np.einsum("cii->ci", R[chans]))
    vals = []
    for i in range(len(el)):
        for j in range(i + 1, len(el)):
            den = np.sqrt(d[:, el[i]] * d[:, el[j]])
            ok = den > 0
            if ok.any():
                vals.append(np.median(np.abs(R[chans[ok], el[i], el[j]]) / den[ok]))
    return float(np.median(vals)) if vals else float("nan")


def cmd_readers(args):
    frames = list_frames(args.input)
    if args.frame is not None:
        idx = args.frame
    elif args.time:
        t = parse_utc(args.time)
        idx = min(frames, key=lambda k: abs(frame_start_unix(frames[k][0]) + FRAME_S / 2 - t))
    else:
        idx = sorted(frames)[len(frames) // 2]
    paths = frames[idx]
    ants = antennas_arg(args)
    conv = real_io.loader_convention()
    R, V = read_R(paths), read_V(paths)
    r = compare_readers(R, V, ants)
    chans = band_channels(args.bands)
    rho_d = coherence_map(R, ants, chans, True)
    rho_a = coherence_map(R, ants, chans, False)
    print(f"frame {idx} ({utc(frame_start_unix(paths[0]))} start)  {os.path.basename(paths[0])}")
    print(f"charts-utils loader convention (real_io.loader_convention): {conv}")
    print(f"antennas {ants}  ({r['pairs']} cross pairs)")
    print(f"max|V| {r['scale']:.4g}  max|Im V|/max|V| {r['imag_frac']:.3g}")
    print(f"H_A  max|R[63-a,63-b] - V[a,b]| / max|V| = {r['d_same']:.3g}")
    print(f"H_B  max|R[63-a,63-b] - conj V[a,b]| / max|V| = {r['d_conj']:.3g}")
    print(f"median |rho| ({args.bands} MHz): descending map {rho_d:.4f}, ascending map {rho_a:.4f}")
    tol = args.tol
    if r["d_same"] < tol and r["d_conj"] >= tol:
        verdict = "H_A (identical after the element map)"
    elif r["d_conj"] < tol and r["d_same"] >= tol:
        verdict = "H_B (complex conjugates)"
    else:
        verdict = "NEITHER: check the element map and the triangle layout before any sky test"
    print(f"VERDICT readers: {verdict}")
    return verdict


# ---------------------------------------------------------------------------
# sky
# ---------------------------------------------------------------------------

def coherence_vs_alpha(r, phi, alphas):
    """Median over channels of |sum_t r e^{+j a phi}| / sum_t |r| for each alpha; r, phi (n_t, n_c)."""
    norm = np.abs(r).sum(axis=0)
    out = np.empty((len(alphas), r.shape[1]))
    for k, a in enumerate(alphas):
        out[k] = np.abs(np.einsum("tc,tc->c", r, np.exp(1j * a * phi)))
    with np.errstate(invalid="ignore", divide="ignore"):
        c = out / norm[None, :]
    return c


def analyse_pair(r, phi, alpha_step=0.05, alpha_max=1.5):
    """Fringe-sign metrics of one baseline: r (n_t, n_c) complex, phi (n_t, n_c) model phase
    k s(t).(p_i - p_j); model r ~ exp(-j alpha phi). Channels where the pair has no power are
    left out; a pair with none left returns NaN metrics."""
    alphas = np.round(np.arange(-alpha_max, alpha_max + alpha_step / 2, alpha_step), 6)
    live = np.abs(r).sum(axis=0) > 0
    if not live.any():
        nan = float("nan")
        return {"alpha_hat": nan, "c_plus": nan, "c_minus": nan, "frac_plus": nan,
                "c_stationary": nan, "turns": nan, "alphas": alphas,
                "curve": np.full(alphas.size, nan)}
    r, phi = r[:, live], phi[:, live]
    rd = r - r.mean(axis=0, keepdims=True)
    curve = np.nanmedian(coherence_vs_alpha(rd, phi, alphas), axis=1)
    k = int(np.nanargmax(curve))
    fine = np.arange(alphas[k] - alpha_step, alphas[k] + alpha_step + 1e-9, alpha_step / 10)
    fcurve = np.nanmedian(coherence_vs_alpha(rd, phi, fine), axis=1)
    a_hat = float(fine[int(np.nanargmax(fcurve))])
    cpm = coherence_vs_alpha(rd, phi, [1.0, -1.0])
    c0 = np.abs(r.sum(axis=0)) / np.abs(r).sum(axis=0)
    turns = (phi.max(axis=0) - phi.min(axis=0)) / (2 * np.pi)
    return {
        "alpha_hat": a_hat,
        "c_plus": float(np.nanmedian(cpm[0])),
        "c_minus": float(np.nanmedian(cpm[1])),
        "frac_plus": float(np.nanmean(cpm[0] > cpm[1])),
        "c_stationary": float(np.nanmedian(c0)),
        "turns": float(np.median(turns)),
        "alphas": alphas,
        "curve": curve,
    }


def verdict_pair(m, min_turns, ratio):
    if np.isnan(m["turns"]):
        return "dead"
    if m["turns"] < min_turns:
        return "slow"
    if m["c_plus"] >= ratio * m["c_minus"] and 0.5 <= m["alpha_hat"] <= 1.5:
        return "+1"
    if m["c_minus"] >= ratio * m["c_plus"] and -1.5 <= m["alpha_hat"] <= -0.5:
        return "-1"
    return "?"


def pair_class(a, b, flip):
    return "".join(sorted(chain_type(a, flip) + chain_type(b, flip)))


def summarize(rows):
    """Overall reading from the decided pairs (+1/-1); undecided (?) and slow pairs are reported."""
    by = {}
    for r in rows:
        by.setdefault(r["class"], []).append(r["verdict"])
    v = [r["verdict"] for r in rows]
    n_p, n_m, n_q = v.count("+1"), v.count("-1"), v.count("?")
    tail = (f"({n_p} pairs +1, {n_m} pairs -1, {n_q} undecided, {v.count('slow')} slow"
            + (f", {v.count('dead')} without power)" if "dead" in v else ")"))
    if n_p + n_m == 0:
        overall = f"UNDETERMINED: no pair passed the turn and ratio cuts {tail}"
    elif n_m == 0:
        overall = f"H_A: R_ij ~ exp(-j k s.(p_i - p_j)) on every decided pair (x' ~ exp(+j k s.p)) {tail}"
    elif n_p == 0:
        overall = f"H_B: R_ij ~ exp(+j k s.(p_i - p_j)) on every decided pair {tail}"
    else:
        overall = f"MIXED: read the table by class (LSB conjugation, positions, element map) {tail}"
    return by, overall


def cmd_sky(args):
    frames = list_frames(args.input)
    t0, t1 = parse_utc(args.time_start), parse_utc(args.time_stop)
    sel = []
    for k, paths in frames.items():
        t = frame_start_unix(paths[0]) + args.time_offset_s
        if t0 <= t <= t1:
            sel.append((k, t))
    sel = sel[::args.stride]
    flip = parse_chains(args.flip_chains)
    if len(sel) < 10:
        raise SystemExit(f"only {len(sel)} frames in the window")
    ants = antennas_arg(args)
    pos = load_positions(args.positions, mirror=args.mirror_positions)
    pos3 = np.column_stack([pos, np.zeros(len(pos))])
    chans = band_channels(args.bands)
    f_hz = freqs_mhz()[chans] * 1e6
    el = [element_of(a) for a in ants]
    times = np.array([t for _, t in sel])
    X = np.empty((len(sel), chans.size, len(ants), len(ants)), dtype=np.complex64)
    for n, (k, _) in enumerate(sel):
        R = read_R(frames[k])
        X[n] = R[np.ix_(chans, el, el)]
        if n % 50 == 0:
            print(f"  read {n}/{len(sel)}", end="\r", flush=True)
    print(" " * 30, end="\r")
    lm, d_sun = sun_direction(times, pos3, args.location)
    if d_sun is not None and d_sun > args.max_sun_error_deg:
        raise SystemExit(f"Sun direction disagrees with the analytic ephemeris by {d_sun:.3f} deg: stop")
    rows, curves, alphas = [], [], None
    for i, a in enumerate(ants):
        for j in range(i + 1, len(ants)):
            b = ants[j]
            bl = pos[a] - pos[b]
            phi = 2 * np.pi * f_hz[None, :] / C_LIGHT * (lm[:, :1] * bl[0] + lm[:, 1:2] * bl[1])
            m = analyse_pair(X[:, :, i, j].astype(np.complex128), phi)
            row = {"a": a, "b": b, "class": pair_class(a, b, flip), "east": float(bl[0]),
                   "north": float(bl[1]), **{k: m[k] for k in ("alpha_hat", "c_plus", "c_minus",
                   "frac_plus", "c_stationary", "turns")}}
            row["verdict"] = verdict_pair(row, args.min_turns, args.ratio)
            rows.append(row)
            curves.append(m["curve"])
            alphas = m["alphas"]
    print(f"run {args.input}  frames {len(sel)} ({utc(times[0])} .. {utc(times[-1])}, stride {args.stride})")
    print(f"bands {args.bands} MHz ({chans.size} channels)  positions {args.positions}"
          f"{'  [MIRRORED p -> -p]' if args.mirror_positions else ''}")
    print(f"Sun l {lm[0,0]:+.3f} -> {lm[-1,0]:+.3f}, m {lm[0,1]:+.3f} -> {lm[-1,1]:+.3f}"
          + ("  (analytic ephemeris; no charts-utils)" if d_sun is None
             else f"  (vs analytic ephemeris: max {d_sun:.3f} deg)"))
    print("   a   b cls   east  north  turns  alpha   C(+1)   C(-1)  f(+>-)  C_stat  verdict")
    for r in rows:
        print(f"{r['a']:4d}{r['b']:4d} {r['class']:>3} {r['east']:+6.2f} {r['north']:+6.2f}"
              f" {r['turns']:6.2f} {r['alpha_hat']:+6.2f} {r['c_plus']:7.3f} {r['c_minus']:7.3f}"
              f" {r['frac_plus']:7.2f} {r['c_stationary']:7.3f}  {r['verdict']}")
    by, overall = summarize(rows)
    for cls in sorted(by):
        v = by[cls]
        print(f"class {cls}: +1 {v.count('+1')}, -1 {v.count('-1')}, ? {v.count('?')}, slow {v.count('slow')}"
              + (f", dead {v.count('dead')}" if "dead" in v else ""))
    print(f"VERDICT sky: {overall}")
    if args.out:
        np.savez(args.out, rows=json.dumps(rows), curves=np.array(curves), alphas=alphas,
                 times=times, lm=lm, chans=chans, antennas=np.array(ants))
        print(f"saved {args.out}")
    return rows, overall


# ---------------------------------------------------------------------------
# synth
# ---------------------------------------------------------------------------

def pack_astron(S_block, n_elem=N_ELEM):
    """int32 payload (freq, blocks, 2, 2, 2) of the stored product S (n_freq, n, n), element pair
    (2 ry + py, 2 rx + px) of block (ry, rx), ry >= rx in row-major order (inverse of the readers)."""
    n_rec = n_elem // 2
    ry, rx = np.tril_indices(n_rec)
    out = np.empty((S_block.shape[0], ry.size, 2, 2, 2), dtype="<i4")
    for py in range(2):
        for px in range(2):
            v = S_block[:, 2 * ry + py, 2 * rx + px]
            out[:, :, py, px, 0] = np.round(v.real).astype("<i4")
            out[:, :, py, px, 1] = np.round(v.imag).astype("<i4")
    return out.tobytes()


def metadata_prefix(template, t_start, seq):
    if template:
        with open(template, "rb") as f:
            meta_size = struct.unpack("<I", f.read(4))[0]
            meta = bytearray(f.read(meta_size))
    else:
        meta_size = META_SIZE_DEFAULT
        meta = bytearray(meta_size)
    struct.pack_into("<q", meta, 8, int(seq))
    struct.pack_into("<Q", meta, meta_size - 8, int(round(t_start * 1e6)))
    return struct.pack("<I", meta_size) + bytes(meta)


def synth_stored(lm, pos, ants, sign, lsb_unconjugated, gains, rho_sun, coupling, noise_rel,
                 rng, flip, n_elem=N_ELEM):
    """Stored product S (672, n, n) of one frame: S[Y, X] = sum_t x'_Y conj(x'_X), with
    x'_a = g_a s exp(+sign j k s.p_a) + noise (the Sun a circular Gaussian process), a constant
    coupling on all signal pairs, and complex Gaussian estimation noise. An unconjugated LSB
    chain carries conj(x'): conjugated fringes with other LSB chains and no correlation with
    the others (the pseudo-covariance of a circular process is zero)."""
    f = freqs_mhz() * 1e6
    k = 2 * np.pi * f / C_LIGHT
    sigma2 = 3.0                                    # per-input power, LSB^2
    n = SAMPLES_PER_FRAME
    S = np.zeros((f.size, n_elem, n_elem), dtype=np.complex128)
    idx = np.arange(n_elem)
    S[:, idx, idx] = n * sigma2
    ants = list(ants)
    ph = np.array([sign * k * (lm[0] * pos[a, 0] + lm[1] * pos[a, 1]) for a in ants])  # (M, F)
    s = gains[:, None] * np.exp(1j * ph)                                            # (M, F)
    lsb = np.array([chain_type(a, flip) == "L" for a in ants])
    for i, a in enumerate(ants):
        for j, b in enumerate(ants):
            if j >= i:
                continue
            ey, ex = element_of(a, n_elem), element_of(b, n_elem)
            if lsb_unconjugated and lsb[i] != lsb[j]:
                c = np.zeros(f.size, complex)
            elif lsb_unconjugated and lsb[i] and lsb[j]:
                c = np.conj(s[i] * np.conj(s[j]))
            else:
                c = s[i] * np.conj(s[j])
            val = n * sigma2 * (rho_sun * c + coupling)
            val = val + n * sigma2 * noise_rel * (rng.standard_normal(f.size)
                                                  + 1j * rng.standard_normal(f.size)) / np.sqrt(2)
            S[:, ey, ex] = val
            S[:, ex, ey] = np.conj(val)
    return S


def cmd_synth(args):
    os.makedirs(args.out, exist_ok=True)
    ants = [int(a) for a in args.antennas.split(",")]
    pos = load_positions(args.positions)
    pos3 = np.column_stack([pos, np.zeros(len(pos))])
    rng = np.random.default_rng(args.seed)
    gains = np.exp(1j * rng.uniform(-np.pi, np.pi, len(ants))) * rng.uniform(0.7, 1.3, len(ants))
    t_start = parse_utc(args.start)
    times = t_start + args.cadence_s * np.arange(args.n_frames)
    lm, _ = sun_direction(times + FRAME_S / 2, pos3, args.location)
    drift = np.deg2rad(args.drift_deg_per_hour) * (times - times[0]) / 3600.0
    for n, t in enumerate(times):
        g = gains * np.exp(1j * drift[n] * np.linspace(-0.5, 0.5, len(ants)))
        S = synth_stored(lm[n], pos, ants, args.sign, args.lsb_unconjugated, g, args.rho_sun,
                         args.coupling, args.noise, rng, parse_chains(args.flip_chains))
        prefix = metadata_prefix(args.template, t, n * SAMPLES_PER_FRAME)
        for blk in range(N_BLOCKS):
            sl = slice(blk * N_FREQ_BLOCK, (blk + 1) * N_FREQ_BLOCK)
            with open(os.path.join(args.out, f"synth_corr_freq_{blk}_{n:07d}.bin"), "wb") as fh:
                fh.write(prefix)
                fh.write(pack_astron(S[sl]))
    meta = {"signal_antennas": ants, "synthetic": True, "sign": args.sign,
            "lsb_unconjugated": bool(args.lsb_unconjugated)}
    with open(os.path.join(args.out, "run_metadata_synth.json"), "w") as fh:
        json.dump(meta, fh)
    print(f"wrote {args.n_frames} frames to {args.out} ({utc(times[0])} .. {utc(times[-1])}), "
          f"sign {args.sign:+d}, lsb_unconjugated {bool(args.lsb_unconjugated)}")


# ---------------------------------------------------------------------------

def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_site_arguments(p):
        p.add_argument("--location", type=float, nargs=2, required=True, metavar=("LAT_DEG", "LON_DEG"),
                       help="array latitude and longitude (east positive)")
        p.add_argument("--flip-chains", required=True,
                       help="lower-sideband chains (input mod 8), comma list; '' for none")

    p = sub.add_parser("readers", help="one frame through both readers")
    p.add_argument("--input", required=True, help="run directory (*_corr_freq_<b>_<frame>.bin)")
    p.add_argument("--frame", type=int, help="frame index (default: middle of the run)")
    p.add_argument("--time", help="UTC time; the frame centred nearest to it is used")
    p.add_argument("--antennas", help="logical inputs, comma list (default: run_metadata signal_antennas)")
    p.add_argument("--bands", default="325-355,381.5-399.5", help="MHz ranges for the coherence check")
    p.add_argument("--tol", type=float, default=1e-5, help="relative tolerance for 'identical'")
    p.set_defaults(func=cmd_readers)

    p = sub.add_parser("sky", help="fringe-rate sign on a Sun transit")
    p.add_argument("--input", required=True)
    p.add_argument("--positions", required=True, help=".npy (>= 64, 2|3) ENU m, logical order")
    add_site_arguments(p)
    p.add_argument("--antennas")
    p.add_argument("--time-start", required=True)
    p.add_argument("--time-stop", required=True)
    p.add_argument("--stride", type=int, default=2)
    p.add_argument("--bands", default="325-355,381.5-399.5")
    p.add_argument("--time-offset-s", type=float, default=FRAME_S / 2,
                   help="added to time0_fpga to get the frame time (default: half a frame)")
    p.add_argument("--min-turns", type=float, default=0.5, help="fringe turns needed to decide a pair")
    p.add_argument("--ratio", type=float, default=3.0, help="C(+-1) ratio needed to decide a pair")
    p.add_argument("--mirror-positions", action="store_true", help="negative control: p -> -p")
    p.add_argument("--max-sun-error-deg", type=float, default=0.5,
                   help="stop if the Sun direction differs from the analytic one by more than this")
    p.add_argument("--out", help="output .npz")
    p.set_defaults(func=cmd_sky)

    p = sub.add_parser("synth", help="synthetic run of known sign")
    p.add_argument("--out", required=True)
    p.add_argument("--positions", required=True, help="positions used to generate the data")
    add_site_arguments(p)
    p.add_argument("--antennas", required=True)
    p.add_argument("--start", required=True, help="UTC start of the first frame")
    p.add_argument("--n-frames", type=int, default=40)
    p.add_argument("--cadence-s", type=float, default=FRAME_S)
    p.add_argument("--sign", type=int, choices=(1, -1), default=1, help="x' ~ exp(sign j k s.p)")
    p.add_argument("--lsb-unconjugated", action="store_true")
    p.add_argument("--template", help="correlator block file whose metadata prefix is reused")
    p.add_argument("--rho-sun", type=float, default=0.15)
    p.add_argument("--coupling", type=float, default=0.05)
    p.add_argument("--noise", type=float, default=0.02, help="estimation noise / sigma^2 per frame")
    p.add_argument("--drift-deg-per-hour", type=float, default=10.0, help="spread of slow gain-phase drifts across inputs")
    p.add_argument("--seed", type=int, default=1)
    p.set_defaults(func=cmd_synth)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    main()
