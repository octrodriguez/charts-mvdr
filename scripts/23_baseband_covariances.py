#!/usr/bin/env python3
"""Raw Kotekan baseband dumps: is the recording continuous, and short covariances as cubes for the other scripts.

  check   reads only the frame headers and says for each file CONTINUOUS, WINDOWS or GAPS (exit code 1 if one cannot be read)
  blocks  <out>_dense.npz: blocks of --dense-ms, one after the other, for --dense-s seconds;
          <out>_sparse.npz: one block of --sparse-ms every --sparse-every seconds, over the whole dump
  mean    <out>_mean.npz: one covariance from every K-th frame

The cubes have the format of 16_rfi_census.py extract (charts_mvdr.real_io.read_cube). A block that is not whole in some
channel is left out; a channel without any data stays in the cube as NaN and does not remove the blocks of the others.
Run it beside the data: it reads the dump in pieces, and the cubes are small.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from charts_mvdr import baseband as bb  # noqa: E402


def pick_channels(text):
    """Channels of "lo-hi[:number], ..." in MHz: `number` of them, evenly spaced in the band (all without a number)."""
    f, out = bb.channel_mhz(np.arange(bb.N_CHAN)), []
    for item in text.split(","):
        band, _, number = item.partition(":")
        lo, hi = (float(x) for x in band.split("-"))
        idx = np.flatnonzero((f >= lo - 1e-6) & (f < hi - 1e-6))
        if not idx.size:
            raise SystemExit(f"no channel in {band} MHz")
        out += idx[np.linspace(0, idx.size - 1, min(int(number or idx.size), idx.size)).astype(int)].tolist()
    return np.unique(out)


def save_cube(path, dump, R, channels, inputs, starts, length):
    """R (block, channel, input, input) as a cube; returns the number of blocks kept."""
    ok = np.isfinite(R).all(axis=(2, 3))
    empty = ~ok.any(axis=0)
    good = ok[:, ~empty].all(axis=1) & bool((~empty).any())
    np.savez(path, vis=np.moveaxis(R[good], (0, 1), (3, 2)), freqs=bb.channel_mhz(channels), ants=np.array(inputs),
             times=dump.unix(np.asarray(starts)[good] + length / 2), vis_convention=2, block_s=length / bb.SPECTRA_PER_S)
    text = f", {empty.sum()} channel(s) without data: {channels[empty][:8].tolist()}" if empty.any() else ""
    print(f"{path}: {good.sum()} of {good.size} blocks of {length / bb.SPECTRA_PER_S * 1e3:g} ms, {channels.size} channels{text}", flush=True)
    return int(good.sum())


def cmd_check(a):
    status = 0
    for folder in map(Path, a.dumps):
        print(f"== {folder}")
        p = folder / "dispersion.json"
        d = json.loads(p.read_text()) if p.exists() else {}
        period, window = a.period_ms and a.period_ms / 1e3, None
        if d.get("mode") == "dispersed_periodic":
            period, window = d["period_s"], int(d["window_spectra"])
        files = sorted(folder.glob("baseband_*_*.data"))
        if not files:
            print("no baseband_*_*.data files")
            status = 1
        for path in files:
            try:
                rows, _, headers = bb.read_headers(path, d.get("output_spectra_per_frame"))
            except ValueError as e:
                print(f"UNREADABLE {e}")
                status = 1
                continue
            kind, text = bb.continuity(headers, rows, period, window)
            print(f"{kind} {path.name}\n  " + "\n  ".join(text))
    return status


def _open(a):
    dump = bb.Dump(a.dump)
    inputs = [int(x) for x in a.antennas.split(",")] if a.antennas else dump.inputs
    return dump, inputs, pick_channels(a.channels)


def cmd_blocks(a):
    dump, inputs, channels = _open(a)
    print(f"{a.dump}: {(dump.last - dump.first) / bb.SPECTRA_PER_S:.2f} s from unix {dump.unix(dump.first):.3f}, "
          f"{channels.size} channels, {len(inputs)} of {len(dump.inputs)} inputs", flush=True)
    counts = lambda seconds: max(int(round(seconds * bb.SPECTRA_PER_S)), 1)  # noqa: E731
    dense, sparse, kept = counts(a.dense_ms / 1e3), counts(a.sparse_ms / 1e3), 0
    for name, length, starts in (
            ("sparse", sparse, np.arange(dump.first, dump.last, counts(a.sparse_every))),
            ("dense", dense, np.arange(dump.first, min(dump.last, dump.first + counts(a.dense_s)), dense))):
        starts = starts[starts + length <= dump.last]
        kept += save_cube(f"{a.out}_{name}.npz", dump, dump.covariances(channels, inputs, starts, length), channels, inputs, starts, length)
    return 0 if kept else 1


def cmd_mean(a):
    dump, inputs, channels = _open(a)
    R, when = dump.mean_covariance(channels, inputs, a.every)
    np.savez(f"{a.out}_mean.npz", vis=np.moveaxis(R, 0, 2)[..., None], freqs=bb.channel_mhz(channels), ants=np.array(inputs),
             times=np.array([when]), vis_convention=2)
    n = int(np.isfinite(R).all(axis=(1, 2)).sum())
    print(f"{a.out}_mean.npz: {n} of {channels.size} channels with data, unix {when:.1f}", flush=True)
    return 0 if n else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.set_defaults(run=cmd_check)
    p.add_argument("dumps", nargs="+")
    p.add_argument("--period-ms", type=float, help="compare the distance of the windows with this period")
    for name, run in (("blocks", cmd_blocks), ("mean", cmd_mean)):
        p = sub.add_parser(name)
        p.set_defaults(run=run)
        p.add_argument("--dump", required=True)
        p.add_argument("--out", required=True, help="prefix of the output files")
        p.add_argument("--antennas", help="logical inputs a,b,c (default: all those of the dump)")
        p.add_argument("--channels", default="300-501.6:64", help="lo-hi[:number], ... in MHz (default %(default)s)")
        if name == "mean":
            p.add_argument("--every", type=int, default=1, help="use every K-th frame")
        else:
            p.add_argument("--dense-s", type=float, default=12.0)
            p.add_argument("--dense-ms", type=float, default=1.0)
            p.add_argument("--sparse-every", type=float, default=0.5)
            p.add_argument("--sparse-ms", type=float, default=10.0)
    a = ap.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
