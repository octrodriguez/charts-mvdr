#!/usr/bin/env python3
"""Online spatial filter: read the newest correlation, write one matrix per coarse channel, and score it.

It follows the output folder of a running correlator. For each new integration it (1) scores the filter of the
PREVIOUS one on the new data, as the beams would see it, (2) updates the noise of each input, and (3) writes
filter_shard0.npy and filter_shard1.npy (charts_mvdr.online). Nothing is sent to Kotekan unless --post is given:
without it this is a shadow run, which only reads the correlator files.

<out>/scores.csv: one line per integration. <out>/excess_<UTC date>.f32: for each integration one float64 (Unix time)
and 3 x channels float32: median excess over the beams with 1/noise weights and with the filter [dB], and largest
eigenvalue of the whitened covariance over the median [dB]. Plot them against time and frequency with --plot.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
from pathlib import Path
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from charts_mvdr import online, real_io, tracking  # noqa: E402
from charts_mvdr.beamforming import steering_vectors  # noqa: E402

NAME = re.compile(r".*_corr_freq_(\d+)_(\d+)\.bin$")
SHARD = 336


def newest(folder, after=-1, blocks=(0, 1), in_order=False):
    """Newest integration with all its blocks complete: (index, paths), or None. A file is complete when a later one
    of the same block exists or when its size is that of the previous one. in_order: the next one, not the newest."""
    found = {}
    for p in Path(folder).iterdir():
        m = NAME.match(p.name)
        if m:
            found.setdefault(int(m[2]), {})[int(m[1])] = p
    for k in sorted((k for k in found if k > after), reverse=not in_order):
        if set(blocks) <= set(found[k]):
            sizes = [found[k][b].stat().st_size for b in blocks]
            before = found.get(k - 1, {})
            same = all(b in before and before[b].stat().st_size == s for b, s in zip(blocks, sizes))
            if min(sizes) > 0 and (same or set(blocks) <= set(found.get(k + 1, {}))):
                return k, [str(found[k][b]) for b in blocks]
    return None


def read_frame(paths, antennas, n_chan):
    """R (chan, ant, ant) in the internal version, and the Unix time of the integration."""
    from charts_utils.core.gpu_frames import GpuCorrFrameGroup, gpu_corr_frame_index, read_gpu_corr_frame_header
    from charts_utils.core.io import load_gpu_triangular_series

    group = GpuCorrFrameGroup(frame_index=gpu_corr_frame_index(paths[0]), frequency_blocks=(0, 1), paths=tuple(paths))
    vis = load_gpu_triangular_series([group], antennas, n_chan, online.N_INPUTS)[..., 0]
    R = np.moveaxis(real_io.to_internal(vis, real_io.loader_convention()), 2, 0).astype(np.complex128)
    lower = np.tril_indices(len(antennas), -1)
    if not np.any(R[:, lower[0], lower[1]]):                                     # only the upper triangle is filled
        R[:, lower[0], lower[1]] = R[:, lower[1], lower[0]].conj()
    return R, read_gpu_corr_frame_header(paths[0]).time0_fpga / 1e6


def beam_grid(step=0.2):
    l, m = (x.ravel() for x in np.meshgrid(np.arange(-0.8, 0.81, step), np.arange(-0.8, 0.81, step)))
    keep = np.hypot(l, m) < 0.8
    return l[keep], m[keep]


class OnlineFilter:
    """State of the loop: noise history, last matrices, and the beams used for the score."""

    def __init__(self, gains, positions, freqs_mhz, antennas, base, loading):
        self.g, self.antennas, self.base, self.loading = gains, list(antennas), base, loading
        self.g2 = np.abs(gains) ** 2
        l, m = beam_grid()
        pos = positions[self.antennas]
        # raw units: a source d gives g d; both in the internal version
        self.D = np.stack([steering_vectors(l, m, f * 1e6, pos[:, 0], pos[:, 1]).conj().T for f in freqs_mhz])
        self.tracker = online.NoiseTracker()
        self.M = None

    def weights(self, M):
        """Raw weights w (chan, ant, beam) of W0 @ M in y = w^H z, with z = conj(x) as in the internal version.

        The beamformer computes sum_e W[e] z[e] (up to a phase), so w = conj(W), and W0 = conj(d) / g."""
        W0 = self.D.conj() / self.g[:, :, None]
        if self.base == "correction":
            W0 = W0 / (self.noise / self.g2)[:, :, None]
        return np.conj(np.swapaxes(np.swapaxes(W0, 1, 2) @ M, 1, 2))

    def step(self, R):
        """Score the matrices of the previous frame on R, then update them. Returns (scores, excess rows)."""
        self.noise = self.tracker.update(R)
        good = np.isfinite(self.noise).all(axis=1) & online.has_data(R)
        ref = np.full(self.noise.shape, np.nan)
        ref[good] = 1 / self.noise[good]
        w_ref = self.D * (self.g * ref)[:, :, None]                             # d / (conj(g) S)
        rows = np.full((3, len(R)), np.nan, dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            rows[0] = 10 * np.log10(np.median(online.beam_excess(R, self.noise, w_ref), axis=1))
            if self.M is not None:
                w = self.weights(self.M)
                rows[1] = 10 * np.log10(np.median(online.beam_excess(R, self.noise, w), axis=1))
            s = np.sqrt(ref[good])
            ev = np.linalg.eigvalsh(s[:, :, None] * R[good] * s[:, None, :])
            rows[2, good] = 10 * np.log10(ev[:, -1] / np.median(ev, axis=1))
        self.M, solved = online.filter_matrices(R, self.noise, self.g2, self.base, self.loading)

        def pct(x, q):
            x = x[np.isfinite(x)]
            return float(np.percentile(x, q)) if x.size else float("nan")
        return {"channels_solved": int(solved.sum()), "channels_with_interference": int(np.sum(rows[2] > 10 * np.log10(3))),
                "excess_static_p50": pct(rows[0], 50), "excess_static_p90": pct(rows[0], 90),
                "excess_filter_p50": pct(rows[1], 50), "excess_filter_p90": pct(rows[1], 90), "noise_resets": self.tracker.resets}, rows


def post(url, paths):
    """Tell a running beamformer where the new matrices are. `url` has {shard}."""
    import requests

    for k, p in enumerate(paths):
        requests.post(url.format(shard=k), json={"file": str(p)}, timeout=5).raise_for_status()


def plot(out, date, path, freqs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.fromfile(Path(out) / f"excess_{date}.f32", np.float32).reshape(-1, 2 + 3 * len(freqs))
    t = data[:, :2].copy().view(np.float64)[:, 0]
    x = data[:, 2:].reshape(len(data), 3, -1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), sharey=True, constrained_layout=True)
    titles = ("1/noise weights: excess", "spatial filter: excess", "strongest mode over noise")
    for ax, y, title, top in zip(axes, np.moveaxis(x, 1, 0), titles, (15, 15, 20)):
        im = ax.pcolormesh(freqs, (t - t[0]) / 3600, y, vmin=0, vmax=top, shading="nearest", cmap="viridis", rasterized=True)
        ax.set(title=title, xlabel="Frequency [MHz]")
        fig.colorbar(im, ax=ax, label="dB")
    axes[0].set_ylabel(f"Hours since {dt.datetime.fromtimestamp(t[0], dt.timezone.utc):%Y-%m-%d %H:%M} UTC")
    fig.savefig(path, dpi=130)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="output folder of the correlator (*_corr_freq_<block>_<n>.bin)")
    ap.add_argument("--positions", help=".npy (64, 2 or 3) in metres, by antenna")
    ap.add_argument("--out", required=True)
    ap.add_argument("--antennas", help="default: those of the gains file")
    ap.add_argument("--gains", help="charts-utils gains .npz")
    ap.add_argument("--base", choices=("inverse", "correction"), default="inverse", help="--gain-convention of the static weights")
    ap.add_argument("--loading", type=float, default=1.0)
    ap.add_argument("--poll", type=float, default=2.0, help="seconds between looks at the folder")
    ap.add_argument("--replay-from", type=int, help="old data: every integration in order from this index")
    ap.add_argument("--frames", type=int, default=0, help="stop after N integrations (0: never)")
    ap.add_argument("--timeout", type=float, default=120.0, help="stop after N seconds without a new integration (0: never)")
    ap.add_argument("--post", help="URL with {shard}; without it nothing is sent to Kotekan")
    ap.add_argument("--plot", metavar="YYYYMMDD", help="only make <out>/excess_<date>.png")
    a = ap.parse_args(argv)
    freqs, out = 300 + 0.3 * np.arange(2 * SHARD), Path(a.out)
    if a.plot:
        plot(out, a.plot, out / f"excess_{a.plot}.png", freqs)
        return 0
    if not (a.input and a.gains and a.positions):
        ap.error("--input, --gains and --positions are needed")
    gf = real_io.read_gains(a.gains)
    have = gf.antennas if gf.antennas is not None else list(range(gf.gains.shape[1]))
    ants = [int(x) for x in a.antennas.split(",")] if a.antennas else have
    g = tracking.interpolate_gains(gf.gains, freqs)[0][:, [have.index(x) for x in ants]]
    loop = OnlineFilter(g, np.load(a.positions), freqs, ants, a.base, a.loading)
    out.mkdir(parents=True, exist_ok=True)
    in_order = a.replay_from is not None
    last, count, seen = a.replay_from - 1 if in_order else -1, 0, time.time()
    print(f"{len(ants)} inputs, base {a.base}, loading {a.loading:g}, {'POST to ' + a.post if a.post else 'shadow run'}", flush=True)
    while not a.frames or count < a.frames:
        new = newest(a.input, last, in_order=in_order)
        if new is None:
            if a.timeout and time.time() - seen > a.timeout:
                print("no new integration, stop", flush=True)
                break
            time.sleep(a.poll)
            continue
        skipped, last, seen, t0 = new[0] - last - 1 if last >= 0 else 0, new[0], time.time(), time.perf_counter()
        R, when = read_frame(new[1], ants, len(freqs))
        t1 = time.perf_counter()
        scores, rows = loop.step(R)
        M = online.to_kotekan(loop.M, ants)
        info = {"frame": last, "frame_time_unix": when, "antennas": ants, "base": a.base, "loading": a.loading, "gains": str(a.gains)}
        paths = [online.write_filter(out, k, M[k * SHARD:(k + 1) * SHARD], info) for k in (0, 1)]
        if a.post:
            post(a.post, paths)
        count += 1
        line = {"utc": f"{dt.datetime.fromtimestamp(when, dt.timezone.utc):%Y-%m-%dT%H:%M:%S}", "frame": last, "skipped": skipped,
                **scores, "read_s": t1 - t0, "compute_s": time.perf_counter() - t1, "age_s": time.time() - when}
        path = out / "scores.csv"
        fresh = not path.exists()
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, line)
            if fresh:
                w.writeheader()
            w.writerow({k: f"{v:.3f}" if isinstance(v, float) else v for k, v in line.items()})
        with (out / f"excess_{line['utc'][:10].replace('-', '')}.f32").open("ab") as f:
            f.write(np.float64(when).tobytes() + rows.astype(np.float32).tobytes())
        print(f"{line['utc']} frame {last}: excess p90 {scores['excess_static_p90']:.2f} -> {scores['excess_filter_p90']:.2f} dB, "
              f"{scores['channels_with_interference']} channels with interference, {line['compute_s']:.2f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
