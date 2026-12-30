"""Short covariances from raw Kotekan baseband dumps, also from those with gaps or with a dispersed start.

A dump is a folder with antenna_selection.json, files baseband_<event>_<first channel>.data and, if the start of each
channel follows a dispersion, dispersion.json. A file is a run of frames: a header of 96 bytes and then one byte per
sample, ordered (time, channel, input). Three kinds of dump exist:

* continuous: each frame starts where the one before it ends;
* dispersed: channel q of row t of a file holds the spectrum start_spectrum[q] + t, so a row is not one instant;
* "dispersed_periodic": the rows are windows of window_spectra, one per period, joined and then cut into frames. A frame
  can hold the end of one window and the start of the next, and its header gives only the time of its first row.

`charts_utils.core.io.RawBasebandReader` returns the voltages of continuous dumps whose files start together, and
refuses the others. This module does not return voltages: it takes the same spectra in every channel, sets a block that
is not whole to NaN, and leaves lost packets (samples of only zeros in every input) out of the mean.

A byte holds the F-engine sample x (real part in the high nibble) and the voltage is v = conj(x), as in charts-utils, so
the covariances v v^H are cubes of version 2 (see charts_mvdr.real_io).
"""
from __future__ import annotations

import json
import struct
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import numpy as np

SPECTRA_PER_S = 300_000.0
F0_MHZ, DF_MHZ, N_CHAN = 300.0, 0.3, 672
HEADER = struct.Struct("<QQQQQdddqqQii")


class Header(NamedTuple):
    event: int
    first_channel: int
    event_start: int            # FPGA counts (spectra)
    event_end: int
    unix_us: int                # time of the first spectrum of the frame
    unix_s: float
    unused_1: float
    unused_2: float
    spectrum: int               # FPGA count of the first row
    valid: int                  # rows with data
    unused_3: int
    n_inputs: int
    unused_4: int


_nibble = np.where(np.arange(16) < 8, np.arange(16), np.arange(16) - 16)
VOLTAGE = (_nibble[np.arange(256) >> 4] - 1j * _nibble[np.arange(256) & 15]).astype(np.complex64)    # byte -> v = conj(x)


def channel_mhz(channels):
    return F0_MHZ + DF_MHZ * np.asarray(channels)


# ---- frame headers -----------------------------------------------------------------------------------------------

def _frame_size(f, size, head, declared):
    """(rows, bytes) of a frame, from the declared number of rows or from the first header; None if neither fits."""
    for n_chan in (N_CHAN // 2, N_CHAN, 1):
        for rows in dict.fromkeys(x for x in (declared, head.valid) if x):
            step = HEADER.size + rows * n_chan * head.n_inputs
            if step + HEADER.size > size:
                if step == size:
                    return rows, step
                continue
            f.seek(step)
            h = Header(*HEADER.unpack(f.read(HEADER.size)))
            if (h.first_channel, h.n_inputs) == (head.first_channel, head.n_inputs) and size % step == 0:
                return rows, step
    for n_chan in (N_CHAN // 2, N_CHAN):                                # one short capture, filled with zeros to a whole frame
        rows, rest = divmod(size - HEADER.size, n_chan * head.n_inputs)
        if not rest and rows >= head.valid > 0 and _zeros_from(f, HEADER.size + head.valid * n_chan * head.n_inputs):
            return rows, size                                           # the zeros tell 336 from 672 channels
    return None


def _zeros_from(f, start, block=1 << 20):
    """True if all the bytes of the file from start to the end are zero."""
    f.seek(start)
    while data := f.read(block):
        if data.count(0) != len(data):
            return False
    return True


def read_headers(path, rows_per_frame=None):
    """(rows per frame, bytes per frame, list of Header) of one file. It reads 96 bytes per frame, and the samples only to
    find the zeros at the end of a short capture."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as f:
        raw = f.read(HEADER.size)
        if len(raw) < HEADER.size:
            raise ValueError(f"{path.name}: {size} bytes, less than one header")
        head = Header(*HEADER.unpack(raw))
        fit = _frame_size(f, size, head, rows_per_frame) if head.n_inputs > 0 else None
        if fit is None:
            raise ValueError(f"{path.name}: {size} bytes do not hold whole frames of the first header")
        rows, step = fit
        headers = []
        for i in range(size // step):
            f.seek(i * step)
            headers.append(Header(*HEADER.unpack(f.read(HEADER.size))))
    return rows, step, headers


def continuity(headers, rows, period_s=None, window=None):
    """Is a file one recording? Returns ("CONTINUOUS" | "WINDOWS" | "GAPS", lines of text).

    WINDOWS: separate pieces at a regular distance. With the period and the length of the window (dispersion.json) it
    also says if the windows follow the period, and how many frames hold parts of two windows."""
    spectrum, valid = [h.spectrum for h in headers], [h.valid for h in headers]
    jumps = [b - a for a, b in zip(spectrum, spectrum[1:])]
    pieces, longest, now = 1, valid[0], valid[0]
    for jump, v0, v1 in zip(jumps, valid, valid[1:]):
        now = now + v1 if jump == v0 else v1
        pieces, longest = pieces + (jump != v0), max(longest, now)
    span = spectrum[-1] + valid[-1] - spectrum[0]
    text = [f"{len(headers)} frames of {rows} spectra ({rows / SPECTRA_PER_S * 1e3:.2f} ms), {headers[0].n_inputs} inputs, "
            f"first channel {headers[0].first_channel}, {len({h.event for h in headers})} event id(s)",
            f"first spectrum {spectrum[0]}, unix {headers[0].unix_us / 1e6:.6f}; data {sum(valid) / SPECTRA_PER_S:.3f} s "
            f"in a span of {span / SPECTRA_PER_S:.3f} s",
            f"{pieces} continuous piece(s), longest {longest / SPECTRA_PER_S * 1e3:.2f} ms; steps (spectra: times) "
            f"{dict(Counter(jumps).most_common(6))}"]
    if pieces == 1:
        return "CONTINUOUS", text
    if any(j <= 0 for j in jumps):
        text.append(f"{sum(j <= 0 for j in jumps)} step(s) backwards or repeated: more than one recording in the file")
    gaps = sorted(j for j, v in zip(jumps, valid) if j != v)
    low, high = gaps[len(gaps) // 20], gaps[-1 - len(gaps) // 20]
    if not (pieces > 0.9 * len(headers) and low > 0 and high < 1.2 * low):
        return "GAPS", text
    mean = sum(gaps) / len(gaps)
    line = f"one window every {mean:.1f} spectra ({mean / SPECTRA_PER_S * 1e3:.3f} ms), {gaps[0]} to {gaps[-1]}"
    if window and period_s:                                             # row r of the file is row r % window of window r // window
        first = [i * rows for i in range(len(headers))]
        want = [spectrum[0] + round(r // window * period_s * SPECTRA_PER_S) + r % window for r in first]
        follow = max(abs(a - b) for a, b in zip(want, spectrum)) <= 1
        mixed = sum(r % window + v > window for r, v in zip(first, valid))
        line += (f"; windows of {window} spectra joined and cut into frames: {mixed} frames hold parts of two windows or "
                 f"more; the windows {'FOLLOW' if follow else 'DO NOT FOLLOW'} the period")
    elif period_s:
        period = period_s * SPECTRA_PER_S
        line += f"; the period is {period:.1f} spectra: {(mean - period) * (len(headers) - 1):+.0f} spectra after the last window"
    return "WINDOWS", [*text, line]


# ---- covariances -------------------------------------------------------------------------------------------------

def pieces(spectrum, valid, rows, dispersion):
    """Pieces of a file without a gap: first spectrum, frame, first row in that frame, number of rows."""
    if dispersion.get("mode") != "dispersed_periodic":
        return spectrum, np.arange(spectrum.size), np.zeros(spectrum.size, int), valid
    window, total = int(dispersion["window_spectra"]), int(dispersion["capture_spectra"])
    frames = np.arange(0, total, rows)
    cut = np.unique(np.concatenate([frames, np.arange(0, total, window)]))
    start = (spectrum[0] + np.rint(cut // window * dispersion["period_s"] * SPECTRA_PER_S).astype(np.int64) + cut % window)
    if frames.size != spectrum.size or np.abs(start[np.searchsorted(cut, frames)] - spectrum).max() > 1:
        raise ValueError("the headers do not follow the windows of dispersion.json")
    return start, cut // rows, cut % rows, np.diff(np.append(cut, total))


class Dump:
    """Index of the frames of a dump. Spectra are absolute FPGA counts, inputs are the logical ones of the dump.

    `first` and `last` bound the spectra that every channel has."""

    def __init__(self, folder):
        folder = Path(folder)
        self.inputs = [int(a) for a in json.loads((folder / "antenna_selection.json").read_text())["selected_antennas"]]
        p = folder / "dispersion.json"
        dispersion = json.loads(p.read_text()) if p.exists() else {}
        start = {int(c["freq_id"]): int(c["start_spectrum"]) for c in dispersion.get("channels", [])}
        self.files = []
        for path in sorted(folder.glob("baseband_*_*.data")):
            rows, step, headers = read_headers(path, dispersion.get("output_spectra_per_frame"))
            if headers[0].n_inputs != len(self.inputs):
                raise ValueError(f"{path.name}: {headers[0].n_inputs} inputs, but antenna_selection.json has {len(self.inputs)}")
            spectrum, valid = np.array([h.spectrum for h in headers]), np.array([h.valid for h in headers])
            spectrum, frame, row, valid = pieces(spectrum, valid, rows, dispersion)
            if np.any(np.diff(spectrum) < valid[:-1]):
                raise ValueError(f"{path.name}: frames repeat or go backwards, look at the headers")
            first = headers[0].first_channel
            q = np.arange(first, first + (step - HEADER.size) // (rows * len(self.inputs)))
            missing = [int(x) for x in q if start and int(x) not in start]
            if missing:
                raise ValueError(f"{path.name}: dispersion.json has no start for {len(missing)} channels")
            shift = np.array([start.get(int(x), 0) for x in q]) - start.get(first, 0)     # of each channel, in spectra
            self.files.append(dict(path=path, step=step, rows=rows, spectrum=spectrum, valid=valid, frame=frame, row=row,
                                   channels=q, shift=shift, unix_s=headers[0].unix_us / 1e6))
        if not self.files:
            raise FileNotFoundError(f"no baseband_*_*.data in {folder}")
        f = self.files[0]
        self.zero_unix = f["unix_s"] - f["spectrum"][0] / SPECTRA_PER_S
        self.first = max(int(f["spectrum"][0] + f["shift"].max()) for f in self.files)
        self.last = min(int(f["spectrum"][-1] + f["valid"][-1] + f["shift"].min()) for f in self.files)

    def unix(self, spectrum):
        return self.zero_unix + np.asarray(spectrum) / SPECTRA_PER_S

    def _columns(self, inputs):
        missing = [a for a in inputs if a not in self.inputs]
        if missing:
            raise ValueError(f"inputs {missing} are not in the dump, which has {self.inputs}")
        return np.array([self.inputs.index(a) for a in inputs])

    @staticmethod
    def _frame(f, i):
        raw = np.memmap(f["path"], np.uint8, "r", offset=int(i) * f["step"] + HEADER.size, shape=(f["step"] - HEADER.size,))
        return raw.reshape(f["rows"], f["channels"].size, -1)

    def _read(self, f, local, columns, first, count):
        """Bytes (count, channel, input) of the spectra first .. first + count of the first channel, which spectra exist,
        and which samples were received (count, channel): a lost packet is 0 in ALL the inputs of the dump, not only in
        the chosen ones, because 0 is also a normal value of a 4-bit sample."""
        out, have = np.zeros((count, local.size, columns.size), np.uint8), np.zeros(count, bool)
        received = np.zeros((count, local.size), bool)
        i = max(int(np.searchsorted(f["spectrum"], first, "right")) - 1, 0)
        while i < f["spectrum"].size and f["spectrum"][i] < first + count:
            start = int(f["spectrum"][i])
            a, b = max(first, start), min(first + count, start + int(f["valid"][i]))
            if b > a:
                row = a - start + int(f["row"][i])
                x = self._frame(f, f["frame"][i])[row:row + b - a][:, local]
                out[a - first:b - first], received[a - first:b - first] = x[:, :, columns], x.any(axis=2)
                have[a - first:b - first] = True
            i += 1
        return out, have, received

    def covariances(self, channels, inputs, starts, length, blocks_at_once=100):
        """Mean of v v^H over `length` spectra from each start: complex64 (block, channel, input, input).

        A block of a channel is NaN if a spectrum of it is not in the dump, or if half of it or more was lost. An input
        without signal gives a row and a column of zeros: leave it out before an inverse (charts_mvdr.adaptive.usable_inputs)."""
        columns, channels, starts = self._columns(inputs), np.asarray(channels), np.asarray(starts, dtype=np.int64)
        out = np.full((starts.size, channels.size, columns.size, columns.size), np.nan, np.complex64)
        breaks = np.flatnonzero(np.diff(starts) != length) + 1                          # runs of blocks without a gap
        runs = [r[i:i + blocks_at_once] for r in np.split(np.arange(starts.size), breaks) for i in range(0, r.size, blocks_at_once)]
        for f in self.files:
            here = np.flatnonzero(np.isin(channels, f["channels"]))
            local = channels[here] - f["channels"][0]
            for shift in np.unique(f["shift"][local]):
                same = f["shift"][local] == shift
                for run in runs:
                    b, have, received = self._read(f, local[same], columns, int(starts[run[0]] - shift), run.size * length)
                    b, have = b.reshape(run.size, length, -1, columns.size), have.reshape(run.size, length).all(axis=1)
                    n = received.reshape(run.size, length, -1).sum(axis=1)
                    v = np.moveaxis(VOLTAGE[b], 1, 3)                                   # (block, channel, input, time)
                    R = v @ np.conj(np.swapaxes(v, 2, 3)) / np.maximum(n, 1)[:, :, None, None]
                    R[~(have[:, None] & (n > length // 2))] = np.nan
                    out[np.ix_(run, here[same])] = R
        return out

    def mean_covariance(self, channels, inputs, every=1):
        """Mean of v v^H over all the rows of every `every`-th frame, (channel, input, input), and the middle Unix time.

        The channels of a dispersed dump do not cover the same instants here. NaN: a channel without data."""
        columns, channels = self._columns(inputs), np.asarray(channels)
        out = np.full((channels.size, columns.size, columns.size), np.nan, np.complex64)
        for f in self.files:
            here = np.flatnonzero(np.isin(channels, f["channels"]))
            if not here.size:
                continue
            local, acc, n = channels[here] - f["channels"][0], 0, 0
            rows = np.bincount(f["frame"], f["valid"]).astype(int)                      # rows with data in each frame
            for i in range(0, rows.size, every):
                x = self._frame(f, i)[:rows[i]][:, local]
                v = np.moveaxis(VOLTAGE[x[:, :, columns]], 0, 2)                        # (channel, input, row)
                acc = acc + v @ np.conj(np.swapaxes(v, 1, 2))
                n = n + x.any(axis=2).sum(axis=0)
            ok = n > 0
            out[here[ok]] = acc[ok] / n[ok, None, None]
        f = self.files[0]
        return out, float(self.unix((f["spectrum"][0] + f["spectrum"][-1] + f["valid"][-1]) / 2))
