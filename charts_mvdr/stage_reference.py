"""NumPy reference of the Kotekan correlation-domain MVDR stage (chartsMVDRBeams).

The stage forms beams from a stream of correlation frames. For frame t it
estimates a covariance from the neighbouring frames only (blind local window),

    F(t) = sum_{k in W_t} S_k / (n_t K_s),   W_t = {k : guard < |k - t| <= half_window},

computes DFT weights w = d / N and MVDR weights
w = (F + delta I)^-1 d / (d^H (F + delta I)^-1 d) per channel and beam, and
outputs the beam power P = w^H R(t) w with R(t) = S_t / K_s. S_k are the
correlation sums of frame k (R_ij = sum v_i v_j^*, as data_io and np_correlator)
and K_s the samples per frame. The current frame and its neighbours never enter
their own F, so a dispersed burst cannot null itself; RFI that starts with the
burst is only partly in F.

Weights are recomputed every ``update_every`` frames (and at the first frame
with enough frames in its window) and held in between; frames before the first
update are flagged (NaN power). An update is skipped when n_t < min_frames.

Gains files are read as the stage reads them (chartsMvdr::load_gains_npy): by default
the file holds the voltage-domain gain g_v, v_obs = g_v v (charts-utils gains format 2:
charts-utils reads the stored S_ij = sum conj(v_i) v_j as V = conj(S) = v v^H), and the
covariances R_ij = sum v_i conj(v_j) of this module are corrected as G_v^-1 R G_v^-H with
G_v = diag(g_v). Files of format 1 (charts-utils before format 2, which read S itself as V,
so x = conj(v)) hold conj(g_v) and need conjugate=True (stage option conjugate_gains). The
gains are indexed by logical antenna (the gains file order); correlator element e holds
antenna n - 1 - e with antenna_order "descending" (default, as the baseband frames and
cudaDirectBeamTracker) or e with "ascending". A narrower file needs the logical antenna
of each column (stage option gains_antennas); other antennas get no gain. Antennas
whose gain is NaN or zero in a channel are left out of that channel (zero weight), unless
the missing gains are interpolated (stage option interpolate_gains). A channel whose
loaded covariance is not positive definite keeps its previous weights.

Every rule here is mirrored by the Kotekan stage; scripts compare the two with a
floating-point tolerance, not an exact match. One difference is known: builds of the
stage before kotekan#94 can give weights, with loading_ref "min", in a channel whose covariance
is singular (for example, an input with only zeros). Here that channel has none.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .beamforming import dft_weights, mvdr_weights, steering_vectors
from .data_io import numbered_files, read_rawfile_payload


def window_indices(t: int, n_frames: int, half_window: int, guard: int) -> np.ndarray:
    """Frame indices k with guard < |k - t| <= half_window inside [0, n_frames)."""
    if half_window < 1 or guard < 0 or guard >= half_window:
        raise ValueError("need half_window >= 1 and 0 <= guard < half_window")
    k = np.arange(max(0, t - half_window), min(n_frames, t + half_window + 1))
    return k[np.abs(k - t) > guard]


def element_to_antenna(n: int, antenna_order: str = "descending") -> np.ndarray:
    """Logical antenna of each correlator element: n - 1 - e (descending) or e."""
    if antenna_order not in ("descending", "ascending"):
        raise ValueError("antenna_order must be descending or ascending")
    e = np.arange(n)
    return n - 1 - e if antenna_order == "descending" else e


def load_gains(path, channels=None, n_ant: int | None = None, conjugate: bool = False,
               antennas=None, first_channel: int = 0, num_freq: int | None = None,
               interpolate: bool = False) -> np.ndarray:
    """Read a gains file (n_freq_file, n_cols) complex .npy as chartsMVDRBeams does.

    Rows [first_channel, first_channel + num_freq) (all from first_channel when num_freq is
    None; stage options gains_first_channel and the frame's channel count), returned
    complex128 with one column per logical antenna:
      * n_cols == n_ant (or n_ant None) without ``antennas``: the file as is;
      * ``antennas``: one distinct logical antenna per column (stage option
        gains_antennas), placed in an (n, n_ant) array, 0 (no gain) elsewhere;
      * any other shape is refused, as by the stage.
    ``conjugate`` conjugates the values (format-1 files, stage option conjugate_gains);
    ``interpolate`` fills missing gains along these rows (interpolate_missing_gains, stage
    option interpolate_gains). ``channels`` then selects rows of the result.
    Time-resolved solutions (n_freq, n_ant, n_time) are rejected: average them first.
    """
    g = np.load(Path(path))
    if not np.iscomplexobj(g) or g.ndim != 2:
        raise ValueError(f"{path}: expected a complex (n_freq, n_ant) array, got "
                         f"{g.dtype} {g.shape}")
    g = g.astype(np.complex128)
    if antennas is not None:
        antennas = [int(a) for a in antennas]
        if len(antennas) != g.shape[1]:
            raise ValueError(f"{path}: {g.shape[1]} columns but {len(antennas)} antennas")
        if len(set(antennas)) != len(antennas):
            raise ValueError(f"{path}: repeated antennas in {antennas}")
        if n_ant is None or min(antennas) < 0 or max(antennas) >= n_ant:
            raise ValueError(f"{path}: antennas {antennas} outside [0, {n_ant})")
        full = np.zeros((g.shape[0], n_ant), dtype=np.complex128)
        full[:, antennas] = g
        g = full
    elif n_ant is not None and g.shape[1] != n_ant:
        raise ValueError(f"{path}: {g.shape[1]} antennas, expected {n_ant} (or give the "
                         f"antenna of each column)")
    stop = g.shape[0] if num_freq is None else first_channel + num_freq
    if first_channel < 0 or stop > g.shape[0]:
        raise ValueError(f"{path}: {g.shape[0]} channels do not cover rows "
                         f"{first_channel}-{stop - 1}")
    g = g[first_channel:stop]
    if conjugate:
        g = np.conj(g)
    if interpolate:
        g, _ = interpolate_missing_gains(g)
    return g if channels is None else g[np.asarray(channels, dtype=int)]


def interpolate_missing_gains(g, n_edge: int = 20):
    """Fill missing gains (non-finite or zero) per antenna along the rows, as the stage.

    tracking.interpolate_gains_with_delay(edge="linear", n_edge) with the channel index as
    abscissa: the stage does not take out the delay of each antenna, so a gap where the phase
    changes by more than half a turn is filled wrong (tracking.interpolate_gains corrects it).
    It is applied to every antenna with at least two solved channels and at least one missing;
    other antennas are left unchanged. Returns (filled gains, number of channels changed).
    """
    from .tracking import interpolate_gains_with_delay

    g = np.array(g, dtype=np.complex128)
    solved = np.isfinite(g) & (g != 0)
    cols = [a for a in range(g.shape[1]) if 2 <= solved[:, a].sum() < g.shape[0]]
    changed = np.zeros(g.shape[0], dtype=bool)
    if cols:
        filled, mask = interpolate_gains_with_delay(
            g[:, cols], np.arange(g.shape[0], dtype=float), edge="linear", n_edge=n_edge)
        g[:, cols] = filled
        changed = mask.any(axis=1)
    return g, int(changed.sum())


def correct_gains(R: np.ndarray, g: np.ndarray) -> np.ndarray:
    """G^-1 R G^-H for one covariance R (n, n) and gains g (n,); NaN gains give 0 rows."""
    ok = np.isfinite(g) & (g != 0)
    inv = np.zeros_like(g, dtype=np.complex128)
    inv[ok] = 1.0 / g[ok]
    return inv[:, None] * R * inv.conj()[None, :]


@dataclass
class StageConfig:
    """Parameters of the stage (names as in the Kotekan config)."""

    beams: list                      # [(l, m), ...]
    positions_x_m: np.ndarray
    positions_y_m: np.ndarray
    samples_per_frame: int
    half_window: int = 40            # cov_half_window
    guard: int = 1                   # cov_guard
    min_frames: int | None = None    # cov_min_frames (default half_window - guard)
    update_every: int = 1
    loading: float = 10.0
    loading_ref: str = "noise"
    antenna_order: str = "descending"

    def __post_init__(self):
        if self.antenna_order not in ("descending", "ascending"):
            raise ValueError("antenna_order must be descending or ascending")
        if self.min_frames is None:
            self.min_frames = self.half_window - self.guard
        if self.update_every < 1:
            raise ValueError("update_every must be >= 1")


@dataclass
class StageOutput:
    """Beam power and weights of one run, for the channels processed."""

    power: np.ndarray                # (2, n_frames, n_chan, n_beam): [dft, mvdr]
    n_window: np.ndarray             # (n_frames,) frames in each window
    update_frames: list = field(default_factory=list)
    weights: list = field(default_factory=list)   # per update: (n_chan, n_beam, n_ant)
    wng: list = field(default_factory=list)       # per update: (n_chan, n_beam), N ||w||^2
    failed: list = field(default_factory=list)    # (frame, channels failed) of every attempt
                                                  # with a failed channel


def run_stage(S: np.ndarray, freqs_hz, cfg: StageConfig, gains=None) -> StageOutput:
    """Run the stage on correlation sums S (n_frames, n_chan, n_ant, n_ant).

    freqs_hz holds one frequency per channel of S; gains, if given, is
    (n_chan, n_ant) for the same channels, indexed by logical antenna
    (reordered to elements with cfg.antenna_order).
    """
    S = np.asarray(S)
    n_frames, n_chan, n_ant, _ = S.shape
    freqs_hz = np.asarray(freqs_hz, dtype=float)
    if freqs_hz.shape != (n_chan,):
        raise ValueError("freqs_hz must have one value per channel")
    beams = np.asarray(cfg.beams, dtype=float).reshape(-1, 2)
    n_beam = beams.shape[0]
    if gains is not None:
        gains = np.asarray(gains, dtype=np.complex128)
        if gains.shape != (n_chan, n_ant):
            raise ValueError("gains must be (n_chan, n_ant)")
        gains = gains[:, element_to_antenna(n_ant, cfg.antenna_order)]

    def corrected(R, c):
        return R if gains is None else correct_gains(R, gains[c])

    good = (np.ones((n_chan, n_ant), bool) if gains is None
            else np.isfinite(gains) & (gains != 0))

    power = np.full((2, n_frames, n_chan, n_beam), np.nan)
    n_window = np.zeros(n_frames, dtype=int)
    out = StageOutput(power=power, n_window=n_window)

    # DFT weights and steering vectors per channel (restricted to good antennas)
    W_dft, D = [], []
    for c in range(n_chan):
        idx = np.flatnonzero(good[c])
        A = steering_vectors(beams[:, 0], beams[:, 1], freqs_hz[c],
                             np.asarray(cfg.positions_x_m)[idx],
                             np.asarray(cfg.positions_y_m)[idx])
        D.append(A)
        W_dft.append(dft_weights(A))

    W_mvdr = None                      # weights in force (n_chan, n_beam, n_ant)
    has_w = np.zeros(n_chan, dtype=bool)
    for t in range(n_frames):
        k = window_indices(t, n_frames, cfg.half_window, cfg.guard)
        n_window[t] = k.size
        is_update = (W_mvdr is None) or (t % cfg.update_every == 0)
        if is_update and k.size >= cfg.min_frames:
            Ssum = S[k].sum(axis=0) / (k.size * cfg.samples_per_frame)
            W_new = (np.zeros((n_chan, n_beam, n_ant), dtype=np.complex128) if W_mvdr is None
                     else W_mvdr.copy())
            has_new = has_w.copy()
            updated = failed = 0
            for c in range(n_chan):
                idx = np.flatnonzero(good[c])
                if idx.size == 0:
                    continue
                F = corrected(Ssum[c], c)[np.ix_(idx, idx)]
                w = mvdr_weights(F, D[c], loading=cfg.loading, loading_ref=cfg.loading_ref)
                if not np.isfinite(w).all():     # F + delta I is not positive definite
                    failed += 1                  # previous weights stay in force
                    continue
                W_new[c] = 0
                W_new[c][:, idx] = w
                has_new[c] = True
                updated += 1
            if failed:
                out.failed.append((t, failed))
            if updated or not failed:
                W_mvdr, has_w = W_new, has_new
                out.update_frames.append(t)
                out.weights.append(W_new)
                out.wng.append(n_ant_good(good)[:, None] * np.sum(np.abs(W_new) ** 2, axis=-1))
        for c in range(n_chan):
            idx = np.flatnonzero(good[c])
            if idx.size == 0:                    # no usable antenna: NaN, as the stage writes
                continue
            R = corrected(S[t, c], c)[np.ix_(idx, idx)] / cfg.samples_per_frame
            power[0, t, c] = np.real(np.einsum("bi,ij,bj->b", W_dft[c].conj(), R, W_dft[c]))
            if W_mvdr is not None and has_w[c]:
                w = W_mvdr[c][:, idx]
                power[1, t, c] = np.real(np.einsum("bi,ij,bj->b", w.conj(), R, w))
    return out


def stack_updates(outs: list, n_ant: int, dtype=np.complex128):
    """Join the updates of consecutive channel chunks (StageOutput) as the stage writes them.

    The stage writes every channel when at least one was updated, and a channel without new
    weights keeps the last ones (0 before the first). A chunk without a usable antenna in any
    channel does not decide when there is an update. Returns update_frames (list), weights
    (n_update, n_chan, n_beam, n_ant) and wng (n_update, n_chan, n_beam).

    Limit: with update_every > 1, a chunk whose first attempt fails tries again in every frame,
    but the stage waits for the next multiple of update_every once any channel has weights.
    """
    usable = [o for o in outs if o.failed or np.any(o.wng)] or outs
    frames = sorted({t for o in usable for t in o.update_frames})
    chunk_end = np.cumsum([o.power.shape[2] for o in outs])
    weights = np.zeros((len(frames), chunk_end[-1], outs[0].power.shape[3], n_ant), dtype)
    wng = np.zeros(weights.shape[:3])
    for o, end in zip(outs, chunk_end):
        chunk = slice(end - o.power.shape[2], end)
        in_force = np.searchsorted(o.update_frames, frames, side="right") - 1
        for k, i in enumerate(in_force):
            if i >= 0:
                weights[k, chunk], wng[k, chunk] = o.weights[i], o.wng[i]
    return frames, weights, wng


def n_ant_good(good: np.ndarray) -> np.ndarray:
    """Number of usable antennas per channel (WNG normalization N)."""
    return good.sum(axis=1)


def load_correlation_stack(corr_dir, num_freq: int, num_ant: int, channels=None):
    """Correlation sums of all dumps in corr_dir, (n_frames, n_chan, n_ant, n_ant).

    Uses data_io.read_astron_correlation (conjugated to R_ij = sum v_i v_j^*).
    Returns (dump indices, stack).
    """
    from .data_io import list_correlation_dumps, read_astron_correlation

    dumps = list_correlation_dumps(corr_dir)
    if not dumps:
        raise FileNotFoundError(f"no correlation dumps in {corr_dir}")
    sel = slice(None) if channels is None else np.asarray(channels, dtype=int)
    idx = sorted(dumps)
    stack = np.stack([read_astron_correlation(dumps[i], num_freq, num_ant)[sel] for i in idx])
    return idx, stack


def read_stage_power(directory, num_freq: int, num_beams: int) -> np.ndarray:
    """Beam power written by chartsMVDRBeams (mvdr_power_%07d.bin), (2, n_frames, num_freq,
    num_beams): plane 0 DFT, plane 1 MVDR (NaN before the first update)."""
    files = numbered_files(directory, "mvdr_power")
    if not files:
        raise FileNotFoundError(f"no mvdr_power_*.bin in {directory}")
    size = 2 * num_freq * num_beams
    frames = []
    for p in files:
        d = np.frombuffer(read_rawfile_payload(p), "<f4")
        if d.size != size:
            raise ValueError(f"{p}: {d.size} values, expected {size}")
        frames.append(d.reshape(2, num_freq, num_beams))
    return np.stack(frames, axis=1)


def read_stage_weights(directory, num_freq: int, num_beams: int, num_elements: int) -> dict:
    """Weights written by chartsMVDRBeams (mvdr_weights_%07d.bin, one per update).

    Returns update_frames, n_window (n_update,), weights (n_update, num_freq, num_beams,
    num_elements) complex64 and wng (n_update, num_freq, num_beams).
    """
    files = numbered_files(directory, "mvdr_weights")
    nw = num_freq * num_beams * num_elements
    out = {"update_frames": [], "n_window": [], "weights": [], "wng": []}
    for p in files:
        d = read_rawfile_payload(p)
        expected = 16 + nw * 8 + num_freq * num_beams * 4
        if len(d) != expected:
            raise ValueError(f"{p}: {len(d)} bytes, expected {expected}")
        hdr = np.frombuffer(d[:16], "<i8")
        out["update_frames"].append(int(hdr[0]))
        out["n_window"].append(int(hdr[1]))
        out["weights"].append(np.frombuffer(d[16:16 + nw * 8], "<c8")
                              .reshape(num_freq, num_beams, num_elements))
        out["wng"].append(np.frombuffer(d[16 + nw * 8:], "<f4").reshape(num_freq, num_beams))
    return {k: np.asarray(v) for k, v in out.items()}
