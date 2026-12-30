"""Online spatial filter: one matrix per coarse channel, from the correlations of the running correlator.

A beamformer with fixed weights W0 (chan, beam, ant) becomes adaptive with a matrix per coarse channel,
W = W0 @ M, the same for all the beams. For W0 = conj(d / g) (gain correction and steering, as in the static
beamformer of Kotekan) the product gives the MVDR weights with noise whitening of `adaptive.mvdr_by_input`:

    M[k, e] = r_k X[k, e],   X = (R + L mu N)^-1

R: covariance of the raw voltages in the internal version of `real_io` (conj(x x^H), x = high + i low nibble),
N: noise of each input in the same raw units, L: loading, mu: median eigenvalue of the whitened covariance.
r_k = |g_k|^2 if W0 has no noise weighting, |g_k|^2 S_k if W0 already divides by the noise S = N / |g|^2. In the
second case a channel without interference gives the identity. The phases of the gains are only in W0.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from charts_mvdr import adaptive as ad

N_INPUTS = 64
FORMAT = "charts_spatial_filter"
VERSION = 1


def has_data(R: np.ndarray) -> np.ndarray:
    """Channels (chan,) where every value is finite and every input has power."""
    R = np.asarray(R)
    return np.isfinite(R).all(axis=(1, 2)) & (np.real(np.einsum("cii->ci", R)) > 0).all(axis=1)


def fit_noise(R: np.ndarray, max_modes: int = 6, n_iter: int = 60) -> np.ndarray:
    """Noise power of each input (chan, ant) by factor analysis: R = signals of low rank + diag(noise).

    Modes: eigenvalues of the normalized covariance above 3 times the median, at least 1. Needs more than
    about 2 inputs for each mode. Channels without data (`has_data`) give NaN.
    """
    R = np.asarray(R)
    good = has_data(R)
    out = np.full(R.shape[:2], np.nan)
    if not good.any():
        return out
    R = R[good].astype(np.complex128)
    n, power = R.shape[-1], np.real(np.einsum("cii->ci", R))
    s = 1 / np.sqrt(power)
    ev = np.linalg.eigvalsh(s[:, :, None] * R * s[:, None, :])
    k = np.clip((ev > 3 * np.median(ev, axis=1, keepdims=True)).sum(axis=1), 1, min(max_modes, n - 1))
    use = np.arange(n)[None, :] >= n - k[:, None]
    psi = power.copy()
    for _ in range(n_iter):
        s = 1 / np.sqrt(psi)
        ev, U = np.linalg.eigh(s[:, :, None] * R * s[:, None, :])
        lam = np.where(use, np.clip(ev - 1, 0, None), 0)
        new = np.clip(power - psi * np.einsum("cij,cj->ci", np.abs(U) ** 2, lam), 1e-4 * power, None)
        done = np.max(np.abs(new - psi) / power) < 1e-4
        psi = new
        if done:
            break
    out[good] = psi
    return out


class NoiseTracker:
    """Noise per input from the last frames: low percentile of the fits of single frames.

    A moving source is a mode in one frame and looks like noise in a long average, so every frame is fitted
    alone. If the level of the new frame differs from the history by more than `reset_db` (median over inputs
    and channels), as after a new equalization of the digital gains, the history starts again.
    """

    def __init__(self, frames: int = 24, percentile: float = 20.0, reset_db: float = 0.5):
        if frames < 1 or not 0 <= percentile <= 100 or not reset_db > 0:
            raise ValueError(f"bad options: {frames}, {percentile}, {reset_db}")
        self.history: deque = deque(maxlen=frames)
        self.percentile, self.reset_db, self.resets = percentile, reset_db, 0

    def update(self, R: np.ndarray) -> np.ndarray:
        new = fit_noise(R)
        if self.history:
            with np.errstate(invalid="ignore", divide="ignore"):
                step = 10 * np.log10(new / self.value())
            if np.isfinite(step).any() and abs(np.nanmedian(step)) > self.reset_db:
                self.history.clear()
                self.resets += 1
        if np.isfinite(new).any():
            self.history.append(new)
        return self.value() if self.history else new

    def value(self) -> np.ndarray:
        stack = np.array(self.history)
        out = np.full(stack.shape[1:], np.nan)
        seen = np.isfinite(stack).any(axis=0)
        out[seen] = np.nanpercentile(stack[:, seen], self.percentile, axis=0)
        return out


def filter_matrices(R, noise, gain_power, base: str = "inverse", loading: float = 1.0):
    """M (chan, ant, ant) for W = W0 @ M, and the channels where it comes from the data (bool).

    R, noise: raw units; gain_power: |g|^2 (chan, ant). base: "inverse" for W0 = conj(d / g), "correction" for
    W0 = conj(d / (g S)). M has the scale that keeps the power of a clean beam near that of 1/noise weights.
    A channel without a solution gets the weights of the noise alone, or the identity if there is no noise.
    """
    if base not in ("inverse", "correction"):
        raise ValueError(f"base must be 'inverse' or 'correction', got {base!r}")
    R, noise, g2 = np.asarray(R), np.asarray(noise, dtype=float), np.asarray(gain_power, dtype=float)
    if g2.shape != noise.shape or not np.all(np.isfinite(g2) & (g2 > 0)):
        raise ValueError("gain_power needs the shape of noise and values > 0")
    n = noise.shape[1]
    row = g2 if base == "inverse" else noise                      # |g|^2 S = N
    M = np.tile(np.eye(n, dtype=np.complex128), (len(noise), 1, 1))
    known = np.isfinite(noise).all(axis=1) & (noise > 0).all(axis=1)
    M[known] = np.einsum("ci,ij->cij", (row / np.where(known[:, None], noise, 1))[known], np.eye(n))
    X = np.full(R.shape, np.nan, dtype=np.complex128)
    ok = known & has_data(R)
    if ok.any():
        X[ok] = ad.coarse_projector(R[ok], noise[ok], loading, unit_clean=False)
        # without interference R = N and mu = 1, so X = N^-1 / (1 + loading)
        X[ok] *= 1 + loading
    ok &= np.isfinite(X).all(axis=(1, 2))
    M[ok] = row[ok, :, None] * X[ok]
    return M, ok


def to_kotekan(M: np.ndarray, antennas, n_inputs: int = N_INPUTS) -> np.ndarray:
    """complex64 (chan, 64, 64) in the element order of Kotekan (raw = 63 - antenna); 0 for the other inputs."""
    raw = n_inputs - 1 - np.asarray(antennas, dtype=int)
    if np.unique(raw).size != raw.size or raw.min() < 0 or raw.max() >= n_inputs or M.shape[1:] != (raw.size,) * 2:
        raise ValueError("antennas must be different inputs of the array, one for each row of M")
    out = np.zeros((len(M), n_inputs, n_inputs), dtype=np.complex64)
    out[np.ix_(np.arange(len(M)), raw, raw)] = M
    return out


def write_filter(folder, shard: int, M: np.ndarray, info: dict) -> Path:
    """Write filter_shard<k>.npy and then its .json (sha256), each with a rename, so a reader never sees a part."""
    if M.dtype != np.complex64 or M.ndim != 3 or not np.isfinite(M).all():
        raise ValueError("need a finite complex64 (chan, ant, ant) array")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"filter_shard{shard}.npy"
    tmp = folder / f".filter_shard{shard}.tmp.npy"
    np.save(tmp, np.ascontiguousarray(M))
    digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
    text = json.dumps({"format": FORMAT, "version": VERSION, "shard": shard, "shape": list(M.shape),
                       "element_order": "kotekan_raw", "apply": "W[b, f, e] = sum_k W0[b, f, k] M[f // 32, k, e]",
                       "sha256": digest, **info}, indent=1)
    side = path.with_suffix(".json")
    tmp_side = folder / f".filter_shard{shard}.tmp.json"
    tmp_side.write_text(text)
    os.replace(tmp, path)
    os.replace(tmp_side, side)
    return path


def beam_excess(R, noise, W) -> np.ndarray:
    """Power of the beams W (chan, ant, beam) over the thermal noise of the same beams (chan, beam); same units."""
    P = np.real(np.sum(W.conj() * (R @ W), axis=1))
    T = np.sum(np.abs(W) ** 2 * noise[:, :, None], axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return P / T
