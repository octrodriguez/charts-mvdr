#!/usr/bin/env python3
"""Compare the beams of Kotekan's cudaDirectBeamTrackerCommand with an independent NumPy beamformer.

The reference is written from Kotekan's charts/SIGN_CONVENTION.md and from the option descriptions,
not from the C++ code: byte -> x (real = high nibble) -> v = conj(x); the tracker records i * B with
B(t, f, b) = sum_a t_a c_a(f) exp(+j k p_a . s_b) v_a(t, f). A masked input leaves before the
1/SEFD step, so its SEFD does not change the level of the others (kotekan#90; without it, only the
case inv_sefd_masked has another scale).

The window is synthetic, with a known answer: a source at S0 in channels 0-139, no source in
channels 140-167, per-input gains and noise, inputs without signal, and channels with bad gains or
bad SEFD values. Unlike a comparison of two tracker runs, this sees a mirrored beam.

  prepare  write the window, the gains and SEFD files, and one Kotekan config per case
  rest     run the hot-reload case and post new gains, SEFD files and modes to it
  compare  read the beams of every case, print the tables, write summary.txt and weights.npz;
           exit code 1 if something is not as expected

jobs/tracker_against_numpy.sh runs the three on a GPU node.
"""
import argparse
import importlib.util
import json
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import yaml

C = 299792458.0
N, F, T, ROWS = 64, 336, 1536, 672
FREQ = 300.0e6 + 0.3e6 * np.arange(F)
ACT = [0, 1, 2, 3, 4, 5, 6, 8, 9, 12, 13, 42, 43, 45, 46]        # inputs with signal; the others are zeros
HOT = [42, 43, 45, 46]                                          # three times more noise
S0 = (0.28, 0.36)
BEAMS = [S0, (-0.28, -0.36), (0.0, 0.0), (-0.28, 0.36), (0.28, -0.36), (0.15, -0.25),
         (-0.40, 0.10), (0.45, -0.05)]
SRC = 0.1                       # source variance; the noise variance of a good input is ~1
CLEAN, NOSIG = slice(0, 140), slice(140, 168)
B_GAIN, B_SEFD = slice(168, 200), slice(200, 232)
B_TINY, B_SUB, B_NONE = slice(232, 264), slice(264, 296), slice(296, 312)
MASKED = 4
JY = 1.0e5
WARN_START = "optimal inverse-SEFD SNR weighting requires"
REST = "127.0.0.1:12055"

# tracker options per case; tc: tensor core kernel, warn: a warning is expected, fail: no output expected
G, S = "gains_fmt2.npy", "sefd_full.npy"
CASES = {
    "ref_fp32": dict(tc=False),
    "inverse_fp32": dict(tc=False, gains=G, mode="inverse"),
    "inverse_wmma": dict(gains=G, mode="inverse"),
    "phase_wmma": dict(gains=G, mode="phase_only"),
    "default_wmma": dict(gains=G),
    "matched_wmma": dict(gains=G, mode="matched"),
    "inv_sefd_fp32": dict(tc=False, gains=G, mode="inverse", sefd=S),
    "inv_sefd_wmma": dict(gains=G, mode="inverse", sefd=S),
    "phase_sefd_wmma": dict(gains=G, mode="phase_only", sefd=S, warn=True),
    "matched_sefd_wmma": dict(gains=G, mode="matched", sefd=S, warn=True),
    "inv_sefd_masked": dict(tc=False, gains=G, mode="inverse", sefd="sefd_mask.npy", bad=[MASKED]),
    "phase_nonorm": dict(tc=False, gains=G, mode="phase_only", normalize=False),
    "phase_coherent": dict(tc=False, gains=G, mode="phase_only", coherent=True),
    "inv_sefd_coherent": dict(tc=False, gains=G, mode="inverse", sefd=S, coherent=True),
    "inv_sefd_narrow": dict(tc=False, gains="gains_narrow.npy", mode="inverse",
                            sefd="sefd_narrow.npy", subset=ACT),
    "inverse_fmt1": dict(tc=False, gains="gains_fmt1.npy", mode="inverse", conj=True),
    "sefd_4col_rejected": dict(tc=False, gains=G, mode="inverse", sefd="sefd_4col.npy", fail=True),
}


def positions():
    a = np.arange(N)
    return -0.6 * (a % 8), 0.6 * (a // 8)


def steering(l, m):
    """exp(+j k p.s) [F, N] for physical antennas."""
    px, py = positions()
    return np.exp(2j * np.pi * FREQ[:, None] / C * (px * l + py * m)[None, :])


def truth():
    """Per-channel voltage gains g [F, N] (v_obs = g v) and noise variances S [F, N]."""
    rng = np.random.default_rng(20261222)
    level = 8.0 * 10 ** (rng.uniform(-2.0, 2.0, N) / 10)        # power per input, LSB^2
    var = rng.uniform(0.85, 1.15, N) * np.where(np.isin(np.arange(N), HOT), 3.0, 1.0)
    x = (FREQ - FREQ[0]) / (FREQ[-1] - FREQ[0])
    S_ = var[None, :] * (1.0 + 0.2 * x[:, None] * rng.uniform(-1, 1, N)[None, :])
    amp = np.sqrt(level[None, :] / S_) * (1 + 0.1 * np.sin(2 * np.pi * 3 * x)[:, None])
    ph = rng.uniform(-np.pi, np.pi, N) - 2 * np.pi * FREQ[:, None] * rng.uniform(-15e-9, 15e-9, N)
    return amp * np.exp(1j * ph), S_


def write_frame(path, data):
    with open(path, "wb") as fh:
        fh.write(struct.pack("<I", 0))
        fh.write(np.ascontiguousarray(data).tobytes())


def read_frame(path, dtype, shape):
    raw = np.fromfile(path, np.uint8)
    head = 4 + int(raw[:4].view("<u4")[0])
    data = raw[head:].view(dtype)
    if data.size != int(np.prod(shape)):
        raise SystemExit(f"{path}: {data.size} values, expected {shape}")
    return data.reshape(shape)


def make_yaml(src, out, name, keys, frames, rest=False):
    spec = importlib.util.spec_from_file_location(
        "tracker_gains", Path(src) / "test_charts" / "sim" / "tracker_gains.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = out / name
    beams = BEAMS[:1] if rest else BEAMS
    p = mod.create_tracker_gains_yaml(d / "config.yaml", out / "window", "win", d / "beams",
                                      "beams", frames, beams, samples_per_data_set=T)
    cfg = yaml.safe_load(p.read_text())
    cmd = next(c for c in cfg["gpu"]["commands"] if c["name"] == "cudaDirectBeamTrackerCommand")
    cmd["enable_tensor_core"] = bool(keys.get("tc", True))
    if keys.get("gains"):
        cmd["gains_file"] = str(out / keys["gains"])
        cmd["gains_first_channel"] = 0
    for key, opt in (("mode", "gain_weight_mode"), ("bad", "bad_antennas"),
                     ("subset", "gains_antennas"), ("conj", "conjugate_gains"),
                     ("normalize", "normalize_weights"),
                     ("coherent", "coherent_gain_normalization")):
        if key in keys:
            cmd[opt] = keys[key]
    if keys.get("sefd"):
        cmd["sefd_weights_file"] = str(out / keys["sefd"])
    if rest:
        cfg["baseband_reader"].update(file_name="one", loop_files=True, max_repeats=300,
                                      frame_period_us=60000, end_interrupt=True)
        cfg["tracker_dump"].pop("exit_after_n_files")
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))


def cmd_prepare(a):
    out = Path(a.out).resolve()                                 # Kotekan needs absolute paths
    (out / "window").mkdir(parents=True, exist_ok=False)
    g, S_ = truth()
    a_s = np.conj(steering(*S0))                                # v = s exp(-j k p.s0)
    rng = np.random.default_rng(1222)
    cn = lambda *sh: ((rng.standard_normal(sh, np.float32) + 1j * rng.standard_normal(sh, np.float32))
                      * np.float32(np.sqrt(0.5)))
    s_all, clipped = [], 0
    for k in range(a.frames):
        s = cn(T, F) * np.float32(np.sqrt(SRC))
        s_all.append(s)
        on = s.copy()
        on[:, NOSIG] = 0
        raw = np.zeros((T, F, N), np.uint8)
        for ant in ACT:
            v = g[:, ant] * (a_s[:, ant] * on + np.sqrt(S_[:, ant]) * cn(T, F))
            x = np.conj(v)                                      # F-engine sample
            re, im = np.rint(x.real).astype(int), np.rint(x.imag).astype(int)
            clipped += int((np.abs(re) > 7).sum() + (np.abs(im) > 7).sum())
            re, im = np.clip(re, -7, 7), np.clip(im, -7, 7)
            raw[:, :, N - 1 - ant] = ((re & 15) << 4) | (im & 15)
        write_frame(out / "window" / f"win_{k:07d}.bin", raw)
        if k == 0:
            write_frame(out / "window" / "one_0000000.bin", raw)
    np.savez(out / "truth.npz", s=np.stack(s_all), g=g, S=S_)

    gf = np.zeros((ROWS, N), np.complex64)
    gf[:F, ACT] = g[:, ACT]
    gf[F:, ACT] = g[::-1, ACT]                                  # wrong rows would show up
    gf[B_GAIN, 3] = np.nan
    gf[B_GAIN, 6] = 0
    np.save(out / "gains_fmt2.npy", gf)
    np.save(out / "gains_fmt1.npy", np.conj(gf))
    np.save(out / "gains_narrow.npy", np.ascontiguousarray(gf[:, ACT]))
    sf = np.full((ROWS, N), 1.0e5, np.float64)
    sf[:F] = S_ * JY
    sf[F:] = S_[::-1] * JY
    sf[B_SEFD, 12], sf[B_SEFD, 13], sf[B_SEFD, 42], sf[B_SEFD, 43] = np.nan, 0.0, -5.0, np.inf
    sf[B_TINY, 7] = 1e-200
    sf[B_SUB, 5] = 1e-320
    sf[B_NONE] = 0.0
    np.save(out / "sefd_full.npy", sf)
    np.save(out / "sefd_narrow.npy", np.ascontiguousarray(sf[:, ACT]))
    sm = sf.copy()
    sm[:F, MASKED] = S_[:, MASKED] * JY * 1e-4
    np.save(out / "sefd_mask.npy", sm)
    np.save(out / "sefd_4col.npy", np.ascontiguousarray(sf[:, [0, 5, 32, 37]]))

    for name, keys in CASES.items():
        make_yaml(a.src, out, name, keys, a.frames)
    make_yaml(a.src, out, "rest", dict(tc=False, gains=G, mode="phase_only"), 0, rest=True)
    (out / "cases.txt").write_text("\n".join(CASES) + "\n")
    print(f"prepared {len(CASES)} cases + rest in {out}; clipped components "
          f"{clipped / (2.0 * a.frames * T * F * len(ACT)):.1e}")


def correctors(out, keys):
    """Documented corrector c [F, N]: mode, then 1/SEFD with the norm of the kept inputs preserved."""
    if not keys.get("gains"):
        return None
    g = np.load(out / keys["gains"])[:F].astype(complex)
    sub = keys.get("subset")
    if sub:
        full = np.zeros((F, N), complex)
        full[:, sub] = g
        g = full
    if keys.get("conj"):
        g = np.conj(g)
    ok = np.isfinite(g) & (np.abs(g) > 1e-12)
    g = np.where(ok, g, 1.0)
    mode = keys.get("mode", "phase_only")
    c = {"inverse": 1 / g, "phase_only": np.conj(g) / np.abs(g), "matched": np.conj(g)}[mode]
    c = np.where(ok, c, 0)
    if keys.get("sefd"):
        ok[:, keys.get("bad", [])] = False                      # masked inputs leave first
        c = np.where(ok, c, 0)
        s = np.load(out / keys["sefd"])[:F]
        if sub:
            full = np.zeros((F, N))
            full[:, sub] = s
            s = full
        with np.errstate(all="ignore"):
            w = np.where(np.isfinite(s) & (s > 0), 1.0 / s, 0.0)
        w = np.where(np.isfinite(w) & ok, w, 0.0)
        top = w.max(1, keepdims=True)
        w = np.divide(w, top, out=np.zeros_like(w), where=top > 0)
        old = (np.abs(c) ** 2 * (w > 0)).sum(1, keepdims=True)
        new = (np.abs(c) ** 2 * w ** 2).sum(1, keepdims=True)
        c = c * w * np.sqrt(np.divide(old, new, out=np.zeros_like(old), where=new > 0))
    return c


def weights(out, keys, beams):
    """Reference weights [F, N, B] and the taper: documented normalization rules."""
    c = correctors(out, keys)
    alive = np.ones(N, bool) if c is None else (np.abs(c) > 0).any(0)
    alive[keys.get("bad", [])] = False
    coh, norm = keys.get("coherent", False), keys.get("normalize", True)
    n = alive.sum()
    t = alive * ((1.0 / n if coh else 1.0 / np.sqrt(n)) if norm else 1.0)
    if c is None:
        c = np.ones((F, N), complex)
    elif norm:
        live = (np.abs(c) > 0) & alive
        base = np.abs(c) * t if keys.get("mode", "phase_only") == "matched" else t * live
        p = 1 if coh else 2
        ref, kept = (t ** p).sum(), ((base * live) ** p).sum(1)
        c = c * np.where(kept > 0, (ref / np.maximum(kept, 1e-300)) ** (1 / p), 0.0)[:, None]
    return np.stack([t * c * steering(l, m) for l, m in beams], axis=-1)


def load_iv(out, name, k):
    """i * v [F, T, len(ACT)] of a frame: x real = high nibble, v = conj(x)."""
    raw = read_frame(out / "window" / f"{name}_{k:07d}.bin", np.uint8, (T, F, N))
    raw = raw[:, :, [N - 1 - ant for ant in ACT]]
    sx = lambda q: ((q.astype(np.int16) ^ 8) - 8).astype(np.float64)
    x = sx(raw >> 4) + 1j * sx(raw & 15)
    return 1j * np.conj(x).transpose(1, 0, 2)


def ratio(num, den):
    return float(np.sqrt((np.abs(num) ** 2).sum() / max((np.abs(den) ** 2).sum(), 1e-300)))


def cmd_compare(a):
    out = Path(a.out)
    tr = np.load(out / "truth.npz")
    g, S_, s = tr["g"][:, ACT], tr["S"][:, ACT], tr["s"].astype(complex)
    frames = s.shape[0]
    iv = np.concatenate([load_iv(out, "win", k) for k in range(frames)], axis=1)   # [F, nT, A]
    s = np.concatenate(list(s), axis=0).T                                          # [F, nT]
    gram = np.einsum("fta,ftb->fab", iv.conj(), iv)
    lines, est, bad = [], {}, []

    def say(txt=""):
        print(txt)
        lines.append(txt)

    commit = (out / "kotekan_commit.txt")
    say(f"kotekan {commit.read_text().strip() if commit.exists() else '?'}; {frames} frames, "
        f"{len(BEAMS)} beams, inputs {ACT}")
    say(f"{'case':20s} {'files':>5s} {'|Y-ref|/|ref|':>13s} {'channel scale':>19s} "
        f"{'after scale':>11s} {'sum|w|^2 (0-139)':>17s} {'warn':>5s}  verdict")
    snr = {}
    for name, keys in CASES.items():
        d = out / name
        log = (d / "kotekan.log").read_text(errors="replace") if (d / "kotekan.log").exists() else ""
        files = sorted((d / "beams").glob("beams_*.bin"))
        nwarn = log.count(WARN_START)
        if keys.get("fail"):
            ok = not files and "columns: expected 64" in log
            say(f"{name:20s} {len(files):5d} {'':13s} {'':19s} {'':11s} {'':17s} {nwarn:5d}  "
                + ("REJECTED as expected" if ok else "NOT REJECTED"))
            bad += [] if ok else [name]
            continue
        if len(files) != frames:
            say(f"{name:20s} {len(files):5d}  NO OUTPUT (see {name}/kotekan.log)")
            bad.append(name)
            continue
        Y = np.concatenate([read_frame(p, "<c8", (T, F, len(BEAMS))) for p in files], axis=0)
        Y = Y.transpose(1, 0, 2).astype(complex)                                   # [F, nT, B]
        W = weights(out, keys, BEAMS)[:, ACT, :]
        R = np.matmul(iv, W)
        wg = np.linalg.solve(gram, np.matmul(iv.conj().transpose(0, 2, 1), Y))     # GPU weights
        est[name] = wg.astype(np.complex64)
        den = (np.abs(R) ** 2).sum((1, 2))
        al = np.divide((R.conj() * Y).sum((1, 2)), den, out=np.zeros(F, complex), where=den > 0)
        tol = 1e-5 if not keys.get("tc", True) else 2e-3
        r1, r2 = ratio(Y - R, R), ratio(Y - al[:, None, None] * R, Y)
        live = den > 0
        finite = bool(np.isfinite(Y).all())
        zero_ok = bool((np.abs(Y[~live]) == 0).all())
        warn_ok = (nwarn > 0) == keys.get("warn", False)
        good = finite and zero_ok and r1 < tol
        verdict = "MATCH" if good else ("SAME SHAPE, OTHER SCALE" if finite and r2 < tol else "MISMATCH")
        verdict += "" if warn_ok else (" (warning missing)" if keys.get("warn") else " (extra warning)")
        norm = (np.abs(wg[CLEAN, :, 0]) ** 2).sum(1)
        say(f"{name:20s} {len(files):5d} {r1:13.2e} {np.abs(al[live]).min():9.3g}..{np.abs(al[live]).max():<8.3g} "
            f"{r2:11.2e} {norm.min():8.3g}..{norm.max():<7.3g} {nwarn:5d}  {verdict}")
        bad += [] if good and warn_ok else [name]
        # known answer: project the beams on the injected source
        ch = np.arange(F)[CLEAN]
        q = 1.0 / 6.0
        p_s = (np.abs(s) ** 2).sum(1)
        A = np.einsum("ft,ftb->fb", s.conj(), Y) / p_s[:, None]
        var = (np.abs(Y - A[:, None, :] * s[:, :, None]) ** 2).mean(1)
        c = {"inverse": 1 / g, "phase_only": np.conj(g) / np.abs(g),
             "matched": np.conj(g)}[keys.get("mode", "phase_only")] if keys.get("gains") else np.ones_like(g)
        c = c / S_ if keys.get("sefd") else c
        if keys.get("bad"):
            c = c * ~np.isin(ACT, keys["bad"])
        sig2 = np.abs(g) ** 2 * S_ + q
        if keys.get("gains"):
            th = np.abs((c * g).sum(1)) ** 2 * SRC / (np.abs(c) ** 2 * sig2).sum(1)
            bound = SRC * (np.abs(g) ** 2 / sig2).sum(1)
            with np.errstate(all="ignore"):
                me = np.abs(A[:, 0]) ** 2 * SRC / var[:, 0]
                mir = np.abs(A[:, 1]) ** 2 / np.abs(A[:, 0]) ** 2
                nos = (np.abs(A[NOSIG, 0]) ** 2 * p_s[NOSIG] / var[NOSIG, 0]).mean()
            snr[name] = (me[ch].mean(), th[ch].mean(), bound[ch].mean(), mir[ch].mean(), nos)

    say()
    say("Known answer, channels 0-139: beam 0 on the source at (+0.28, +0.36); S/N per sample (power)")
    say(f"{'case':20s} {'measured':>9s} {'theory':>8s} {'optimum':>8s} {'loss (dB)':>9s} "
        f"{'mirror/true':>11s} {'no source':>10s}")
    for name, (me, th, bo, mir, nos) in snr.items():
        flag = "" if abs(me / th - 1) < 0.02 and mir < 0.2 and 0.4 < nos < 1.9 else "  <-- CHECK"
        bad += [name + ":snr"] if flag else []
        say(f"{name:20s} {me:9.4f} {th:8.4f} {bo:8.4f} {10 * np.log10(me / bo):9.3f} "
            f"{mir:11.4f} {nos:10.2f}{flag}")

    rest_dir = out / "rest"
    if (rest_dir / "steps.json").exists():
        steps = json.loads((rest_dir / "steps.json").read_text())
        ivr = load_iv(out, "one", 0)
        states = {"phase_only": dict(gains=G, mode="phase_only"),
                  "inverse+SEFD": dict(gains=G, mode="inverse", sefd=S),
                  "phase_only+SEFD": dict(gains=G, mode="phase_only", sefd=S)}
        refs = {k: np.matmul(ivr, weights(out, v, BEAMS[:1])[:, ACT, :]) for k, v in states.items()}
        seq, partial, size = [], 0, T * F * 8
        for p in sorted((rest_dir / "beams").glob("beams_*.bin")):
            if p.stat().st_size < 4 + size:                     # cut when Kotekan was stopped
                partial += 1
                continue
            Y = read_frame(p, "<c8", (T, F, 1)).transpose(1, 0, 2)
            res = {k: ratio(Y - R, R) for k, R in refs.items()}
            k = min(res, key=res.get)
            k = k if res[k] < 1e-5 else f"NONE ({res[k]:.1e})"
            if not seq or seq[-1][0] != k:
                seq.append([k, 0])
            seq[-1][1] += 1
        say()
        say("Hot reload over REST")
        for st in steps:
            say(f"  {st['step']:34s} -> HTTP {st['http']} {st['reply']}")
        say("  frames: " + " -> ".join(f"{k} x{n}" for k, n in seq) + f"; cut files: {partial}")
        log = (rest_dir / "kotekan.log").read_text(errors="replace")
        say(f"  warnings in the log: reload_gains {log.count('reload_gains set sefd_weights_file')}, "
            f"upload {log.count('sefd_weights_file=') - log.count('reload_gains set sefd_weights_file')}")
        want = ["phase_only", "inverse+SEFD", "phase_only+SEFD", "phase_only"]
        ok = [k for k, _ in seq] == want and [st["http"] for st in steps] == [st["expect"] for st in steps]
        say("  verdict: " + ("AS EXPECTED" if ok else f"DIFFERENT (expected {' -> '.join(want)}, "
                             f"HTTP {[st['expect'] for st in steps]})"))
        bad += [] if ok else ["rest"]
    else:
        say("REST run missing")
        bad.append("rest")
    say()
    say("TRACKER " + ("ALL AS EXPECTED" if not bad else "DIFFERENCES IN: " + ", ".join(bad)))
    np.savez_compressed(out / "weights.npz", **est)
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    return int(bool(bad))


def post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, json.load(r)


def cmd_rest(a):
    out, src = Path(a.out).resolve(), Path(a.src).resolve()
    d = out / "rest"
    sys.path.insert(0, str(src / "charts" / "scripts"))
    from solve_cal_gains import reload_kotekan_gains
    url = f"http://{REST}/direct_tracker/reload_gains"
    gains, sefd = out / G, out / S
    rel = Path(S)                                               # a path relative to the caller
    steps = [
        ("client: SEFD + inverse", 200, lambda: reload_kotekan_gains(
            url, gains, sefd_weights_file=str(sefd), gain_weight_mode="inverse")),
        ("client: SEFD + phase_only", 200, lambda: reload_kotekan_gains(
            url, gains, sefd_weights_file=str(sefd), gain_weight_mode="phase_only")),
        ("client: 4-column SEFD", 400, lambda: reload_kotekan_gains(
            url, gains, sefd_weights_file=str(out / "sefd_4col.npy"))),
        ("client: relative SEFD path", 400, lambda: reload_kotekan_gains(
            url, gains, sefd_weights_file=str(rel))),
        ("client: no SEFD argument", 200, lambda: reload_kotekan_gains(url, gains)),
        ("raw POST: sefd_weights_file ''", 200, lambda: post(
            url, {"gains_file": str(gains), "sefd_weights_file": ""})[1]),
    ]
    done = []
    with open(d / "kotekan.log", "w") as log:
        proc = subprocess.Popen([a.bin, "-c", str(d / "config.yaml"), "-b", REST], cwd=src,
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            t0 = time.monotonic()
            while True:                                         # wait until beams are written
                if len(list((d / "beams").glob("beams_*.bin"))) >= 5:
                    break
                if proc.poll() is not None or time.monotonic() - t0 > 90:
                    raise RuntimeError("Kotekan wrote no beams; see rest/kotekan.log")
                time.sleep(0.2)
            for name, expect, call in steps:
                time.sleep(1.0)
                try:
                    r = call()
                    code = 200
                    txt = {k: (Path(v).name if k.endswith("file") else v) for k, v in r.items()
                           if k in ("sefd_weights_file", "gain_weight_mode", "gains_generation")}
                except urllib.error.HTTPError as e:
                    code, txt = e.code, e.read().decode(errors="replace").strip()[-160:]
                except Exception as e:                          # noqa: BLE001
                    code, txt = 0, repr(e)
                done.append(dict(step=name, http=code, expect=expect, reply=str(txt)))
                print(f"{name}: HTTP {code} {txt}")
            time.sleep(1.0)
        finally:
            (d / "steps.json").write_text(json.dumps(done, indent=1))
            proc.terminate()
            try:
                proc.wait(20)
            except subprocess.TimeoutExpired:
                proc.kill()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("prepare", cmd_prepare), ("rest", cmd_rest), ("compare", cmd_compare)):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        p.add_argument("--out", required=True)
        if name != "compare":
            p.add_argument("--src", required=True, help="Kotekan worktree")
        if name == "prepare":
            p.add_argument("--frames", type=int, default=2)
        if name == "rest":
            p.add_argument("--bin", required=True, help="Kotekan binary")
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
