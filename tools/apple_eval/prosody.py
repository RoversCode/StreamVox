"""Paired time-aligned speech metrics and within-precision seed controls.

Constrained dynamic time warping uses spectral shape only. Pitch, voicing
and energy are held out of the matching cost. Report timing displacement
too, since time warping can hide changes in expression and missing words.
Values are descriptive diagnostics. There is no universal threshold for
an audible change or for correct lexical tone.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.fft import dct
from scipy.spatial.distance import cdist

from .generate import digest, write
from .metrics import audio16
from .report import read, stats


def align(x, y):
    x, y = map(np.asarray, (x, y))
    if (
        x.ndim != 2
        or y.ndim != 2
        or x.shape[1] != y.shape[1]
        or any(not a.size or not np.isfinite(a).all() for a in (x, y))
    ):
        raise ValueError("Expected two nonempty feature matrices of the same width")
    n, m = len(x), len(y)
    if min(n, m) == 1:
        return np.minimum(np.arange(max(n, m)), n - 1), np.minimum(np.arange(max(n, m)), m - 1)
    # Keep a scaled diagonal band. The rolling cost row and a byte per
    # reachable cell permit backtracking without a full float distance table.
    half = max(3, int(np.ceil(0.15 * m)), int(np.ceil((m - 1) / (n - 1))))
    width = min(m, 2 * half + 1)
    prev = np.full(m + 1, np.inf)
    prev[0] = 0.0
    start = np.empty(n, np.int32)
    track = np.empty((n, width), np.uint8)
    penalty = 0.12
    for i in range(n):
        center = round(i * (m - 1) / (n - 1))
        lo = max(0, center - half)
        hi = min(m, center + half + 1)
        start[i] = lo
        cost = cdist(x[i : i + 1], y[lo:hi], "euclidean")[0] / np.sqrt(x.shape[1])
        diag = prev[lo:hi]
        up = prev[lo + 1 : hi + 1] + penalty
        entry = np.minimum(diag, up)
        # A run of horizontal moves is a prefix sum of costs and penalties.
        # Minimize over every possible entry into the current row in one pass.
        sums = np.cumsum(cost + penalty)
        path = sums + np.minimum.accumulate(entry + cost - sums)
        left = np.r_[np.inf, path[:-1] + penalty]
        track[i, : hi - lo] = np.where(left < entry, 2, up < diag)
        prev.fill(np.inf)
        prev[lo + 1 : hi + 1] = path
    if not np.isfinite(prev[-1]):
        raise ValueError("Cannot align the speech segments")
    i, j = n - 1, m - 1
    path = []
    while i >= 0 and j >= 0:
        path.append((i, j))
        step = int(track[i, j - start[i]])
        if step != 2:
            i -= 1
        if step != 1:
            j -= 1
    if path[-1] != (0, 0):
        raise ValueError("Incomplete alignment")
    return tuple(np.array(path[::-1], dtype=np.int64).T)


def describe(audio, pitch):
    """20 ms hop, 64 log Mel bands, cepstra 1..20. Discard overall log level."""
    from streamvox.utils.mel import MelExtractor

    mel = MelExtractor(sr=16000, n_fft=512, hop_length=320, n_mels=64, fmin=40.0, fmax=7800.0)
    samples = np.ascontiguousarray(audio, dtype=np.float32)
    if samples.ndim != 1 or len(samples) < 512 or not len(pitch):
        raise ValueError("Too little speech to match")
    spec = mel.extract(samples)
    shape = dct(spec, axis=-1, norm="ortho")[:, 1:21]
    level = samples[: len(spec) * 320].reshape(len(spec), 320)
    level = 10 * np.log10(np.maximum(np.mean(level**2, axis=1), 1.0e-12))
    # Both the Praat analysis grid and the FFT hop are centered on the clip.
    t = (np.arange(len(spec)) + 0.5) * 0.02
    t0 = (len(samples) / 16000.0 - (len(pitch) - 1) * 0.01) * 0.5
    grid = np.clip(np.rint((t - t0) * 100).astype(int), 0, len(pitch) - 1)
    return shape, np.asarray(pitch)[grid], level


def compare(x, y):
    a, u, e = x
    b, v, f = y
    if not (len(a) == len(u) == len(e) and len(b) == len(v) == len(f)):
        raise ValueError("Inconsistent prosody features")
    i, j = align(a, b)
    u, v = u[i].astype(float), v[j].astype(float)
    e, f = e[i].astype(float), f[j].astype(float)
    both = (u > 0) & (v > 0)
    mismatch = (u > 0) != (v > 0)
    gross = both & (np.abs(u - v) > 0.2 * u)
    shift = np.abs((i + 0.5) / len(a) - (j + 0.5) / len(b))
    out = dict(
        steps=len(i),
        cepstral_rmse=float(np.sqrt(np.mean((a[i] - b[j]) ** 2))),
        shift_p95=float(np.percentile(shift, 95)),
        voicing_disagreement=float(mismatch.mean()),
        f0_frame_error=float((gross | mismatch).mean()),
        rms_change_db=float(np.median(f - e)),
    )

    def correlate(k, p, q):
        if len(p) > 2 and min(p.std(), q.std()) > 1.0e-6:
            out[k] = float(np.corrcoef(p, q)[0, 1])

    correlate("energy_r", np.maximum(e, -70), np.maximum(f, -70))
    if both.sum() >= 8:
        px, py = 12 * np.log2(u[both]), 12 * np.log2(v[both])
        out["gross_pitch_error"] = float(gross.sum() / both.sum())
        out["pitch_mae_st"] = float(np.abs(px - py).mean())
        out["pitch_bias_st"] = float(np.median(py - px))
        correlate("pitch_r", px, py)
        # Compare rising/falling direction over four aligned steps. Exclude
        # unvoiced gaps, flat fragments and stretched repeats of a single frame.
        allowed = np.lib.stride_tricks.sliding_window_view(both, 5).all(1)
        allowed &= (i[4:] > i[:-4]) & (j[4:] > j[:-4])
        xdiff = 12 * np.log2(np.maximum(u[4:], 1) / np.maximum(u[:-4], 1))
        ydiff = 12 * np.log2(np.maximum(v[4:], 1) / np.maximum(v[:-4], 1))
        changed = allowed & (np.abs(xdiff) >= 0.75) & (np.abs(ydiff) >= 0.75)
        if changed.sum() >= 4:
            out["opposite_pitch_motion"] = float(np.mean(xdiff[changed] * ydiff[changed] < 0))
    return out


def summarize(values):
    return {name: stats([row.get(name) for row in values]) for name in sorted(set().union(*values))}


def run(a, b, cache, out):
    cfg1, cfg2 = [read(r / "settings.json") for r in (a, b)]
    if any(cfg1[k] != cfg2[k] for k in ("corpus", "references")):
        raise ValueError("Mismatched corpus or reference")

    def records(path):
        report = cache / "reports" / (path.name + "-report.json")
        meta = read(report)
        if meta["config"] != read(path / "settings.json"):
            raise ValueError("Stale report")
        result = {}
        for row in read(cache / "reports" / (path.name + "-records.json")):
            key = (row["role"], row["ix"], row["cycle"], row["seed"])
            if key in result or "error" in row:
                raise ValueError("Failed or duplicated trial")
            result[key] = (path, row)
        return meta["model"], result

    model, left = records(a)
    test, right = records(b)
    keys = sorted(left.keys() & right.keys())
    if not keys or test != model:
        raise ValueError("No paired inputs")

    @lru_cache(maxsize=64)
    def features(folder, case, sha):
        wav = folder / (case + ".wav")
        if not wav.resolve().is_relative_to(folder.resolve()) or digest(wav) != sha:
            raise ValueError("Recording changed")
        with np.load(cache / "features" / (sha + ".npz"), allow_pickle=False) as saved:
            return describe(audio16(wav)[-1], saved["pitch"])

    def get(item):
        root, row = item
        return features(root, row["case"], row["sha256"])

    outputs = defaultdict(list)
    groups = defaultdict(list)
    for key in keys:
        groups[key[:-1]].append(key)
    for group in groups.values():
        for key in group:
            outputs["paired"].append(compare(get(left[key]), get(right[key])))
        for p, q in combinations(group, 2):
            for name, rows in (("reference_seeds", left), ("candidate_seeds", right)):
                outputs[name].append(compare(get(rows[p]), get(rows[q])))
    result = dict(
        model=model,
        n=len(keys),
        baseline=cfg1["model_manifest"],
        candidate=cfg2["model_manifest"],
        options_equal=cfg1["options"] == cfg2["options"],
        corpus=cfg1["corpus"],
        **{k: summarize(v) for k, v in outputs.items()},
    )
    out.parent.mkdir(exist_ok=True, parents=True)
    write(out, result)
    for k in outputs:
        print(k, len(outputs[k]), {n: round(stat["mean"], 4) for n, stat in result[k].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    run(args.reference, args.candidate, args.cache, args.out)


if __name__ == "__main__":
    main()
