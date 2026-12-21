"""Decompose within-role variation on a balanced repeated-measures speech grid.

All roles get their own means and effects. Keep every interaction. A 'condition'
may change several components, and the fractions on this grid do not identify
causes or perceptual quality. Only aggregate statistics are exported.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

from .generate import write
from .report import read, stats


def partition(x):
    """Role × condition × text × seed × features, equal weights, squared Euclidean norm."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 5 or x.shape[1] != 2 or min(x.shape[2:4]) < 2 or not np.isfinite(x).all():
        raise ValueError("Expected two finite conditions, several texts and multiple seeds")
    names = ("role", "condition", "text", "seed")
    axes = (1, 2, 3)

    def variance(z):
        return float(np.mean(np.sum(np.square(z), axis=-1)))

    total = variance(x - np.mean(x, axis=axes, keepdims=True))
    components = {(): np.mean(x, axis=axes, keepdims=True)}
    result = {"total": total}
    for size in range(1, 4):
        for subset in combinations(axes, size):
            reduce = tuple(i for i in axes if i not in subset)
            term = np.mean(x, axis=reduce, keepdims=True)
            for indices, marginal in components.items():
                if all(i in subset for i in indices):
                    term -= marginal
            components[subset] = term
            result["_".join(names[i] for i in subset)] = variance(term)
    if not np.isclose(sum(result.values()) - total, total, atol=1.0e-12, rtol=1.0e-10):
        raise ValueError("Unbalanced variance decomposition")
    return result


def grid(a, b):
    def select(data):
        out = {}
        for r in data:
            k = (r["role"], r["ix"], r["seed"])
            if r["cycle"] != 0 or k in out or "error" in r:
                raise ValueError("Use complete single-cycle trials")
            out[k] = r
        return out

    pair = [select(a), select(b)]
    common = pair[0].keys() & pair[1].keys()
    roles, texts, seeds = [sorted({k[i] for k in common}) for i in range(3)]
    if not roles or min(len(texts), len(seeds)) < 2 or len(common) != len(roles) * len(texts) * len(seeds):
        raise ValueError("Need a balanced intersection of role, text and seed")
    if any(pair[0][k]["text"] != pair[1][k]["text"] for k in common):
        raise ValueError("Non-matching text")
    return np.asarray(
        [[[[data[(r, t, s)] for s in seeds] for t in texts] for data in pair] for r in roles], dtype=object
    )


def cosines(x):
    """Keep the matched draws separate from the seed-only perturbation and other contexts."""

    def cosine(a, b):
        return np.sum(a * b, axis=-1)

    result = {"paired": stats(cosine(x[:, 0], x[:, 1]).reshape(-1))}
    for j, name in enumerate(("reference", "candidate")):
        v = x[:, j]
        seed = np.stack([cosine(v[:, :, s], v[:, :, t]) for s, t in combinations(range(v.shape[2]), 2)])
        text = np.stack([cosine(v[:, s], v[:, t]) for s, t in combinations(range(v.shape[1]), 2)])
        result[name] = {"different_seed": stats(seed.ravel()), "different_text": stats(text.ravel())}
    return result


def compute(cache, reference, candidate):
    def get(folder):
        settings = read(folder / "settings.json")
        meta = read(cache / "reports" / (folder.name + "-report.json"))
        if settings != meta["config"]:
            raise ValueError("Stale report")
        return meta["model"], settings, read(cache / "reports" / (folder.name + "-records.json"))

    name, left, a = get(reference)
    name2, right, b = get(candidate)
    if name != name2 or any(left[k] != right[k] for k in ("corpus", "references")):
        raise ValueError("Different models, corpus or references")
    items = grid(a, b)

    def vector(r):
        key = r["sha256"]
        if len(key) != 64 or not all(v in "0123456789abcdef" for v in key):
            raise ValueError("Invalid feature key")
        with np.load(cache / "features" / (key + ".npz"), allow_pickle=False) as data:
            return np.asarray(data["voice"], dtype="d")

    vec = np.stack([vector(r) for r in items.ravel()]).reshape(*items.shape, -1)
    if not np.allclose(np.linalg.norm(vec, axis=-1), 1.0, atol=1.0e-5):
        raise ValueError("Expected unit-normalized speaker features")
    n, _, texts, seeds = items.shape
    result = {
        "model": name,
        "reference": left["model_manifest"],
        "candidate": right["model_manifest"],
        "sampling_options_equal": left["options"] == right["options"],
        "grid": [n, texts, seeds],
        "paired_n": n * texts * seeds,
        "cosine": cosines(vec),
        "embedding": partition(vec),
    }
    for key in ("speaker", "f0_median", "range_st", "utmos", "pause_fraction", "rate", "cer", "tail_ms"):
        v = np.asarray([r.get(key) for r in items.ravel()], dtype=float).reshape(items.shape)
        valid = np.isfinite(v).all(axis=(0, 1, 3))
        if key == "f0_median":
            valid &= (v > 0).all(axis=(0, 1, 3))
        if valid.sum() < 2:
            continue
        v = v[:, :, valid]
        if key == "f0_median":
            key = "pitch_st"
            v = 12 * np.log2(v)
        result[key] = {"complete_texts": int(valid.sum()), **partition(v[..., None])}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "cache"):
        parser.add_argument("--" + k, required=True, type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    result = compute(args.cache, args.reference, args.candidate)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, result)
    effect = result["embedding"]
    print(args.reference.name, args.candidate.name, result["paired_n"])
    print(
        {k: round(100 * v / effect["total"], 3) for k, v in effect.items() if k != "total" and effect["total"]}
    )
    cos = result["cosine"]
    print(
        "cosine",
        *[
            round(v["mean"], 5)
            for v in (
                cos["paired"],
                cos["reference"]["different_seed"],
                cos["candidate"]["different_seed"],
                cos["reference"]["different_text"],
                cos["candidate"]["different_text"],
            )
        ],
    )


if __name__ == "__main__":
    main()
