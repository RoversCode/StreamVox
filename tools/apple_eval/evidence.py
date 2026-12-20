"""Aggregate complete, paired TTS grids without publishing prompts, recordings or per-role identifiers.

Use a two-way cluster bootstrap. Resample speaker and sentence indices independently, preserving both
conditions, seeds and repeated calls within each cell. This describes sensitivity to the measured grid,
not perceptual equivalence or a population guarantee.
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .generate import write
from .report import stats

FIELDS = (
    "cer",
    "spoken_cer",
    "speaker",
    "role_similarity",
    "speaker_floor",
    "speaker_drift",
    "other_margin",
    "utmos",
    "audio_s",
    "rate",
    "pause_fraction",
    "tail_ms",
    "f0_median",
    "range_st",
    "jumps_st_p95",
    "hnr_db",
    "high_band_ratio",
    "flatness",
    "repeated",
    "delete3",
    "insert5",
    "duration_outlier",
    "clipped",
)


def index(rows):
    result = {}
    for row in rows:
        key = tuple(row[k] for k in ("role", "ix", "seed", "cycle"))
        if key in result or "error" in row:
            raise ValueError("Failed or duplicated trial in paired grid")
        result[key] = row
    return result


CHARACTER_RATES = (
    ("micro_cer", "chars", ("substitutions", "insertions", "deletions")),
    ("spoken_micro_cer", "spoken_chars", ("spoken_edits",)),
)


def crossed(baseline, candidate, *, draws=4000, rates=CHARACTER_RATES, fields=FIELDS):
    left, right = index(baseline), index(candidate)
    if left.keys() != right.keys() or not left:
        raise ValueError("Both conditions need the exact same trials")
    keys = sorted(left)
    groups = [sorted({k[i] for k in keys}) for i in range(4)]
    shape = tuple(len(g) for g in groups)
    if len(keys) != np.prod(shape) or any(left[k]["text"] != right[k]["text"] for k in keys):
        raise ValueError("Expected a complete matched grid of speaker, text, seed and repeated runs")
    n, m, seeds, _ = shape
    rng = np.random.default_rng(62025)
    a = rng.multinomial(n, np.full(n, 1 / n), draws)
    b = rng.multinomial(m, np.full(m, 1 / m), draws)
    weights = (a[:, :, None] * b[:, None, :]).reshape(draws, n * m).astype("d")
    out = dict(
        n=len(keys),
        grid=dict(zip(("speakers", "texts", "seeds", "cycles"), shape, strict=True)),
        method="Paired speaker × text cluster resampling. All seeds retained together.",
        draws=draws,
    )

    def values(rows, f):
        return np.array([rows[k].get(f) for k in keys], dtype="d").reshape(shape)

    def interval(numerator, denominator):
        cell = lambda x: x.sum(axis=(2, 3)).reshape(-1)
        size = weights @ cell(denominator)
        valid = size > 0
        if not np.any(valid):
            raise ValueError("No observed denominators")
        samples = (weights @ cell(numerator))[valid] / size[valid]
        return np.percentile(samples, [2.5, 97.5]).tolist()

    for field, units, edits in rates:
        count = values(left, units)
        if not np.array_equal(count, values(right, units)) or not np.isfinite(count).all() or not count.sum():
            raise ValueError("Transcript scoring is missing or uses different denominators")
        x, y = (sum(values(rows, f) for f in edits) for rows in (left, right))
        if not np.isfinite(x + y).all():
            raise ValueError("Missing transcript scores")
        out[field] = dict(
            reference=float(x.sum() / count.sum()),
            candidate=float(y.sum() / count.sum()),
            delta=float((y - x).sum() / count.sum()),
            ci95=interval(y - x, count),
        )
    for field in fields:
        x, y = values(left, field), values(right, field)
        valid = np.isfinite(x) & np.isfinite(y)
        if not np.any(valid):
            continue
        d = y - x
        row = dict(
            reference=stats(x[valid]),
            candidate=stats(y[valid]),
            delta=stats(d[valid]),
            paired_abs=stats(np.abs(d[valid])),
            ci95=interval(np.where(valid, d, 0), valid),
        )
        if seeds > 1:
            for label, z in (("reference", x), ("candidate", y)):
                zz = np.stack([abs(z[:, :, i] - z[:, :, j]) for i, j in combinations(range(seeds), 2)])
                row["within_" + label + "_seeds"] = stats(zz[np.isfinite(zz)])
        out[field] = row
    return out


def validate_policy(model, configs, control):
    """Keep strategy ablations separate from same-parameter precision evidence."""
    left, right = configs
    a, b = left["options"], right["options"]
    if control is None:
        if a != b:
            raise ValueError("Mismatched sampling controls")
        return {}
    if model != "moss-tts-nano-onnx" or control not in {"end_guard", "max_length"}:
        raise ValueError("Expected one supported MOSS control")
    if {k: v for k, v in left.items() if k != "options"} != {k: v for k, v in right.items() if k != "options"}:
        raise ValueError("Only one policy on the same checkpoint can change")
    changed = {k for k in set(a) | set(b) if (k in a) != (k in b) or a.get(k) != b.get(k)}
    if changed != {control}:
        raise ValueError("Expected exactly the declared MOSS control to change")
    return dict(control=control, reference=a.get(control), candidate=b.get(control))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--moss-control",
        choices=("end_guard", "max_length"),
        help="A single policy change on the same MOSS checkpoint. Excluded from precision comparisons.",
    )
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    data = []
    for f in (args.baseline, args.candidate):
        if not f.name.endswith("-records.json"):
            raise ValueError("Pass model-records.json generated by tools.apple_eval.report")
        data.append(
            (
                json.loads(f.with_name(f.name.removesuffix("-records.json") + "-report.json").read_bytes()),
                json.loads(f.read_bytes()),
            )
        )
    (ref, a), (test, b) = data
    cfg = [report["config"] for report, _ in data]
    if ref["model"] != test["model"] or any(cfg[0][k] != cfg[1][k] for k in ("references", "corpus")):
        raise ValueError("Mismatched model, voices, corpus or sampling controls")
    policy = validate_policy(ref["model"], cfg, args.moss_control)
    report = crossed(a, b)
    if policy:
        report["policy_change"] = policy
    if not all(key in report and report[key]["delta"]["n"] == len(a) for key in ("speaker", "utmos", "cer")):
        raise ValueError("Missing quality measurements")
    report.update(
        model=ref["model"],
        corpus=cfg[0]["corpus"],
        reference_manifest=cfg[0]["model_manifest"],
        candidate_manifest=cfg[1]["model_manifest"],
    )
    write(args.out, report)


if __name__ == "__main__":
    main()
