"""Aggregate paired ASR runs, including official MPS scores, without redistributing speech or text."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import numpy as np

from .generate import digest, write
from .metrics import edit_counts, normalize
from .report import read, stats


def units_for(text, *, words=False):
    if not words:
        return normalize(text)
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))


def error_rates(rows, *, words=False):
    clusters = defaultdict(list)
    for item in rows:
        truth = units_for(item["truth"], words=words)
        if not truth:
            raise ValueError("Empty transcript")
        before, after = [edit_counts(truth, units_for(item[key], words=words)) for key in ("before", "after")]
        clusters[item["speaker"]].append((len(truth), *before, *after))
    if not clusters:
        raise ValueError("No ASR measurements")
    all_rows = np.concatenate(list(clusters.values()))
    groups = np.asarray([np.sum(v, axis=0) for _, v in sorted(clusters.items())])
    edits = np.stack([all_rows[:, left : left + 3].sum(axis=1) for left in (1, 4)])
    counts = all_rows[:, 0]
    gap = edits[1] - edits[0]
    n = len(groups)
    weights = np.random.default_rng(317).multinomial(n, np.full(n, 1 / n), size=4000)
    d = groups[:, 4:].sum(1) - groups[:, 1:4].sum(1)
    delta = (weights @ d) / (weights @ groups[:, 0])
    report = dict(
        n=len(rows),
        speakers=n,
        units=int(counts.sum()),
        better=int((gap < 0).sum()),
        same_edits=int((gap == 0).sum()),
        worse=int((gap > 0).sum()),
        delta=float(gap.sum() / counts.sum()),
        delta_ci95=np.percentile(delta, [2.5, 97.5]).tolist(),
    )
    for i, k in enumerate(("reference", "candidate")):
        start = 3 * i + 1
        changes = all_rows[:, start : start + 3]
        report[k] = dict(
            zip(("replace", "delete", "insert"), map(int, changes.sum(axis=0)), strict=True),
            error_rate=float(edits[i].sum() / counts.sum()),
            per_clip=stats(edits[i] / counts),
            over_20_percent=int(np.sum(edits[i] / counts > 0.2)),
        )
    return report


def compare(groups):
    out = {}
    for name, group in sorted(groups.items()):
        result = out[name] = dict(
            cer=error_rates(group),
            identical=sum(x["before"] == x["after"] for x in group),
            identical_normalized=sum(normalize(x["before"]) == normalize(x["after"]) for x in group),
        )
        if all(x["truth"].isascii() for x in group):
            result["wer"] = error_rates(group, words=True)
        if "time" in group[0]:
            result["timings"] = {}
            for field in ("elapsed_ms", "encode_ms", "prefill_ms", "decode_ms", "rtf"):
                a, b = np.asarray([x["time"][field] for x in group]).T
                result["timings"][field] = dict(
                    reference=stats(a), candidate=stats(b), paired_delta=stats(b - a)
                )
            seconds = sum(x["duration"] for x in group)
            result["weighted_rtf"] = (
                np.sum([x["time"]["elapsed_ms"] for x in group], axis=0) / (1000 * seconds)
            ).tolist()
    return out


def paired(file, folders, limit=None):
    labels = {}
    for d in folders:
        for p in sorted(d.glob("*.wav")):
            m = read(p.with_suffix(".json"))
            if digest(p) != m["sha256"] or m["sha256"] in labels:
                raise ValueError("Changed or duplicate audio")
            labels[m["sha256"]] = (d.name, m)
    if limit is not None:
        if not 0 < limit <= len(labels):
            raise ValueError("Invalid ASR sample size")
        # Replay exactly the permutation used before running the timed pair.
        keys = list(labels)
        np.random.default_rng(20261220).shuffle(keys)
        labels = {k: labels[k] for k in keys[:limit]}
    data = read(file)
    groups = defaultdict(list)
    for row in data["rows"]:
        name, m = labels.pop(row["sha256"])
        if row["speaker"] != m["role"] or row["seconds"] != m["audio_s"]:
            raise ValueError("Trace metadata mismatch")
        times = {
            k: [row[side][k] for side in ("original", "native")]
            for k in ("elapsed_ms", "encode_ms", "prefill_ms", "decode_ms", "rtf")
        }
        groups[name].append(
            dict(
                speaker=row["speaker"],
                truth=m["text"],
                before=row["original"]["text"],
                after=row["native"]["text"],
                duration=m["audio_s"],
                time=times,
            )
        )
    if labels:
        raise ValueError("Not all declared recordings were tested")
    return dict(
        input_sha256=digest(file),
        gguf=data["gguf"],
        valid_tail=data.get("valid_tail", False),
        runtime=data.get("runtime", False),
        language=data.get("language"),
        backend_sampling=data.get("backend_sampling", False),
        groups=compare(groups),
    )


def official(folder):
    info = read(folder / "settings.json")
    items = [read(folder / (name + ".json")) for name in info["rows"]]
    if not items or len(set(info["rows"])) != len(items) or info["rows"] != [r["sha256"] for r in items]:
        raise ValueError("Incomplete upstream controls")
    groups = defaultdict(list)
    short = defaultdict(list)
    for r in items:
        groups[r["corpus"]].append(
            dict(speaker=r["speaker"], truth=r["text"], before=r["reference"], after=r["native"])
        )
        for length, t in r["short"].items():
            short[length].append(t)

    def summary(rows):
        return {k: stats(r[k] for r in rows) for k in rows[0]}

    result = {k: v for k, v in info.items() if k not in ("rows", "short_count")}
    result.update(
        groups=compare(groups),
        n=len(items),
        natural_stop=sum(int(r["eos"]) for r in items),
        embeddings=summary([r["hidden"] for r in items]),
        first_token=summary([r["first"] for r in items]),
        short={
            k: {a: summary([r[a] for r in values]) for a in ("normal", "exact_length")}
            for k, values in short.items()
        },
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--speech", type=Path, nargs="+")
    parser.add_argument("--paired", type=Path)
    parser.add_argument("--official", type=Path)
    parser.add_argument("--limit", type=int, help="Original paired sample size after seed 20261220")
    a = parser.parse_args()
    if bool(a.official) == bool(a.paired) or a.paired and not a.speech:
        parser.error("Choose an official result directory or a paired run with its speech folders")
    data = official(a.official) if a.official else paired(a.paired, a.speech, a.limit)
    write(a.out, data)
    for name, group in data["groups"].items():
        metric = group.get("wer", group["cer"])
        print(
            name,
            metric["n"],
            group["identical_normalized"],
            *[metric[k]["error_rate"] for k in ("reference", "candidate")],
            metric["delta_ci95"],
        )


if __name__ == "__main__":
    main()
