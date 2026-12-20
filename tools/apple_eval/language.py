"""Paired English WER from two independent ASR systems, by text and prompt language.

Only explicitly designated review phrases are split from the unseen phrases.
Keep all seeds together in each speaker/text cell. Nothing in this analysis
attributes a speech recognition error to synthesis without listening.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
from itertools import combinations
import numpy as np

from .cross_asr import REV, inspect, language
from .evidence import crossed, index
from .generate import write
from .report import read

RATES = (("primary_wer", "words", ("primary_words",)), ("secondary_wer", "words", ("secondary_words",)))


def paired_languages(before, after, left, right, references):
    def load(source, transcriptions):
        raw = transcriptions["rows"]
        if (
            transcriptions["revision"] != REV
            or set(raw) != {r["case"] for r in source}
            or len(raw) != len(source)
        ):
            raise ValueError("Missing or incompatible independent transcriptions")
        result = []
        for r in source:
            score = raw[r["case"]]
            if "error" in r or score["sha256"] != r["sha256"]:
                raise ValueError("Wrong waveform or failed recording")
            if language(r["text"]) != "en":
                continue
            if score["words"] <= 0:
                raise ValueError("Missing English word count")
            result.append(dict(r, **{k: score[k] for k in ("words", "primary_words", "secondary_words")}))
        return index(result)

    a, b = load(before, left), load(after, right)
    if a.keys() != b.keys() or any(a[k]["category"] != b[k]["category"] for k in a):
        raise ValueError("Mismatched language panel")
    review = any(r["category"] == "英文复核" for r in a.values())
    groups = defaultdict(list)
    for key, r in a.items():
        groups["all"].append(key)
        if review:
            groups["repeat_texts" if r["category"] == "英文复核" else "new_texts"].append(key)
        groups[language(references[r["role"]][1]) + "_prompt"].append(key)
    data = {}
    for name, keys in groups.items():
        row = crossed([a[k] for k in keys], [b[k] for k in keys], rates=RATES, fields=())
        for tag, _, (metric,) in RATES:
            old = np.array([a[k][metric] for k in keys])
            new = np.array([b[k][metric] for k in keys])
            count = sum(a[k]["words"] for k in keys)
            row[tag].update(
                words=count,
                reference_edits=int(old.sum()),
                candidate_edits=int(new.sum()),
                better=int(np.sum(new < old)),
                worse=int(np.sum(new > old)),
                same=int(np.sum(new == old)),
                paired_absolute_change=float(np.abs(new - old).sum() / count),
            )
            for label, src in (("reference", a), ("candidate", b)):
                cells = defaultdict(list)
                for k in keys:
                    cells[(k[0], k[1], k[3])].append(src[k])
                pairs = [pair for cell in cells.values() for pair in combinations(cell, 2)]
                if pairs:
                    row[tag][label + "_seed_difference"] = sum(
                        abs(x[metric] - y[metric]) for x, y in pairs
                    ) / sum(x["words"] for x, y in pairs)
        data[name] = row
    return data


def force_reader(records, evaluated, folder):
    """Re-score only the first reader, keeping the automatic measurements available."""
    if read(folder / "recognizer.json")["language"] != "English":
        raise ValueError("Use the separate English-only recognizer output")
    rows = dict(evaluated["rows"])
    for r in records:
        if language(r["text"]) != "en":
            continue
        sha = r["sha256"]
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid English recording SHA-256")
        transcript = read(folder / (sha + ".json"))
        if transcript["sha256"] != sha:
            raise ValueError("Wrong language-constrained waveform")
        score = inspect(r["text"], transcript["text"], "")
        case = r["case"]
        if rows[case]["words"] != score["words"]:
            raise ValueError("Mismatched English word count")
        rows[case] = dict(rows[case], primary_words=score["primary_words"])
    return dict(evaluated, rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--english-only", type=Path, help="Separate English-constrained Qwen3-ASR cache")
    p.add_argument("reference")
    p.add_argument("candidate")
    args = p.parse_args()
    labels = [args.reference, args.candidate]
    reports = [read(args.cache / "reports" / (k + "-report.json")) for k in labels]
    cfg = [x["config"] for x in reports]
    if reports[0]["model"] != reports[1]["model"] or any(
        cfg[0][f] != cfg[1][f] for f in ("references", "options", "corpus")
    ):
        raise ValueError("Mismatched reference or sampling settings")
    sources = [
        read(args.cache / sub / (k + "-records.json")) for sub in ("reports", "alternative") for k in labels
    ]
    if args.english_only:
        known = read(args.english_only / "recognizer.json")
        auto = read(args.cache / "asr" / "recognizer.json")
        if auto["language"] != "auto" or dict(auto, language="English") != known:
            raise ValueError("Both recognizer runs must use the same weight files and backends")
        for i in range(2):
            sources[i + 2] = force_reader(sources[i], sources[i + 2], args.english_only)
    out = paired_languages(*sources, cfg[0]["references"])
    write(
        args.out,
        dict(
            model=reports[0]["model"],
            manifests=[x["model_manifest"] for x in cfg],
            corpus=cfg[0]["corpus"],
            revision=REV,
            primary_language="English" if args.english_only else "auto",
            groups=out,
        ),
    )
    for k, r in out.items():
        print(k, r["n"], *[round(r[metric]["delta"], 5) for metric, _, _ in RATES])


if __name__ == "__main__":
    main()
