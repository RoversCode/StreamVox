"""Measure ASR language sensitivity without treating the better transcript as ground truth.

Run a fixed recognizer twice. Pass only the language on the second run.
Mixed Latin/Han slices are spelling diagnostics, not independent sentences.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re

from .cross_asr import REV, key as whisper_key, language
from .evidence import crossed, index
from .generate import write
from .metrics import edit_counts, normalize
from .report import read

HAN = re.compile(r"[\u3400-\u9fff]")
LATIN = re.compile(r"[A-Za-z]")
RATES = (
    ("automatic", "chars", ("auto_edits",)),
    ("chinese", "chars", ("zh_edits",)),
    ("auto_han", "han_chars", ("auto_han_edits",)),
    ("chinese_han", "han_chars", ("zh_han_edits",)),
)
MIXED = (
    ("auto_latin", "latin_chars", ("auto_latin_edits",)),
    ("chinese_latin", "latin_chars", ("zh_latin_edits",)),
)


def diagnostic(row, cache, whisper=False):
    sha = row["sha256"]
    if not re.fullmatch("[a-f0-9]{64}", sha):
        raise ValueError("Invalid recording digest")
    sample = dict(row)
    expected = normalize(row["text"])
    readers = [("asr", "auto", sha), ("asr-zh", "zh", sha)]
    if whisper:
        readers.append(("whisper", "whisper", whisper_key(sha, "zh")))
    for folder, label, name in readers:
        record = read(cache / folder / (name + ".json"))
        if label == "whisper" and (record["language"] != "zh" or record["revision"] != REV):
            raise ValueError("Mismatched independent reader")
        if record["sha256"] != sha:
            raise ValueError("Waveform digest mismatch")
        observed = normalize(record["text"])
        sample["chars"] = len(expected)
        sample[label + "_edits"] = sum(edit_counts(expected, observed))
        for alphabet, regex in (("han", HAN), ("latin", LATIN)):
            target = regex.findall(expected)
            sample[alphabet + "_chars"] = len(target)
            sample[f"{label}_{alphabet}_edits"] = sum(edit_counts(target, regex.findall(observed)))
    return sample


def compare(cache, names, subset=None, whisper=False):
    auto = read(cache / "asr" / "recognizer.json")
    if auto["language"] != "auto" or dict(auto, language="Chinese") != read(
        cache / "asr-zh" / "recognizer.json"
    ):
        raise ValueError("Expected the same recognizer with and without a Chinese language hint")
    root = cache / "reports"
    a, b = [read(root / (k + "-report.json")) for k in names]
    if a["model"] != b["model"] or any(
        a["config"][k] != b["config"][k] for k in ("options", "references", "corpus")
    ):
        raise ValueError("Mismatched conditions")

    def load(name):
        rows = read(root / (name + "-records.json"))
        if subset is not None:
            if not subset or not set(subset).issubset(r["ix"] for r in rows):
                raise ValueError("Missing comparison subset")
            rows = [r for r in rows if r["ix"] in subset]
        return index([diagnostic(r, cache, whisper) for r in rows if HAN.search(r["text"])])

    x, y = map(load, names)
    if not x or x.keys() != y.keys():
        raise ValueError("Mismatched Mandarin observations")
    groups = {}
    mixed = [k for k in x if x[k]["latin_chars"]]
    refs = a["config"]["references"]
    for label, keys in (
        ("all", list(x)),
        ("mixed", mixed),
        ("mixed_zh_prompt", [k for k in mixed if language(refs[k[0]][1]) == "zh"]),
        ("mixed_en_prompt", [k for k in mixed if language(refs[k[0]][1]) == "en"]),
        ("without_latin", [k for k in x if not x[k]["latin_chars"]]),
    ):
        if not keys:
            continue
        rates = RATES + MIXED if label.startswith("mixed") else RATES
        if whisper:
            rates += (
                ("whisper", "chars", ("whisper_edits",)),
                ("whisper_han", "han_chars", ("whisper_han_edits",)),
            )
            if label.startswith("mixed"):
                rates += (("whisper_latin", "latin_chars", ("whisper_latin_edits",)),)
        group = crossed([x[k] for k in keys], [y[k] for k in keys], rates=rates, fields=())
        for name, units, (metric,) in rates:
            group[name].update(
                chars=sum(x[k][units] for k in keys),
                max_edits=[max(r[k][metric] for k in keys) for r in (x, y)],
                reference_edits=sum(x[k][metric] for k in keys),
                candidate_edits=sum(y[k][metric] for k in keys),
                worse=sum(y[k][metric] > x[k][metric] for k in keys),
                better=sum(y[k][metric] < x[k][metric] for k in keys),
            )
        groups[label] = group
    return dict(
        model=a["model"],
        corpus=a["config"]["corpus"],
        manifests=[r["config"]["model_manifest"] for r in (a, b)],
        recognizer=auto,
        whisper_revision=REV if whisper else None,
        groups=groups,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sentences", type=lambda s: [int(x) for x in s.split(",")])
    parser.add_argument("--with-whisper", action="store_true")
    parser.add_argument("runs", nargs=2)
    args = parser.parse_args()
    data = compare(args.cache, args.runs, args.sentences, args.with_whisper)
    write(args.out, data)
    for label, r in data["groups"].items():
        print(label, r["n"], r["automatic"]["delta"], r["chinese"]["delta"])


if __name__ == "__main__":
    main()
