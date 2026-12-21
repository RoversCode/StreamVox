"""Build a private, offline review of the recordings behind the ASR measurements.

The output includes reference recordings, transcripts and model responses.
Keep it on the evaluation machine. Publish only the aggregate from recognition.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import wave

from .generate import digest
from .metrics import edit_counts
from .recognition import error_rates, units_for
from .report import read, stats

PROFILES = {
    "asr-balanced": ("普通话", "Chinese", "AISHELL-3", "原始窗口与原生窗口，指定中文"),
    "asr-librispeech": ("英语", None, "LibriSpeech", "原始窗口与原生窗口，自动语种"),
    "asr-short-zh": ("短应答", "Chinese", "AISHELL-3", "完整的一至三个字，指定中文。两端都使用原生权重"),
}


def review_panel(file, folder):
    """Validate a paired recording collection and return the review data and source paths."""
    if folder.name not in PROFILES:
        raise ValueError("Unknown evaluation collection")
    name, language, source, method = PROFILES[folder.name]
    short = folder.name == "asr-short-zh"
    words = folder.name == "asr-librispeech"
    data = read(file)
    if data["language"] != language or (not short and data.get("runtime") is not True):
        raise ValueError("Unexpected language or framing")
    speech = {}
    for path in sorted(folder.glob("*.wav")):
        meta = read(path.with_suffix(".json"))
        key = meta["sha256"]
        if path.is_symlink() or digest(path) != key or key in speech:
            raise ValueError("Changed or duplicate stimulus")
        with wave.open(str(path), "rb") as signal:
            length = signal.getnframes() / signal.getframerate()
        if abs(length - meta["audio_s"]) > 0.001:
            raise ValueError("Incorrect audio duration")
        speech[key] = (path, meta)
    items = []
    paired = []
    assets = {}
    for record in data["rows"]:
        if short and record.get("corpus") == "no-speech" and record["sha256"] is None:
            continue
        key = record["sha256"]
        if key not in speech:
            raise ValueError("Duplicate or unknown measurement")
        path, meta = speech.pop(key)
        truth = meta["text"]
        if short:
            if (
                record["case"] != "complete"
                or record["corpus"] != folder.name
                or record["truth"] != truth
                or len(truth) > 3
                or abs(record["samples"] / 16000 - meta["audio_s"]) > 0.001
            ):
                raise ValueError("Expected the uncut short speech panel")
            sides = [record["measurements"][k] for k in ("fixed", "runtime")]
        else:
            if record["seconds"] != meta["audio_s"] or record["speaker"] != meta["role"]:
                raise ValueError("Wrong length or speaker")
            sides = [record[k] for k in ("original", "native")]
        delay = [r["elapsed_ms"] for r in sides]
        if not all(math.isfinite(v) and v > 0 for v in delay):
            raise ValueError("Invalid elapsed time")
        text = [r["text"] for r in sides]
        expected = units_for(truth, words=words)
        changes = [list(edit_counts(expected, units_for(t, words=words))) for t in text]
        paired.append(dict(speaker=meta["role"], truth=truth, before=text[0], after=text[1]))
        assets[key] = path
        items.append(
            dict(
                audio=f"audio/{key}.wav",
                seconds=meta["audio_s"],
                truth=truth,
                texts=text,
                units=len(expected),
                changes=changes,
                delay=delay,
            )
        )
    if speech or not items:
        raise ValueError("Incomplete evaluation")
    totals = error_rates(paired, words=words)
    latencies = [stats([x["delay"][j] for x in items]) for j in (0, 1)]
    return (
        dict(
            name=name,
            source=source,
            method=method,
            metric="WER" if words else "CER",
            quality=totals,
            latencies=latencies,
            rows=items,
            trace=digest(file),
        ),
        assets,
    )


def build(inputs, out):
    panels = []
    sources = {}
    for file, folder in inputs:
        row, files = review_panel(file, folder)
        if row["name"] in [r["name"] for r in panels] or sources.keys() & files.keys():
            raise ValueError("Overlapping evaluation collections")
        panels.append(row)
        sources.update(files)
    if not panels:
        raise ValueError("Need at least one evaluation")
    payload = json.dumps(panels, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("asr_review.html").read_text(encoding="utf-8")
    page = template.replace("__READINGS__", payload.replace("<", "\\u003c"))
    if any(p.is_symlink() for p in (out, out / "audio", out / "index.html")):
        raise ValueError("Use a separate local review folder")
    target = out / "audio"
    target.mkdir(parents=True, exist_ok=True)
    for key, source in sources.items():
        dest = target / (key + ".wav")
        if not dest.exists() and not dest.is_symlink():
            shutil.copyfile(source, dest)
        if dest.is_symlink() or digest(dest) != key:
            raise ValueError("Review audio failed verification")
    (out / "index.html").write_text(page, encoding="utf-8")
    return panels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panel", type=Path, required=True, nargs=2, action="append", metavar=("TRACE", "SPEECH"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    panels = build(args.panel, args.out)
    for group in panels:
        print(group["name"], group["quality"]["n"], group["metric"])
    print(args.out / "index.html")


if __name__ == "__main__":
    main()
