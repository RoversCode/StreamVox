"""Second, independent ASR pass for evaluating TTS.

Read complete local waveforms using a pinned MLX Whisper Large v3 Turbo.
Supply only the language. Never pass the target sentence as a decoding
prompt. Keep both automatic readings and disagreement for listening review.
The cached transcripts and per-case results are private evaluation data.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

from .generate import digest, write
from .metrics import normalize, edit_counts, score_transcript

MODEL = "mlx-community/whisper-large-v3-turbo"
REV = "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb"
FILES = {
    "weights.safetensors": "951ed3fc1203e6a62467abb2144a96ce7eafca8fa77e3704fdb8635ff3e7f8a6",
    "config.json": "b34fc29e4e11e0a25e812775dd67f4dd16fc2c8eb43d28ae25ff7d660ecb6379",
}


def language(text):
    return "en" if re.search("[a-zA-Z]", text) and not re.search("[\u3400-\u9fff]", text) else "zh"


def key(sha, locale):
    if locale not in ("zh", "en") or not re.fullmatch("[0-9a-f]{64}", sha):
        raise ValueError("Invalid language or recording hash")
    value = f"{REV}/{sha}/{locale}/0.4.3/greedy/independent/t2s-0.1.7"
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def inspect(target, a, b):
    first, second = (score_transcript(target, t) for t in (a, b))
    row = dict(
        chars=first["chars"],
        spoken_chars=first["spoken_chars"],
        apart=sum(edit_counts(normalize(a), normalize(b))),
    )
    for name, sc in (("primary", first), ("secondary", second)):
        row[name] = sc["insertions"] + sc["deletions"] + sc["substitutions"]
        row[name + "_spoken"] = sc["spoken_edits"]
        row[name + "_missing3"] = sc["deletions"] >= 3
        row[name + "_extra5"] = sc["insertions"] >= 5
    if language(target) == "en":

        def words(text):
            return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))

        ref = words(target)
        row.update(
            words=len(ref),
            primary_words=sum(edit_counts(ref, words(a))),
            secondary_words=sum(edit_counts(ref, words(b))),
        )
    return row


def read(path):
    return json.loads(path.read_bytes())


def transcribe(model, cache, runs, limit):
    from importlib.metadata import version
    import mlx.core as mx
    import mlx_whisper
    from opencc import OpenCC
    import soundfile
    import soxr

    if version("mlx-whisper") != "0.4.3" or version("opencc-python-reimplemented") != "0.1.7":
        raise RuntimeError("Expected mlx-whisper 0.4.3 and opencc-python-reimplemented 0.1.7")
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError("A Metal GPU is required")
    for f, sha in FILES.items():
        if digest(model / f) != sha:
            raise ValueError(f"Unexpected weight or configuration file {f}")
    converter = OpenCC("t2s")
    cache.mkdir(exist_ok=True, parents=True)
    for folder in runs:
        files = sorted(folder.glob("*.wav"))
        if not files:
            raise ValueError("No test waveforms")
        for i, path in enumerate(files[:limit], 1):
            meta = read(path.with_suffix(".json"))
            sha = digest(path)
            if sha != meta["sha256"]:
                raise ValueError("Modified recording")
            locale = language(meta["text"])
            dest = cache / (key(sha, locale) + ".json")
            if dest.is_file():
                stored = read(dest)
                if (stored["sha256"], stored["language"], stored["revision"]) != (sha, locale, REV):
                    raise ValueError("Wrong ASR record")
                continue
            wav, sr = soundfile.read(path, dtype="float32", always_2d=True)
            x = soxr.resample(wav.mean(1), sr, 16000, quality="HQ")
            result = mlx_whisper.transcribe(
                x,
                path_or_hf_repo=str(model),
                language=locale,
                fp16=True,
                condition_on_previous_text=False,
                temperature=0.0,
                verbose=None,
                task="transcribe",
            )
            raw = result["text"].strip()
            write(
                dest,
                dict(
                    sha256=sha,
                    language=locale,
                    model=MODEL,
                    revision=REV,
                    raw=raw,
                    text=converter.convert(raw) if locale == "zh" else raw,
                ),
            )
            if i <= 3 or i % 50 == 0:
                print(folder.name, i, len(files), flush=True)
        print(folder.name, "done", len(files[:limit]), flush=True)


def aggregate(rows):
    if not rows:
        raise ValueError("Empty ASR score set")

    def total(f):
        return sum(r.get(f, 0) for r in rows)

    result = dict(
        n=len(rows),
        chars=total("chars"),
        words=total("words"),
        divergence=sum(r["apart"] >= max(3, r["chars"] * 0.25) for r in rows),
    )
    for side in ("primary", "secondary"):
        result[side] = dict(
            cer=total(side) / total("chars"),
            spoken_cer=total(side + "_spoken") / total("spoken_chars"),
            wer=total(side + "_words") / total("words") if total("words") else None,
            missing3=total(side + "_missing3"),
            extra5=total(side + "_extra5"),
        )
    return result


def evaluate(cache, reports, out):
    out.mkdir(exist_ok=True, parents=True)
    for report in reports:
        data = read(report)
        rows = {}
        languages = defaultdict(list)
        for record in data:
            sha = record["sha256"]
            locale = language(record["text"])
            entry = read(cache / (key(sha, locale) + ".json"))
            if (entry["sha256"], entry["language"], entry["revision"]) != (sha, locale, REV):
                raise ValueError("Wrong cached ASR transcript")
            result = inspect(record["text"], record["transcript"], entry["text"])
            if record["case"] in rows:
                raise ValueError("Duplicate case")
            rows[record["case"]] = dict(**result, sha256=sha, independent=entry["text"])
            languages["mixed" if locale == "zh" and re.search("[a-zA-Z]", record["text"]) else locale].append(
                result
            )
        summary = dict(all=aggregate(list(rows.values())), **{k: aggregate(v) for k, v in languages.items()})
        write(out / report.name, dict(model=MODEL, revision=REV, summary=summary, rows=rows))
        print(report.name, summary["all"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--limit", type=int)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--model", type=Path, help="Transcribe folders using this local Whisper snapshot")
    choice.add_argument("--out", type=Path, help="Score both readings from existing *-records.json files")
    p.add_argument("paths", type=Path, nargs="+")
    args = p.parse_args()
    if args.model:
        transcribe(args.model, args.cache, args.paths, args.limit)
    else:
        evaluate(args.cache, args.paths, args.out)


if __name__ == "__main__":
    main()
