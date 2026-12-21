"""MOSS reference stress test. Compare outputs against independent same-speaker anchors."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .generate import digest, write
from .report import Store, read, stats, summary, summarize_delta

# A distinct recording and a short recording for each of four adult speakers.
CLIPS = {
    "SSB1630": ("0193", "0365"),
    "SSB1110": ("0091", "0217"),
    "SSB0434": ("0172", "0392"),
    "SSB0993": ("0420", "0141"),
}


def add_noise(x, snr_db):
    noise = np.random.default_rng(2026).standard_normal(len(x))
    scale = np.linalg.norm(x) / np.linalg.norm(noise) * 10 ** (-snr_db / 20)
    signal = x + noise * scale
    return signal / max(1.0, np.max(np.abs(signal)) / 0.999)


def reference_centroid(keys, exclude, vectors):
    trimmed = sorted(set(keys) - exclude)
    if len(trimmed) < 2:
        raise ValueError("Not enough independent reference clips")
    center = np.mean([vectors[k] for k in trimmed], axis=0)
    norm = float(np.linalg.norm(center))
    if not norm:
        raise ValueError("Invalid reference vectors")
    return center / norm


def prepare(out, source, balanced):
    import soundfile as sf

    out.mkdir(exist_ok=True, parents=True)
    voices = {row["id"]: row for row in read(source)}
    variants = defaultdict(list)
    clips = {}
    for path in balanced.glob("*.json"):
        row = read(path)
        if row["role"] in CLIPS:
            key = Path(row["source"]).stem
            wav = path.with_suffix(".wav")
            if digest(wav) != row["sha256"] or key in clips:
                raise ValueError(key)
            clips[key] = row, wav
    unused = {}
    for sp, (alt, short) in CLIPS.items():
        v = voices[sp]
        if digest(v["reference"]) != v["sha256"]:
            raise ValueError("First reference hash mismatch")
        ref, rate = sf.read(v["reference"])
        unused[sp] = [
            row["sha256"]
            for key, (row, _) in sorted(clips.items())
            if key.startswith(sp) and key not in {sp + alt, sp + short}
        ]
        if len(unused[sp]) != 18:
            raise ValueError("Require 18 independent anchors per speaker")
        variants["original"].append(v)
        for name, code in [("alternate", alt), ("brief", short)]:
            data, file = clips[sp + code]
            variants[name].append(
                dict(
                    v,
                    reference=str(file.resolve()),
                    prompt=data["text"] + "。",
                    duration_s=data["audio_s"],
                    source=data["source"],
                    sha256=data["sha256"],
                )
            )
        extra = variants["alternate"][-1]
        audio, sr = sf.read(extra["reference"])
        if sr != rate:
            raise ValueError("Mismatched sample rates")
        for name in ("combined", "noise20", "quiet"):
            prompt = v["prompt"]
            if name == "combined":
                signal = np.concatenate((ref, np.zeros(round(0.2 * rate)), audio))
                prompt += extra["prompt"]
            elif name == "noise20":
                signal = add_noise(ref, 20)
            else:
                signal = ref * 0.1
            dest = out / f"{sp}-{name}.wav"
            sf.write(dest, signal, rate, subtype="PCM_16")
            variants[name].append(
                dict(
                    v,
                    source=name,
                    reference=str(dest.resolve()),
                    prompt=prompt,
                    duration_s=len(signal) / rate,
                    sha256=digest(dest),
                )
            )
    for name, entries in variants.items():
        write(out / (name + ".json"), entries)
    write(out / "held-out.json", unused)
    write(out / "all.json", [row for group in variants.values() for row in group])


def evaluate(cache, anchors, folders, target):
    store = Store(cache)
    keys = read(anchors)
    enrolled = set()
    for d in folders:
        enrolled.update(k[0] for k in read(d / "settings.json")["references"].values())
    centers, clean = {}, {}
    for sp, clips in keys.items():
        if set(clips) & enrolled:
            raise ValueError("Held-out reference was also used for enrollment")
        for k in clips:
            store.open(k)
        centers[sp] = reference_centroid(clips, enrolled, store.voices)
        clean[sp] = stats(float(store.voices[k] @ reference_centroid(clips, {k}, store.voices)) for k in clips)
    output = dict(real_loo=clean, experiments={})
    base = None
    for folder in folders:
        _, rows = store.run(folder)
        records = {}
        for r in rows:
            if "error" in r or r["role"] not in centers:
                continue
            key, sp = r["sha256"], r["role"]
            center, vec = centers[sp], store.voices[key]
            r["anchor"] = float(center @ vec)
            r["anchor_margin"] = r["anchor"] - max(float(vec @ centers[s]) for s in centers if s != sp)
            records[r["case"]] = r
        if base is None:
            base = records
        if not base or set(records) != set(base):
            raise ValueError("Need identical completed cases for all reference conditions")
        changes = {}
        for key in ("anchor", "anchor_margin", "role_similarity", "utmos", "cer", "spoken_cer", "f0_median"):
            deltas = [
                (r["ix"], r[key] - base[k][key]) for k, r in records.items() if key in r and key in base[k]
            ]
            if deltas:
                changes[key] = summarize_delta(deltas)
        output["experiments"][folder.name] = dict(
            summary=summary(list(records.values())),
            changes=changes,
            anchor=stats(r["anchor"] for r in records.values()),
            by_speaker={sp: stats(r["anchor"] for r in records.values() if r["role"] == sp) for sp in centers},
        )
    write(target, output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="command", required=True)
    prepare_parser = modes.add_parser("prepare")
    for opt in ("out", "voices", "balanced"):
        prepare_parser.add_argument("--" + opt, type=Path, required=True)
    score = modes.add_parser("score")
    for opt in ("cache", "anchors", "out"):
        score.add_argument("--" + opt, type=Path, required=True)
    score.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    if args.command == "prepare":
        prepare(args.out, args.voices, args.balanced)
    else:
        evaluate(args.cache, args.anchors, args.folders, args.out)


if __name__ == "__main__":
    main()
