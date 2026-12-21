"""Local ABX sets from verified 24 kHz qwen_codec caches. No voice generation."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .blind import build, read
from .generate import digest, write
from .qwen_codec import _speech

# Different LM and text configurations don't affect this fixed-code comparison.
VARIANTS = {
    "qwen": ("Qwen3-TTS", "bf16-indexed-stream32", "fp16-stream"),
    "breeze": ("Breeze", "breeze-bf16-indexed-depth-fp32", "breeze-q8"),
}


def challenges(scores):
    if not scores or not scores[0] or any(s.keys() != scores[0].keys() for s in scores):
        raise ValueError("Incomplete codec comparison")
    out = set()
    for group in scores:
        for zone in (0, 1):
            if not all(math.isfinite(row[zone]) for row in group.values()):
                raise ValueError("Nonfinite reconstruction measurement")
            ranked = sorted(group, key=lambda k: (group[k][zone], k))
            out.update(ranked[: math.ceil(len(ranked) / 20)])
    return out


def source(files, order, samples):
    if not order or any(k not in files for k in order):
        raise ValueError("Missing or changed source recording")
    original = np.concatenate([_speech(files[k]) for k in order])
    if len(original) < samples:
        raise ValueError("Missing end of source speech")
    return original[:samples]


def attach(path, destination):
    try:
        os.link(path, destination)
    except OSError:
        shutil.copyfile(path, destination)


def prepare(cache, speech, out, seed, keys):
    import soundfile as sf

    names = [variant for key in keys for variant in VARIANTS[key][1:]]
    recordings = {digest(f): f for f in speech.glob("*.wav")}
    items = {f.stem: f for f in (cache / "official").glob("*.npz")}
    scores, meta = {}, {}
    for name in names:
        scores[name] = {}
        meta[name] = {}
        ids = set()
        for f in (cache / name).glob("*.json"):
            if f.name == "summary.json":
                continue
            row = read(f)
            meta[name][f.stem] = row
            ids.add((row["id"][0], row["id"][2]))
            scores[name][f.stem] = row["total"]["snr_db"], row["boundary"]["snr_db"]
        if scores[name].keys() != items.keys() or len(ids) != 1:
            raise ValueError("Missing or mixed run in " + name)
    focus = challenges(list(scores.values()))
    out.parent.mkdir(parents=True, exist_ok=True)
    groups = []
    for key in keys:
        title, full, partial = VARIANTS[key]
        for k, left, label in [
            ("original", "original", "上游 FP32 整句"),
            ("mixed", partial, "早期混合精度流式"),
        ]:
            groups.append(
                dict(
                    id=key + "-" + k,
                    title=title + " · " + label + "对照",
                    left=left,
                    right=full,
                    names=[label, "FP32 流式"],
                    note="上游提供同一份 16 路声码。重点组取各实现整段或分包边界信噪比最低的 5% 的并集。"
                    "参考音是实际送入编码器的波形，可能拼接多句话并截到固定长度。此处没有文本生成或随机采样。",
                )
            )
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".codec-") as td:
        folder = Path(td)
        inputs = {}
        voices = []
        for name in ["original", *names]:
            (folder / name).mkdir()
        for i, (stem, path) in enumerate(sorted(items.items())):
            sha = digest(path)
            role = f"C{i + 1:03d}"
            leaf = role + "-000-0-000"
            text = "请对照原声，留意音色、齿音、呼吸、底噪和分包边界是否平顺。"
            ref = folder / (role + ".wav")
            with np.load(path, allow_pickle=False) as data:
                y = data["ref"]
                if data["codes"].shape != (len(y) // 1920, 16) or len(y) % 1920 or not np.isfinite(y).all():
                    raise ValueError("Invalid original codes")
                sf.write(ref, source(recordings, data["sha256"].tolist(), len(y)), 24000, subtype="PCM_16")
                sf.write(folder / "original" / (leaf + ".wav"), y, 24000, subtype="PCM_16")
                if digest(folder / "original" / (leaf + ".wav")) != digest(path.with_suffix(".wav")):
                    raise ValueError("Original waveform changed")
            inputs[role] = [digest(ref), text]
            voices.append(dict(id=role, reference=str(ref), sha256=digest(ref), prompt=text))
            for name in ["original", *names]:
                new = folder / name / (leaf + ".wav")
                if name != "original":
                    row = meta[name][stem]
                    pcm = cache / name / (stem + ".wav")
                    if row["id"][1] != sha or row["wav"] != digest(pcm) or row["file"] != stem:
                        raise ValueError("Decoder and original codes do not match")
                    attach(pcm, new)
                category = "重点复核" if stem in focus else "其余片段"
                write(
                    new.with_suffix(".json"),
                    dict(
                        role=role,
                        ix=0,
                        seed=0,
                        cycle=0,
                        text=text,
                        sha256=digest(new),
                        category=category,
                        priority=stem in focus,
                    ),
                )
        for name in ["original", *names]:
            write(folder / name / "settings.json", dict(references=inputs, corpus="fixed-codes", options={}))
        data = build(folder, voices, groups, out, seed)
        return dict(pairs=len(data["pairs"]), items=len(items), priority=len(focus))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "speech", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=80929)
    parser.add_argument("--family", choices=tuple(VARIANTS), nargs="+", default=list(VARIANTS))
    args = parser.parse_args()
    print(prepare(args.cache, args.speech, args.out, args.seed, args.family))


if __name__ == "__main__":
    main()
