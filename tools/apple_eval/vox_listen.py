"""Local ABX with the same VoxCPM2 AudioVAE latents on both sides and the original clip as a reference."""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

from .blind import build, read
from .codec_listen import attach, challenges
from .generate import digest, write
from .vox_codec import verify_pair

GROUP = dict(
    id="vox-codec",
    title="VoxCPM2 · 48 kHz 波形解码",
    left="original",
    right="stream",
    names=["上游 FP32 整句", "原生 FP32 流式"],
    note="同一段录音经上游编码，两侧解码同一份隐变量。参考按钮播放原录音。"
    "送入模型时统一到 16 kHz，末尾补零至 160 毫秒的整倍数。"
    "重点复核包含整段或分包边界信噪比最低的 5% 的并集。"
    "本组只比较波形重建，未调用文本生成或扩散采样。",
)


def prepare(cache, speech, out, seed):
    import soundfile as sf

    summary = read(cache / "summary.json")
    records = {p.stem: read(p) for p in cache.glob("*.json") if p.name != "summary.json"}
    if (
        not records
        or len(records) != summary["n"]
        or sum(r["patches"] for r in records.values()) != summary["patches"]
    ):
        raise ValueError("Incomplete AudioVAE set")
    inputs = {}
    for folder in speech:
        for file in sorted(folder.glob("*.wav")):
            key = digest(file)
            if key not in records:
                continue
            meta = read(file.with_suffix(".json"))
            if file.is_symlink() or meta["sha256"] != key or key in inputs:
                raise ValueError("Duplicate or changed source recording")
            inputs[key] = (file, meta["text"])
    if inputs.keys() != records.keys():
        raise ValueError("Missing AudioVAE recordings")

    scores = {}
    for key, r in records.items():
        if r["setup"] != summary["setup"] or r["sha256"] != key or r["patches"] < 1:
            raise ValueError("Different source or codec")
        verify_pair(cache, key, r.get("audio", {}))
        for side in ("original", "stream"):
            audio = sf.info(cache / side / (key + ".wav"))
            if (
                audio.channels != 1
                or audio.samplerate != 48000
                or audio.subtype != "PCM_16"
                or audio.frames != r["patches"] * 7680
            ):
                raise ValueError("Incorrect reconstruction shape")
        whole = r["total"]["snr_db"]
        scores[key] = whole, r.get("boundary", r["total"])["snr_db"]
    focus = challenges([scores])

    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".vox-listen-") as staging:
        root = Path(staging)
        sides = [root / name for name in ("original", "stream")]
        for folder in sides:
            folder.mkdir()
        voices, refs = [], {}
        for i, (key, (path, text)) in enumerate(sorted(inputs.items())):
            role = f"clip{i + 1:03d}"
            voices.append(dict(id=role, reference=str(path), sha256=key, prompt=text))
            refs[role] = [key, text]
            for side in sides:
                file = side / f"{role}-000-0-000.wav"
                attach(cache / side.name / (key + ".wav"), file)
                write(
                    file.with_suffix(".json"),
                    dict(
                        role=role,
                        ix=0,
                        seed=0,
                        cycle=0,
                        text=text,
                        sha256=records[key]["audio"][side.name],
                        priority=key in focus,
                        category="重点复核" if key in focus else "其余片段",
                    ),
                )
        for folder in sides:
            write(folder / "settings.json", dict(references=refs, corpus="fixed-vox-latents", options={}))
        result = build(root, voices, [GROUP], out, seed)
    return dict(pairs=len(result["pairs"]), priority=len(focus))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--speech", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=81391)
    args = p.parse_args()
    print(prepare(args.cache, args.speech, args.out, args.seed))


if __name__ == "__main__":
    main()
