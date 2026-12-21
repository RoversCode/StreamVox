"""Fixed-code reconstruction against Qwen's official FP32 decoder on MPS.

Use the tokenizer_12hz directory from QwenLM/Qwen3-TTS at
022e286b98fbec7e1e916cb940cdf532cd9f488e and transformers 4.57.2.
No network access, arbitrary hub loading or runtime model conversion.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import types

import numpy as np
from .generate import digest, write


def _reference(code, weights):
    from safetensors.torch import load_file

    pins = [
        (
            "configuration_qwen3_tts_tokenizer_v2",
            "9e30c24394b00cb0366d7da3482b7436468acc1cd3da1a6fe614a1d34653a5e3",
        ),
        ("modeling_qwen3_tts_tokenizer_v2", "844e8dd8c0182ef9c6463c874631c22ef3c5a4fd1899dd657016164cc5379628"),
    ]
    if digest(
        weights / "model.safetensors"
    ) != "836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258" or (
        digest(weights / "config.json") != "ee65bb901c876664ab8707c487157aa1a6ee57c65969b28fb5ec9dc211e68167"
    ):
        raise ValueError("Wrong Qwen speech tokenizer files")
    pkg = types.ModuleType("_qwen_codec_reference")
    pkg.__path__ = []
    sys.modules[pkg.__name__] = pkg
    for name, sha in pins:
        data = code / (name + ".py")
        if digest(data) != sha:
            raise ValueError(f"Wrong Qwen codec implementation {data.name}")
        fullname = pkg.__name__ + "." + name
        module = types.ModuleType(fullname)
        module.__file__ = str(data)
        module.__package__ = pkg.__name__
        sys.modules[fullname] = module
        exec(compile(data.read_bytes(), str(data), "exec"), module.__dict__)
    config = module.Qwen3TTSTokenizerV2Config(**json.loads((weights / "config.json").read_bytes()))
    config._attn_implementation = "eager"
    model = module.Qwen3TTSTokenizerV2Model(config)
    model.load_state_dict(load_file(str(weights / "model.safetensors")), strict=True, assign=True)
    return model.eval().to("mps")


def _speech(p):
    import soundfile as sf
    from scipy.signal import resample_poly
    import math

    y, sr = sf.read(p, dtype="float32", always_2d=True)
    g = math.gcd(sr, 24000)
    return resample_poly(y.mean(axis=1), 24000 // g, sr // g)


def original(args):
    import torch
    import soundfile as sf

    groups = defaultdict(list)
    for p in sorted(args.speech.glob("*.wav")):
        record = json.loads(p.with_suffix(".json").read_bytes())
        if digest(p) != record["sha256"]:
            raise ValueError("Speech recording changed")
        groups[record["role"]].append(p)
    model = _reference(args.code, args.weights)
    target = args.cache / "official"
    target.mkdir(parents=True, exist_ok=True)
    items = sorted((p, group, i) for group in groups.values() for i, p in enumerate(group))
    with torch.inference_mode():
        for index, (p, group, i) in enumerate(items[: args.limit]):
            dest = target / (p.stem + ".npz")
            if dest.is_file():
                continue
            paths = []
            clips = []
            total = 0
            while total < args.frames * 1920:
                src = group[(i + len(paths)) % len(group)]
                clip = _speech(src)
                if not clip.size:
                    raise ValueError("Empty recording")
                clips.append(clip)
                paths.append(digest(src))
                total += len(clip)
            x = torch.from_numpy(np.concatenate(clips)[: args.frames * 1920]).reshape(1, 1, -1).to("mps")
            codes = model.encoder.encode(input_values=x, return_dict=True).audio_codes[:, :16]
            ref = model.decoder(codes).squeeze().cpu().numpy()
            if (
                codes.shape != (1, 16, args.frames)
                or len(ref) != args.frames * 1920
                or not np.isfinite(ref).all()
            ):
                raise ValueError("Reference shape mismatch")
            sf.write(dest.with_suffix(".wav"), ref, 24000, subtype="PCM_16")
            np.savez(dest, codes=codes[0].T.contiguous().cpu().numpy(), ref=ref, sha256=paths)
            if index % 10 == 0:
                print("MPS", index + 1, p.stem, flush=True)


def score(y, z):
    y, z = y.astype("d"), z.astype("d")
    if not np.isfinite(z).all() or y.shape != z.shape:
        raise ValueError("Unexpected decoder output")
    error = y - z
    return dict(
        corr=float(np.corrcoef(y, z)[0, 1]),
        snr_db=float(20 * np.log10(np.linalg.norm(y) / max(1.0e-12, np.linalg.norm(error)))),
        rmse=float(np.sqrt(np.mean(error**2))),
        peak=float(np.max(np.abs(error))),
    )


def compare(args):
    from streamvox.backends.ort.session import OrtSessionConfig
    from streamvox.families.qwen3.vocoder import Qwen3Vocoder
    from .report import stats
    import soundfile as sf
    import mlx.core as mx

    mx.set_cache_limit(192 << 20)
    for root in args.models:
        manifest = json.loads((root / "manifest.json").read_bytes())
        breeze = manifest["model"] == "breeze-tts-2-gguf"
        tag = manifest["apple"]["mode"]
        if breeze:
            tag = "breeze-" + tag
            if manifest["apple"]["precision"]["decoder"] == "FP32":
                tag += "-fp32"
        out = args.cache / tag
        out.mkdir(exist_ok=True)
        if breeze:
            from streamvox.families.breeze.vocoder import BreezeStreamingVocoder

            decoder = BreezeStreamingVocoder(root / "ckpt/breeze_decoder.mlx.json", backend="mlx")
        else:
            decoder = Qwen3Vocoder(
                root / "ckpt/qwen_decoder.mlx.json",
                OrtSessionConfig(backend="cpu"),
                use_mlx=True,
                causal="-stream" in tag,
                full_decoder=tag.endswith("stream32"),
            )
        values = []
        try:
            if breeze:
                decoder.warmup()
            for i, path in enumerate(sorted((args.cache / "official").glob("*.npz"))[: args.limit]):
                data = np.load(path, allow_pickle=False)
                codes, y = data["codes"], data["ref"]
                output = out / path.with_suffix(".json").name
                pcm = out / path.with_suffix(".wav").name
                key = [digest(root / "manifest.json"), digest(path), args.chunk]
                if output.is_file() and pcm.exists():
                    previous = json.loads(output.read_bytes())
                    if previous["id"] == key and digest(pcm) == previous["wav"]:
                        values.append(previous)
                        continue
                decoder.reset(None)
                pieces = []
                for j in range(0, len(codes), args.chunk):
                    pieces.append(
                        decoder.decode_chunk(
                            codes[j : j + args.chunk], frame_offset=j, is_final=j + args.chunk >= len(codes)
                        )
                    )
                z = np.concatenate(pieces)
                sf.write(pcm, z, 24000, subtype="PCM_16")
                edge = np.cumsum(list(map(len, pieces)))[:-1]
                edge = np.unique((edge[:, None] + np.arange(-120, 120)).reshape(-1))
                edge = edge[(edge >= 0) & (edge < len(y))]
                row = dict(
                    file=path.stem,
                    id=key,
                    wav=digest(pcm),
                    total=score(y, z),
                    early=score(y[: 64 * 1920], z[: 64 * 1920]),
                    late=score(y[78 * 1920 :], z[78 * 1920 :]),
                    boundary=score(y[edge], z[edge]),
                )
                write(output, row)
                values.append(row)
                if i % 10 == 0:
                    print(tag, i + 1, round(row["late"]["snr_db"], 2), flush=True)
        finally:
            decoder.close()
        if not values:
            raise ValueError("No reference clips")
        summary = {
            zone: {k: stats([r[zone][k] for r in values]) for k in values[0][zone]}
            for zone in ("total", "early", "late", "boundary")
        }
        write(out / "summary.json", dict(count=len(values), measurements=summary))
        print(tag, summary["total"]["snr_db"]["mean"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    for n in ("code", "weights", "speech"):
        p.add_argument("--" + n, type=Path)
    p.add_argument("--models", nargs="+", type=Path)
    p.add_argument("--frames", type=int, default=112)
    p.add_argument("--chunk", type=int, default=4)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    if a.frames < 80 or a.chunk < 1 or a.chunk > 12:
        p.error("Need at least 80 frames and chunks of size 1..12")
    if a.models:
        compare(a)
    elif a.code and a.weights and a.speech:
        original(a)
    else:
        p.error("Supply reference code + weights + speech or one or more native models")


if __name__ == "__main__":
    main()
