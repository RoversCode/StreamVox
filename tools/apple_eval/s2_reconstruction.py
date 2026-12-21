"""S2-Pro real voice codes, decoder seams and reconstruction on paired MPS/MLX input."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from .generate import digest, write
from .s2_codec import reference
from .qwen_codec import score
from .report import stats


def code_comparison(expected, observed):
    if expected.shape != observed.shape or expected.ndim != 2 or expected.shape[0] != 10 or not expected.size:
        raise ValueError("Unaligned S2-Pro codes")
    errors = expected != observed
    changed = errors.any(0)
    first = errors[:, changed].argmax(0)
    return dict(
        ids=int(errors.size),
        different=int(errors.sum()),
        frames_changed=int(changed.sum()),
        first_changed=np.bincount(first, minlength=10).tolist(),
        per_book=errors.sum(1).tolist(),
    )


def store_pair(folder, clip, expected, actual):
    """Save matched 44.1 kHz previews. Metrics use the original float arrays."""
    import soundfile as sf

    if (
        not re.fullmatch("[a-f0-9]{64}", clip)
        or expected.ndim != 1
        or not len(expected)
        or expected.shape != actual.shape
        or any(not np.isfinite(x).all() for x in (expected, actual))
    ):
        raise ValueError("Invalid aligned decoder signals")
    hashes = {}
    for key, data in (("original", expected), ("mlx", actual)):
        path = folder / key / (clip + ".wav")
        path.parent.mkdir(exist_ok=True, parents=True)
        pcm = np.clip(np.rint(data * 32768), -32768, 32767).astype("i2")
        sf.write(path, pcm, 44100, subtype="PCM_16")
        hashes[key] = digest(path)
    return hashes


def run(args):
    import torch
    import mlx.core as mx
    import soundfile as sf
    from scipy.signal import resample_poly
    from streamvox.families.s2_pro.apple import AppleVocoder
    from streamvox.families.s2_pro.vocoder import load_codec_meta
    from streamvox.backends.apple.s2_encoder import S2Encoder
    from streamvox.assets.model_bundle import validate_local_bundle

    if not mx.metal.is_available() or not torch.backends.mps.is_available():
        raise RuntimeError("Requires MLX Metal and PyTorch MPS")
    mx.set_cache_limit(96 << 20)
    validate_local_bundle(args.model, "s2-pro-4b-gguf", verify_model_sha256=True)
    args.out.mkdir(parents=True, exist_ok=True)
    key = digest(args.model / "manifest.json")
    ckpt = args.model / "ckpt"
    encode, decode = reference(args.original, include_encoder=True)
    enc = S2Encoder(ckpt / "s2_encoder.mlx.json")
    voc = AppleVocoder(ckpt / "s2_decoder.mlx.json", load_codec_meta(ckpt / "codec_true_streaming_meta.json"))
    sources = [p for parts in zip(*[sorted(folder.glob("*.wav")) for folder in args.speech]) for p in parts]
    if not sources:
        raise ValueError("Missing real audio")
    results = []
    for i, f in enumerate(sources[: args.limit]):
        clip = digest(f)
        if clip != json.loads(f.with_suffix(".json").read_bytes())["sha256"]:
            raise ValueError("Reference speech has changed")
        target = args.out / (clip + ".json")
        if target.exists():
            item = json.loads(target.read_bytes())
            if args.save_wav and any(
                (not (args.out / k / (clip + ".wav")).is_file())
                or digest(args.out / k / (clip + ".wav")) != item.get("preview", {}).get(k)
                for k in ("original", "mlx")
            ):
                raise ValueError("Missing or changed decoder previews. Use a separate output directory.")
            if item["manifest"] != key or item["clip"] != clip:
                raise ValueError("Mixed checkpoints")
        else:
            x, sr = sf.read(f, always_2d=True, dtype="float32")
            g = math.gcd(sr, 44100)
            # Match the model's own 168-frame limit for reference conditioning.
            x = resample_poly(x.mean(1), 44100 // g, sr // g)[:344064].copy()
            codes, margin = encode(x)
            observed = enc.encode(x)
            if observed.ndim == 3:
                observed = observed[0]
            rec = code_comparison(codes, observed)
            changed = (codes != observed).any(axis=0)
            diffs = margin[(codes != observed).argmax(0), np.arange(codes.shape[1])][changed]
            # The decoder receives exactly the same ten codes, including at any encoder tie.
            expected = decode(codes)
            voc.reset()
            parts = []
            pos = 0
            while pos < codes.shape[1]:
                size = min(codes.shape[1] - pos, (1, 2, 4)[min(2, len(parts))])
                parts.append(voc.decode_chunk(codes[:, pos : pos + size].T, frame_offset=pos))
                pos += size
            y = np.concatenate(parts)
            boundary = (np.cumsum([len(a) for a in parts])[:-1, None] + np.arange(-256, 256)).ravel()
            item = dict(
                manifest=key,
                clip=clip,
                samples=len(x),
                encoder=rec,
                margins=diffs.tolist(),
                total=score(expected, y),
                late=score(expected[len(y) // 2 :], y[len(y) // 2 :]),
                boundary=score(expected[boundary], y[boundary]),
            )
            if args.save_wav:
                item["preview"] = store_pair(args.out, clip, expected, y)
            write(target, item)
            torch.mps.empty_cache()
        results.append(item)
        if i < 4 or i % 20 == 19:
            print(
                i + 1,
                len(sources[: args.limit]),
                item["encoder"]["different"],
                round(item["total"]["snr_db"], 2),
                flush=True,
            )
    voc.close()
    totals = {k: np.sum([r["encoder"][k] for r in results], axis=0).tolist() for k in results[0]["encoder"]}
    measurements = {
        k: {field: stats([r[k][field] for r in results]) for field in results[0][k]}
        for k in ("total", "late", "boundary")
    }
    write(
        args.out / "summary.json",
        dict(
            n=len(results),
            manifest=key,
            encoder=totals,
            with_changes=sum(r["encoder"]["different"] > 0 for r in results),
            measurements=measurements,
        ),
    )
    print(totals, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "original", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument(
        "--save-wav",
        action="store_true",
        help="Use a fresh output folder to retain both decoder previews for private listening",
    )
    p.add_argument("--limit", type=int, default=240)
    p.add_argument("--speech", type=Path, nargs="+", required=True)
    run(p.parse_args())
