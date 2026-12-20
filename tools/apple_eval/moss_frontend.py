"""Separate resampling errors from MOSS tokenizer and backend errors.

Compare the SDK's existing soxr HQ, the upstream torchaudio 2.7.0 Hann sinc
reference and an independent NumPy polyphase reconstruction. Do not change
installed or confirmed voices. No CPU inference performance measurements.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .generate import digest, write
from .report import stats


def resample(x, sr):
    """Bandlimited interpolation for a channel-first signal with bounded temporary memory."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all() or type(sr) is not int or not 8000 <= sr <= 384000:
        raise ValueError("Expected finite PCM and a valid sample rate")
    if sr == 48000:
        return x
    common = math.gcd(sr, 48000)
    step, phases = sr // common, 48000 // common
    width = math.ceil(6 * step / (0.99 * min(step, phases)))
    offsets = np.arange(-width, width + 1)

    def coefficients(n):
        center = (n * step) // phases
        if phases > 4096:
            at = ((offsets - (n[:, None] * step % phases) / phases) / step).astype("f")
        else:
            at = (center[:, None] + offsets).astype("f") / step
            at -= n[:, None].astype("f") / phases
        cutoff = np.float32(0.99 * min(step, phases))
        t = np.clip(at * cutoff, -6.0, 6.0)
        win = np.cos(t * np.pi / 12) ** 2
        return (np.sinc(t) * win * np.float32(cutoff / step)).astype("f")

    # Unusual source rates can have many phases. Compute bounded batches there.
    table = coefficients(np.arange(phases)) if phases <= 4096 else None
    padded = np.pad(x, ((0, 0), (width, width + 1)))
    length = (x.shape[1] * phases + step - 1) // step
    result = np.empty((len(x), length), dtype="f")
    views = np.lib.stride_tricks.sliding_window_view(padded, len(offsets), axis=1)
    for start in range(0, length, 16384):
        grid = np.arange(start, min(start + 16384, length), dtype=np.int64)
        phase = grid % phases
        coeff = coefficients(phase) if table is None else table[phase]
        result[:, grid] = np.einsum("cti,ti->ct", views[:, grid * step // phases, :], coeff, optimize=False)
    return result


def audio(path, mode):
    import soundfile as sf

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = np.ascontiguousarray(x.T)
    if mode == "numpy":
        return resample(x, sr)
    if mode != "torchaudio":
        raise ValueError(mode)
    import torch
    import torchaudio

    if not torchaudio.__version__.startswith("2.7.0"):
        raise ValueError("Use torchaudio 2.7.0 for the MOSS reference")
    torch.set_num_threads(2)
    return torchaudio.functional.resample(torch.from_numpy(x), sr, 48000).numpy()


def compare(args):
    from streamvox.backends.apple.moss_codec import MossEncoder
    from streamvox.families.moss_tts_nano.common import resample_and_match_channels
    import soundfile as sf

    voices = json.loads(args.voices.read_bytes())
    files = [(Path(v["reference"]), v["sha256"]) for v in voices]
    for f in sorted(args.speech.glob("*.wav"))[: args.limit]:
        files.append((f, json.loads(f.with_suffix(".json").read_bytes())["sha256"]))
    enc = MossEncoder(args.model / "ckpt/moss_codec.mlx.json")

    def codes(w):
        actual = enc.run({"waveform": w, "input_lengths": np.asarray([w.shape[-1]])})
        n = int(actual["audio_code_lengths"].reshape(-1)[0])
        return actual["audio_codes"][0, :n].copy()

    data = []
    for i, (f, sha) in enumerate(files):
        if digest(f) != sha:
            raise ValueError("Audio changed")
        x, sr = sf.read(f, dtype="float32", always_2d=True)
        old = resample_and_match_channels(x, sr, 48000, 2)
        checks = {k: resample_and_match_channels(audio(f, k), 48000, 48000, 2) for k in ("numpy", "torchaudio")}
        orig = checks["torchaudio"]
        base = codes(orig)
        row = {"index": i, "speech": sha, "rate": sr, "count": int(base.size), "role": i < len(voices)}
        for label, w in [("numpy", checks["numpy"]), ("soxr", old)]:
            y = codes(w)
            if y.shape != base.shape:
                raise ValueError("Frame length mismatch")
            n = min(orig.shape[-1], w.shape[-1])
            noise = orig[:, :, :n].astype("d") - w[:, :, :n]
            signal = float(np.square(orig[:, :, :n].astype("d")).sum())
            power = float(np.square(noise).sum())
            row[label] = dict(
                delta=w.shape[-1] - orig.shape[-1],
                different=(y != base).sum(0).tolist(),
                max_abs=float(np.max(abs(noise))),
                snr=10 * math.log10(signal / power) if power > 0 and signal > 0 else None,
            )
        data.append(row)
        if i < len(voices) or i % 20 == 0:
            print(
                "evaluated",
                i + 1,
                "of",
                len(files),
                sr,
                base.size,
                *[sum(row[k]["different"]) for k in ("numpy", "soxr")],
                flush=True,
            )
    out = {}
    for name, group in [("references", data[: len(voices)]), ("test", data[len(voices) :])]:
        if not group:
            continue
        part = out[name] = dict(n=len(group), codes=sum(r["count"] for r in group))
        for key in ("numpy", "soxr"):
            differences = np.stack([r[key]["different"] for r in group])
            part[key] = dict(
                per_book=differences.sum(0).tolist(),
                different=int(differences.sum()),
                changed_files=int(np.any(differences, axis=1).sum()),
                snr=stats(r[key]["snr"] for r in group),
                max_length_delta=max(abs(r[key]["delta"]) for r in group),
            )
            print(name, key, part[key]["different"], part["codes"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, dict(summary=out, records=data))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("voices", "model", "speech", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--limit", type=int, default=240)
    compare(p.parse_args())


if __name__ == "__main__":
    main()
