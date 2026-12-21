"""VoxCPM2 16 kHz encoder and 48 kHz continuous decoder vs the pinned upstream FP32 VAE.

Pass audio_vae_v2.py from OpenBMB/VoxCPM at 300e4260b509066151d623dc9c0aa922cf82232b.
Torch evaluates the original waveform in one pass, MLX never sees a future patch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import tempfile
from pathlib import Path

import numpy as np

from .generate import digest, write
from .qwen_codec import score
from .report import stats


def aligned(samples):
    if samples.ndim != 1 or not samples.size or not np.isfinite(samples).all():
        raise ValueError("Expected a nonempty finite mono waveform")
    return np.pad(samples, (0, -samples.size % 2560))[None, None]


def scores(y, z):
    if y.shape != z.shape or y.ndim != 1 or y.size % 7680 or not np.isfinite(y).all():
        raise ValueError("Incomplete or inconsistent VoxCPM2 sample count")
    result = dict(total=score(y, z), late=score(y[y.size // 2 :], z[y.size // 2 :]))
    if y.size > 7680:
        ix = (np.arange(7680, y.size, 7680)[:, None] + np.arange(-256, 256)).reshape(-1)
        result["boundary"] = score(y[ix], z[ix])
    return result


def verify_code(path):
    if digest(path) != "2efdff1708d8ec1471624aae6f232d0f933de26b788b6901c434246847e2d3a8":
        raise ValueError("Wrong AudioVAE source revision")


def official(code, source):
    import torch
    from tools.apple_checkpoints.export import source_for, verified_weight

    upstream = source_for("voxcpm2-gguf")["upstream"]
    cfg = verified_weight(source, upstream, "config.json")
    data = verified_weight(source, upstream, "audiovae.pth")
    verify_code(code)
    spec = importlib.util.spec_from_file_location("voxcpm2_vae", code)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    config = api.AudioVAEConfig(**json.loads(cfg.read_bytes())["audio_vae_config"])
    model = api.AudioVAE(config=config)
    obj = torch.load(data, map_location="cpu", weights_only=True)
    model.load_state_dict(obj.get("state_dict", obj), strict=True)
    for layer in model.modules():
        if hasattr(layer, "weight_g"):
            torch.nn.utils.remove_weight_norm(layer)
    return model.float().eval().to("mps")


def save_pair(folder, key, original, stream):
    """Keep both reconstructions on the evaluation machine for offline listening."""
    import soundfile as sf

    if (
        not re.fullmatch(r"[0-9a-f]{64}", key)
        or stream.shape != original.shape
        or stream.ndim != 1
        or not stream.size
        or stream.size % 7680
        or not np.isfinite(original).all()
        or not np.isfinite(stream).all()
    ):
        raise ValueError("Invalid VoxCPM2 listening pair")
    files = {}
    for name, signal in (("original", original), ("stream", stream)):
        target = folder / name / (key + ".wav")
        target.parent.mkdir(exist_ok=True, parents=True)
        if target.parent.is_symlink():
            raise ValueError("Expected a local audio folder")
        pcm = np.clip(np.rint(signal * 32768), -32768, 32767).astype("<i2")
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            temporary = Path(staging) / target.name
            sf.write(temporary, pcm, 48000, subtype="PCM_16")
            temporary.replace(target)
        files[name] = digest(target)
    return files


def verify_pair(folder, key, files):
    if not re.fullmatch(r"[0-9a-f]{64}", key) or not isinstance(files, dict):
        raise ValueError("Invalid VoxCPM2 listening pair")
    for name in ("original", "stream"):
        path = folder / name / (key + ".wav")
        if path.is_symlink() or not path.is_file() or digest(path) != files.get(name):
            raise ValueError("Missing or changed listening pair")


def run(args):
    import mlx.core as mx
    import soundfile as sf
    from scipy.signal import resample_poly
    import torch
    from streamvox.backends.apple.voxcpm_vae import AudioEncoder, AudioDecoder, _weights
    from streamvox.assets.model_bundle import validate_local_bundle

    if not mx.metal.is_available() or not torch.backends.mps.is_available():
        raise RuntimeError("Both the test network and reference require Apple GPU")
    validate_local_bundle(args.model, "voxcpm2-gguf", verify_model_sha256=True)
    meta = dict(upstream=digest(args.code), model=digest(args.model / "manifest.json"))
    vae = official(args.code, args.original)
    ckpt = args.model / "ckpt"
    dec = AudioDecoder(ckpt / "vox_decoder.mlx.json")
    enc = AudioEncoder(ckpt / "vox_encoder.mlx.json", None)
    weights = _weights(enc.path, True)
    results = []
    files = [p for parts in zip(*[sorted(folder.glob("*.wav")) for folder in args.speech]) for p in parts]
    if not files:
        raise ValueError("Missing reference speech")
    args.output.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(128 << 20)
    try:
        with torch.inference_mode():
            for i, file in enumerate(files[: args.limit]):
                key = digest(file)
                if key != json.loads(file.with_suffix(".json").read_bytes())["sha256"]:
                    raise ValueError(f"Changed speech control {file.name}")
                log = args.output / (key + ".json")
                if log.is_file():
                    row = json.loads(log.read_bytes())
                    if row["setup"] != meta or row["sha256"] != key:
                        raise ValueError("Refusing to compare different conditions")
                    if args.listen:
                        verify_pair(args.output, key, row.get("audio", {}))
                else:
                    x, hz = sf.read(file, dtype="float32", always_2d=True)
                    g = math.gcd(hz, 16000)
                    waveform = aligned(resample_poly(x.mean(axis=1), 16000 // g, hz // g))
                    ref = vae.encode(torch.from_numpy(waveform).to("mps"), 16000)
                    patches = ref.transpose(1, 2).contiguous().cpu().numpy().reshape(1, -1, 4, 64)
                    candidate = enc._encode(waveform, weights)
                    if patches.shape != candidate.shape or not np.isfinite(patches).all():
                        raise ValueError("Unaligned latent sequences")
                    # Test the same fixed latent sequence through both decoders.
                    y = vae.decode(ref).reshape(-1).cpu().numpy()
                    dec.reset_states_zero()
                    parts = [
                        dec.step({"latent_patch": patch[None]})["waveform_chunk"].ravel()
                        for patch in patches[0]
                    ]
                    z = np.concatenate(parts)
                    row = dict(
                        setup=meta,
                        sha256=key,
                        patches=len(parts),
                        encoder=score(patches.ravel(), candidate.ravel()),
                        **scores(y, z),
                    )
                    if args.listen:
                        row["audio"] = save_pair(args.output, key, y, z)
                    write(log, row)
                    del ref, y
                    if i % 5 == 4:
                        # Bound allocations retained by MPS across hundreds of dynamic shapes.
                        torch.mps.empty_cache()
                results.append(row)
                if i < 2 or i % 20 == 19:
                    print(
                        i + 1,
                        row["patches"],
                        {k: round(row[k]["snr_db"], 3) for k in ("encoder", "total", "late")},
                        flush=True,
                    )
    finally:
        enc.close()
        dec.close()
    report = dict(n=len(results), patches=sum(r["patches"] for r in results), setup=meta)
    for key in ("encoder", "total", "late", "boundary"):
        report[key] = {
            m: stats([r[key][m] for r in results if key in r]) for m in ("snr_db", "corr", "peak", "rmse")
        }
    write(args.output / "summary.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "original", "output", "code"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--speech", type=Path, nargs="+", required=True)
    p.add_argument("--limit", type=int, default=240)
    p.add_argument("--listen", action="store_true", help="Save private 48 kHz pairs in the output folder")
    run(p.parse_args())
