"""Compare MOSS reference encoding and true streaming decoding with upstream FP32 PyTorch on MPS."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
from .generate import digest, write
from .qwen_codec import score
from .report import stats


def official(root):
    from safetensors.torch import load_file
    from tools.apple_checkpoints.export import source_for, verified_weight

    pin = source_for("moss-tts-nano-onnx")["audio_tokenizer"]
    cfg = verified_weight(root, pin, "config.json")
    weights = verified_weight(root, pin, "model-00001-of-00001.safetensors")
    package = types.ModuleType("_moss_reference")
    package.__path__ = []
    sys.modules[package.__name__] = package
    for name, sha in (
        (
            "configuration_moss_audio_tokenizer",
            "b2d67dc4581e70f4b69b2d7eccefe32581d0c5192fe4d97fe1830e94a255b8aa",
        ),
        ("modeling_moss_audio_tokenizer", "b14af7c188944da5101adbd4aaa9c3617d66b83507f0efbd6eb416381a105930"),
    ):
        path = root / (name + ".py")
        if digest(path) != sha:
            raise ValueError(f"Wrong reference revision for {path.name}")
        spec = importlib.util.spec_from_file_location(package.__name__ + "." + name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    model = module.MossAudioTokenizerModel(module.MossAudioTokenizerConfig(**json.loads(cfg.read_bytes())))
    model.load_state_dict(load_file(weights), strict=True, assign=True)
    return model.eval().to("mps")


def main():
    import mlx.core as mx
    import soundfile as sf
    import torch
    from streamvox.backends.apple.moss_codec import MossDecoder, MossEncoder
    from streamvox.families.moss_tts_nano.common import resample_and_match_channels

    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("original", "speech", "bundle", "out"):
        parser.add_argument("--" + n, required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    mx.set_cache_limit(128 << 20)
    model = official(args.original)
    path = args.bundle / "ckpt/moss_codec.mlx.json"
    checked = digest(path)
    enc = MossEncoder(path)
    dec = MossDecoder(path)
    dec.warmup()
    rows = []
    with torch.inference_mode():
        for i, p in enumerate(sorted(args.speech.glob("*.wav"))[: args.limit]):
            file = args.out / p.with_suffix(".json").name
            sha = digest(p)
            if file.is_file():
                prior = json.loads(file.read_bytes())
                if prior["speech"] != sha or prior["ckpt"] != checked:
                    raise ValueError("Cache inputs changed")
                rows.append(prior)
                continue
            data, rate = sf.read(p, dtype="float32")
            y = resample_and_match_channels(data, rate, 48000, 2)
            # Use the exact valid lengths, excluding zero-padded residual frames.
            e = model._encode_frame(torch.from_numpy(y).to("mps"))
            n = int(e.audio_codes_lengths.item())
            original = e.audio_codes[:, :, :n].contiguous()
            codes = original[:, 0].T.cpu().numpy()
            gpu = enc.run({"waveform": y, "input_lengths": np.array([y.shape[-1]])})["audio_codes"][0]
            if gpu.shape != codes.shape:
                raise ValueError("Encoder length changed")
            ref = model._decode_frame(original).audio.mean(1)[0].cpu().numpy()
            dec.reset()
            z = []
            offset = 0
            while offset < n:
                chunk = 1 if offset == 0 else 2 if offset == 1 else 4
                z.append(dec.decode_chunk(codes[offset : offset + chunk], frame_offset=offset))
                offset += chunk
            result = np.concatenate(z)
            edge = np.unique((np.cumsum(list(map(len, z)))[:-1, None] + np.arange(-240, 240)).reshape(-1))
            edge = edge[(edge >= 0) & (edge < len(result))]
            row = dict(
                speech=sha,
                ckpt=checked,
                frames=n,
                errors=(gpu != codes).sum(axis=0).tolist(),
                scores=score(ref, result),
                boundary=score(ref[edge], result[edge]),
            )
            rows.append(row)
            write(file, row)
            if i % 10 == 0:
                torch.mps.empty_cache()
                print(i + 1, p.stem, sum(row["errors"]), round(row["scores"]["snr_db"], 2), flush=True)
    enc.close()
    dec.close()
    errors = np.array([r["errors"] for r in rows])
    report = {
        "n": len(rows),
        "frames": sum(r["frames"] for r in rows),
        "code_errors": errors.sum(axis=0).tolist(),
        "changed_clips": int((errors.sum(axis=1) > 0).sum()),
        **{key: {k: stats(r[key][k] for r in rows) for k in rows[0][key]} for key in ("scores", "boundary")},
    }
    write(args.out / "summary.json", report)
    print("complete", report["n"], report["changed_clips"], report["scores"]["snr_db"]["mean"], flush=True)


if __name__ == "__main__":
    main()
