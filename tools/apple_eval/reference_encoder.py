"""Compare prompt codes or speaker vectors on the same waveforms as qwen_codec.

Run qwen_codec original first. For ECAPA use the local modeling_qwen3_tts.py
from QwenLM/Qwen3-TTS at 022e286b98fbec7e1e916cb940cdf532cd9f488e.
Time is recorded only for the Metal candidate. Legacy ONNX runs are precision controls.
"""

from __future__ import annotations

import argparse
import ast
from functools import lru_cache
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from .generate import digest, write
from .qwen_codec import _speech


def clips(args):
    paths = {digest(p): p for p in args.speech.glob("*.wav")}

    @lru_cache(maxsize=48)
    def read(k):
        return _speech(paths[k])

    files = sorted((args.cache / "official").glob("*.npz"))[: args.limit]
    if not files:
        raise ValueError("Missing qwen_codec original controls")
    for path in files:
        with np.load(path, allow_pickle=False) as ref:
            ids = ref["codes"]
            n = len(ids) * 1920
            y = np.concatenate([read(k) for k in ref["sha256"]])[:n].astype(np.float32)
        if y.shape != (n,) or ids.shape != (n // 1920, 16) or not np.isfinite(y).all():
            raise ValueError("Incomplete reference")
        yield digest(path), y, ids


def speaker_reference(path, src):
    import torch

    if digest(path) != "25c42656bcf810f06ef6bc1839bd7083f3c8cfedac3a147c4060b4262b1c96a0":
        raise ValueError("Expected the pinned Qwen3-TTS modeling file")
    names = {
        "Res2NetBlock",
        "SqueezeExcitationBlock",
        "AttentiveStatisticsPooling",
        "TimeDelayNetBlock",
        "SqueezeExcitationRes2NetBlock",
        "Qwen3TTSSpeakerEncoder",
    }
    tree = ast.parse(path.read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in names]
    scope = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "Qwen3TTSSpeakerEncoderConfig": object}
    exec(compile(tree, str(path), "exec"), scope)
    config = SimpleNamespace(
        mel_dim=128,
        enc_channels=[512, 512, 512, 512, 1536],
        enc_kernel_sizes=[5, 3, 3, 3, 1],
        enc_dilations=[1, 2, 3, 4, 1],
        enc_attention_channels=128,
        enc_res2net_scale=8,
        enc_se_channels=128,
        **src.config["speaker_encoder_config"],
    )
    net = scope["Qwen3TTSSpeakerEncoder"](config)
    weights = {
        k.removeprefix("speaker_encoder."): torch.from_numpy(src.numpy(k))
        for k in src.names
        if k.startswith("speaker_encoder.")
    }
    net.load_state_dict(weights, strict=True)
    return net.eval().to("mps")


def difference(y, x):
    a, b = np.asarray(y, dtype="d"), np.asarray(x, dtype="d")
    if (
        a.shape != b.shape
        or not (np.isfinite(a).all() and np.isfinite(b).all())
        or min(np.linalg.norm(a), np.linalg.norm(b)) == 0
    ):
        raise ValueError("Invalid vector comparison")
    return {
        "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
        "relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(a)),
        "max_abs": float(abs(a - b).max()),
    }


def speaker(args):
    import torch
    from tools.apple_checkpoints.reader import Tensors
    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.speaker import packed
    from streamvox.backends.apple.checkpoint import load_component
    from streamvox.backends.apple.speaker import encode
    from streamvox.families.qwen3.assets import Qwen3SpeakerEncoder
    from streamvox.utils.mel import MelExtractor

    torch.set_num_threads(2)
    src = Tensors(args.original, source_for(f"qwen3-tts-clone-{args.size}b-gguf")["upstream"])
    ref = speaker_reference(args.code, src)
    mel = MelExtractor()
    weights = (
        load_component(args.model / "ckpt/speaker_encoder.mlx.json", "speaker_encoder", {"w"})["w"]
        if args.model
        else packed(src)
    )
    old = Qwen3SpeakerEncoder(
        args.old_qwen / "ckpt" / f"clone_{args.size}B/qwen3_tts_speaker_encoder.fp16.onnx", intra_op_threads=2
    )
    try:
        with torch.inference_mode():
            for key, wav, _ in clips(args):
                features = np.ascontiguousarray(mel.extract(wav))
                oracle = ref(torch.from_numpy(features[None]).to("mps"))[0].cpu().numpy()
                start = time.perf_counter()
                y = np.asarray(encode(weights, features))
                elapsed = (time.perf_counter() - start) * 1000
                yield dict(
                    sha256=key,
                    ms=elapsed,
                    mlx=difference(oracle, y),
                    legacy=difference(oracle, old.encode(wav)),
                )
    finally:
        old.close()


def dynamic(args):
    import torch
    from streamvox.assets.prompt_audio import load_and_resample_audio
    from .qwen_codec import _reference

    ref = _reference(args.code, args.original / "speech_tokenizer").encoder
    voices = json.loads(args.voices.read_bytes())
    with torch.inference_mode():
        for v in voices:
            raw = load_and_resample_audio(audio_path=v["reference"], target_sample_rate=24000)
            for seconds in (None, 0.18, 0.77, 1.1, 4.717, 9.981, 10.77, 13.2, 23.515):
                wav = raw if seconds is None else np.resize(raw, round(seconds * 24000))
                x = torch.from_numpy(wav).reshape(1, 1, -1).to("mps")
                codes = ref.encode(input_values=x, return_dict=True).audio_codes
                yield digest(Path(v["reference"])), wav, codes[0, :16].T.contiguous().cpu().numpy()
                torch.mps.empty_cache()


def mimi(args):
    import onnxruntime as ort
    from streamvox.backends.apple.checkpoint import load_component
    from streamvox.backends.apple.mimi import encode

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sessions = {}
    for name, path in {
        "qwen": args.old_qwen / "ckpt/qwen3_tts_codec_encoder.fp16.onnx",
        "breeze": args.old_breeze / "ckpt/audio_encoder.onnx",
    }.items():
        sessions[name] = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    weights = load_component(args.model / "ckpt/mimi_encoder.mlx.json", "mimi_encoder", {"w"})["w"]
    samples = dynamic(args) if args.voices else clips(args)
    for key, x, truth in samples:
        start = time.perf_counter()
        results = {"mlx": encode(weights, x)}
        ms = (time.perf_counter() - start) * 1000
        for name, s in sessions.items():
            field = s.get_inputs()[0]
            value = x[None].astype(np.float16 if "float16" in field.type else np.float32)
            output = s.run(None, {field.name: value})[0][0]
            results[name] = output if output.shape == truth.shape else output.T
        if any(y.shape != truth.shape for y in results.values()):
            raise ValueError("Reference length mismatch")
        different = {k: (y != truth).sum(0).tolist() for k, y in results.items()}
        yield {"sha256": key, "samples": len(x), "codes": truth.size, "ms": ms, "different": different}


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", choices=["speaker", "mimi"])
    for key in ("code", "voices", "cache", "speech", "original", "model", "old-qwen", "old-breeze", "out"):
        parser.add_argument("--" + key, type=Path, required=key in {"out", "old-qwen"})
    parser.add_argument("--size", choices=["0.6", "1.7"])
    parser.add_argument("--limit", type=int, default=240)
    args = parser.parse_args()
    if args.voices and (args.test != "mimi" or not args.original or not args.code):
        parser.error("Variable lengths require mimi, --code and --original")
    if not args.voices and (not args.cache or not args.speech or args.limit <= 0):
        parser.error("Expected --cache and --speech from qwen_codec original and a positive --limit")
    if args.test == "speaker" and not (args.original and args.code and args.size):
        parser.error("speaker needs --original --code --size")
    if args.test == "mimi" and not (args.model and args.old_breeze):
        parser.error("mimi needs --model and --old-breeze")
    mx.set_cache_limit(96 << 20)
    rows = []
    for row in mimi(args) if args.test == "mimi" else speaker(args):
        rows.append(row)
        if len(rows) == 1 or len(rows) % 20 == 0:
            print(len(rows), row, flush=True)
    if not rows:
        raise ValueError("No inputs")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write(args.out, rows)
    if args.test == "mimi":
        for name in rows[0]["different"]:
            errors = np.stack([r["different"][name] for r in rows])
            print(name, errors.sum(), sum(r["codes"] for r in rows), errors.sum(0).tolist())
    else:
        for name in ("mlx", "legacy"):
            for stat in ("cosine", "relative_l2", "max_abs"):
                print(name, stat, np.percentile([r[name][stat] for r in rows], [0, 50, 95, 100]))


if __name__ == "__main__":
    main()
