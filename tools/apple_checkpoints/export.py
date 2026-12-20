"""Offline Apple Silicon bundle builder. Never convert, calibrate or import hub code at run time."""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
import json
from pathlib import Path
import shutil
import tempfile

from streamvox.assets.model_bundle import (
    load_local_manifest,
    normalize_safe_relative_path,
    validate_local_bundle,
)
from streamvox.assets.verified_files import cached_sha256, checked_sha256
from streamvox.backends.apple.checkpoint import FORMAT, load_component, save_component


def source_for(model: str) -> dict:
    return json.loads(Path(__file__).with_name("sources.json").read_bytes())[model]


def verified_weight(root: Path, source: dict, name: str) -> Path:
    expected = source["files"][name]
    path = root / normalize_safe_relative_path(name)
    if path.stat().st_size != expected["bytes"] or cached_sha256(path) != expected["sha256"]:
        raise ValueError(f"Original weight does not match pinned revision: {name}")
    return path


def _identical(a, b):
    """Compare underlying bits (including signed zero), dtype, shape and containers."""
    import mlx.core as mx

    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_identical(x, y) for x, y in zip(a, b))
    if a is None:
        return True
    if not isinstance(a, mx.array) or a.dtype != b.dtype or a.shape != b.shape:
        return False
    return mx.array_equal(a.reshape(-1).view(mx.uint8), b.reshape(-1).view(mx.uint8)).item()


class Builder:
    def __init__(self, src: Path, target: Path, sources: dict):
        self.src = src.resolve(strict=True)
        self.target = target.resolve()
        self.sources = sources
        self.base = self.src / "ckpt"
        self.committed = False

    def _verify_bundle(self):
        if self.target.exists():
            raise FileExistsError(self.target)
        if self.target.is_relative_to(self.src):
            raise ValueError("Create a separate bundle outside the original model")
        if checked_sha256(self.src / "manifest.json") != self.sources["universal"]["sha256"]:
            raise ValueError("Unrecognized universal manifest")
        original = load_local_manifest(self.src)
        self.model = original["model"]
        self.adapter = original["adapter"]
        validation = validate_local_bundle(self.src, self.model)
        self.inputs = {
            p.relative_to(self.base).as_posix() for p in validation.asset_paths if p.is_relative_to(self.base)
        }

    def __enter__(self):
        src = self.sources["universal"]
        if "files" in src:
            if self.target.exists() or self.target.is_relative_to(self.src):
                raise ValueError("Require a new, separate output directory")
            self.model = self.adapter = src["model"]
            self.base = self.src
            self.inputs = set(src["files"])
            for file in self.inputs:
                verified_weight(self.src, src, file)
        else:
            self._verify_bundle()
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.stage = Path(tempfile.mkdtemp(prefix=".building-", dir=self.target.parent))
        self.ckpt = self.stage / "ckpt"
        self.ckpt.mkdir()
        return self

    def __exit__(self, *args):
        if not self.committed:
            shutil.rmtree(self.stage)

    def reuse(self, name: str):
        name = normalize_safe_relative_path(name)
        if name not in self.inputs:
            raise ValueError(f"Unverified input: {name}")
        dst = self.ckpt / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise FileExistsError(dst)
        if name == "audio_vae_metadata.json" and self.model == "voxcpm2-gguf":
            metadata = json.loads((self.base / name).read_bytes())
            metadata["export"] = {k: v for k, v in metadata["export"].items() if not k.endswith("_path")}
            dst.write_text(
                json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
            )
        elif name.endswith(".json"):
            dst.write_bytes((self.base / name).read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copyfile(self.base / name, dst)

    def pack(self, component: str, state: dict, provenance: dict):
        path = self.ckpt / f"{component}.mlx.json"
        streamed = any(isinstance(v, Iterator) for v in state.values())
        save_component(path, component, state, provenance=provenance, verify=_identical if streamed else None)
        if not streamed and not _identical(state, load_component(path, component, set(state))):
            raise ValueError(f"Serialization changed array values: {component}")
        print("Verified bitwise", component, flush=True)

    def finish(self, precision: Mapping[str, str], **extra):
        assets = [
            dict(path=p.relative_to(self.stage).as_posix(), sha256=cached_sha256(p), size=p.stat().st_size)
            for p in sorted(self.ckpt.rglob("*"))
            if p.is_file()
        ]
        if not assets:
            raise ValueError("Empty checkpoint")
        meta = dict(
            format=FORMAT,
            arch="darwin-arm64",
            min_sdk="3.1.0",
            precision=precision,
            sources=self.sources,
            **extra,
        )
        manifest = dict(
            model=self.model,
            sources=["local", "modelscope"],
            adapter=self.adapter,
            schema_version=2,
            apple=meta,
            assets=assets,
        )
        path = self.stage / "manifest.json"
        path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        validate_local_bundle(self.stage, self.model)
        if self.target.exists():
            raise FileExistsError(self.target)
        self.stage.rename(self.target)
        self.committed = True


def pack_codec(b: Builder, name: str):
    if name == "breeze":
        from streamvox.backends.apple.breeze_codec import BreezeCodec

        cls, filename, fields = BreezeCodec, "decoder_step.onnx", ("books", "mats", "project", "snakes", "w")
    elif name == "s2":
        from streamvox.backends.apple.s2_codec import S2Codec

        cls, filename, fields = S2Codec, "codec_decode_stream.onnx", ("books", "mats", "rotary", "w")
    elif name == "qwen":
        from streamvox.backends.apple.qwen_codec import QwenCodec

        cls, filename, fields = (
            QwenCodec,
            "qwen3_tts_decoder.fp16.onnx",
            ("books", "mats", "rotary", "snake", "w"),
        )
    else:
        raise ValueError(name)
    path = b.base / filename
    model = cls(path)
    try:
        b.pack(
            name + "_decoder",
            {k: getattr(model, k) for k in fields},
            {"file": filename, "sha256": cached_sha256(path), "layout": "NLC"},
        )
    finally:
        model.close()


def pack_vox(b: Builder, *, original=None, reference_encoder=None, full=False):
    import numpy as np
    from streamvox.backends.apple.voxcpm import _LocalTransformer
    from streamvox.backends.apple.voxcpm_linear import supports_packed_weights
    from streamvox.backends.apple.voxcpm_vae import _weights

    if not supports_packed_weights():
        raise ValueError("VoxCPM2 export requires Metal SIMD bfloat support")
    files = {
        "vox_encoder": "audio_vae_encoder_fp16.onnx",
        "vox_decoder": "audio_vae_decoder_stateful_fp16.onnx",
        "vox_locenc": "locenc.onnx",
        "vox_locdit": "locdit_estimator.onnx",
    }
    table = "embedding/base_lm_embed_tokens.npy"
    details = "embedding/base_lm_embed_tokens.json"
    values = np.load(b.base / table, mmap_mode="r", allow_pickle=False)
    if values.dtype != np.float32 or values.shape != (73448, 2048) or np.any(values.view("<u2")[:, ::2]):
        raise ValueError("Embedding cannot be stored reversibly")
    (b.ckpt / "embedding").mkdir()
    np.save(b.ckpt / table, values.view("<u2")[:, 1::2], allow_pickle=False)
    meta = json.loads((b.base / details).read_bytes())
    meta.update(weight_path=table, dtype="bfloat16")
    (b.ckpt / details).write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lms = set()
    precision = "GGUF Q8_0"
    if original is not None:
        from .vox import original_lms

        original_lms(b, original)
        lms = {"base_lm_q8_0.gguf", "residual_lm_q8_0.gguf"}
        precision = "GGUF BF16"
    for name in sorted(b.inputs - set(files.values()) - {table, details} - lms):
        b.reuse(name)
    for component, filename in files.items():
        path = b.base / filename
        meta = {"file": filename, "sha256": cached_sha256(path)}
        if component == "vox_encoder" and reference_encoder is not None:
            from .vox import original_encoder

            original_encoder(b, reference_encoder, full=full)
        elif component == "vox_decoder" and full:
            from .vox import original_decoder

            original_decoder(b, reference_encoder)
        elif component in {"vox_encoder", "vox_decoder"}:
            b.pack(component, {"w": _weights(path, component == "vox_encoder")}, meta)
        else:
            encoder = component == "vox_locenc"
            net = _LocalTransformer(path, encoder=encoder)
            fields = ["weights", "in_proj", "layers", "norm", "cos", "sin"]
            if not encoder:
                fields.extend(("cond_proj", "out_proj"))
            b.pack(component, {k: getattr(net, k) for k in fields}, meta)
            net.close()
    b.finish(
        {
            "base_lm": precision,
            "residual_lm": precision,
            "LocEnc/LocDiT": "FP32, lossless bfloat storage",
            "AudioVAE": "FP32"
            if full
            else ("FP32 first two encoder strides, FP16/FP32 thereafter" if reference_encoder else "FP16/FP32"),
            "table": "BF16 (bit-exact)",
        },
        requires=["bfloat-simd"],
    )


def pack_qwen(b: Builder):
    for name in sorted(b.inputs - {"qwen3_tts_decoder.fp16.onnx"}):
        b.reuse(name)
    pack_codec(b, "qwen")
    b.finish({"talker": "GGUF Q5_K", "predictor": "GGUF Q8_0", "codec": "FP16/FP32"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream", type=Path, help="directory of original files from the pinned revision")
    p.add_argument("--audio-tokenizer", type=Path, help="pinned MOSS-Audio-Tokenizer-Nano directory")
    p.add_argument("--mode", default="bf16")
    p.add_argument("--speaker", action="store_true", help="Pack original Qwen3-TTS ECAPA weights for Metal")
    p.add_argument("--mimi", action="store_true", help="Pack the pinned 24 kHz reference encoder for Metal")
    p.add_argument(
        "--fp32-dac", action="store_true", help="Keep S2, Breeze or VoxCPM2 waveform projections in FP32"
    )
    p.add_argument("--plan", type=Path, help="per-layer projection bit schedule")
    p.add_argument("--calibration", type=Path, help="second moments from held-out activation collection")
    args = p.parse_args()
    model = (
        load_local_manifest(args.bundle)["model"]
        if (args.bundle / "manifest.json").is_file()
        else "qwen3-asr-0.6b"
    )
    if args.fp32_dac and model not in ("s2-pro-4b-gguf", "breeze-tts-2-gguf", "voxcpm2-gguf"):
        p.error("--fp32-dac requires S2-Pro, Breeze or VoxCPM2")
    if args.mimi and not (
        args.upstream
        and (model == "breeze-tts-2-gguf" or (model.startswith("qwen3-tts-") and args.mode != "reuse"))
    ):
        p.error("--mimi requires Qwen3-TTS or Breeze and the original --upstream weights")
    if args.speaker and not (args.mimi and model.startswith("qwen3-tts-")):
        p.error("--speaker requires Qwen3-TTS and --mimi")
    pins = source_for(model)
    with Builder(args.bundle, args.output, pins) as b:
        if b.model == "qwen3-asr-0.6b":
            from .asr import convert

            convert(b, args.upstream)
        elif b.model == "moss-tts-nano-onnx":
            from .moss import convert

            convert(b, args.upstream, args.mode, args.audio_tokenizer)
        elif b.model in {"s2-pro-4b-gguf", "breeze-tts-2-gguf"}:
            from .voice import convert

            convert(
                b, args.upstream, args.mode, args.plan, args.calibration, mimi=args.mimi, fp32_dac=args.fp32_dac
            )
        elif b.model == "voxcpm2-gguf":
            if args.mode in {"bf16-reference", "q8-reference"} and not args.upstream:
                p.error("VoxCPM2 original tensors require --upstream")
            if args.fp32_dac and args.mode not in {"bf16-reference", "q8-reference"}:
                p.error("Full VoxCPM2 AudioVAE requires a reference mode")
            pack_vox(
                b,
                full=args.fp32_dac,
                original=args.upstream if args.mode == "bf16-reference" else None,
                reference_encoder=args.upstream if args.mode in {"bf16-reference", "q8-reference"} else None,
            )
        elif b.model.startswith("qwen3-tts-"):
            if args.mode == "reuse":
                pack_qwen(b)
            else:
                from .qwen import convert

                convert(b, args.upstream, args.mode, mimi=args.mimi, speaker=args.speaker)
        else:
            raise ValueError(f"Unsupported model: {b.model}")
    print(checked_sha256(b.target / "manifest.json"), b.target)


if __name__ == "__main__":
    main()
