"""Bit comparisons on actual Qwen predictor trajectories and a synthetic adapter isolation test."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .generate import digest, write
from .qwen_probe import predictor_layers


def synthetic(path, stage="predictor", width=1024):
    import gguf
    from streamvox.assets.voice_bundle import MountedAdapter

    writer = gguf.GGUFWriter(path, "qwen3" if stage == "predictor" else "qwen3vl")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", 8.0)
    rng = np.random.default_rng(89)
    for name, n, k in (
        ("blk.0.attn_q", 2048, width),
        ("blk.1.ffn_up", 3 * width, width),
        ("blk.3.ffn_down", width, 3 * width),
        ("output", 30720 if stage == "predictor" else 3072, width),
    ):
        writer.add_tensor(name + ".weight.lora_a", rng.normal(size=(8, k), scale=0.03).astype("f2"))
        writer.add_tensor(name + ".weight.lora_b", rng.normal(size=(n, 8), scale=0.05).astype("f2"))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return MountedAdapter("test:" + stage, stage, "gguf_lora", path, digest(path), 1.0)


def exercise(model):
    from streamvox import TTSEngine
    from streamvox.families.qwen3.predictor import build_predictor_sampling_params
    from streamvox.stages.sampler import UnifiedSampler

    with (
        TemporaryDirectory() as root,
        TTSEngine(model=model, device="gpu", voice_store_dir=Path(root) / "voices") as engine,
    ):
        net = engine.runtime
        if net.runtime_info.metadata["predictor_mode"] not in {"mlx_indexed_f16", "mlx_indexed_bf16"}:
            raise ValueError("Use a dictionary model")
        mount = synthetic(Path(root) / "test.gguf")
        hidden = np.random.default_rng(39).normal(size=(4, net.assets.hidden_dim)).astype("f")

        def read():
            series = []
            for i, x in enumerate(hidden):
                code, _ = net.predictor.predict_frame(
                    x,
                    41 + i,
                    sampler=UnifiedSampler(seed=100 + i),
                    sampling_params=build_predictor_sampling_params(),
                )
                series.append(code.copy())
            return np.stack(series)

        a = read()
        net.preload_adapters([mount])
        if net.predictor.adapter_fingerprint != "base":
            raise ValueError("Preloading activated an adapter")
        net.mount_adapters([mount])
        b = read()
        net.mount_adapters([])
        c = read()
        net.mount_adapters([mount])
        d = read()
        net.evict_adapter("test")
        e = read()
        changed = int((a != b).sum())
        if (
            not changed
            or not np.array_equal(a, c)
            or not np.array_equal(b, d)
            or not np.array_equal(a, e)
            or len(net.predictor_adapter_pool)
            or net.predictor.adapter_fingerprint != "base"
        ):
            raise ValueError("Predictor adapter leakage or stale graph")
        return dict(
            codes=a.size,
            changed=changed,
            restored=True,
            adapter_sha256=mount.sha256,
            compat_fingerprint=net.runtime_info.compat_fingerprint,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["dense", "indexed", "traces", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--frames", type=int, default=6)
    args = p.parse_args()
    left, right = [json.loads((folder / "manifest.json").read_bytes()) for folder in (args.dense, args.indexed)]
    if left["model"] != right["model"] or left["apple"]["sources"] != right["apple"]["sources"]:
        raise ValueError("Expected the same model and pinned original files")
    cases = []
    for path in sorted(args.traces.glob("*.npz")):
        with np.load(path, allow_pickle=False) as trace:
            cases.append({k: trace[k] for k in ("start", "codes")})
    if not cases:
        raise ValueError("No predictor traces")
    (binary,) = (args.dense / "ckpt").glob("clone_*/qwen3_tts_predictor.f16.gguf")
    index = args.indexed / "ckpt/qwen_predictor.mlx.json"
    a = predictor_layers(binary, cases, args.frames)
    b = predictor_layers(index, cases, args.frames)
    result = dict(
        model=left["model"],
        dense=digest(args.dense / "manifest.json"),
        indexed=digest(args.indexed / "manifest.json"),
        frames=len(a[0]),
    )
    for key, x, y in zip(("inputs", "codes", "hidden", "logits"), a, b, strict=True):
        if x.shape != y.shape or x.dtype != y.dtype or not np.isfinite(y).all():
            raise ValueError("Inconsistent " + key)
        diff = int(np.count_nonzero(x.view("u1") != y.view("u1")))
        result[key] = dict(elements=x.size, different_bytes=diff)
        print(key, result[key], flush=True)
        if diff:
            raise ValueError("Changed predictor " + key)
    result["adapter"] = exercise(args.indexed)
    write(args.out, result)
    print(result["adapter"])


if __name__ == "__main__":
    main()
