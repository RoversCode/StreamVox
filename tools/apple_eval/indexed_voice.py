"""Audit a reversible S2 or Breeze checkpoint against its pinned BF16 source.

Compare each bit pattern, then measure numerical changes separately for short
decode projections and complete teacher-forced prefill with the same inputs.
A matching dictionary cannot guarantee identical Metal reductions.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .generate import digest, write
from .probe import Observations, differences, distributions


def words(projection):
    from tools.apple_checkpoints.dictionary import decode

    lo, hi, table = projection
    if table.dtype != np.uint16 or not len(table):
        raise ValueError("Missing raw BF16 elements")
    size, rem = divmod(lo.size * 4, len(table))
    if rem:
        raise ValueError("Incomplete dictionary")
    return decode(lo, hi, table, block=size)


def verify_projection(stored, raw):
    restored = words(stored)
    if raw.dtype == np.float32:
        restored = restored.astype(np.uint32) << 16
        raw = raw.view(np.uint32)
    if restored.dtype != raw.dtype or not np.array_equal(restored, raw):
        raise ValueError("Indexed projection does not match the original bit patterns")
    return raw.size


def text_matrices(args, src):
    from streamvox.backends.apple.checkpoint import load_component

    state = load_component(
        args.model / "ckpt/breeze_text.mlx.json",
        "breeze_text",
        {"special", "layers", "final_norm", "projection"},
    )
    layers = state["layers"]
    if len(layers) != 26:
        raise ValueError("Unexpected text encoder")
    total = stored = 0
    for i, layer in enumerate(layers):
        for col, parts in [
            (1, ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj")),
            (4, ("self_attn.o_proj",)),
            (7, ("mlp.gate_proj", "mlp.up_proj")),
            (8, ("mlp.down_proj",)),
        ]:
            target = np.concatenate([src.raw(f"text_encoder.layers.{i}.{key}.weight") for key in parts])
            data = tuple(np.asarray(v) for v in layer[col])
            total += verify_projection(data, target)
            stored += sum(x.nbytes for x in data)
    return dict(exact_weights=total, original_bytes=2 * total, indexed_bytes=stored)


def verify_stage(args, src, name):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer, _linear
    from tools.apple_checkpoints.voice import layer, heads
    from .sensitivity import _prototype, _read_inputs, _host, _rows, _scores

    model = VoiceTransformer(args.model / "ckpt" / (name + ".mlx.json"))
    base, spec = _prototype(name, src)
    recorded, _, pos, subset = _read_inputs(args, name, src, base)
    reference = recorded.astype(model.dtype)
    test = reference
    if model.dtype not in (mx.bfloat16, mx.float32):
        raise ValueError("Expected BF16 or FP32 execution")

    def equal(a, b):
        if a is None or b is None:
            if a is b:
                return
            raise ValueError("Missing tensor")
        if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(a, b).item():
            raise ValueError("Changed head, norm or embedding")

    for key, tensor in heads(src, name, model.dtype).items():
        equal(tensor, getattr(model, key))
    blocks = Counter()
    total = storage = 0
    short = {str(m): dict(tested=0, different=0, max_abs=0.0) for m in (1, 2, 4)}
    stats = Observations()
    for i, stored in enumerate(model.layers):
        raw = layer(src, name, i, model.dtype, [0] * 4)
        for k in (0, 2, 3, 5):
            equal(raw[k], stored[k])
        vector = _rows(reference, pos[:4])
        for k in (1, 4, 6, 7):
            tensor = raw[k][0]
            if len(stored[k]) == 1:
                equal(tensor, stored[k][0])
                total += tensor.size
                storage += tensor.nbytes
                blocks["dense"] += 1
                continue
            maps = tuple(np.asarray(v) for v in stored[k])
            reference_bits = tensor.view(mx.uint16) if model.dtype == mx.bfloat16 else tensor
            total += verify_projection(maps, np.asarray(reference_bits))
            storage += sum(a.nbytes for a in maps)
            blocks[str(tensor.size // len(maps[2]))] += len(maps[2])
            # Exercise down and attention output widths as well as the model width.
            x = mx.tile(vector, (1, (tensor.shape[1] + spec.width - 1) // spec.width))[:, : tensor.shape[1]]
            for m, target in short.items():
                values = x[: int(m)]
                expected = _linear(values, raw[k])
                result = _linear(values, stored[k])
                change = mx.abs(expected.astype(mx.float32) - result.astype(mx.float32))
                target["tested"] += expected.size
                target["different"] += int((expected != result).sum().item())
                target["max_abs"] = max(target["max_abs"], float(change.max().item()))
            del maps, reference_bits
        reference, _, _ = base._block(reference, raw, 0)
        test, _, _ = model._block(test, stored, 0)
        mx.eval(test, reference)
        stats.add(f"layer/{i}", differences(_host(_rows(reference, pos)), _host(_rows(test, pos))))
        del raw

    def scores(state):
        h = mx.fast.rms_norm(_rows(state, pos), model.norm, model.eps)
        return _host(_scores(name, h, model.output))

    expected, observed = scores(reference), scores(test)
    stats.add("logits", differences(expected, observed))
    stats.add("distribution", distributions(expected, observed))
    result = dict(
        **subset,
        exact_weights=total,
        original_bytes=2 * total,
        indexed_bytes=storage,
        blocks=dict(blocks),
        projection=short,
        statistics=stats.export(),
    )
    print(
        name,
        total,
        storage,
        dict(blocks),
        short,
        result["statistics"]["distribution"]["kl"]["mean"],
        flush=True,
    )
    model.close()
    return result


def main():
    import mlx.core as mx
    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.reader import Tensors
    from streamvox.assets.model_bundle import validate_local_bundle

    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "model", "traces", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--depth-frames", type=int, default=6)
    p.add_argument("--calibration-roles", default="SSB0784,SSB1055")
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    mx.set_cache_limit(160 << 20)
    path = args.model / "manifest.json"
    metadata = json.loads(path.read_bytes())
    model = metadata["model"]
    validate_local_bundle(args.model, model, verify_model_sha256=True)
    if metadata["apple"]["mode"] not in ("bf16-indexed", "bf16-indexed-depth", "bf16-indexed-fp32"):
        raise ValueError("Expected reversible BF16")
    upstream = source_for(model)["upstream"]
    if upstream != metadata["apple"]["sources"]["upstream"]:
        raise ValueError("Unexpected source revision")
    src = Tensors(args.original, upstream)
    stages = {
        "s2-pro-4b-gguf": ("s2_slow", "s2_fast"),
        "breeze-tts-2-gguf": ("breeze_backbone", "breeze_depth"),
    }[model]
    report = dict(model=model, manifest=digest(path), revision=upstream["revision"], stages={})
    if metadata["apple"]["mode"] == "bf16-indexed-fp32":
        import os

        if os.getenv("MLX_ENABLE_TF32") != "0":
            raise ValueError("Run with MLX_ENABLE_TF32=0 for full precision control")
        if model == "breeze-tts-2-gguf":
            report["text"] = text_matrices(args, src)
    for stage in stages:
        report["stages"][stage] = verify_stage(args, src, stage)
        mx.clear_cache()
    write(args.out, report)


if __name__ == "__main__":
    main()
