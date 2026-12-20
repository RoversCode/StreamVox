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


def verify_stage(args, src, name):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer, _linear
    from tools.apple_checkpoints.voice import layer, heads
    from .sensitivity import _prototype, _read_inputs, _host, _rows, _scores

    model = VoiceTransformer(args.model / "ckpt" / (name + ".mlx.json"))
    base, spec = _prototype(name, src)
    recorded, _, pos, subset = _read_inputs(args, name, src, base)
    reference = recorded.astype(mx.bfloat16)
    test = reference
    if model.dtype != mx.bfloat16:
        raise ValueError("Requires BF16 execution")

    def equal(a, b):
        if a is None or b is None:
            if a is b:
                return
            raise ValueError("Missing tensor")
        if a.shape != b.shape or a.dtype != b.dtype or not mx.array_equal(a, b).item():
            raise ValueError("Changed head, norm or embedding")

    for key, tensor in heads(src, name, mx.bfloat16).items():
        equal(tensor, getattr(model, key))
    blocks = Counter()
    total = storage = 0
    short = {str(m): dict(tested=0, different=0, max_abs=0.0) for m in (1, 2, 4)}
    stats = Observations()
    for i, stored in enumerate(model.layers):
        raw = layer(src, name, i, mx.bfloat16, [0] * 4)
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
            reconstructed = words(maps)
            if not np.array_equal(reconstructed, np.asarray(tensor.view(mx.uint16))):
                raise ValueError(f"Projection differs in {name} layer {i} matrix {k}")
            total += tensor.size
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
            del maps, reconstructed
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
    if metadata["apple"]["mode"] not in ("bf16-indexed", "bf16-indexed-depth"):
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
    for stage in stages:
        report["stages"][stage] = verify_stage(args, src, stage)
        mx.clear_cache()
    write(args.out, report)


if __name__ == "__main__":
    main()
