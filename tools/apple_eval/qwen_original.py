"""Audit every original BF16 block against its offline lossless mapping.
Exercise changing the speaker cache and mounting a synthetic Talker + predictor
LoRA in one engine, including a failed request and an eviction.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from .generate import digest, write
from .indexed_predictor import exercise, synthetic


def audit(root, original):
    import mlx.core as mx
    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.qwen import source_name
    from tools.apple_checkpoints.reader import Tensors
    from tools.apple_checkpoints.qwen_indexed import decode
    from streamvox.backends.apple.qwen_lora import projections
    from streamvox.backends.apple.checkpoint import load_component

    name = json.loads((root / "manifest.json").read_bytes())["model"]
    upstream = source_for(name)["upstream"]
    tensors = Tensors(original, upstream)
    total = changed = blocks = 0
    for predictor in (True, False):
        stage = "qwen_predictor" if predictor else "qwen_talker"
        state = load_component(root / "ckpt" / (stage + ".mlx.json"), stage, {"norm", "layers", "output"})
        dim = int(state["norm"].size)

        def check(stored, names):
            nonlocal total, changed, blocks
            if stored[2].dtype != mx.uint16:
                raise ValueError("Missing original BF16 bit patterns")
            a = decode(*(np.asarray(t) for t in stored))
            start = 0
            for key in names:
                b = tensors.raw(key)
                if b.dtype != np.uint16 or not np.array_equal(a[start : start + len(b)], b):
                    raise ValueError("Mismatch in original " + key)
                values = tensors.numpy(key)
                changed += int(np.count_nonzero(values != values.astype("f2").astype("f")))
                start += len(b)
                total += b.size
            if start != len(a):
                raise ValueError("Unmapped rows")
            blocks += len(stored[2])

        for i, layer in enumerate(state["layers"]):
            for slot, k, parts in projections(dim):
                names = [source_name(f"blk.{i}.{tag}.weight", predictor) for tag, n in parts]
                check(layer[slot], names)
            for slot, tag in [(0, "attn_norm"), (2, "attn_q_norm"), (3, "attn_k_norm"), (5, "ffn_norm")]:
                orig = tensors.numpy(source_name(f"blk.{i}.{tag}.weight", predictor))
                if not np.array_equal(orig, np.asarray(layer[slot])):
                    raise ValueError("Changed normalization")
        if not np.array_equal(
            tensors.numpy(source_name("output_norm.weight", predictor)), np.asarray(state["norm"])
        ):
            raise ValueError("Unexpected output normalization")
        heads = (
            [f"talker.code_predictor.lm_head.{i}.weight" for i in range(15)]
            if predictor
            else ["talker.codec_head.weight"]
        )
        check(state["output"], heads)
        del state
    return dict(
        manifest=digest(root / "manifest.json"),
        model=name,
        revision=upstream["revision"],
        exact=total,
        blocks=blocks,
        f16_rounding_would_change=changed,
        original_bytes=total * 2,
        indexed_bytes=total * 3 // 2 + blocks * 8192,
    )


def talker(model):
    from streamvox import TTSEngine
    from types import SimpleNamespace

    with (
        TemporaryDirectory() as directory,
        TTSEngine(model=model, device="gpu", voice_store_dir=Path(directory) / "voices") as engine,
    ):
        net = engine.runtime
        t = net.talker
        width = net.assets.hidden_dim
        rng = np.random.default_rng(806)

        def data(n):
            return rng.normal(size=(n, width), scale=0.015).astype("f")

        pref = data(131)
        suffix = data(9)
        movements = data(3)
        fingerprint = digest(model / "manifest.json")
        mount = synthetic(Path(directory) / "talker.gguf", "talker", width)

        alternate = data(117)  # the final step crosses the KV allocation boundary

        def run(hit, good=True, *, other=False):
            start = alternate if other else pref
            info = SimpleNamespace(
                total_prompt_tokens=len(start) + len(suffix),
                prefix_fingerprint=fingerprint + ("-b" if other else "-a"),
                prefix_embd=start,
                suffix_embd=suffix,
                trailing_text_embd=None,
            )
            logits, h, found = t.prefill(info)
            if found != hit:
                raise ValueError("Incorrect cache hit")
            out = [logits.copy(), h.copy()]
            for v in movements:
                y, z = t.decode_step(v)
                out.extend([y.copy(), z.copy()])
            t.finish_request(succeeded=good)
            vals = np.concatenate(out)
            if not np.isfinite(vals).all():
                raise ValueError("Invalid adapter result")
            return vals

        a = run(False)
        b = run(True, False)
        alt = run(False, False, other=True)
        replay = run(True, other=True)
        returned = run(False)
        if np.array_equal(a, alt) or not np.array_equal(alt, replay) or not np.array_equal(a, returned):
            raise ValueError("Prefix replay changed after cancelling and switching voices")
        net.preload_adapters([mount])
        c = run(True)
        net.mount_adapters([mount])
        d = run(False)
        z = run(True)
        net.mount_adapters([])
        e = run(False)
        net.mount_adapters([mount])
        y = run(False)
        net.evict_adapter("test")
        f = run(False)
        if (
            not all(np.array_equal(a, v) for v in (b, c, e, f))
            or not all(np.array_equal(d, v) for v in (y, z))
            or np.array_equal(a, d)
            or len(net.talker_adapter_pool)
        ):
            raise ValueError("Stale or inactive Talker adapter")
        return dict(
            restored=True,
            cache_stable=True,
            prefix_switch=True,
            changed_outputs=int((d != a).sum()),
            elements=a.size,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "original", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    proof = audit(args.model, args.original)
    print(proof, flush=True)
    proof["predictor"] = exercise(args.model)
    proof["talker"] = talker(args.model)
    write(args.out, proof)
    print(proof["talker"], flush=True)


if __name__ == "__main__":
    main()
