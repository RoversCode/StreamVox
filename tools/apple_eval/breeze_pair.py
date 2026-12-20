"""Breeze two-branch backbone replay. Preserve both histories, varying instruction lengths."""

from __future__ import annotations
import argparse
from pathlib import Path
import time
import numpy as np

from .generate import digest, write
from .report import stats


def streams(traces, frames):
    if len(traces) < 2 or frames < 1:
        raise ValueError("Need at least two recorded trajectories")
    for i, (x, split) in enumerate(traces):
        y, other = traces[(i + 1) % len(traces)]
        if (
            x.ndim != 2
            or y.ndim != 2
            or y.shape[1] != x.shape[1]
            or not 1 <= split < len(x)
            or not 1 <= other < len(y)
        ):
            raise ValueError("Incompatible histories")
        yield x[:split], y[:other], x[split : split + frames]


class _Inline:
    @staticmethod
    def call(method, *args, **kwargs):
        return method(*args, **kwargs)


def replay(model, traces, frames):
    import mlx.core as mx

    from streamvox.assets.model_bundle import validate_local_bundle
    from streamvox.backends.apple.breeze_backbone import BreezeBackbone
    from streamvox.backends.apple.breeze_cfg import step

    validate_local_bundle(model, "breeze-tts-2-gguf", verify_model_sha256=True)
    dataset = []
    for path in sorted(traces.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            dataset.append((data["inputs"], int(data["positions"][0]) + 1))
    net = BreezeBackbone(model / "ckpt/breeze_backbone.mlx.json", 4096, _Inline())
    paired = mx.compile(lambda x, ofs, caches, valid: step(net.model, x, ofs, caches, valid))
    mx.set_cache_limit(128 << 20)
    ms = [[], []]
    changed = [0, 0]
    values = [0, 0]
    different_prefixes = steps = 0
    options = dict(seq_ids=(0, 1), extract_embeddings=True, extract_logits=True)
    try:
        for a, b, series in streams(dataset, frames):
            net.invalidate_all()
            prefixes = [a, b]
            different_prefixes += int(len(a) != len(b))
            for i, row in enumerate(prefixes):
                net._advance(i, 0, row[None])
            histories = [net._cache, net._cache]
            for j, row in enumerate(series):
                x = np.stack([row, row])
                positions = [len(a) + j, len(b) + j]
                ys = [None, None]
                for path in [(steps + 1) % 2, steps % 2]:
                    net._cache = histories[path]
                    net._positions = positions.copy()
                    net._paired = paired if path else None
                    t = time.perf_counter()
                    ys[path] = net.step_embeddings(x, positions=positions, **options)
                    ms[path].append((time.perf_counter() - t) * 1000)
                    histories[path] = net._cache
                for i, (old, new) in enumerate(zip(*ys, strict=True)):
                    assert old.shape == new.shape and np.isfinite(old).all() and np.isfinite(new).all()
                    values[i] += old.size
                    changed[i] += int(np.count_nonzero(old != new))
                steps += 1
            same = mx.stack(
                [
                    mx.array_equal(c, d)
                    for r, s in zip(*histories, strict=True)
                    for c, d in zip(r, s, strict=True)
                ]
            )
            if not mx.all(same).item():
                raise ValueError(f"KV discrepancy after {steps} steps, changed logits/hidden {changed}")
    finally:
        net.close()
    return dict(
        manifest=digest(model / "manifest.json"),
        trajectories=len(dataset),
        unequal_lengths=different_prefixes,
        steps=steps,
        logits=values[0],
        hidden=values[1],
        changed_logits=changed[0],
        changed_hidden=changed[1],
        kv_identical=True,
        serial_ms=stats(ms[0]),
        paired_ms=stats(ms[1]),
    )


def main():
    import sys

    if sys.argv[1:2] == ["serial"]:
        from unittest.mock import patch
        from .generate import main as generate

        sys.argv.pop(1)
        with patch("streamvox.backends.apple.breeze_cfg.can_pair", return_value=False):
            generate(experiment={"breeze_guidance": "serial"})
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = replay(args.model, args.traces, args.frames)
    print(result, flush=True)
    write(args.out, result)
    if result["changed_logits"] or result["changed_hidden"]:
        raise RuntimeError("Breeze paired backbone parity failed")


if __name__ == "__main__":
    main()
