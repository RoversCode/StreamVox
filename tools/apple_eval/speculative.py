"""Feasibility of one draft code + one verified bonus code on real S2 and Breeze traces.

This is a developer probe. It never changes the runtime. A 4-bit proposal uses the
unchanged target KV prefix. We measure the cost of a target-only step, a draft step
and a two-position verification, and the exact overlap of their filtered distributions.
See Leviathan et al., ICML 2023, https://proceedings.mlr.press/v202/leviathan23a.html .
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import copy
import json
from pathlib import Path
import time

import numpy as np

from .generate import digest, write
from .probe import differences
from .report import stats


def verify(target, draft):
    """Acceptance conditional on each proposal token and residual on rejection."""
    p, q = (np.asarray(v, dtype=np.float64) for v in (target, draft))
    if (
        p.shape != q.shape
        or p.ndim != 2
        or any(
            not np.isfinite(v).all() or np.any(v < 0) or not np.allclose(v.sum(-1), 1.0, atol=1e-12, rtol=0)
            for v in (p, q)
        )
    ):
        raise ValueError("Require normalized distributions on a shared vocabulary")
    common = np.minimum(p, q)
    accept = np.divide(common, q, out=np.zeros_like(q), where=q > 0)
    residual = p - common
    total = residual.sum(-1, keepdims=True)
    return accept, np.divide(residual, total, out=p.copy(), where=total > 0)


def policy(name, logits):
    """Reapply the registered sampling order to full GPU logits in float64."""

    def softmax(a):
        v = np.exp(a - a.max(axis=-1, keepdims=True))
        return v / v.sum(axis=-1, keepdims=True)

    x = np.asarray(logits, dtype=np.float64)
    if name == "breeze":
        left = np.partition(x, -50, axis=-1)[:, -50:]
        return softmax(np.where(x >= left.min(-1, keepdims=True), x / 0.9, -np.inf))
    if name != "s2":
        raise ValueError(name)
    top = np.argsort(-x, axis=-1, kind="stable")[:, :30]
    scores = np.take_along_axis(x, top, axis=-1)
    keep = np.ones_like(scores, dtype=bool)
    keep[:, 1:] = np.cumsum(softmax(scores)[:, :-1], axis=-1) <= 0.8
    result = np.zeros_like(x)
    np.put_along_axis(result, top, softmax(np.where(keep, scores / 0.9, -np.inf)), axis=-1)
    return result


def run(args):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer
    from tools.apple_checkpoints.reader import Tensors
    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.voice import layer

    mx.set_cache_limit(160 << 20)
    root = args.model / "ckpt"
    model = json.loads((args.model / "manifest.json").read_bytes())["model"]
    s2 = model == "s2-pro-4b-gguf"
    if not s2 and model != "breeze-tts-2-gguf":
        raise ValueError(model)
    stage, depth, name = ("s2_fast", 9, "s2") if s2 else ("breeze_depth", 15, "breeze")
    target = VoiceTransformer(root / (stage + ".mlx.json"))
    if target.dtype != mx.float16:
        raise ValueError("Use production 8-bit target")
    embedding = target.embedding
    if s2:
        b = np.load(root / "embeddings/fast_embeddings.npy", allow_pickle=False)
        embedding = mx.array(b).view(mx.bfloat16).astype(mx.float16)
    original = Tensors(args.original, source_for(model)["upstream"])
    with np.load(args.moments, allow_pickle=False) as data:
        moments = {k: data[k] for k in data.files}
    draft = copy(target)
    draft.layers = [layer(original, stage, i, mx.float16, [4] * 4, moments) for i in range(len(target.layers))]
    mx.eval(embedding, draft.layers)
    draft_bytes = sum(
        t.nbytes if isinstance(t, mx.array) else sum(w.nbytes for w in t)
        for block in draft.layers
        for t in block
        if t is not None
    )
    entries = []
    for path in sorted(args.traces.glob("*.npz")):
        if path.name.startswith(("SSB0784-", "SSB1055-")):
            continue
        with np.load(path, allow_pickle=False) as f:
            k = len(f["codes"])
            for j in np.linspace(0, k - 1, min(args.frames, k), dtype=int):
                entries.append(
                    (mx.array(f["condition"][j], dtype=target.dtype), mx.array(f["codes"][j], dtype=mx.int32))
                )
    if not entries:
        raise ValueError("Missing held-out activations")
    mx.eval(entries)

    def embed(ids, j):
        return embedding[ids[j] + (0 if s2 else j * 2051)].reshape(1, 1, -1)

    def scores(hidden, j):
        return target.logits(hidden, 0 if s2 else j * 2051, 0 if s2 else 2048)[0]

    def two(x, cache, j):
        new = []
        for i, block in enumerate(target.layers):
            x, k, v = target._block(x, block, j + 1, cache[2 * i : 2 * i + 2])
            new.extend((k, v))
        x = mx.fast.rms_norm(x, target.norm, target.eps)
        return scores(x[:, :1], j), scores(x[:, 1:], j + 1), new

    @mx.compile
    def replay(hidden, ids):
        first = mx.concatenate([hidden.reshape(1, 1, -1), embed(ids, 0)], axis=1)
        _, cache = target.forward(first, 0)
        p, q, parallel, sequential = [], [], [], []
        for j in range(1, depth, 2):
            x = embed(ids, j)
            y = embed(ids, j + 1)
            h, _ = draft.forward(x, j + 1, cache)
            q.append(scores(h, j))
            a, b, _ = two(mx.concatenate([x, y], axis=1), cache, j)
            parallel.extend((a, b))
            h, cache = target.forward(x, j + 1, cache)
            p.append(scores(h, j))
            h, cache = target.forward(y, j + 2, cache)
            sequential.extend((p[-1], scores(h, j + 1)))
        return [mx.stack(x) for x in [p, q, parallel, sequential]]

    acceptance, residual_error, agreement, divergence = [], [], [], []
    diffs = []
    for index, item in enumerate(entries):
        raw = replay(*item)
        mx.eval(raw)
        logits = [np.array(v) for v in raw]
        p, q, a, b = [policy(name, v) for v in logits]
        rates, residual = verify(p, q)
        chance = np.sum(q * rates, axis=-1)
        check = q * rates + (1 - chance[:, None]) * residual
        acceptance.append(chance)
        residual_error.append(float(np.abs(p - check).max()))
        agreement.extend((a.argmax(-1) == b.argmax(-1)).tolist())
        divergence.extend((0.5 * np.abs(a - b).sum(-1)).tolist())
        diffs.extend(differences(*logits[2:])["relative_l2"].tolist())
        if index % 24 == 0:
            print(name, index + 1, len(entries), np.mean(acceptance), flush=True)
    rng = np.random.default_rng(2026)
    # Benchmark three depths; do not time conversion, compilation or CPU scoring.
    by_size = {}
    for j in [1, (depth - 1) // 2, depth - 2]:
        x0, ids = entries[0]
        prefix = mx.concatenate([x0.reshape(1, 1, -1), *[embed(ids, i) for i in range(j)]], axis=1)
        _, cache = target.forward(prefix, 0)
        x = embed(ids, j)
        pair = mx.concatenate([x, embed(ids, j + 1)], axis=1)
        mx.eval(cache, x, pair)

        def one(net):
            def step(x, c):
                h, k = net.forward(x, j + 1, c)
                return scores(h, j), k

            return mx.compile(step)

        funcs = dict(
            single=(one(target), x),
            draft=(one(draft), x),
            verify=(mx.compile(lambda xy, c: two(xy, c, j)), pair),
        )
        times = defaultdict(list)
        for rep in range(33):
            for key in rng.permutation(list(funcs)):
                f, inp = funcs[key]
                start = time.perf_counter()
                values = f(inp, cache)
                mx.eval(values)
                elapsed = (time.perf_counter() - start) * 1000
                if rep >= 3:
                    times[key].append(elapsed)
        by_size[j] = {k: stats(v) for k, v in times.items()}

    mean = float(np.mean(acceptance))
    ratio = np.mean([(r["draft"]["p50"] + r["verify"]["p50"]) / r["single"]["p50"] for r in by_size.values()])
    summary = dict(
        model=model,
        target=digest(args.model / "manifest.json"),
        draft_bits=4,
        draft_bytes=draft_bytes,
        trajectories=len(entries),
        probability_error=max(residual_error),
        acceptance=stats(np.ravel(acceptance)),
        by_position=np.mean(acceptance, axis=0).tolist(),
        target_pair_vs_single=dict(
            tv=stats(divergence), top1_agreement=float(np.mean(agreement)), relative_l2=stats(diffs)
        ),
        measured_ms=by_size,
        ideal_tokens_per_cost=float((1 + mean) / ratio),
        fixed_pair_speedup=float(2 / (ratio + 1 - mean)),
    )
    print(
        name,
        "accept",
        mean,
        "upper estimate",
        summary["ideal_tokens_per_cost"],
        "batch drift",
        summary["target_pair_vs_single"]["tv"]["mean"],
        flush=True,
    )
    write(args.output, summary)
    draft.close()
    target.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "original", "traces", "moments", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--frames", type=int, default=4)
    run(p.parse_args())


if __name__ == "__main__":
    main()
