"""Check the actual 2+1+...+1 depth schedule against dense BF16, one KV per branch."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from .generate import write, digest
from .probe import differences, distributions, Observations


def frames(folder, count, excluded):
    for file in sorted(folder.glob("*.npz")):
        if any(file.stem.startswith(name + "-") for name in excluded):
            continue
        with np.load(file, allow_pickle=False) as raw:
            codes, states = raw["codes"], raw["condition"]
            if codes.shape != (len(states), 16) or states.shape[1] != 1024 or not len(codes):
                raise ValueError("Not a Breeze depth trace")
            if np.any((codes < 0) | (codes >= 2048)) or not np.isfinite(states).all():
                raise ValueError("Invalid depth inputs")
            for ix in np.unique(np.linspace(0, len(codes) - 1, count, dtype=int)):
                yield np.array(states[ix]), np.array(codes[ix], dtype="i")


def compile_depth(net):
    """Return every 2048-way distribution and unrounded hidden state on the production schedule."""
    import mlx.core as mx

    def go(h, ids):
        logits, hidden = [], []
        cache = None
        for book in range(15):
            x = net.embedding[book * 2051 + ids[book]].reshape(1, 1, -1)
            x = mx.broadcast_to(x, (h.shape[0], 1, h.shape[-1]))
            if not book:
                x = mx.concatenate([h[:, None, :], x], axis=1)
            y, cache = net.forward(x, book + 1 if book else 0, cache)
            hidden.append(y[:, -1, :].astype(mx.float32))
            logits.append(net.logits(y, book * 2051, 2048))
        return mx.stack(hidden), mx.stack(logits)

    return mx.compile(go)


def check(args):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer
    from streamvox.assets.model_bundle import validate_local_bundle

    roots = args.reference, args.candidate
    spec = []
    for folder in roots:
        validate_local_bundle(folder, "breeze-tts-2-gguf", verify_model_sha256=True)
        spec.append(json.loads((folder / "manifest.json").read_bytes())["apple"])
    if [x["mode"] for x in spec] != ["bf16", "bf16-indexed-depth"] or spec[0]["sources"] != spec[1]["sources"]:
        raise ValueError("Expected a source-matched comparison with original BF16")
    fused = [VoiceTransformer(p / "ckpt/breeze_depth.mlx.json") for p in roots]
    steps = []
    for net in fused:
        if net.dtype != mx.bfloat16:
            raise ValueError("Depth model is not BF16")

        steps.append(compile_depth(net))

    samples = list(frames(args.traces, args.frames, set(args.exclude.split(","))))
    if len(samples) < 2:
        raise ValueError("At least two held-out activation samples required")
    out = dict(manifests=[digest(x / "manifest.json") for x in roots], frames=len(samples), conditions={})
    mx.set_cache_limit(128 << 20)
    try:
        for count in (1, 2):
            ledger = Observations()
            different = total = hidden_changed = 0
            for pos, (state, codes) in enumerate(samples):
                # Two distinct recorded conditions, one shared previous code per book.
                # Tests the branch geometry without assuming a specific CFG scale.
                states = [state] if count == 1 else [state, samples[(pos + 1) % len(samples)][0]]
                x = mx.array(np.stack(states)).astype(mx.bfloat16)
                ids = mx.array(codes)
                (a, b), (c, d) = [tuple(map(np.asarray, f(x, ids))) for f in steps]
                hidden_changed += int(np.count_nonzero(a != c))
                different += int(np.count_nonzero(b != d))
                total += int(b.size)
                ledger.add("hidden", differences(a, c))
                ledger.add("distribution", distributions(b.reshape(-1, 2048), d.reshape(-1, 2048)))
            result = dict(
                logits=total,
                changed_logits=different,
                changed_hidden=hidden_changed,
                statistics=ledger.export(),
            )
            out["conditions"][str(count)] = result
            print(
                "branches", count, "logits", total, "different", different, "hidden", hidden_changed, flush=True
            )
            write(args.out, out)
    finally:
        steps.clear()
        for net in fused:
            net.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["reference", "candidate", "traces", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--frames", type=int, default=6)
    p.add_argument("--exclude", default="SSB0784,SSB1055")
    check(p.parse_args())
