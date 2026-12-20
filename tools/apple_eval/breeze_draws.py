"""Developer control for separating PyTorch MPS sampling draws from MLX model math.

Validate the exponential-race method against the actual upstream speech
sampler before reusing its independent draws. Never substitute ground-truth
outputs or recorded speech probabilities into the streaming model.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .generate import digest, write

SEEDS = (17, 2026)


def choose(probs, draws):
    p, q = map(np.asarray, (probs, draws))
    if (
        p.shape != q.shape
        or p.ndim != 1
        or not len(p)
        or not np.isfinite(p).all()
        or not np.isfinite(q).all()
        or q.min() <= 0
        or p.min() < 0
        or not p.max()
    ):
        raise ValueError("Invalid exponential race")
    return int(np.argmax(p / q))


def schedule(widths):
    if len(widths) < 17 or len(widths) % 16 != 1:
        raise ValueError("Unknown control and residual cadence")
    a, b = widths[:2]
    if a != 2052 or b not in (2048, 2051) or any(v != (b if i % 16 else a) for i, v in enumerate(widths)):
        raise ValueError("Unexpected sampling vocabulary")
    return a, b


def record(args):
    import gc
    import torch
    from .breeze_reference import render

    ref = args.reference
    root = args.draws
    root.mkdir(parents=True, exist_ok=True)
    info = dict(torch=torch.__version__, seeds={})
    for seed in SEEDS:
        calls = []
        sample = torch.multinomial

        def observed(probs, *a, **kw):
            result = sample(probs, *a, **kw)
            if (
                probs.device.type != "mps"
                or probs.dtype != torch.float32
                or not probs.is_contiguous()
                or probs.ndim != 2
                or probs.shape[0] != 1
                or result.numel() != 1
            ):
                raise ValueError(
                    f"Unexpected sampling distribution: {probs.shape} {probs.dtype} {probs.stride()}"
                )
            calls.append((probs.detach().clone(), result.detach().clone()))
            return result

        out = root / f"witness-{seed}"
        if out.exists() and list(out.glob("*.wav")):
            raise FileExistsError("Use a fresh witness directory")
        case = f"design4-003-{seed}-000"
        config = argparse.Namespace(
            original=args.original,
            code=args.code,
            tokenizer=args.tokenizer,
            design=args.design,
            output=out,
            speakers=[3],
            sentences=[3],
            seeds=[seed],
        )
        with patch.object(torch, "multinomial", observed):
            render(config)
        # Transformers generation hooks can retain model cycles. Reclaim
        # the first checkpoint before loading the next witness on a 16 GB Mac.
        gc.collect()
        torch.mps.empty_cache()
        widths = [p.shape[1] for p, _ in calls]
        print(seed, len(widths), widths[:18], flush=True)
        a, b = schedule(widths)
        with np.load(ref / (case + ".npz"), allow_pickle=False) as data:
            codes = np.asarray(data["codes"])
        expected = [*codes.ravel().tolist(), 2051]
        selected = [int(t.item()) for _, t in calls]
        if selected != expected:
            raise ValueError("The upstream witness did not reproduce the recorded codes")
        torch.manual_seed(seed)
        # MPS PyTorch 2.12.1 samples one category by an independent Exp(1)
        # race over the complete probability vector, including zero entries.
        noise = np.empty((750, a + 15 * b), dtype=np.float32)
        differences = 0
        for i in range(750):
            row = [torch.empty((1, n), device="mps").exponential_(1.0) for n in [a] + 15 * [b]]
            noise[i] = torch.cat(row, dim=1).cpu().numpy()[0]
            if i * 16 < len(calls):
                for j, r in enumerate(row):
                    k = i * 16 + j
                    if k >= len(calls):
                        break
                    p, t = calls[k]
                    differences += int(choose(p.cpu().numpy()[0], r.cpu().numpy()[0]) != selected[k])
        print(seed, "draws", len(expected), "mismatches", differences, flush=True)
        if differences or noise.min() <= 0 or not np.isfinite(noise).all():
            raise ValueError("Wrong RNG stream or invalid exponential draws")
        f = root / f"exp-{seed}.npy"
        np.save(f, noise, allow_pickle=False)
        info["seeds"][str(seed)] = dict(
            main=a, depth=b, verified=len(expected), changed=differences, sha256=digest(f)
        )
        calls.clear()
        del noise
        torch.mps.empty_cache()
    write(root / "witness.json", info)


def depth(model):
    import mlx.core as mx
    from streamvox.backends.apple.breeze_depth import depth_probabilities
    from streamvox.backends.apple.precise import product

    def frame(hidden, first, draws):
        if model.conditioner is not None:
            hidden = product(hidden, model.conditioner)
        hidden = hidden.astype(model.model.dtype)
        cache = None
        codes = [first]
        for j in range(15):
            x = model.model.embedding[codes[-1] + j * 2051].reshape(1, 1, -1)
            if j == 0:
                x = mx.concatenate([hidden[:, None, :], x], axis=1)
            h, cache = model.model.forward(x, 0 if j == 0 else j + 1, cache)
            scores = model.model.logits(h, start=j * 2051, count=2048)[0]
            probs = depth_probabilities(scores, 0.9, 50, 1.0, False)
            codes.append(mx.argmax(probs / draws[j, :2048]).astype(mx.int32))
        return mx.stack(codes)

    return mx.compile(frame)


def replay(root):
    import mlx.core as mx
    from streamvox.stages.sampler import UnifiedSampler
    from streamvox.backends.apple.breeze_depth import BreezeDepth
    from . import generate

    witness = json.loads((root / "witness.json").read_bytes())
    data = {}
    for seed in SEEDS:
        meta = witness["seeds"][str(seed)]
        f = root / f"exp-{seed}.npy"
        if meta["sha256"] != digest(f) or meta["changed"] or meta["verified"] < 17:
            raise ValueError("Unverified draw stream")
        data[seed] = np.load(f, allow_pickle=False, mmap_mode="r")
    state = {}
    base, inner, render = UnifiedSampler.sample, BreezeDepth.frame, generate.measure

    def main_sample(self, logits, params, **kwargs):
        if "draws" not in state:
            return base(self, logits, params, **kwargs)
        if (
            kwargs.get("negative_logits") is not None
            or params.temperature != 0.9
            or params.top_k != 50
            or params.top_p != 1
            or not params.do_sample
            or params.repetition_penalty != 1.1
        ):
            raise ValueError("Only default unconstrained single-speaker generation")
        scores, start, extras = self._extract_candidates(logits, None, params)
        if start or extras or len(scores) != 2052:
            raise ValueError("Unexpected semantic vocabulary")
        self._apply_penalties_and_mask(scores, start, extras, params, kwargs.get("history_set"))
        scores /= params.temperature
        threshold = np.partition(scores, -50)[-50]
        p = np.exp(np.where(scores >= threshold, scores - scores.max(), -np.inf))
        return choose(p, state["draws"][len(state["frames"]), :2052])

    def sample_depth(self, hidden, first, sampler, parameters):
        if "draws" not in state:
            return inner(self, hidden, first, sampler, parameters)
        if (
            hidden.shape[0] != 1
            or parameters.temperature != 0.9
            or parameters.top_k != 50
            or parameters.top_p != 1
            or not parameters.do_sample
            or parameters.cfg_scale != 1
        ):
            raise ValueError("Only default single-branch depth sampling")
        if "step" not in state:
            state["step"] = depth(self)
        row = state["draws"][len(state["frames"]), 2052:].reshape(15, -1)
        values = state["step"](mx.array(hidden), mx.array(first, dtype=mx.int32), mx.array(row))
        result = np.asarray(values, dtype=np.int64)
        state["frames"].append(result)
        return result

    def measure(engine, voice, text, seed, options, wav):
        if engine.model != "breeze-tts-2-gguf" or not voice.startswith("design"):
            raise ValueError("Pass the Breeze voice design panel")
        state.update(draws=data[seed], frames=[])
        try:
            result = render(engine, voice, text, seed, options, wav)
            np.savez(wav.with_suffix(".npz"), codes=np.stack(state["frames"]))
            return result
        finally:
            del state["draws"], state["frames"]

    with (
        patch.object(UnifiedSampler, "sample", main_sample),
        patch.object(BreezeDepth, "frame", sample_depth),
        patch.object(generate, "measure", measure),
    ):
        generate.main(experiment=dict(sampler="MPS multinomial Exp(1) replay", witness=witness))
    state.clear()


def main():
    import sys

    if sys.argv[1:2] == ["render"]:
        root = Path(sys.argv[2])
        del sys.argv[1:3]
        return replay(root)
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("draws", "reference", "original", "code", "tokenizer", "design"):
        p.add_argument("--" + field, type=Path, required=True)
    record(p.parse_args())


if __name__ == "__main__":
    main()
