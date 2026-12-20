"""Build and evaluate a stand-alone acoustic-code draft offline.

The optional render action instruments a dedicated tools.apple_eval.generate
process. This file and the low-bit proposals are not required by the SDK.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from streamvox.backends.apple.checkpoint import save_component, load_component
from streamvox.backends.apple.precise import product
from streamvox.backends.apple.voice_transformer import VoiceTransformer
from . import generate
from .generate import digest, write
from .report import stats
from .verified_depth import Verification, distribution, project


def build(args):
    from tools.apple_checkpoints.export import _identical, source_for
    from tools.apple_checkpoints.reader import Tensors
    from tools.apple_checkpoints.voice import layer

    target = VoiceTransformer(args.model / "ckpt" / (args.stage + ".mlx.json"))
    count = len(target.layers)
    sources = source_for(args.family)
    manifest = json.loads((args.model / "manifest.json").read_bytes())
    meta = manifest["apple"]
    if meta["calibration_sha256"] != digest(args.moments) or meta["sources"]["upstream"] != sources["upstream"]:
        raise ValueError("Use the same pinned source and activation statistics as the target")
    if args.share_bytes:
        from .planes import decompose

        def split(source):
            row = list(source)
            for slot in (1, 4, 6, 7):
                if len(row[slot]) != 1:
                    row[slot] = decompose(row[slot])
            return tuple(row)

        bits = 4
        state = {"layers": [split(original) for original in target.layers]}
        target.close()
    else:
        target.close()
        original = Tensors(args.original, sources["upstream"])
        with np.load(args.moments, allow_pickle=False) as cal:
            moments = {k: cal[k] for k in cal.files}
        bits = 4 if args.draft_bits is None else args.draft_bits
        state = {
            "layers": [layer(original, args.stage, i, mx.float16, [bits] * 4, moments) for i in range(count)]
        }
    info = {
        "target": args.pin,
        "group_size": 32,
        "bits": bits,
        "moments": digest(args.moments),
        "upstream": sources["upstream"]["revision"],
    }
    if args.share_bytes:
        info["mapping"] = "q8-high-and-low"
    name = args.stage + "_draft"
    save_component(args.draft, name, state, provenance=info)
    if not _identical(state, load_component(args.draft, name, {"layers"})):
        raise ValueError("Draft layout mismatch")
    print("Verified draft", args.stage, digest(args.draft), flush=True)


def check(args):
    """Teacher-forced multi-row vs serial logits plus randomized end-to-end frame costs."""
    net = VoiceTransformer(args.model / "ckpt" / (args.stage + ".mlx.json"))
    emb = net.embedding
    if args.s2:
        table = np.load(args.model / "ckpt/embeddings/fast_embeddings.npy", allow_pickle=False)
        emb = mx.array(table).view(mx.bfloat16).astype(mx.float16)
    modes = ["serial", "coupled", "residual"]
    nets = {
        mode: Verification(net, emb, args.draft, s2=args.s2, width=args.width, mode=mode) for mode in modes[1:]
    }
    # Both variants use the same mapped weights. No two-draft memory claim.
    depth = 9 if args.s2 else 15
    decoder = nets["coupled"]

    def logits(h, i):
        return net.logits(h, 0 if args.s2 else i * 2051, 0 if args.s2 else 2048)[0]

    @mx.compile
    def serial(h, first, r):
        x = mx.concatenate([h.reshape(1, 1, -1), decoder.embed(first, 0)], axis=1)
        cache = None
        codes = [first]
        for j in range(depth):
            state, cache = net.forward(x, j + 1 if j else 0, cache)
            _, z = distribution(logits(state, j), r[j], args.s2)
            if j < depth - 1:
                x = decoder.embed(z, j + 1)
            codes.append(z)
        return mx.stack(codes)

    @mx.compile
    def teacher(h, ids):
        x = mx.concatenate([h.reshape(1, 1, -1), decoder.embed(ids[0], 0)], axis=1)
        state, cache = net.forward(x, 0)
        checked, prefix_cache = decoder.net.forward(x, 0)
        baseline = [logits(state, 0)]
        verified = [logits(checked, 0)]
        for j in range(1, depth, args.width):
            end = min(j + args.width, depth)
            xs = [decoder.embed(ids[i], i) for i in range(j, end)]
            ys = mx.concatenate(xs, axis=1)
            next_cache = []
            for index, layer in enumerate(decoder.net.layers):
                past = prefix_cache[2 * index : 2 * index + 2]
                ys, k, v = decoder.net._block(ys, layer, j + 1, past, project=project)
                next_cache.extend((k, v))
            prefix_cache = next_cache
            ys = mx.fast.rms_norm(ys, net.norm, net.eps)
            for i, z in enumerate(xs):
                state, cache = net.forward(z, j + i + 1, cache)
                baseline.append(logits(state, j + i))
                verified.append(logits(ys[:, i : i + 1], j + i))
        return mx.stack(baseline), mx.stack(verified)

    mx.set_cache_limit(192 << 20)
    data = []
    for path in sorted(args.traces.glob("*.npz")):
        if path.stem.startswith(("SSB0784", "SSB1055")):
            continue
        with np.load(path, allow_pickle=False) as f:
            for pos in np.linspace(0, len(f["codes"]) - 1, 4, dtype=int):
                data.append((mx.array(f["condition"][pos], dtype=net.dtype), int(f["codes"][pos, 0])))
    if not data:
        raise ValueError("No activation trajectories")
    mx.eval([hidden for hidden, _ in data])
    rng = np.random.default_rng(820)
    values = {mode: [] for mode in modes}
    pairs = 0
    elements = different = 0
    for i, (h, token) in enumerate(data[:4] + data):
        seed = int(rng.integers(0, 1 << 60))
        out = {}
        for mode in rng.permutation(modes):
            sampler = np.random.default_rng(seed)
            t = time.perf_counter()
            if mode == "serial":
                out[mode] = np.asarray(
                    serial(
                        h, mx.array(token, dtype=mx.int32), mx.array(sampler.random(depth), dtype=mx.float32)
                    )
                )
            else:
                out[mode] = nets[mode].frame(h, token, sampler)
            ms = (time.perf_counter() - t) * 1.0e3
            if i >= 4:
                values[mode].append(ms)
        if i < 4:
            continue
        pairs += int(np.array_equal(out["coupled"], out["serial"]))
        a, b = teacher(h, mx.array(out["residual"], dtype=mx.int32))
        mx.eval(a, b)
        different += int((np.asarray(a) != np.asarray(b)).sum())
        elements += a.size
        if (i - 3) % 12 == 0:
            print("Compared", i - 3, "equivalent", pairs, "changed", different, elements, flush=True)
    report = {
        "manifest": args.pin,
        "draft": digest(args.draft),
        "width": args.width,
        "proposal_bits": json.loads(args.draft.read_bytes())["provenance"]["bits"],
        "storage": json.loads(args.draft.read_bytes())["provenance"].get("mapping", "separate"),
        "n": len(data),
        "exact_coupled_frames": pairs,
        "logits": elements,
        "different": different,
        "methods": {},
    }
    for name, times in values.items():
        info = {
            "ms": stats(times),
            "relative": stats(np.divide(values["serial"], times)),
            "speedup": float(sum(values["serial"]) / sum(times)),
        }
        if name != "serial":
            info.update(proposed=nets[name].proposed, accepted=nets[name].accepted)
        report["methods"][name] = info
        print(name, "speedup", round(info["speedup"], 4), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write(args.out, report)
    for obj in nets.values():
        obj.close()
    net.close()
    if pairs != len(data) or different:
        raise ValueError("Verification does not preserve serial predictions")


@contextmanager
def measured(args):
    """Restrict experimental patching to one dedicated profiling process and restore on any exit."""
    from streamvox.backends.apple.breeze_depth import BreezeDepth
    from streamvox.families.s2_pro.apple import AppleFastStage

    cls = AppleFastStage if args.s2 else BreezeDepth
    original, close = cls.__init__, cls.close
    serial_breeze = BreezeDepth.frame
    counters = []

    def opened(self, *a, **kw):
        original(self, *a, **kw)
        net = self._model if args.s2 else self.model
        embedding = self._embedding if args.s2 else self.model.embedding
        self.proposals = Verification(net, embedding, args.draft, s2=args.s2, width=args.width, mode=args.mode)
        counters.append(self.proposals)

    def cleanup(self):
        if hasattr(self, "proposals"):
            self.proposals.close()
        return close(self)

    def fast(
        self, semantic_token, hidden_state, semantic_begin_id, num_codebooks, temperature, top_p, top_k, rng
    ):
        if (temperature, top_p, top_k, num_codebooks) != (0.9, 0.8, 30, 10):
            raise ValueError("Use S2 default sampling")
        return self.proposals.frame(
            mx.array(hidden_state), max(0, min(4095, semantic_token - semantic_begin_id)), rng
        )

    def breeze(self, hidden, first, sampler, parameters):
        # Breeze warms up both branches even for single-branch synthesis.
        # Preserve the stock two-branch graph and count only verified frames.
        if hidden.shape[0] == 2 and parameters.cfg_scale == 4.0:
            return serial_breeze(self, hidden, first, sampler, parameters)
        if (
            hidden.shape[0] != 1
            or not parameters.do_sample
            or (parameters.temperature, parameters.top_k, parameters.top_p) != (0.9, 50, 1.0)
        ):
            raise ValueError("Use single-branch default sampling")
        return self.proposals.frame(product(mx.array(hidden), self.conditioner), first, sampler.rng)

    with ExitStack() as ctx:
        ctx.enter_context(patch.object(cls, "__init__", opened))
        ctx.enter_context(patch.object(cls, "close", cleanup))
        ctx.enter_context(
            patch.object(cls, "_generate_codes" if args.s2 else "frame", fast if args.s2 else breeze)
        )
        yield counters


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("build", "check", "render"))
    for key in ("original", "moments", "model", "draft", "traces", "out"):
        p.add_argument("--" + key, type=Path, required=key in {"model", "draft"})
    p.add_argument(
        "--draft-bits",
        type=int,
        choices=(2, 3, 4, 6),
        help="Offline proposals only. Does not change the verifier or the target distribution.",
    )
    p.add_argument(
        "--share-bytes",
        action="store_true",
        help="Offline reversible split of each Q8 target byte, using the high nibble for proposals",
    )
    p.add_argument("--width", type=int, choices=(2, 3, 4))
    p.add_argument("--mode", choices=("coupled", "residual"), default="residual")
    args, other = p.parse_known_args()
    f = args.model / "manifest.json"
    args.pin = digest(f)
    args.family = json.loads(f.read_bytes())["model"]
    if args.family not in {"s2-pro-4b-gguf", "breeze-tts-2-gguf"}:
        p.error("Unsupported model")
    args.s2 = args.family.startswith("s2")
    args.stage = "s2_fast" if args.s2 else "breeze_depth"
    args.width = args.width or (4 if args.s2 else 3)
    if args.action != "render" and other:
        p.error("Unexpected arguments")
    if args.action != "build" and args.draft_bits is not None:
        p.error("--draft-bits is only for offline build")
    if args.share_bytes and (args.action != "build" or args.draft_bits is not None):
        p.error("Use --share-bytes alone with build")
    if args.action == "build":
        if not args.original or not args.moments:
            p.error("Need --original and --moments")
        build(args)
        return
    if json.loads(args.draft.read_bytes())["provenance"]["target"] != args.pin:
        raise ValueError("Cannot verify with a draft built for a different target")
    if args.action == "check":
        if not args.traces or not args.out:
            p.error("Need --traces and --out")
        check(args)
        return
    config = dict(draft=digest(args.draft), width=args.width, acceptance=args.mode)
    sys.argv = [sys.argv[0], "--model", str(args.model), *other]
    with measured(args) as counters:
        generate.main(experiment=config)
    print("draft counters", [(d.steps, d.proposed, d.accepted) for d in counters], flush=True)


if __name__ == "__main__":
    main()
