"""Replay real Breeze prefixes, KV updates and all 15 depth heads on Metal.

In a separate process with MLX_ENABLE_TF32=0, record a dense FP32 control
from the original BF16 parameters. Compare deployed kernels using their
normal math settings. Never sample or substitute ground-truth logits.
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import numpy as np

from .generate import digest, write
from .probe import Observations, differences, distributions

MODEL = "breeze-tts-2-gguf"


def inputs(folder):
    samples = []
    hashes = []
    for path in sorted(folder.glob("*.npz")):
        h = digest(path)
        if h in hashes:
            raise ValueError("Duplicate recorded trajectory")
        hashes.append(h)
        with np.load(path, allow_pickle=False) as data:
            try:
                trace = {k: data[k] for k in ("inputs", "positions", "condition", "codes")}
            except KeyError as e:
                raise ValueError("Incomplete Breeze trace") from e
        x, positions, cond, codes = trace.values()
        n = positions.size
        if (
            n < 2
            or positions.shape != (n,)
            or positions.dtype.kind not in "iu"
            or x.ndim != 2
            or x.shape[1] != 2048
            or len(x) < n
            or len(x) > 4096
            or not np.array_equal(positions, np.arange(len(x) - n, len(x)))
            or cond.shape != (n, 1024)
            or codes.shape != (n, 16)
            or codes.dtype.kind not in "iu"
            or codes.min() < 0
            or codes.max() >= 2048
            or not np.isfinite(x).all()
            or not np.isfinite(cond).all()
        ):
            raise ValueError("Malformed Breeze trace")
        samples.append(trace)
    if len(samples) < 2:
        raise ValueError("Need at least two independent traces")
    return samples, hashes


def compare(h, observed_h, scores, observed_scores):
    if h.ndim < 2 or not h.size or not scores.size or h.shape[:-1] != scores.shape[:-1]:
        raise ValueError("Unaligned score and hidden histories")
    ledger = Observations()
    ledger.add("hidden", differences(h, observed_h))
    ledger.add("distribution", distributions(scores, observed_scores))
    return dict(
        positions=int(np.prod(h.shape[:-1])),
        logits=scores.size,
        different=int(np.count_nonzero(scores != observed_scores)),
        **ledger.export(),
    )


def dense(src, stage):
    import mlx.core as mx
    from tools.apple_checkpoints.voice import layer
    from .sensitivity import _prototype

    net, spec = _prototype(stage, src)
    net.output_q8 = None
    net.dtype = mx.float32
    net.layers = []
    for i in range(spec.blocks):
        data = layer(src, stage, i, mx.float32, [0] * 4)
        mx.eval(data)
        net.layers.append(data)
    return net


def backbone(net, samples):
    import mlx.core as mx
    from streamvox.backends.apple.breeze_backbone import BreezeBackbone
    from .breeze_pair import _Inline

    # Use the actual prefix and page update functions. Do not construct a
    # second checkpoint just to install the dense diagnostic projection.
    stream = object.__new__(BreezeBackbone)
    stream.model = net
    stream.worker = _Inline()
    stream.n_ctx = 4096
    stream._paired = None
    stream._step = mx.compile(stream._decode_one)
    hidden, scores = [], []
    try:
        for sample in samples:
            stream.invalidate_all()
            previous = 0
            for last in sample["positions"]:
                stop = int(last) + 1
                h, y = stream._advance(0, previous, sample["inputs"][None, previous:stop])
                previous = stop
                hidden.append(h.copy())
                scores.append(y.copy())
    finally:
        stream.close()
    return {"backbone_hidden": np.stack(hidden), "backbone_scores": np.stack(scores)}


def depth(net, samples):
    import mlx.core as mx
    from .depth_replay import compile_depth

    conditions = np.concatenate([x["condition"] for x in samples])
    codes = np.concatenate([x["codes"] for x in samples])
    f = compile_depth(net)
    outputs = {}
    try:
        for branches in (1, 2):
            states = []
            scores = []
            for i, (cond, ids) in enumerate(zip(conditions, codes, strict=True)):
                hidden = np.stack([cond, conditions[(i + 1) % len(conditions)]][:branches])
                h, y = f(mx.array(hidden, dtype=net.dtype), mx.array(ids, dtype=mx.int32))
                mx.eval(h, y)
                states.append(np.array(h))
                scores.append(np.array(y))
            outputs[f"depth{branches}_hidden"] = np.stack(states)
            outputs[f"depth{branches}_scores"] = np.stack(scores)
    finally:
        del f
        net.close()
    return outputs


def run(args):
    import mlx.core as mx
    from streamvox.assets.model_bundle import validate_local_bundle
    from streamvox.backends.apple.voice_transformer import VoiceTransformer
    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.reader import Tensors

    mx.set_cache_limit(128 << 20)
    if not mx.metal.is_available():
        raise ValueError("Use Metal")
    data, hashes = inputs(args.traces)
    source = source_for(MODEL)["upstream"]
    identity = dict(source=source, traces=hashes, mlx=mx.__version__, device=mx.device_info()["device_name"])
    file, meta = args.control, args.control.with_suffix(".json")
    if args.original:
        if os.environ.get("MLX_ENABLE_TF32") != "0" or file.exists() or meta.exists() or args.out:
            raise ValueError("Use a new control and disable TF32 explicitly")
        src = Tensors(args.original, source)
        out = backbone(dense(src, "breeze_backbone"), data)
        mx.clear_cache()
        out.update(depth(dense(src, "breeze_depth"), data))
        with file.open("xb") as dest:
            np.savez(dest, **out)
        write(meta, dict(identity=identity, sha256=digest(file), math="fp32"))
        print("dense", len(data), digest(file))
        return

    if not args.out:
        raise ValueError("Need an aggregate output path")
    control = json.loads(meta.read_bytes())
    if control != dict(identity=identity, sha256=digest(file), math="fp32"):
        raise ValueError("Mismatched control, device or traces")
    validate_local_bundle(args.candidate, MODEL, verify_model_sha256=True)
    manifest = args.candidate / "manifest.json"
    apple = json.loads(manifest.read_bytes())["apple"]
    if apple["sources"]["upstream"] != source:
        raise ValueError("Wrong upstream revision")
    output = dict(
        control_sha256=control["sha256"],
        source_revision=source["revision"],
        traces=len(data),
        candidate_manifest=digest(manifest),
        mode=apple["mode"],
        tf32=os.getenv("MLX_ENABLE_TF32", "default"),
        stages={},
    )

    def model(k):
        return VoiceTransformer(args.candidate / "ckpt" / f"breeze_{k}.mlx.json")

    deployed = backbone(model("backbone"), data)
    mx.clear_cache()
    deployed.update(depth(model("depth"), data))
    with np.load(file, allow_pickle=False) as reference:
        for k in ("backbone", "depth1", "depth2"):
            a, b = k + "_hidden", k + "_scores"
            value = compare(reference[a], deployed[a], reference[b], deployed[b])
            output["stages"][k] = value
            print(
                k,
                value["positions"],
                value["distribution"]["kl"]["mean"],
                value["distribution"]["argmax_flip"]["mean"],
            )
    write(args.out, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("control", "traces"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--original", type=Path)
    mode.add_argument("--candidate", type=Path)
    args = parser.parse_args()
    if args.control.suffix != ".npz":
        parser.error("Use an .npz control")
    run(args)


if __name__ == "__main__":
    main()
