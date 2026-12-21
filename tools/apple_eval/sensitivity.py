"""Layer-wise replay of real S2/Breeze prompts and generated frame trajectories, without resampling.

Reference: upstream weights with FP32 MLX operations. Held-out roles never contribute to
the calibration moments. Activation statistics and audio candidates are separate outputs.
"""

from __future__ import annotations

import argparse
import gc
import os
import json
from pathlib import Path
import time

# Limit this to the standalone benchmark process. Changing a parent
# application's GPU math policy would invalidate the comparison.
if __name__ == "__main__":
    os.environ["MLX_ENABLE_TF32"] = "0"

import mlx.core as mx
import numpy as np

from streamvox.backends.apple import voice_transformer as vt
from tools.apple_checkpoints.export import source_for
from tools.apple_checkpoints.reader import Tensors
from tools.apple_checkpoints.voice import calibrated, heads, layer, pack, plan_for
from .generate import digest, write
from .legacy import MixedPrecision
from .probe import Observations, choose_projections, differences, distributions, candidate_config

SLOTS = (1, 4, 6, 7)
SCOPES = ("qkv", "out", "gate_up", "down")


def _prototype(stage, src):
    net = object.__new__(vt.VoiceTransformer)
    spec = vt._MODELS[vt.NATIVE_MODELS[stage]]
    net.width, net.eps, net.traditional = spec.width, spec.eps, spec.traditional
    net.n_heads, net.n_kv = spec.queries, spec.kv
    net.is_depth = stage == "breeze_depth"
    net.backbone = stage == "breeze_backbone"
    net.rotary_base = None if net.is_depth else 1e6
    raw = heads(src, stage, mx.float32)
    net.rotary_freqs = raw["rotary_freqs"]
    net.norm, net.embedding, net.output = raw["norm"], raw["embedding"], raw["output"]
    net.activation = mx.compile(vt._swiglu)
    mx.eval(net.norm, net.output, [] if net.embedding is None else net.embedding)
    return net, spec


def _legacy_probe(stage, ckpt):
    if stage.startswith("breeze"):
        return None
    from streamvox.families.s2_pro.assets import S2ProAssets
    from streamvox.families.s2_pro.tokenizer import InferenceTokenizer
    from streamvox.families.s2_pro.prompt_builder import build_role_prefix_prompt

    assets = S2ProAssets(ckpt, num_codebooks=10)
    rng = np.random.default_rng(142)
    codes = rng.integers(0, 4096, (10, 64))
    if stage == "s2_fast":
        hidden = rng.standard_normal((64, 1, 2560)).astype("f") * 0.25
        return mx.array(np.concatenate([hidden, assets.fast_embeddings[codes[:9].T]], axis=1), dtype=mx.float16)
    tokenizer = InferenceTokenizer(str(ckpt / "tokenizer"))
    built = build_role_prefix_prompt(tokenizer, 10, ["你好，今天外面有点冷，记得带上外套。"], [codes])
    emb = assets.build_sequence_embeddings(
        built.values, semantic_begin_id=vt.S2_START, semantic_end_id=vt.S2_START + vt.S2_COUNT - 1
    )
    return mx.array(emb[None], dtype=mx.float16)


def _gguf_head(gguf, stage):
    if stage == "s2_slow":
        rows = np.r_[np.arange(vt.S2_START, vt.S2_START + vt.S2_COUNT), vt.S2_END_OF_TURN]
        return vt._unpack(gguf["token_embd"][rows])
    if stage == "breeze_backbone":
        return vt._unpack(gguf["token_embd"])
    if stage == "breeze_depth":
        return vt._unpack(gguf["output"][: 15 * 2051])
    return vt._unpack(gguf["output"])


def _read_inputs(args, stage, src, net):
    train = set(args.calibration_roles.split(","))
    groups = [[], []]
    for file in sorted(args.traces.glob("*.npz")):
        role = file.stem.rsplit("-", 1)[0]
        groups[int(role not in train)].append(file)
    if args.limit:
        groups = [items[: args.limit] for items in groups]
    if not all(groups):
        raise ValueError("Need both held-out and disjoint calibration speakers")
    depth = stage in {"s2_fast", "breeze_depth"}
    ins = []
    targets = []
    sizes = []
    if depth:
        table = src.numpy("audio_decoder.embeddings.weight") if stage == "s2_fast" else np.array(net.embedding)
    for files in groups:
        for file in files:
            with np.load(file, allow_pickle=False) as arr:
                n = len(arr["positions"])
                if not depth:
                    ins.append(arr["inputs"])
                    targets.append(arr["positions"])
                else:
                    for j in np.unique(np.linspace(0, n - 1, args.depth_frames).astype(int)):
                        ids = arr["codes"][j, :-1]
                        if stage == "breeze_depth":
                            ids = ids + np.arange(len(ids)) * 2051
                        x = np.concatenate([arr["condition"][j : j + 1], table[ids]])
                        ins.append(x)
                        targets.append(np.arange(1, len(x)))
        sizes.append(len(ins))
    length = max(map(len, ins))

    def offset(i, pos):
        return np.asarray(pos, dtype=np.int32) + length * i

    train_rows = np.concatenate([offset(i, np.arange(len(ins[i]))) for i in range(sizes[0])])
    valid_rows = np.concatenate([offset(i, targets[i]) for i in range(sizes[0], sizes[1])])
    x = mx.array(np.stack([np.pad(row, ((0, length - len(row)), (0, 0))) for row in ins]))
    counts = {
        "calibration": len(groups[0]),
        "held_out": len(groups[1]),
        "test_positions": len(valid_rows),
        "calibration_positions": len(train_rows),
        "shape": x.shape,
    }
    return x, mx.array(train_rows), mx.array(valid_rows), counts


def _convert_layer(fp, mode, stage, index, total, powers):
    fitted = mode.startswith("fit")
    method = mode.replace("fit", "q")
    dtype, plan = plan_for(method, stage, total, {})
    converted = []
    for j, slot in enumerate(fp):
        if j not in SLOTS:
            converted.append(None if slot is None else slot.astype(dtype))
            continue
        column = SLOTS.index(j)
        bits = plan[index][column]
        weight = slot[0].astype(dtype)
        if fitted:
            converted.append(calibrated(weight, bits, mx.array(powers[f"{stage}.{index}.{column}"])))
        else:
            converted.append(pack(weight, bits))
    mx.eval(converted)
    return tuple(converted)


def _rows(x, idx):
    return x.reshape(-1, x.shape[-1])[idx]


def _host(x):
    return np.array(x.astype(mx.float32))


def _scores(stage, x, w):
    if stage == "breeze_depth":
        # The complete set of 2048 legal tokens in each of the 15 depth heads.
        y = x.reshape(-1, 15, 1024).transpose(1, 0, 2)
        head = w.reshape(15, 2051, 1024)[:, :2048]
        return (y @ head.swapaxes(-1, -2)).transpose(1, 0, 2).reshape(-1, 2048)
    return x @ w.T


def run_stage(args, src, stage, powers):
    start = time.perf_counter()
    net, spec = _prototype(stage, src)
    inputs, calibration, positions, summary = _read_inputs(args, stage, src, net)
    modes = args.modes.split(",")
    candidate = None
    if "candidate" in modes:
        if args.candidate is None:
            raise ValueError("Pass --candidate for checkpoint replay")
        expected = source_for(args.bundle.name)["upstream"]
        manifest = json.loads((args.candidate / "manifest.json").read_bytes())
        summary["candidate_schedule"] = candidate_config(
            manifest, args.bundle.name, expected, stage, spec.blocks
        )
        candidate = vt.VoiceTransformer(args.candidate / "ckpt" / (stage + ".mlx.json"))
    states = {
        k: inputs.astype(candidate.dtype if k == "candidate" else mx.bfloat16 if k == "bf16" else mx.float16)
        for k in modes
    }
    validation = positions[:: max(1, len(positions) // 64)][:64]
    selected = calibration[:: max(1, len(calibration) // 96)][:96]
    summary["schedule"] = {}
    summary["threshold"] = args.threshold
    summary["thresholds"] = {"8": args.threshold, "6": args.threshold6, "4": args.threshold4}
    summary["adaptive_bits"] = args.adaptive_bits
    obs = Observations()
    hidden = inputs
    old = vt.NATIVE_MODELS[stage]
    ckpt = args.bundle / "ckpt"
    path = ckpt / old
    gguf = vt._tensors(path, spec)
    gguf_head = _gguf_head(gguf, stage)
    probe = _legacy_probe(stage, ckpt)
    print(stage, summary, flush=True)
    with path.open("rb") as stream:
        for i in range(spec.blocks):
            fp = layer(src, stage, i, mx.float32, [0] * 4)
            prefix = f"blk.{i}."
            g = {
                k[len(prefix) :]: v.read(stream.fileno()) if isinstance(v, vt._Projection) else v
                for k, v in gguf.items()
                if k.startswith(prefix)
            }
            samples = []

            def collect(x, w):
                v = vt._linear(x, w)
                idx = len(samples)
                activation = _rows(x, calibration)
                power = mx.mean(mx.square(activation), axis=0)
                power = mx.maximum(power / mx.maximum(mx.mean(power), 1e-20), 1e-5)
                powers[f"{stage}.{i}.{idx}"] = _host(power)
                samples.append(
                    (_rows(x, validation), _rows(v, validation), _rows(x, selected), _rows(v, selected))
                )
                mx.eval(samples[-1])
                return v

            hidden, _, _ = net._block(hidden, fp, 0, project=collect)
            mx.eval(hidden)
            expected = _host(_rows(hidden, positions))
            for mode in modes:
                if mode == "adaptive":
                    row = [0] * 4
                    params = list(_convert_layer(fp, "fp16", stage, i, spec.blocks, powers))
                    for bits, threshold in [(8, args.threshold), (6, args.threshold6), (4, args.threshold4)]:
                        if bits < args.adaptive_bits:
                            break
                        test_layer = _convert_layer(fp, f"fit{bits}", stage, i, spec.blocks, powers)
                        errors = []
                        for k, (_, _, x, y) in enumerate(samples):
                            prediction = vt._linear(x.astype(mx.float16), test_layer[SLOTS[k]])
                            delta = differences(_host(y), _host(prediction))
                            errors.append(delta["relative_l2"])
                            prefix = "calibration" if bits == 8 else f"calibration{bits}"
                            obs.add(f"{prefix}/{i}/{SCOPES[k]}", delta)
                        row = choose_projections(np.stack(errors, axis=1), threshold, bits=bits, fallback=row)
                        for selected_bits, pos in zip(row, SLOTS, strict=True):
                            if selected_bits == bits:
                                params[pos] = test_layer[pos]
                        del test_layer
                    summary["schedule"][str(i)] = row
                    params = tuple(params)
                elif mode == "candidate":
                    params = candidate.layers[i]
                elif mode == "legacy":
                    params, probe = MixedPrecision._layer(net, g, probe)
                    mx.eval(params, [] if probe is None else probe)
                elif mode == "gguf":
                    params = net._layer(g)
                else:
                    params = _convert_layer(fp, mode, stage, i, spec.blocks, powers)
                prev = states[mode]
                for k, (x, y, _, _) in enumerate(samples):
                    test = vt._linear(x.astype(prev.dtype), params[SLOTS[k]])
                    error = differences(_host(y), _host(test))
                    obs.add(f"{mode}/{i}/{SCOPES[k]}", error)
                state, _, _ = net._block(prev, params, 0)
                mx.eval(state)
                states[mode] = state
                obs.add(f"{mode}/{i}/hidden", differences(expected, _host(_rows(state, positions))))
                del state, params, prev
            samples.clear()
            del g, fp
            print(
                stage,
                "layer",
                i + 1,
                round(time.perf_counter() - start, 2),
                round(mx.get_peak_memory() / 2**20),
                flush=True,
            )
            if i % 4 == 3:
                gc.collect()
    reference = mx.fast.rms_norm(_rows(hidden, positions), net.norm, net.eps)
    reference_logits = _host(_scores(stage, reference, net.output))
    for mode, state in states.items():
        w = gguf_head if mode in {"gguf", "legacy"} else net.output.astype(state.dtype)
        norm = (
            mx.array(gguf["output_norm"]).astype(state.dtype)
            if mode in {"gguf", "legacy"}
            else net.norm.astype(state.dtype)
        )
        if mode == "candidate":
            w, norm = candidate.output, candidate.norm
        final = mx.fast.rms_norm(_rows(state, positions), norm, net.eps)
        obs.add(mode + "/final", differences(_host(reference), _host(final)))
        logits = _host(_scores(stage, final, w))
        for j in range(0, len(logits), 128):
            obs.add(mode + "/distribution", distributions(reference_logits[j : j + 128], logits[j : j + 128]))
    results = obs.export()
    for mode in modes:
        print(
            "KL",
            stage,
            mode,
            {k: round(v["mean"], 8) for k, v in results[mode + "/distribution"].items()},
            flush=True,
        )
    if candidate is not None:
        candidate.close()
    summary.update(seconds=round(time.perf_counter() - start, 3), statistics=results)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "traces", "original", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--modes", default="bf16,fp16,gguf,q8,fit8,q6,fit6,q4,fit4,mxfp8,mix34,legacy")
    p.add_argument("--threshold", type=float, default=0.0045)
    p.add_argument("--adaptive-bits", type=int, choices=(4, 6, 8), default=8)
    p.add_argument("--threshold6", type=float, default=0.018)
    p.add_argument("--threshold4", type=float, default=0.076)
    p.add_argument(
        "--candidate", type=Path, help="Replay projections and heads from a complete on-disk Apple checkpoint"
    )
    p.add_argument("--stage")
    p.add_argument("--limit", type=int)
    p.add_argument("--depth-frames", type=int, default=6)
    p.add_argument("--calibration-roles", default="SSB0784,SSB1055")
    args = p.parse_args()
    if args.candidate is not None:
        from streamvox.assets.model_bundle import validate_local_bundle

        validate_local_bundle(args.candidate, args.bundle.name, verify_model_sha256=True)
        if "candidate" not in args.modes.split(","):
            args.modes += ",candidate"
    if os.environ.get("MLX_ENABLE_TF32") != "0":
        raise RuntimeError("Run this module in a fresh process with MLX_ENABLE_TF32=0")
    # Detect unintended TF32 dispatch on the current hardware before trusting
    # any FP32 reference. This is an arithmetic check, not an inference timing.
    rng = np.random.default_rng(17)
    a = rng.standard_normal((25, 1024), dtype="f")
    b = rng.standard_normal((1152, 1024), dtype="f")
    ref = a.astype("d") @ b.astype("d").T
    observed = np.asarray(mx.array(a) @ mx.array(b).T)
    residual = float(np.linalg.norm(observed - ref) / np.linalg.norm(ref))
    if not np.isfinite(residual) or residual >= 5e-6:
        raise RuntimeError(f"Reference matrix precision check failed: {residual}")
    mx.set_cache_limit(192 << 20)
    s2 = args.bundle.name.startswith("s2-")
    stages = ["s2_slow", "s2_fast"] if s2 else ["breeze_backbone", "breeze_depth"]
    if args.stage:
        if args.stage not in stages:
            raise ValueError("stage mismatch")
        stages = [args.stage]
    src = Tensors(args.original, source_for(args.bundle.name)["upstream"])
    powers = {}
    output = dict(
        reference_math=dict(precision="float32", MLX_ENABLE_TF32=0, matmul_relative_l2=residual),
        candidate_manifest=digest(args.candidate / "manifest.json") if args.candidate else None,
        sources=digest(args.traces / "fingerprint.json"),
        calibration_roles=args.calibration_roles,
        files={p.name: digest(p) for p in sorted(args.traces.glob("*.npz"))},
        stages={},
    )
    for stage in stages:
        output["stages"][stage] = run_stage(args, src, stage, powers)
        np.savez_compressed(args.out.with_suffix(".npz"), **powers)
        write(args.out, output)
        if "adaptive" in args.modes.split(","):
            write(args.out.with_suffix(".plan.json"), {k: v["schedule"] for k, v in output["stages"].items()})
        gc.collect()
        mx.clear_cache()


if __name__ == "__main__":
    main()
