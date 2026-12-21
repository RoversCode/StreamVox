"""Independent S2 checks against a pinned upstream TransformerBlock on MPS.

Only one upstream block needs to be resident. Replay fixed histories, keeping
the prompt, generated codebooks and which positions are scored identical. Do
not publish the local teacher data. It contains features of reference voices.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import runpy

import numpy as np

from .generate import digest, write
from .probe import candidate_config, differences, distributions
from .report import stats

MODEL = "s2-pro-4b-gguf"
COMMIT = "0f8a12e8a651062fdee9c33a894bdccd3a8513f1"
MODULE_SHA = "62a483d6ba83690ef890d638659fa51a935fa81340b2a23743c7e3b54685eced"
STAGES = ("s2_slow", "s2_fast")


def held_out(root: Path, excluded=("SSB0784", "SSB1055")):
    files = [p for p in sorted(root.glob("*.npz")) if p.stem.rsplit("-", 1)[0] not in excluded]
    if not files:
        raise ValueError("No held-out traces")
    return files


def batch(files, embeddings=None):
    samples, indices = [], []
    for file in files:
        with np.load(file, allow_pickle=False) as trace:
            values, positions = trace["inputs"], trace["positions"]
            n = len(positions)
            if (
                not n
                or positions.shape != (n,)
                or positions.dtype.kind not in "iu"
                or min(positions) < 0
                or max(positions) >= len(values)
                or np.any(positions[1:] <= positions[:-1])
            ):
                raise ValueError("Invalid scored positions")
            if embeddings is None:
                samples.append(values)
                indices.append(positions)
                continue
            codes, condition = trace["codes"], trace["condition"]
            if (
                codes.shape != (n, 10)
                or condition.shape != (n, values.shape[-1])
                or codes.dtype.kind not in "iu"
                or codes.min() < 0
                or codes.max() >= len(embeddings)
            ):
                raise ValueError("Invalid codebook history")
            for j in np.unique(np.linspace(0, n - 1, 6).astype(int)):
                samples.append(np.vstack((condition[j], embeddings[codes[j, :-1]])))
                # Code 0 is already the slow token, so position 0 just seeds the fast cache.
                indices.append(np.arange(1, 10))
    width = max(map(len, samples))
    x = np.stack([np.pad(s, ((0, width - len(s)), (0, 0))) for s in samples])
    targets = np.concatenate([i * width + p for i, p in enumerate(indices)]).astype(np.int32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite voice features")
    return x, targets


def compare(reference, observed, scores=False):
    metrics = differences(reference, observed)
    if scores:
        metrics.update(distributions(reference, observed))
    return {k: stats(v) for k, v in metrics.items()}


def align_tokens(values, targets, alignment):
    """Keep all original positions and append only causally invisible right padding."""
    if alignment < 1:
        raise ValueError("Require a positive row alignment")
    count, width, _ = values.shape
    unit = alignment // math.gcd(count, alignment)
    extra = -width % unit
    if not extra:
        return values, targets
    return np.pad(values, ((0, 0), (0, extra), (0, 0))), targets + (targets // width) * extra


def place(values, targets, shift):
    """Relocate intact histories. The saved probes stay in the original order."""
    size, length, _ = values.shape
    shift = shift % size
    if not shift:
        return values, targets
    return np.roll(values, shift, axis=0), (targets + shift * length) % (size * length)


def teacher(args):
    import torch

    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.reader import Tensors

    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("An MPS device with CPU fallback disabled is required")
    module = args.code / "fish_speech/models/text2semantic/llama.py"
    if digest(module) != MODULE_SHA:
        raise ValueError(f"Use the upstream llama.py at {COMMIT}")
    source = runpy.run_path(str(module), run_name="__s2_checked_teacher__")
    pin = source_for(MODEL)["upstream"]
    src = Tensors(args.original, pin)
    config = source["BaseModelArgs"]._from_fish_qwen3_omni(src.config)
    files = held_out(args.traces, args.exclude.split(","))
    dtype = getattr(torch, args.dtype)
    info = dict(
        torch=torch.__version__,
        commit=COMMIT,
        module_sha256=MODULE_SHA,
        precision=args.dtype,
        backend="mps",
        trace_count=len(files),
        batch_shift=args.shift,
        row_alignment=args.align,
        traces_sha256=hashlib.sha256("".join(map(digest, files)).encode()).hexdigest(),
        weights=pin,
        stages={},
    )
    args.output.mkdir(parents=True, exist_ok=True)

    def tensor(name, rows=slice(None)):
        return torch.from_numpy(np.array(src.numpy(name, rows), copy=True)).to("mps", dtype=dtype)

    with torch.inference_mode():
        for stage in STAGES:
            fast = stage == "s2_fast"
            count = config.n_fast_layer if fast else config.n_layer
            base = "audio_decoder" if fast else "text_model.model"
            cfg = config
            if fast:
                fields = (
                    "dim",
                    "n_head",
                    "n_local_heads",
                    "head_dim",
                    "intermediate_size",
                    "attention_qkv_bias",
                    "attention_qk_norm",
                    "attention_o_bias",
                )
                cfg = dataclasses.replace(config, **{name: getattr(config, "fast_" + name) for name in fields})
            values, targets = batch(files, src.numpy("audio_decoder.embeddings.weight") if fast else None)
            padded, real = align_tokens(values, targets, args.align)
            trial, locations = place(padded, real, args.shift)
            x = torch.from_numpy(trial).to("mps", dtype=dtype)
            idx = torch.from_numpy(locations).long().to("mps")
            if not torch.equal(x.cpu(), torch.from_numpy(trial).to(dtype=dtype)):
                raise RuntimeError("Input conversion changed between host and MPS")

            def selected(hidden):
                return hidden.reshape(-1, cfg.dim).index_select(0, idx)

            length = trial.shape[1]
            # Keep upstream BF16 sine/cosine rounding even for FP32 matmuls.
            freqs = source["precompute_freqs_cis"](length, cfg.head_dim, cfg.rope_base).to("mps")
            mask = torch.ones((1, 1, length, length), device="mps", dtype=torch.bool).tril()
            saved = dict(inputs=values, positions=targets)
            for i in range(count):
                with torch.device("meta"):
                    block = source["TransformerBlock"](cfg, use_sdpa=not fast)
                prefix = f"{base}.layers.{i}."
                state = {k: tensor(prefix + k) for k in block.state_dict()}
                block.load_state_dict(state, strict=True, assign=True)
                x = block.eval()(x, freqs, mask)
                saved[f"layer_{i}"] = selected(x).float().cpu().numpy()
                print(stage, i, x.dtype, flush=True)
                del block, state
            norm = source["RMSNorm"](cfg.dim, eps=cfg.norm_eps)
            norm.load_state_dict({"weight": tensor(base + ".norm.weight")}, assign=True)
            hidden = norm.eval()(selected(x))
            if fast:
                head = tensor("audio_decoder.output.weight")
            else:
                # Tied output, scored on all and only the legal semantic tokens plus EOS.
                rows = np.r_[
                    np.arange(config.semantic_begin_id, config.semantic_end_id + 1), src.config["eos_token_id"]
                ]
                head = tensor("text_model.model.embeddings.weight", rows)
            saved["normalized"] = hidden.float().cpu().numpy()
            saved["logits"] = torch.nn.functional.linear(hidden, head).float().cpu().numpy()
            if not all(np.isfinite(v).all() for v in saved.values()):
                raise ValueError("Invalid upstream output")
            path = args.output / f"{stage}.npz"
            np.savez(path, **saved)
            info["stages"][stage] = dict(
                blocks=count,
                positions=len(targets),
                shape=values.shape,
                execution_shape=trial.shape,
                logits=saved["logits"].shape,
                sha256=digest(path),
            )
            del x, saved, head, hidden
            torch.mps.empty_cache()
    write(args.output / "teacher.json", info)


def replay(args):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer
    from tools.apple_checkpoints.export import source_for
    from streamvox.assets.model_bundle import validate_local_bundle

    mx.set_cache_limit(128 << 20)
    info = json.loads((args.teacher / "teacher.json").read_bytes())
    upstream = source_for(MODEL)["upstream"]
    if info["weights"] != upstream or info["module_sha256"] != MODULE_SHA:
        raise ValueError("Teacher source mismatch")
    validate_local_bundle(args.model, MODEL)
    path = args.model / "manifest.json"
    manifest = json.loads(path.read_bytes())
    result = dict(teacher=info, mlx=mx.__version__, manifest_sha256=digest(path), stages={})
    for stage in STAGES:
        data = args.teacher / f"{stage}.npz"
        count = info["stages"][stage]["blocks"]
        if digest(data) != info["stages"][stage]["sha256"]:
            raise ValueError("Incomplete teacher cache")
        candidate_config(manifest, MODEL, upstream, stage, count)
        net = VoiceTransformer(args.model / "ckpt" / f"{stage}.mlx.json")
        metrics = result["stages"][stage] = {}
        with np.load(data, allow_pickle=False) as target:
            positions = mx.array(target["positions"])
            x = mx.array(target["inputs"], dtype=net.dtype)

            def rows(array):
                return array.reshape(-1, array.shape[-1])[positions]

            for i, layer in enumerate(net.layers):
                x, _, _ = net._block(x, layer, 0)
                name = f"layer_{i}"
                metrics[name] = compare(target[name], np.array(rows(x).astype(mx.float32)))
            hidden = mx.fast.rms_norm(rows(x), net.norm, net.eps)
            metrics["normalized"] = compare(target["normalized"], np.array(hidden.astype(mx.float32)))
            metrics["logits"] = compare(target["logits"], np.array(net.logits(hidden)), scores=True)
            print(stage, metrics["logits"]["kl"], flush=True)
        net.close()
        del x, hidden, layer, net
        gc.collect()
        mx.clear_cache()
    write(args.output, result)


def order_effect(original, rotated):
    """Check the effect of batch position with no changes to weights or precision."""
    return _execution_effect(original, rotated, padding=False)


def padding_effect(original, padded):
    """Compare right padding while keeping batch order and all scored positions fixed."""
    return _execution_effect(original, padded, padding=True)


def _execution_effect(original, other, *, padding):
    folders = original, other
    infos = [json.loads((f / "teacher.json").read_bytes()) for f in folders]
    stage_data = [t.pop("stages") for t in infos]
    shifts = [t.pop("batch_shift", 0) for t in infos]
    alignments = [t.pop("row_alignment", 1) for t in infos]
    if padding and shifts[0] != shifts[1]:
        raise ValueError("Padding study must use the same batch shift")
    if (padding and alignments != [1, 128]) or (not padding and alignments[0] != alignments[1]):
        raise ValueError("Unexpected row alignment for the selected control")
    reference = infos[0]
    if (
        reference != infos[1]
        or reference["module_sha256"] != MODULE_SHA
        or reference["commit"] != COMMIT
        or reference["backend"] != "mps"
    ):
        raise ValueError("Expected identical source, backend, weights and history")
    output = dict(
        torch=reference["torch"],
        precision=reference["precision"],
        shifts=shifts,
        alignments=alignments,
        traces_sha256=reference["traces_sha256"],
        stages={},
    )
    for stage in STAGES:
        files = [folder / (stage + ".npz") for folder in folders]
        meta = [t[stage].copy() for t in stage_data]
        for spec, alignment in zip(meta, alignments, strict=True):
            n, width, hidden = spec["shape"]
            if alignment not in (1, 128) or min(n, width, hidden) < 1:
                raise ValueError("Invalid recorded execution dimensions")
            step = alignment // math.gcd(n, alignment)
            expected = [n, width + (-width % step), hidden]
            if spec.pop("execution_shape", spec["shape"]) != expected:
                raise ValueError("Mismatched execution dimensions")
        if any(m.pop("sha256") != digest(f) for m, f in zip(meta, files, strict=True)) or meta[0] != meta[1]:
            raise ValueError("Incomplete or mismatched teacher cache")
        spec = meta[0]
        if not padding and (shifts[0] - shifts[1]) % spec["shape"][0] == 0:
            raise ValueError("Use a nontrivial shift for each stage")
        rows = output["stages"][stage] = {}
        with np.load(files[0], allow_pickle=False) as a, np.load(files[1], allow_pickle=False) as b:
            if (
                not np.array_equal(a["inputs"], b["inputs"])
                or not np.array_equal(a["positions"], b["positions"])
                or list(a["inputs"].shape) != spec["shape"]
                or a["positions"].shape != (spec["positions"],)
            ):
                raise ValueError("Inconsistent teacher inputs")
            for name in [*(f"layer_{i}" for i in range(spec["blocks"])), "normalized", "logits"]:
                x, y = a[name], b[name]
                if (
                    x.ndim != 2
                    or x.shape[0] != spec["positions"]
                    or (name == "logits" and list(x.shape) != spec["logits"])
                ):
                    raise ValueError("Mismatched teacher outputs")
                values = differences(x, y)
                rows[name] = dict(
                    relative_l2=stats(values["relative_l2"]),
                    above_tenth=int(np.count_nonzero(values["relative_l2"] > 0.1)),
                    exact=int(np.count_nonzero(values["max_abs"] == 0)),
                )
                if name == "logits":
                    rows[name].update({k: stats(v) for k, v in distributions(x, y).items()})
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="action", required=True)
    p = modes.add_parser("teacher")
    for name in ("original", "code", "traces", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    p.add_argument("--exclude", default="SSB0784,SSB1055")
    p.add_argument(
        "--align",
        type=int,
        choices=(1, 128),
        default=1,
        help="Align flattened token rows with right padding before comparing MPS batches",
    )
    p.add_argument("--shift", type=int, default=0, help="Rotate whole batch rows to test position sensitivity")
    p = modes.add_parser("replay")
    for name in ("teacher", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p = modes.add_parser("order")
    for name in ("original", "rotated", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p = modes.add_parser("padding")
    for name in ("original", "padded", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == "padding":
        write(args.output, padding_effect(args.original, args.padded))
        return
    if args.action == "order":
        write(args.output, order_effect(args.original, args.rotated))
        return
    (teacher if args.action == "teacher" else replay)(args)


if __name__ == "__main__":
    main()
