"""Replay actual Qwen3-TTS prompt embeddings, Talker and 15 local positions on a shared trajectory.

Capture uses the deployed GGUF + Metal and MLX graphs. The control loads only verified upstream
weights, computing directly with PyTorch MPS FP32. It conditions on the same fused real prompt
and feedback embeddings, so this comparison isolates the networks, not preprocessing or WER.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .generate import digest, write
from .probe import Observations, differences, distributions


def select_frames(count, samples):
    if count < 1 or samples < 1:
        raise ValueError("No frames to compare")
    return np.linspace(0, count - 1, min(samples, count), dtype=int)


def talker_batch(items):
    sequences = []
    positions = []
    for case in items:
        initial, inputs = case["initial"], case["inputs"]
        n, count = len(initial), len(case["codes"])
        if not n or not count or count != len(inputs) + 1:
            raise ValueError("Inconsistent prefix or feedback length")
        sequences.append(np.concatenate([initial, inputs]))
        positions.append(np.arange(n - 1, n - 1 + count))
    longest = max(map(len, sequences))
    padded = np.stack([np.pad(x, ((0, longest - len(x)), (0, 0))) for x in sequences])
    indices = np.concatenate([idx + i * longest for i, idx in enumerate(positions)])
    return padded, indices


def capture(args):
    from streamvox import TTSEngine
    from streamvox.families.qwen3.talker import Qwen3Talker
    from streamvox.families.qwen3.predictor import Qwen3CodePredictor

    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    speakers = json.loads(args.voices.read_bytes())
    texts = [line.split("\t", 1)[1] for line in args.corpus.read_text(encoding="utf-8").splitlines() if line]
    original = Qwen3Talker.prefill
    advance = Qwen3Talker.decode_step
    residual = Qwen3CodePredictor.predict_frame
    rows = defaultdict(list)

    def prefill(self, prompt_data, **opts):
        if rows["initial"]:
            raise ValueError("Use only one-segment probe prompts")
        rows["initial"].append(np.concatenate([prompt_data.prefix_embd, prompt_data.suffix_embd]))
        result = original(self, prompt_data, **opts)
        rows["logits"].append(result[0].copy())
        rows["hidden"].append(result[1].copy())
        return result

    def step(self, *a, **opts):
        result = advance(self, *a, **opts)
        rows["inputs"].append(self._fused_buf[0].copy())
        rows["logits"].append(result[0].copy())
        rows["hidden"].append(result[1].copy())
        return result

    def predict(self, *a, **opts):
        result = residual(self, *a, **opts)
        rows["codes"].append(result[0].copy())
        rows["start"].append(self._prefill_buf[0].copy())
        return result

    signature = dict(
        bundle=digest(args.model / "manifest.json"),
        corpus=digest(args.corpus),
        speakers={row["id"]: row["sha256"] for row in speakers},
        frames=args.frames,
    )
    pin = out / "capture.json"
    if pin.exists() and json.loads(pin.read_bytes()) != signature:
        raise ValueError("Do not mix probe conditions")
    write(pin, signature)
    with (
        TTSEngine(model=args.model, device="gpu", voice_store_dir=out / "voices") as engine,
        patch.object(Qwen3Talker, "prefill", prefill),
        patch.object(Qwen3Talker, "decode_step", step),
        patch.object(Qwen3CodePredictor, "predict_frame", predict),
    ):
        print("capture", engine.actual_backends, flush=True)
        for v in speakers:
            name = v["id"]
            if digest(v["reference"]) != v["sha256"] or not name.replace("-", "").isalnum():
                raise ValueError("Invalid voice")
            if name not in engine.list_voices():
                engine.create_voice(name, audio_path=v["reference"], prompt_text=v["prompt"], persist=True)
            for ix in (2, 3, 4, 7):
                target = out / f"{name}-{ix:03d}.npz"
                if target.exists():
                    continue
                rows.clear()
                with closing(
                    engine.stream(texts[ix], voice=name, seed=42, sub_seed=42, max_new_tokens=args.frames)
                ) as stream:
                    for _ in stream:
                        pass
                n = len(rows["codes"])
                if n < 2 or n > args.frames or len(rows["inputs"]) < n - 1:
                    raise ValueError("Missing references")
                data = {k: np.stack(rows[k][:n]) for k in ("logits", "hidden", "codes", "start")}
                data["initial"] = rows["initial"][0]
                data["inputs"] = np.stack(rows["inputs"][: n - 1])
                if not all(np.isfinite(v).all() for v in data.values()):
                    raise ValueError("Invalid activation")
                np.savez(target, **data)
                print(target.stem, n, data["initial"].shape, data["logits"].shape, flush=True)


def predictor_layers(path, trajectories, frames):
    import mlx.core as mx
    from streamvox.backends.apple.qwen_depth import QwenDepth

    assets = None
    if path.name == "qwen_predictor.mlx.json":
        from streamvox.backends.apple.qwen_indexed import IndexedDepth
        from streamvox.families.qwen3.assets import Qwen3Assets

        (core,) = path.parent.glob("clone_*")
        assets = Qwen3Assets(core, precomputed=True)
        net = IndexedDepth(path, assets, max_bytes=1 << 20)
    else:
        net = QwenDepth(path)

    @mx.compile
    def replay(initial, ids):
        cache = None
        layers = []
        logits = []
        x = initial[None]
        for j in range(15):
            updated = []
            states = []
            for i, layer in enumerate(net.layers):
                pair = None if cache is None else cache[2 * i : 2 * i + 2]
                x, k, v = net._block(x, layer, 0 if j == 0 else j + 1, pair, None, i == len(net.layers) - 1)
                states.append(x[0, -1])
                updated.extend((k, v))
            layers.append(mx.stack(states))
            cache = updated
            hidden = mx.fast.rms_norm(x, net.norm, net.eps)
            scores = net._scores(hidden, j)
            logits.append(scores.reshape(-1))
            if j < 14:
                x = net._next_embedding(j, ids[j + 1])
        return mx.stack(layers), mx.stack(logits)

    records = []
    try:
        for trajectory in trajectories:
            for j in select_frames(len(trajectory["codes"]), frames):
                initial, codes = trajectory["start"][j], trajectory["codes"][j]
                h, p = replay(mx.array(initial, dtype=mx.float32), mx.array(codes, dtype=mx.int32))
                mx.eval(h, p)
                records.append((initial, codes, np.asarray(h).copy(), np.asarray(p).copy()))
    finally:
        net.close()
        if assets is not None:
            assets.close()
    return [np.stack(v) for v in zip(*records, strict=True)]


def torch_network(src, inputs, prefix, layers, handle):
    """Fully causal common history. The text-only M-RoPE position planes are identical."""
    import torch
    from torch.nn import functional as F

    x = torch.as_tensor(inputs, dtype=torch.float32, device="mps")
    n, t, _ = x.shape
    theta = 1000000.0 ** (-torch.arange(0, 128, 2, device="mps", dtype=torch.float32) / 128)
    angle = torch.arange(t, dtype=torch.float32, device="mps")[:, None] * theta[None]
    cs, sn = angle.cos(), angle.sin()

    def rotary(h):
        a, b = h.chunk(2, dim=-1)
        return torch.cat([a * cs - b * sn, b * cs + a * sn], dim=-1)

    def weight(name):
        return torch.from_numpy(src.numpy(name + ".weight")).to("mps")

    def norm(h, key):
        return h * torch.rsqrt(torch.mean(h.square(), dim=-1, keepdim=True) + 1e-6) * weight(key)

    for i in range(layers):
        key = prefix + f".layers.{i}."
        z = norm(x, key + "input_layernorm")
        attn = key + "self_attn."

        def reshape(tag, heads):
            y = F.linear(z, weight(attn + tag + "_proj"))
            return y.view(n, t, heads, 128).transpose(1, 2)

        q = rotary(norm(reshape("q", 16), attn + "q_norm"))
        k = rotary(norm(reshape("k", 8), attn + "k_norm"))
        v = reshape("v", 8)
        a = F.scaled_dot_product_attention(
            q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), is_causal=True
        )
        x = x + F.linear(a.transpose(1, 2).reshape(n, t, -1), weight(attn + "o_proj"))
        z = norm(x, key + "post_attention_layernorm")
        mlp = key + "mlp."
        ff = F.silu(F.linear(z, weight(mlp + "gate_proj"))) * F.linear(z, weight(mlp + "up_proj"))
        x = x + F.linear(ff, weight(mlp + "down_proj"))
        handle(i, x)
        if i % 5 == 4:
            torch.mps.synchronize()
    return norm(x, prefix + ".norm")


def compare(args):
    import torch
    import mlx.core as mx
    from torch.nn import functional as F
    from streamvox.families.qwen3.talker import TALKER_ALLOWED_EXTRA_TOKENS
    from tools.apple_checkpoints.export import source_for
    from tools.apple_checkpoints.reader import Tensors

    target = args.out / "probe.json"
    manifest = json.loads((args.model / "manifest.json").read_bytes())
    pin = json.loads((args.out / "capture.json").read_bytes())
    if pin["bundle"] != digest(args.model / "manifest.json"):
        raise ValueError("Incorrect source for these captures")
    src = Tensors(args.original, source_for(manifest["model"])["upstream"])
    paths = sorted(args.out.glob("*.npz"))
    if not paths:
        raise ValueError("Missing captures")
    cases = []
    for file in paths:
        with np.load(file, allow_pickle=False) as sample:
            cases.append({k: sample[k] for k in sample.files})
    records = Observations()
    mx.set_cache_limit(128 << 20)
    if manifest["apple"]["mode"] in {"fp16-indexed-stream", "bf16-indexed-stream", "bf16-indexed-stream32"}:
        binary = args.model / "ckpt" / "qwen_predictor.mlx.json"
    else:
        (binary,) = (args.model / "ckpt").glob("clone_*/qwen3_tts_predictor.f16.gguf")
    first, codes, layers, logits = predictor_layers(binary, cases, args.depth_frames)
    mx.synchronize()
    mx.clear_cache()
    code = "talker.code_predictor"
    base = code + ".model"
    x = np.stack([src.numpy(f"{base}.codec_embedding.{j}.weight", codes[:, j + 1]) for j in range(14)], axis=1)
    projection = code + ".small_to_mtp_projection"
    if projection + ".weight" in src.names:
        x = x @ src.numpy(projection + ".weight").T + src.numpy(projection + ".bias")
    inputs = np.concatenate([first, x], axis=1)

    def local_layer(i, hidden):
        expected = hidden[:, 1:].cpu().numpy()
        records.add(f"predictor/{i}", differences(expected, layers[:, :, i]))

    def weight(name):
        return torch.from_numpy(src.numpy(name + ".weight")).to("mps")

    with torch.inference_mode():
        h = torch_network(src, inputs, base, 5, local_layer)
        for j in range(15):
            ref = F.linear(h[:, j + 1], weight(f"{code}.lm_head.{j}")).cpu().numpy()
            records.add(f"codebook/{j + 1}", distributions(ref, logits[:, j]))
            records.add("predictor/distribution", distributions(ref, logits[:, j]))
        del h, logits
        torch.mps.empty_cache()
        allowed = list(range(2048)) + list(TALKER_ALLOWED_EXTRA_TOKENS)
        # Bound the validation footprint without truncating the recorded context.
        for j in range(0, len(cases), 6):
            group = cases[j : j + 6]
            rows, index = talker_batch(group)
            positions = torch.from_numpy(index.astype("int32")).to("mps")
            actual_hidden = np.concatenate([c["hidden"] for c in group])
            actual_logits = np.concatenate([c["logits"] for c in group])
            h = torch_network(src, rows, "talker.model", 28, lambda i, x: None)
            h = torch.index_select(h.reshape(-1, h.shape[-1]), 0, positions)
            ref = F.linear(h, weight("talker.codec_head")).cpu().numpy()
            records.add("talker/hidden", differences(h.cpu().numpy(), actual_hidden))
            records.add("talker/distribution", distributions(ref[:, allowed], actual_logits[:, allowed]))
            print("verified", j + len(group), len(cases), flush=True)
            del h, ref
            torch.mps.empty_cache()
    stats = records.export()
    write(
        target,
        dict(
            reference="pytorch-mps-fp32",
            model=manifest["model"],
            cases=len(paths),
            pin=pin,
            traces={f.name: digest(f) for f in paths},
            statistics=stats,
        ),
    )
    for key in ["talker/hidden", "talker/distribution", "predictor/distribution"]:
        print(key, {k: r["mean"] for k, r in stats[key].items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("capture", "compare"))
    for name in ("model", "voices", "original", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument(
        "--frames", type=int, default=24, help="Probe positions only. Do not score these as WAV files."
    )
    p.add_argument("--depth-frames", type=int, default=6)
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.tsv"))
    args = p.parse_args()
    (capture if args.mode == "capture" else compare)(args)


if __name__ == "__main__":
    main()
