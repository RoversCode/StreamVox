"""S2-Pro and Breeze MLX authoring. Start from original tensors, never from a quantized copy."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from streamvox.backends.apple.voice_transformer import (
    NATIVE_MODELS,
    S2_COUNT,
    S2_END_OF_TURN,
    S2_START,
    _MODELS,
)

from .reader import Tensors


def pack(w, bits, group=32):
    """Keep unquantized heads/norms. Non-dense projections are packed exactly once."""
    if not bits:
        return (mx.contiguous(w),)
    if bits in {"mxfp4", "mxfp8"}:
        return mx.quantize(w, group_size=32, bits=int(bits[-1]), mode=bits)
    if bits not in (2, 3, 4, 6, 8):
        raise ValueError(f"Unsupported precision: {bits}")
    return mx.quantize(w, bits=bits, group_size=group)


def calibrated(w, bits, power):
    """Weighted least-squares fit of affine scale and bias to real input second moments.

    Keep integer codes fixed. Round the proposed parameters to their actual deployment
    dtype, then accept each group only if its weighted error fell. Statistics are
    supplied by the offline evaluator, never derived from an end user's voice.
    """
    group = 32
    if bits not in (2, 3, 4, 6, 8) or power.shape != (w.shape[-1],):
        raise ValueError("Wrong precision or input dimension for calibration")
    encoded, scales, biases = pack(w, bits, group)
    weights = power.astype(mx.float32).reshape(1, -1, group)
    weights = weights / mx.maximum(mx.sum(weights, axis=-1, keepdims=True), 1e-25)

    def reduce(x):
        return mx.sum(x * weights, axis=-1, keepdims=True)

    chunks = []
    for start in range(0, w.shape[0], 256):
        sl = slice(start, start + 256)
        a0, b0 = scales[sl], biases[sl]
        idx = mx.dequantize(encoded[sl], mx.ones(a0.shape), mx.zeros(b0.shape), bits=bits, group_size=group)
        idx = idx.reshape(*a0.shape, group)
        values = w[sl].astype(mx.float32).reshape(idx.shape)
        mean = reduce(idx)
        center = idx - mean
        variance = reduce(center * center)
        target = reduce(values)
        slope = reduce(center * (values - target)) / mx.maximum(variance, 1e-10)
        a = slope.astype(a0.dtype).astype(mx.float32)
        b = (target - a * mean).astype(b0.dtype).astype(mx.float32)
        old_loss = reduce(mx.square(idx * a0[..., None] + b0[..., None] - values))
        loss = reduce(mx.square(idx * a + b - values))
        accept = (loss < old_loss) & (variance > 1e-9) & mx.isfinite(loss)
        fit = (
            mx.where(accept, a, a0[..., None]).squeeze(-1).astype(a0.dtype),
            mx.where(accept, b, b0[..., None]).squeeze(-1).astype(b0.dtype),
        )
        mx.eval(fit)
        chunks.append(fit)
    s, b = (mx.concatenate(each) for each in zip(*chunks, strict=True))
    return encoded, s, b


def plan_for(mode, stage, count, override):
    default = {
        "bf16": 0,
        "fp16": 0,
        "fp32": 0,
        "q8": 8,
        "q6": 6,
        "q4": 4,
        "q3": 3,
        "mix34": 4,
        "mxfp4": "mxfp4",
        "mxfp8": "mxfp8",
        "q8hq": 8,
    }[mode]
    dtype = {"bf16": mx.bfloat16, "fp32": mx.float32}.get(mode, mx.float16)
    rows = []
    for i in range(count):
        config = [default] * 4
        if mode == "mix34" and stage.startswith("s2"):
            config = [4, 3 if stage.endswith("slow") else 4, 3, 3]
        if mode == "mix34" and stage.endswith("backbone"):
            config = [8] * 4
        if mode == "q8hq" and (stage.endswith(("fast", "depth")) or i in {0, count - 1}):
            config = [0] * 4
        row = override.get(stage, {}).get(str(i), config)
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError(f"Expected QKV, O, gate/up and down bit schedule for {stage}:{i}")
        rows.append(row)
    return dtype, rows


def permute(w, heads, stage):
    if stage == "s2_slow":
        return w.reshape(heads, 64, 2, -1).transpose(0, 2, 1, 3).reshape(w.shape)
    if stage == "breeze_depth":
        return w.reshape(heads, 2, 64, -1).transpose(0, 2, 1, 3).reshape(w.shape)
    return w


def layer(src, stage, i, dtype, schedule, powers=None):
    spec = _MODELS[NATIVE_MODELS[stage]]
    base = {
        "s2_slow": "text_model.model",
        "s2_fast": "audio_decoder",
        "breeze_backbone": "backbone_model",
        "breeze_depth": "depth_decoder.model",
    }[stage]

    def read(name):
        return src.array(f"{base}.layers.{i}.{name}.weight", dtype)

    qn = kn = None
    if stage.startswith("s2"):
        pre, post = read("attention_norm"), read("ffn_norm")
        q, k, v = mx.split(read("attention.wqkv"), [4096, 5120], axis=0)
        if stage == "s2_slow":
            qn, kn = (permute(read(f"attention.{letter}_norm"), 1, stage) for letter in "qk")
        out = read("attention.wo")
        gate, up, down = (read(f"feed_forward.w{j}") for j in (1, 3, 2))
    else:
        pre, post = read("input_layernorm"), read("post_attention_layernorm")
        q, k, v, out = (read(f"self_attn.{letter}_proj") for letter in "qkvo")
        if stage == "breeze_backbone":
            qn, kn = (read(f"self_attn.{letter}_norm") for letter in "qk")
        gate, up, down = (read(f"mlp.{name}_proj") for name in ("gate", "up", "down"))
    qkv = mx.concatenate([permute(q, spec.queries, stage), permute(k, spec.kv, stage), v])
    gate_up = mx.concatenate([gate, up])
    packed = []
    for idx, (w, bits) in enumerate(zip((qkv, out, gate_up, down), schedule, strict=True)):
        if powers is not None and bits in (2, 3, 4, 6, 8):
            packed.append(calibrated(w, bits, mx.array(powers[f"{stage}.{i}.{idx}"])))
        else:
            packed.append(pack(w, bits))
    values = (pre, packed[0], qn, kn, packed[1], post, packed[2], packed[3])
    mx.eval(values)
    return values


def heads(src, stage, dtype):
    def read(name):
        return src.array(name + ".weight", dtype)

    embed = freqs = None
    if stage == "s2_slow":
        row = "text_model.model.embeddings.weight"
        rows = np.r_[np.arange(S2_START, S2_START + S2_COUNT), S2_END_OF_TURN]
        output = mx.array(src.numpy(row, rows), dtype=dtype)
        norm = read("text_model.model.norm")
    elif stage == "s2_fast":
        output, norm = read("audio_decoder.output"), read("audio_decoder.norm")
    elif stage == "breeze_backbone":
        output, norm = read("lm_head"), read("backbone_model.norm")
    else:
        from tools.breeze_reference.gguf_export import _rope_factors

        config = src.config["depth_decoder_config"]
        freqs = mx.array(_rope_factors(config)) * mx.power(
            mx.array(float(config["rope_theta"])), mx.arange(0, 128, 2) / 128
        )
        norm = read("depth_decoder.model.norm")
        head = read("depth_decoder.codebooks_head")
        output = head.transpose(0, 2, 1).reshape(15 * 2051, 1024)
        p = src.numpy("depth_decoder.model.inputs_embeds_projector.weight")
        # BLAS FP32, as in the validated GGUF exporter. Only store the 15 input codebooks.
        emb = src.numpy("depth_decoder.model.embed_tokens.weight", slice(0, 15 * 2051))
        embed = mx.array(emb @ p.T, dtype=dtype)
    return dict(norm=norm, embedding=embed, output=mx.contiguous(output), rotary_freqs=freqs)


def table(path, src, key):
    raw = src.raw(key)
    if raw.dtype != np.uint16 or raw.ndim != 2:
        raise ValueError(f"Expected BF16 table: {key}")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.save(path, raw, allow_pickle=False)


def index_bfloat(weight):
    from .dictionary import subdivide

    if weight.dtype != mx.bfloat16:
        raise ValueError("Expected original BF16 input")
    words = np.asarray(mx.contiguous(weight).view(mx.uint16))
    return tuple(mx.array(v) for v in subdivide(words))


def indexed_layer(tensors, *, full=False):
    """Replace four original BF16 matrices with verified, reversible storage."""
    parts = list(tensors)
    for index in (1, 4, 6, 7):
        projection = parts[index]
        if len(projection) != 1 or projection[0].dtype != mx.bfloat16:
            raise ValueError("Only an original BF16 projection can be indexed")
        parts[index] = index_bfloat(projection[0])
    if full:
        for index in (0, 2, 3, 5):
            if parts[index] is not None:
                parts[index] = parts[index].astype(mx.float32)
    return tuple(parts)


def index_stage(mode, stage):
    """Select only the short, within-frame branch when prompt prefill must stay dense."""
    if mode == "bf16-indexed-depth":
        return stage in {"breeze_depth", "s2_fast"}
    return mode in {"bf16-indexed", "bf16-indexed-fp32"}


def convert(
    b, original: Path, mode: str, plan: Path | None, calibration: Path | None, *, mimi=False, fp32_dac=False
):
    requested = mode
    full = mode == "bf16-indexed-fp32"
    indexed = any(index_stage(mode, stage) for stage in NATIVE_MODELS)
    if indexed:
        if plan or calibration:
            raise ValueError("Reversible indexing does not use a precision plan or calibration")
        mode = "bf16"
    mx.set_cache_limit(128 << 20)
    src = Tensors(original, b.sources["upstream"])
    override = json.loads(plan.read_bytes()) if plan else {}
    stats = None
    if calibration:
        with np.load(calibration, allow_pickle=False) as data:
            stats = {k: np.array(data[k]) for k in data.files}
        if any(arr.ndim != 1 or not np.isfinite(arr).all() or arr.min() < 0 for arr in stats.values()):
            raise ValueError("Invalid activation statistics")
    s2 = b.model == "s2-pro-4b-gguf"
    if s2:
        for name in sorted(b.inputs):
            if name.startswith("tokenizer/") or name in {"codec_true_streaming_meta.json"}:
                b.reuse(name)
        for slot, key in (
            ("text", "text_model.model.embeddings"),
            ("fast", "audio_decoder.embeddings"),
            ("codebook", "audio_decoder.codebook_embeddings"),
        ):
            table(b.ckpt / "embeddings" / f"{slot}_embeddings.npy", src, key + ".weight")
        stages = ("s2_slow", "s2_fast")
        from .s2_codec import convert as export_s2_codec

        export_s2_codec(b, original, full=fp32_dac)
    else:
        from .breeze import frontend

        if mimi:
            from .mimi import pack_mimi

            pack_mimi(b, original)
        frontend(b, src, mode, mimi=mimi, index_text=full)
        stages = ("breeze_backbone", "breeze_depth")
        from .qwen_codec import pack_breeze

        pack_breeze(b, original, full=fp32_dac)
    precision = {"tables": "BF16", "decoder": "FP16/FP32", "encoder": "FP32"}
    if fp32_dac:
        precision["decoder"] = "FP32"
    if mimi:
        precision["encoder"] = "Mimi MLX FP32"
    for stage in stages:
        count = _MODELS[NATIVE_MODELS[stage]].blocks
        dtype, schedule = plan_for(mode, stage, count, override)
        compute = mx.float32 if full else dtype
        state = heads(src, stage, compute)
        state["layers"] = (layer(src, stage, i, dtype, row, stats) for i, row in enumerate(schedule))
        precision[stage] = dict(compute=str(compute), projections=schedule)
        if index_stage(requested, stage):
            state["layers"] = (indexed_layer(item, full=full) for item in state["layers"])
            precision[stage]["storage"] = "BF16 / reversible uint12 dictionary"
        b.pack(stage, state, dict(**precision[stage], group_size=32, order=["qkv", "out", "gate_up", "down"]))
        del state
    if not s2:
        precision["text"] = "BF16 indexed / FP32" if full else ("BF16/FP32" if mode == "bf16" else "FP16/FP32")
    from streamvox.assets.verified_files import cached_sha256

    extra = {"calibration_sha256": cached_sha256(calibration)} if calibration else {}
    if indexed and not full:
        extra["requires"] = ["bfloat-simd"]
    b.finish(precision, mode=requested, **extra)
