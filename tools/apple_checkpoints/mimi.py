"""Offline Mimi encoder. Both sources contain the same original FP32 tokenizer."""

from __future__ import annotations

import numpy as np
import mlx.core as mx

from .export import verified_weight


def packed(checkpoint):
    weights = {}

    def get(key):
        value = checkpoint.get_tensor("encoder." + key)
        if value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError("Missing or invalid original FP32 parameter " + key)
        return value

    keys = sorted(
        name.removeprefix("encoder.")
        for name in checkpoint.keys()
        if name.startswith("encoder.encoder.") or name == "encoder.downsample.conv.weight"
    )
    if len(keys) != 29:
        raise ValueError(f"Unexpected number of Mimi convolutions ({len(keys)})")
    for key in keys:
        value = get(key)
        if value.ndim == 3:
            value = np.ascontiguousarray(value.transpose(0, 2, 1))
        weights[key] = mx.array(value)
    for i in range(8):
        p = f"encoder_transformer.layers.{i}."
        for k in (
            "input_layernorm.weight",
            "input_layernorm.bias",
            "post_attention_layernorm.weight",
            "post_attention_layernorm.bias",
            "mlp_layer_scale.scale",
            "self_attn_layer_scale.scale",
        ):
            weights[p + k] = mx.array(get(p + k))
        for k in ("mlp.fc1.weight", "mlp.fc2.weight", "self_attn.o_proj.weight"):
            weights[p + k] = mx.array(np.ascontiguousarray(get(p + k).T))
        qkv = np.concatenate([get(p + f"self_attn.{s}_proj.weight") for s in "qkv"])
        weights[p + "qkv"] = mx.array(np.ascontiguousarray(qkv.T))
    for name, depth in (("semantic", 1), ("acoustic", 15)):
        p = "quantizer." + name + "_residual_vector_quantizer."
        weights[name] = mx.array(np.ascontiguousarray(get(p + "input_proj.weight")[:, :, 0].T))
        for i in range(depth):
            key = p + f"layers.{i}.codebook."
            book = get(key + "embed_sum") / np.maximum(get(key + "cluster_usage")[:, None], 1.0e-5)
            if book.shape != (2048, 256) or not np.isfinite(book).all():
                raise ValueError("Unexpected encoder vector quantizer")
            w = weights[name + str(i)] = mx.array(book)
            weights[name + str(i) + ".norm"] = mx.sum(w * w, axis=-1)
    mx.eval(weights)
    return weights


def pack_mimi(builder, original):
    from safetensors import safe_open

    src = builder.sources["upstream"]
    filename = (
        "audio_tokenizer/model.safetensors"
        if builder.model == "breeze-tts-2-gguf"
        else "speech_tokenizer/model.safetensors"
    )
    path = verified_weight(original, src, filename)
    with safe_open(path, framework="np") as ckpt:
        weights = packed(ckpt)
    builder.pack(
        "mimi_encoder",
        {"w": weights},
        {
            "file": filename,
            "sha256": src["files"][filename]["sha256"],
            "dtype": "float32",
            "sample_rate": 24000,
            "frame_samples": 1920,
            "codebooks": 16,
        },
    )
