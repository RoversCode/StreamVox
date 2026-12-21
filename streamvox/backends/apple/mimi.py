"""Native 24 kHz prompt encoder shared by the dual-decoder and Qwen3 families.

The full context transformer sees every preceding frame. A small convolutional overlap
bounds memory without inventing padding at an internal window boundary.
"""

from __future__ import annotations

import math
from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import load_component
from .precise import product


def windows(length):
    # Strides 4,5,6,8 give 960 input samples per step. With the initial convolution,
    # residual blocks and final 3-tap layer, the full receptive field is 4280.
    for start in range(0, length, 128 * 960):
        origin = max(start - 4 * 960, 0)
        yield origin, min(length, start + 128 * 960), (start - origin) // 960


def downsample(x, weight):
    return mx.conv1d(
        mx.concatenate([x[:, :1], x[:, :1], x] + ([x[:, -1:]] if x.shape[1] % 2 else []), axis=1),
        weight,
        stride=2,
    )


def _front(w, audio):
    def elu(x):
        return mx.where(x >= 0, x, mx.expm1(x))

    def conv(x, key, stride=1):
        weight = w[key + ".conv.weight"]
        pads = (weight.shape[1] - stride, -x.shape[1] % stride)
        return mx.conv1d(mx.pad(x, ((0, 0), pads, (0, 0))), weight, stride=stride) + w[key + ".conv.bias"]

    x = conv(mx.array(audio).reshape(1, -1, 1), "encoder.layers.0")
    for i, stride in enumerate((4, 5, 6, 8)):
        layer = 3 * i + 1
        p = f"encoder.layers.{layer}.block."
        x = x + conv(elu(conv(elu(x), p + "1")), p + "3")
        x = conv(elu(x), f"encoder.layers.{layer + 2}", stride)
        mx.eval(x)
    return conv(elu(x), "encoder.layers.14")


def _context(w, x):
    n = x.shape[1]

    def rope(z):
        return mx.fast.rope(z, 64, traditional=False, base=10000.0, scale=1.0, offset=0)

    def norm(x, key):
        return mx.fast.layer_norm(x, w[key + ".weight"], w[key + ".bias"], 1.0e-5)

    for j in range(8):
        p = f"encoder_transformer.layers.{j}."
        z = norm(x, p + "input_layernorm")
        q, k, v = mx.split(product(z, w[p + "qkv"]).reshape(1, n, 24, 64).transpose(0, 2, 1, 3), 3, axis=1)
        q, k = rope(q), rope(k)
        blocks = []
        for first in range(0, n, 256):
            end = min(first + 256, n)
            mask = mx.arange(first, end)[:, None] >= mx.arange(end)[None, :]
            logits = product(q[:, :, first:end], k[:, :, :end].swapaxes(-1, -2)) * 0.125
            probs = mx.softmax(mx.where(mask, logits, -mx.inf), axis=-1, precise=True)
            blocks.append(product(probs, v[:, :, :end]))
            if n > 256:
                mx.eval(blocks[-1])
        y = mx.concatenate(blocks, axis=2).transpose(0, 2, 1, 3).reshape(1, n, 512)
        x = x + product(y, w[p + "self_attn.o_proj.weight"]) * w[p + "self_attn_layer_scale.scale"]
        z = product(norm(x, p + "post_attention_layernorm"), w[p + "mlp.fc1.weight"])
        z = 0.5 * z * (1 + mx.erf(z / math.sqrt(2.0)))
        x = x + product(z, w[p + "mlp.fc2.weight"]) * w[p + "mlp_layer_scale.scale"]
    return downsample(x, w["downsample.conv.weight"])


def _indices(w, x):
    # One semantic book and fifteen acoustic residuals start from distinct projections.
    values = []
    valid = mx.all(mx.isfinite(x))
    for name, depth in (("semantic", 1), ("acoustic", 15)):
        hidden = product(x, w[name])
        for i in range(depth):
            table = w[name + str(i)]
            distance = (
                mx.sum(hidden * hidden, axis=-1, keepdims=True)
                - 2 * product(hidden, table.T)
                + w[name + str(i) + ".norm"]
            )
            valid = valid & mx.isfinite(distance).all()
            code = mx.argmin(distance, axis=-1)
            values.append(code)
            if i + 1 < depth:
                hidden = hidden - table[code]
    return mx.where(valid, mx.stack(values, axis=-1).astype(mx.int32), -1)


def encode(w, audio):
    parts = []
    for start, end, skip in windows(audio.size):
        parts.append(_front(w, audio[start:end])[:, skip:])
        mx.eval(parts[-1])
    x = _context(w, mx.concatenate(parts, axis=1))[0]
    codes = []
    for i in range(0, x.shape[0], 128):
        codes.append(np.asarray(_indices(w, x[i : i + 128]), dtype=np.int64))
    result = np.concatenate(codes)
    if result.shape != ((audio.size + 1919) // 1920, 16) or result.min() < 0 or result.max() >= 2048:
        raise RuntimeError("参考音频编码产生无效声码")
    return result


def encode_reference(path: Path, audio: np.ndarray):
    wav = np.asarray(audio, dtype=np.float32)
    if wav.ndim != 1 or not wav.size or not np.isfinite(wav).all():
        raise ValueError("需要非空、有限的单声道波形")
    with mx.stream(mx.gpu):
        # Called only by create_voice. No copy kept during synthesis.
        w = load_component(path, "mimi_encoder", {"w"})["w"]
        return encode(w, wav)
