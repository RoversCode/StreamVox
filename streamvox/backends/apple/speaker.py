"""Qwen3-TTS reference speaker embedding with the original ECAPA-TDNN.

Packed columns preserve the source BF16 bits. Convolutions, attention, variance
and mean operate on float32. The voice package keeps just the final embedding.
"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import load_component
from .precise import product


def context(x, size, dilation):
    if size == 1:
        return x
    n = x.shape[0]
    pad = (size // 2) * dilation
    if pad >= n or size % 2 == 0 or dilation < 1:
        raise ValueError("Invalid reflected convolution window")
    padded = mx.concatenate((x[pad:0:-1], x, x[-2 : -pad - 2 : -1]), axis=0)
    return mx.concatenate([padded[i * dilation : i * dilation + n] for i in range(size)], axis=1)


def statistics(x, weight):
    mean = mx.sum(x * weight, axis=0, keepdims=True)
    delta = x - mean
    variance = mx.sum(weight * mx.square(delta), axis=0, keepdims=True)
    return mean, mx.sqrt(mx.maximum(variance, 1.0e-12))


def encode(w, features):
    def conv(x, name, dilation=1, *, relu=True):
        weight = w[name + ".weight"]
        h = context(x, weight.shape[0] // x.shape[1], dilation)
        y = product(h, weight) + w[name + ".bias"].astype(mx.float32)
        return mx.maximum(y, 0) if relu else y

    x = conv(mx.array(features, dtype=mx.float32), "blocks.0.conv")
    history = []
    for i, dilation in enumerate((2, 3, 4), 1):
        p = f"blocks.{i}."
        parts = mx.split(conv(x, p + "tdnn1.conv"), 8, axis=1)
        outputs = parts[:1]
        for j, part in enumerate(parts[1:]):
            y = part if j == 0 else part + outputs[-1]
            outputs.append(conv(y, p + f"res2net_block.blocks.{j}.conv", dilation))
        y = conv(mx.concatenate(outputs, axis=1), p + "tdnn2.conv")
        se = conv(mx.mean(y, axis=0, keepdims=True), p + "se_block.conv1")
        x = x + y * mx.sigmoid(conv(se, p + "se_block.conv2", relu=False))
        history.append(x)
    x = conv(mx.concatenate(history, axis=1), "mfa.conv")
    mu, std = statistics(x, 1.0 / x.shape[0])
    features = mx.concatenate([x, mx.broadcast_to(mu, x.shape), mx.broadcast_to(std, x.shape)], axis=1)
    hidden = mx.tanh(conv(features, "asp.tdnn.conv"))
    weights = mx.softmax(conv(hidden, "asp.conv", relu=False), axis=0, precise=True)
    stats = mx.concatenate(statistics(x, weights), axis=1)
    return conv(stats, "fc", relu=False)[0]


def embed(path: Path, wav: np.ndarray) -> np.ndarray:
    from ...utils.mel import MelExtractor

    audio = np.asarray(wav, dtype=np.float32)
    if audio.ndim != 1 or len(audio) < 5 * 256 or not np.isfinite(audio).all():
        raise ValueError("说话人参考音频应为至少 1280 个采样点的有限单声道波形")
    features = MelExtractor().extract(np.ascontiguousarray(audio))
    with mx.stream(mx.gpu):
        weights = load_component(path, "speaker_encoder", {"w"})["w"]
        value = np.array(encode(weights, features))
    if value.shape not in {(1024,), (2048,)} or not np.isfinite(value).all():
        raise RuntimeError("无效的说话人特征")
    return value
