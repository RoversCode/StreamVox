"""Qwen2 GQA，文本缓存保留全部上下文，AudioVAE 只保留局部窗口。"""

from __future__ import annotations

import numpy as np


class Qwen:
    def __init__(self, weights, prefix, layers=24, window=None):
        self.w = weights
        self.prefix = prefix
        self.layers = layers
        self.window = window

    def _rotate(self, x, offset):
        if self.w.metal:
            return self.w.xp.fast.rope(x, 64, traditional=False, base=1e6, scale=1.0, offset=offset)
        positions = np.arange(offset, offset + x.shape[2], dtype=np.float32)
        angles = positions[:, None] / np.power(1e6, np.arange(32, dtype=np.float32) / 32)
        c, s = np.cos(angles), np.sin(angles)
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a * c - b * s, b * c + a * s), axis=-1)

    def __call__(self, x, state=None):
        w, xp = self.w, self.w.xp
        batch, length, dim = x.shape
        offset = state.get("offset", 0) if state is not None else 0
        prev = min(offset, self.window) if self.window else offset
        mask = None
        if self.window is None and w.metal:
            mask = "causal" if length > 1 else None
        elif length > 1 or self.window:
            distance = xp.arange(length)[:, None] - xp.arange(-prev, length)
            mask = distance >= 0
            if self.window:
                mask = mask & (distance < self.window)
            if w.metal:
                mask = xp.where(mask, 0.0, -float("inf")).astype(x.dtype)

        for i in range(self.layers):
            p = f"{self.prefix}.layers.{i}."
            y = w.rms(p + "input_layernorm", x)
            q, k, v = (
                w.linear(p + "self_attn." + c + "_proj", y)
                .reshape(batch, length, -1, 64)
                .transpose(0, 2, 1, 3)
                for c in "qkv"
            )
            q, k = self._rotate(q, offset), self._rotate(k, offset)
            if state is not None and self.window is None:
                # 文本上下文最多 512 位置。固定步长分配，避免逐帧拼接和复制长前缀。
                end = offset + length
                if not prev:
                    blocks = ((end + 255) // 256) * 256
                    shape = (batch, k.shape[1], blocks, 64)
                    state[i] = xp.zeros(shape, dtype=k.dtype), xp.zeros(shape, dtype=v.dtype)
                keys, values = state[i]
                if end > keys.shape[2]:
                    pad = xp.zeros((batch, k.shape[1], 256, 64), dtype=k.dtype)
                    keys = xp.concatenate((keys, pad), axis=2)
                    values = xp.concatenate((values, pad), axis=2)
                    state[i] = keys, values
                keys[:, :, prev:end] = k
                values[:, :, prev:end] = v
                k, v = keys[:, :, :end], values[:, :, :end]
            elif state is not None:
                if prev:
                    old_k, old_v = state[i]
                    k = xp.concatenate([old_k, k], axis=2)
                    v = xp.concatenate([old_v, v], axis=2)
                state[i] = k[:, :, -self.window :], v[:, :, -self.window :]
            y = w.attention(q, k, v, mask).transpose(0, 2, 1, 3).reshape(batch, length, dim)
            x = x + w.linear(p + "self_attn.o_proj", y)
            y = w.rms(p + "post_attention_layernorm", x)
            gated = w.silu(w.linear(p + "mlp.gate_proj", y)) * w.linear(p + "mlp.up_proj", y)
            x = x + w.linear(p + "mlp.down_proj", gated)
        if state is not None:
            state["offset"] = offset + length
        return w.rms(self.prefix + ".norm", x)
