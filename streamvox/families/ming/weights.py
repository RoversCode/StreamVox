"""直接按上游 safetensors 名称访问 Ming 权重。CPU 利用 mmap 延迟展开 BF16。"""

from __future__ import annotations

import numpy as np

from ...assets.safetensors_io import load_safetensors


class Weights:
    def __init__(self, xp, tensors):
        self.xp = xp
        self.tensors = tensors
        self.metal = xp is not np
        if self.metal:
            from mlx import nn

            self.silu = nn.silu
            self.gelu = nn.gelu_approx
            self.dtype = tensors["spk_head.weight"].dtype
        else:
            from scipy.special import expit

            self.silu = lambda x: x * expit(x)
            self.gelu = lambda x: 0.5 * x * (1 + np.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))
            self.dtype = np.float32

    @classmethod
    def load(cls, path, metal):
        if metal:
            from ...backends.apple import require_metal

            mx = require_metal()
            tensors = mx.load(str(path))
            mx.eval(tensors)
            return cls(mx, tensors)
        return cls(np, load_safetensors(path, mmap=True)[0])

    def __getitem__(self, name):
        value = self.tensors[name]
        if not self.metal and value.dtype == np.uint16:
            value = to_float(value)
            self.tensors[name] = value
        return value

    def words(self, token_ids):
        # 先索引再展开 BF16，避免为一段文字在 CPU 上复制整个 15 万行的词表。
        rows = self.tensors["model.model.embed_tokens.weight"][self.xp.array(token_ids, dtype=self.xp.int32)]
        return rows if self.metal else to_float(rows)

    def linear(self, name, x):
        w = self[name + ".weight"]
        bias = name + ".bias"
        if self.metal:
            return self.xp.addmm(self[bias], x, w.T) if bias in self.tensors else x @ w.T
        # 合并 batch 和时间维。让 BLAS 对条件、无条件分支只读取一次同一份矩阵。
        out = (x.reshape(-1, x.shape[-1]) @ w.T).reshape(*x.shape[:-1], w.shape[0])
        return out + self[bias] if bias in self.tensors else out

    def rms(self, name, x):
        weight = self[name + ".weight"]
        if self.metal:
            return self.xp.fast.rms_norm(x, weight, 1e-6)
        return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)) * weight

    def attention(self, q, k, v, mask=None):
        scale = q.shape[-1] ** -0.5
        if self.metal:
            return self.xp.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        from scipy.special import softmax

        b, n, t, dim = q.shape
        # GQA 在组内复用 K、V，避免把 KV 头复制到查询头数。
        scores = q.reshape(b, k.shape[1], -1, t, dim) @ k[:, :, None].swapaxes(-2, -1)
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        return (softmax(scores * scale, axis=-1) @ v[:, :, None]).reshape(b, n, t, dim)

    def as_numpy(self, x):
        return np.asarray(x.astype(self.xp.float32))


def to_float(value):
    if value.dtype == np.uint16:
        return (value.astype(np.uint32) << 16).view(np.float32)
    return value.astype(np.float32, copy=False)
