"""Ming 的音频聚合器和条件流匹配。对照 mlx-audio 0.6.13 的 dense / bailingmm 推理。"""

from __future__ import annotations

import math
import secrets
from functools import partial

import numpy as np

# 训练方使用的 EPSS 网格，以 1/32 为单位。
_SCHEDULES = {
    5: (0, 2, 4, 8, 16, 32),
    6: (0, 2, 4, 6, 8, 16, 32),
    7: (0, 2, 4, 6, 8, 16, 24, 32),
    10: (0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32),
    12: (0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32),
    16: (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32),
}
_FLOW = "flowloss.cfm.model"
_PROJECT = "linear_proj_audio"


class Noise:
    """独立随机状态，同进程创建多个引擎不修改 NumPy / MLX 全局 seed。"""

    def __init__(self, weights, seed):
        self.w = weights
        if weights.metal:
            self.key = weights.xp.random.key(secrets.randbits(32) if seed is None else seed)
        else:
            self.rng = np.random.default_rng(seed)

    def draw(self, shape):
        if self.w.metal:
            rng = self.w.xp.random
            self.key, sample_key = rng.split(self.key)
            return rng.normal(shape, dtype=self.w.dtype, key=sample_key)
        return self.rng.standard_normal(shape, dtype=np.float32)


class Flow:
    def __init__(self, weights):
        self.w = weights
        xp = weights.xp
        self.rope = {}
        self.transforms = {}
        for prefix, size in ((_FLOW, 3), (_PROJECT, 2)):
            theta = xp.outer(xp.arange(size, dtype=xp.float32), weights[prefix + ".rotary_embed.inv_freq"])
            self.rope[prefix] = xp.cos(theta), xp.sin(theta)
            # 两个短序列长度固定。只跟踪纯计算，不捕获种子、历史音频或设备流。
            transform = partial(_blocks, weights, prefix, self.rope[prefix])
            self.transforms[prefix] = xp.compile(transform) if weights.metal else transform

    def _blocks(self, prefix, x):
        return self.transforms[prefix](x)

    def project(self, latents):
        """每个 64 维音频 patch 与 CLS 单独聚合成一个 896 维的 LLM 输入。"""
        w, xp = self.w, self.w.xp
        x = w.linear(_PROJECT + ".x_embedder", latents.reshape(-1, 1, 64))
        cls = xp.broadcast_to(w[_PROJECT + ".word_embedder.weight"], x.shape)
        y = self._blocks(_PROJECT, xp.concatenate((cls, x), axis=1))
        return y[:, :1].reshape(1, -1, 896)

    def schedule(self, count):
        w, xp = self.w, self.w.xp
        if count in _SCHEDULES:
            t = xp.array(_SCHEDULES[count], dtype=w.dtype) / 32
        else:
            t = xp.linspace(0, 1, count + 1, dtype=w.dtype)
        t = t - (xp.cos(math.pi / 2 * t) - 1 + t)
        omega = xp.exp(xp.arange(128, dtype=xp.float32) * (-math.log(10000.0) / 127))
        phase = 1000 * t[:-1, None] * omega[None]
        emb = xp.concatenate((xp.sin(phase), xp.cos(phase)), axis=-1).astype(w.dtype)
        p = _FLOW + ".t_embedder.time_mlp."
        time = w.linear(p + "2", w.silu(w.linear(p + "0", emb)))
        return t[1:] - t[:-1], time

    def sample(self, cond, history, schedule, rng, *, cfg, sigma, temperature):
        """条件与无条件两条分支共享上一步音频和初始噪声。"""
        w, xp = self.w, self.w.xp
        dt, time = schedule
        shape = (1, 1, 64)
        x = rng.draw(shape)
        noise = rng.draw((len(dt), *shape))
        both = xp.concatenate((cond, xp.zeros_like(cond)), axis=0)
        c = w.linear(_FLOW + ".c_embedder.cond_embedder", both)
        for i in range(len(dt)):
            # 在 batch 维展开后再投影，与原实现的 BF16 矩阵乘法舍入路径一致。
            audio = w.linear(_FLOW + ".x_embedder", xp.tile(xp.concatenate((history, x), axis=1), (2, 1, 1)))
            inputs = xp.concatenate((time[i] + c, audio), axis=1)
            pred = self._blocks(_FLOW, inputs)[:, -1:]
            velocity = pred[:1] + (pred[:1] - pred[1:]) * cfg
            x = x + dt[i] * velocity
            if temperature and sigma:
                x = x + sigma * math.sqrt(temperature) * xp.sqrt(xp.abs(dt[i])) * noise[i]
        return x


def _blocks(w, prefix, rope, x):
    xp = w.xp
    b, n, width = x.shape
    c, s = rope

    def rotate(y):
        even, odd = y[..., ::2], y[..., 1::2]
        both = xp.stack((even * c - odd * s, even * s + odd * c), axis=-1)
        return both.reshape(y.shape).astype(y.dtype)

    for i in range(8):
        p = f"{prefix}.blocks.{i}."
        h = w.rms(p + "norm1", x)
        q, k, v = (
            w.linear(p + "attn.to_" + key, h).reshape(b, n, 16, 64).transpose(0, 2, 1, 3) for key in "qkv"
        )
        h = w.attention(rotate(q), rotate(k), v).transpose(0, 2, 1, 3).reshape(b, n, width)
        x = x + w.linear(p + "attn.to_out.0", h)
        h = w.gelu(w.linear(p + "mlp.ff.0.0", w.rms(p + "norm2", x)))
        x = x + w.linear(p + "mlp.ff.2", h)
    return w.linear(prefix + ".final_layer.linear", w.rms(prefix + ".final_layer.norm_final", x))
