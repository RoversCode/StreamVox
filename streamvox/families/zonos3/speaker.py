# Adapted from Zyphra ZONOS3-Mini models/speaker_encoder.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""MECT-B2 + attentive statistics pooling。输出原始 192 维向量，保留其幅度。"""

from __future__ import annotations

import math

import numpy as np

from .weights import Checkpoint

# 每个 stage 各块的残差深度、频率步长、时间步长。
_BLOCKS = (
    [(3, 1, 1)] * 2,
    [(3, 2, 1)] + [(3, 1, 2)] * 3,
    [(3, 2, 1)] + [(3, 1, 2)] * 4,
    [(3, 2, 1)] + [(2, 1, 2)] * 2,
)


def grouped_conv(x, weights, stride):
    """CPU 上对 NHWC 波形特征做分组 3×3 卷积。"""
    b, _, _, channels = x.shape
    out, _, _, depth = weights.shape
    groups = channels // depth
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    windows = windows[:, :: stride[0], :: stride[1]]
    _, f, t = windows.shape[:3]
    output = np.einsum(
        "bftgdhw,gohwd->bftgo",
        windows.reshape(b, f, t, groups, depth, 3, 3),
        weights.reshape(groups, out // groups, 3, 3, depth),
    )
    return output.reshape(b, f, t, out)


class SpeakerEncoder:
    def __init__(self, path, ops):
        self.ops, self.xp = ops, ops.xp
        f = Checkpoint(path, "mect_spk")
        if f.meta("backbone") != "MECT_B2" or f.meta("embedding_length") != 192:
            raise ValueError("需要 ZONOS3 MECT-B2 声纹模型")
        self.heads = f.meta("n_heads")
        self.n_fft = f.meta("n_fft")
        self.shift = f.meta("frame_shift")
        self.preemph = f.meta("preemphasis")
        self.scale = f.meta("waveform_scale")
        self.floor = f.meta("log_floor")
        self.ln_eps = f.meta("ln_eps")
        self.var_floor = f.meta("pool_var_floor")
        self.window = f.array("frontend.window").astype(np.float64)
        self.mels = f.array("frontend.mel_banks").astype(np.float64)
        self.resample = f.array("frontend.resample_44100").astype(np.float64)
        self.t = {}
        for name in f.tensors:
            if name.startswith("frontend."):
                continue
            p, _, tail = name.rpartition(".")
            if tail.startswith("w") and tail[1:].isdigit():
                if tail == "w0":
                    parts = []
                    while f"{p}.w{len(parts)}" in f.tensors:
                        parts.append(f.array(f"{p}.w{len(parts)}"))
                    self.t[p] = self.xp.array(np.concatenate(parts, axis=1).transpose(0, 2, 3, 1))
                continue
            self.t[name] = self.xp.array(f.array(name), dtype=self.xp.float32)
        ops.evaluate(self.t)

    def _frontend(self, pcm):
        # 使用 GGUF 内置的 44.1 → 16 kHz 多相重采样核和滤波器组。
        pcm = pcm[: 60 * 44100].astype(np.float64)
        if len(pcm) < 1103:
            raise ValueError("参考语音长度至少需要 25 ms")
        padded = np.pad(pcm, (17, self.resample.shape[1]))
        windows = np.lib.stride_tricks.sliding_window_view(padded, self.resample.shape[1])[: len(pcm) : 441]
        audio = (windows @ self.resample.T).reshape(-1)[: math.ceil(len(pcm) * 160 / 441)]
        audio = audio.astype(np.float32).astype(np.float64)
        frames = np.lib.stride_tricks.sliding_window_view(audio, len(self.window))[:: self.shift] * self.scale
        frames -= frames.mean(1, keepdims=True)
        frames -= self.preemph * np.concatenate((frames[:, :1], frames[:, :-1]), axis=1)
        spec = np.fft.rfft(frames * self.window, n=self.n_fft, axis=1)
        power = spec.real**2 + spec.imag**2
        feat = np.log(np.maximum(power @ self.mels.T, self.floor)).astype(np.float32).astype(np.float64)
        return (feat - feat.mean(0, keepdims=True)).astype(np.float32)

    def _conv(self, x, w, stride):
        if self.ops.metal:
            return self.xp.conv2d(x, w, stride=stride, padding=1, groups=x.shape[-1] // w.shape[-1])
        return grouped_conv(x, w, stride)

    def _bn(self, x, p):
        return x * self.t[p + ".scale"] + self.t[p + ".shift"]

    def _lin(self, x, p, bias=True):
        w = self.t[p + ".weight"]
        y = x @ w.reshape(w.shape[0], -1).T
        return y + self.t[p + ".bias"] if bias else y

    def _ln(self, x, p):
        return self.ops.norm(x, self.t[p + ".weight"], self.t[p + ".bias"], self.ln_eps)

    def _residual(self, x, p, stride):
        y = x
        for i in (1, 2):
            y = self._conv(y, self.t[p + f"conv{i}"], stride if i == 1 else (1, 1))
            y = self.xp.maximum(self._bn(self._lin(y, p + f"pw{i}"), p + f"bn{i}"), 0.0)
        if p + "sc.weight" in self.t:
            x = self._bn(self._lin(x[:, :: stride[0], :: stride[1]], p + "sc", False), p + "sc.bn")
        return y + x

    def _position(self, x, p):
        xp = self.xp
        w = self.t[p + "pos.dw.weight"]
        pad = w.shape[1] // 2
        if self.ops.metal:
            y = xp.conv1d(x[None], w[:, :, None], padding=pad, groups=64)[0]
        else:
            padded = np.pad(x, ((pad, pad), (0, 0)))
            y = np.einsum(
                "tck,ck->tc", np.lib.stride_tricks.sliding_window_view(padded, w.shape[1], axis=0), w
            )
        y = self._bn(y + self.t[p + "pos.dw.bias"], p + "pos.bn")
        return self._lin(0.5 * y * (1.0 + self.ops.erf(y / math.sqrt(2.0))), p + "pos.pw")

    def _mixer(self, h, p):
        h = h + self._position(h, p)
        width = 64 // self.heads
        q, k, v = (
            self._lin(h, p + "attn." + c).reshape(len(h), self.heads, width).transpose(1, 0, 2)[None]
            for c in "qkv"
        )
        attn = self.ops.attention(q * width**-0.5, k, v, 1.0)[0].transpose(1, 0, 2).reshape(len(h), 64)
        h = self._ln(h + self._lin(attn, p + "attn.o"), p + "ln1")

        def gelu(x):
            return 0.5 * x * (1.0 + self.xp.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x * x * x)))

        prob = self.ops.softmax(self._lin(h, p + "moe.gate", False), axis=-1)
        experts = gelu(self._lin(h, p + "moe.experts", False)).reshape(len(h), -1, 64)
        mix = (experts * prob[:, :, None]).sum(axis=1)
        return self._ln(h + self._lin(gelu(mix), p + "ffn_out"), p + "ln2")

    @staticmethod
    def _flatten(x):
        return x[0].transpose(1, 0, 2).reshape(x.shape[2], -1)

    def __call__(self, pcm):
        xp = self.xp
        x = xp.array(self._frontend(pcm).T[None, :, :, None])
        weight = self.t["fe.head.conv.weight"].transpose(0, 2, 3, 1)
        x = self._bn(self._conv(x, weight, (1, 1)) + self.t["fe.head.conv.bias"], "fe.head.bn")
        residual = self._flatten(x)
        features = []
        for stage, blocks in enumerate(_BLOCKS, start=1):
            for block, (depth, sf, st) in enumerate(blocks):
                p = f"fe.b{stage}.{block}."
                for i in range(depth):
                    x = self._residual(x, p + f"cnn.{i}.", (sf, st) if i == 0 else (1, 1))
                if p + "reduce.weight" in self.t:
                    x = self._bn(self._lin(x, p + "reduce"), p + "reduce.bn")
                y = self._flatten(x)
                h = self._ln(self._lin(y, p + "rproj"), p + "rproj.ln")
                z = self._lin(self._mixer(h, p), p + "eproj") + y
                if st > 1:
                    z = xp.repeat(z, st, axis=0)[: len(residual)]
                residual = z + residual
                x = residual.reshape(len(residual), x.shape[1], x.shape[-1]).transpose(1, 0, 2)[None]
                self.ops.evaluate(x, residual)
            features.append(residual)
        y = sum(feat * self.t["fe.dense_w"][i] for i, feat in enumerate(features))
        return self._pool(y)

    def _pool(self, y):
        xp = self.xp
        alpha = self.ops.softmax(self._lin(xp.tanh(self._lin(y, "pool.l1")), "pool.l2"), axis=0)
        mean = (alpha * y).sum(axis=0)
        std = xp.sqrt(xp.maximum((alpha * y * y).sum(axis=0) - mean * mean, self.var_floor))
        return np.asarray(self._lin(self._bn(xp.concatenate((mean, std)), "bn"), "linear", False))
