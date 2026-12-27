# Adapted from Zyphra ZONOS3-Mini models/codec_decoder.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""ZAC keep2 流式解码。跨分块保留卷积历史、局部注意力、双窗 iSTFT 和重采样状态。"""

from __future__ import annotations

import math

import numpy as np

from .stream_host import IstftHeadStream, ResamplerStream
from .weights import Checkpoint


def output_pcm(samples, gain):
    """增益之后应用逐采样软限幅，避免逐包计算峰值造成响度起伏。"""
    x = samples * np.float32(gain)
    knee = np.float32(10.0 ** (-1.0 / 20))
    over = np.abs(x) > knee
    width = 1.0 - knee
    peak = x[over]
    x[over] = np.sign(peak) * (knee + width * np.tanh((np.abs(peak) - knee) / width))
    return x


class LeadingSilence:
    """只裁剪开头的长静音，保留开口前 80 ms，最多略去 450 ms。"""

    def __init__(self):
        self.pending = np.empty(0, np.float32)
        self.done = False

    def push(self, pcm, final):
        if self.done:
            return pcm
        x = np.concatenate((self.pending, pcm))
        window = 441
        limit = 45 * window
        lead = 8 * window
        blocks = x[: len(x) // window * window].reshape(-1, window)
        # 以 10 ms 窗口检测约 -66 dBFS 的信号，保留轻声和换气。
        active = np.flatnonzero(np.mean(blocks**2, axis=1) > 0.0005**2)
        if not len(active) and not final and len(x) < limit + lead:
            self.pending = x
            return np.empty(0, np.float32)
        onset = active[0] * window if len(active) else len(x)
        start = int(np.clip(onset - lead, 0, limit))
        self.done = True
        self.pending = None
        return x[start:]


class ZonosVocoder:
    sample_rate = 44100

    def __init__(self, path, ops):
        f = Checkpoint(path, "mossdual_istft")
        if (f.meta("sample_rate"), f.meta("hop"), f.meta("n_codebooks")) != (44100, 2940, 10):
            raise ValueError("ZONOS3 声码器与模型不匹配")
        self.ops, self.xp = ops, ops.xp
        self.gain = 10.0 ** (-f.meta("headroom_db") / 20.0)
        self.sem_depth = f.meta("sem_head.depth")
        self.head_depth = f.meta("head.depth")
        self.conv_eps = f.meta("convnext_eps")
        self.ln_eps = f.meta("ln_eps")
        self.stages = list(
            zip(
                *(
                    f.meta("stage." + k)
                    for k in (
                        "n_head",
                        "n_layer",
                        "context",
                        "patch",
                        "out_dim",
                    )
                ),
                strict=True,
            )
        )
        host = {"head.window.0", "head.window.1", "head.mixer.weight", "resample.kernel"}
        self.head_args = (
            f.meta("head.n_fft"),
            f.meta("head.hop"),
            [f.array(f"head.window.{i}").astype(np.float32) for i in (0, 1)],
            f.array("head.mixer.weight").astype(np.float32),
            f.meta("head.max_log_magnitude"),
        )
        self.resample_args = (
            f.array("resample.kernel").astype(np.float32),
            f.meta("resample.orig"),
            f.meta("resample.new"),
            f.meta("resample.width"),
        )
        self.resample_args += (ResamplerStream.compact_kernel(self.resample_args[0]),)
        self._load_weights(f, host)

    def _load_weights(self, f, host):
        ops = self.ops
        self.matrices, self.tables = {}, {}
        for name, tensor in f.tensors.items():
            if name in host:
                continue
            if (
                len(tensor.shape) == 2
                and name.endswith(".weight")
                and ".dw." not in name
                and "norm" not in name
                and not name.startswith(("sem.", "res."))
            ):
                weight = ops.matrix(f, name)
                if ops.metal:
                    # 每次解码都会经过全部矩阵。只在载入时展开 F16，避免每个小块重复转换。
                    weight = weight.astype(self.xp.float32)
                    ops.evaluate(weight)
                self.matrices[name] = weight
            else:
                self.tables[name] = self.xp.array(f.array(name), dtype=self.xp.float32)
        ops.evaluate(self.tables, self.matrices)

    def reset(self, initial_state=None):
        self.trim = LeadingSilence() if (initial_state or {}).get("trim_leading_silence", False) else None
        self.head = IstftHeadStream(*self.head_args)
        self.resampler = ResamplerStream(*self.resample_args)
        self.history, self.kv = {}, {}
        self.context_frames = self.context_remaining = 0
        codes = (initial_state or {}).get("context")
        if codes is not None:
            # 只预热声码器，右侧延迟造成的参考音尾部也从后续 PCM 中排除。
            self.context_frames = len(codes)
            self.context_remaining = self.context_frames * 2940
            for index in range(0, len(codes), 32):
                self.context_remaining -= len(self._decode(codes[index : index + 32], index))

    def _linear(self, p, x):
        x = self.ops.matmul(x, self.matrices[p + ".weight"])
        if p + ".bias" in self.tables:
            x = x + self.tables[p + ".bias"]
        return x

    def _norm(self, p, x, eps):
        return self.ops.norm(x, self.tables[p + ".weight"], self.tables[p + ".bias"], eps)

    def _gelu(self, x):
        return 0.5 * x * (1.0 + self.ops.erf(x * (1.0 / math.sqrt(2.0))))

    def _convnext(self, p, x):
        xp, n = self.xp, len(x)
        w = self.tables[p + ".dw.weight"]
        width = w.shape[1]
        hist = self.history.get(p)
        if hist is None:
            hist = xp.zeros((width - 1, x.shape[1]), dtype=x.dtype)
        seq = xp.concatenate((hist, x), axis=0)
        self.history[p] = seq[-(width - 1) :]
        y = seq[:n] * w[:, 0]
        for j in range(1, width):
            y = y + seq[j : j + n] * w[:, j]
        y = self._norm(p + ".norm", y + self.tables[p + ".dw.bias"], self.conv_eps)
        return x + self._linear(p + ".pw2", self._gelu(self._linear(p + ".pw1", y)))

    def _layer(self, p, x, heads, context, offset):
        xp, (n, dim) = self.xp, x.shape
        width = dim // heads
        h = self._norm(p + ".norm1", x, self.ln_eps)
        qkv = self._linear(p + ".qkv", h).reshape(n, 3, heads, width).transpose(1, 2, 0, 3)
        q = self.ops.rope(qkv[0], offset)
        k = self.ops.rope(qkv[1], offset)
        v = qkv[2]
        if p in self.kv:
            prev_k, prev_v = self.kv[p]
            k = xp.concatenate([prev_k, k], axis=1)
            v = xp.concatenate([prev_v, v], axis=1)
        delta = xp.arange(n)[:, None] - xp.arange(n - k.shape[1], n)
        mask = (delta >= 0) & (delta < context)
        attn = self.ops.attention(q[None], k[None], v[None], width**-0.5, mask)[0]
        if context > 1:
            self.kv[p] = k[:, 1 - context :], v[:, 1 - context :]
        x = (
            x
            + self._linear(p + ".wo", attn.transpose(1, 0, 2).reshape(n, dim))
            * self.tables[p + ".attn_scale"]
        )
        y = self._norm(p + ".norm2", x, self.ln_eps)
        y = self._linear(p + ".ffn2", self._gelu(self._linear(p + ".ffn1", y)))
        return x + y * self.tables[p + ".ffn_scale"]

    def _decode(self, codes, offset):
        ids = self.xp.array(codes, dtype=self.xp.int32)
        x = self.tables["sem.table"][ids[:, 0]] + self.tables["sem.bias"]
        for b in range(self.sem_depth):
            x = self._convnext(f"sem_head.{b}", x)
        x = self._linear("sem_head.out", x)
        partial = np.any(codes[:, 1:] < 0)
        for i in range(9):
            row = self.tables[f"res.{i}.table"][ids[:, i + 1]]
            if partial:
                row = self.xp.where(ids[:, i + 1 : i + 2] >= 0, row, 0.0)
            x = x + row
        x = x + self.tables["res.bias"]
        if partial:
            biases = self.xp.stack([self.tables[f"res.{i}.bias"].reshape(-1) for i in range(9)])
            x = x - (ids[:, 1:] < 0).astype(self.xp.float32) @ biases
        for idx, (heads, layers, context, patch, out) in enumerate(self.stages):
            p = f"stage.{idx}"
            x = self._linear(p + ".in", x)
            for i in range(layers):
                x = self._layer(f"{p}.l{i}", x, heads, context, offset)
            if out:
                x = self._linear(p + ".out", x)
            if patch > 1:
                t, c = x.shape
                x = x.reshape(t, c // patch, patch).transpose(0, 2, 1).reshape(t * patch, -1)
                offset *= patch
        for b in range(self.head_depth):
            x = self._convnext(f"head.{b}", x)
        x = self._norm("head.norm", x, self.conv_eps)
        y0, y1 = self._linear("head.out.0", x), self._linear("head.out.1", x)
        self.ops.evaluate(y0, y1, self.history, self.kv)
        return self.resampler.push(self.head.push(np.asarray(y0), np.asarray(y1)))

    def decode_chunk(self, codes_or_latent, *, frame_offset, is_final=False):
        codes = codes_or_latent
        if (
            codes.ndim != 2
            or codes.shape[1] != 10
            or np.any(codes[:, 0] < 0)
            or np.any(codes < -1)
            or np.any(codes >= 4096)
        ):
            raise ValueError("ZONOS3 需要形状为 [帧数, 10] 的有效声学码")
        pcm = (
            self._decode(codes, frame_offset + self.context_frames)
            if len(codes)
            else np.empty(0, np.float32)
        )
        if is_final:
            pcm = np.concatenate([pcm, self.resampler.push(self.head.flush()), self.resampler.flush()])
        if self.context_remaining:
            skip = min(len(pcm), self.context_remaining)
            self.context_remaining -= skip
            pcm = pcm[skip:]
        audio = output_pcm(pcm, self.gain)
        return self.trim.push(audio, is_final) if self.trim else audio

    def warmup(self):
        self.reset()
        if self.ops.metal:
            self.decode_chunk(np.zeros((2, 10), np.int32), frame_offset=0, is_final=True)
            self.reset()

    def snapshot_state(self):
        return {}

    def close(self):
        self.trim = self.history = self.kv = self.head = self.resampler = None
