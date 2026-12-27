"""ZONOS3 GGUF 权重与算子。量化布局转换参考 Zyphra 的 gguf_io.py (MIT)。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from gguf import GGMLQuantizationType as Kind
from gguf import GGUFReader, quants


class Checkpoint:
    def __init__(self, path, arch):
        self.reader = GGUFReader(str(path))
        self.arch = arch
        if self.reader.fields["general.architecture"].contents() != arch:
            raise ValueError(f"需要 {arch} GGUF 权重，文件为 {path}")
        self.tensors = {t.name: t for t in self.reader.tensors}

    def meta(self, key):
        return self.reader.fields[f"{self.arch}.{key}"].contents()

    def array(self, name):
        tensor = self.tensors[name]
        if tensor.tensor_type not in (Kind.F32, Kind.F16, Kind.F64):
            raise ValueError(f"{name} 不是浮点张量")
        return np.asarray(tensor.data).reshape(tuple(map(int, tensor.shape[::-1])))


def repack(data, shape, kind):
    """把 ggml Q4_0 / Q8_0 每 32 个值的有符号块转换成 MLX 仿射量化布局。"""
    if kind not in (Kind.Q4_0, Kind.Q8_0):
        raise ValueError(f"不支持量化格式 {kind}")
    bits = 4 if kind == Kind.Q4_0 else 8
    blocks = data.reshape(*shape[:-1], shape[-1] // 32, 2 + bits * 4)
    scale = np.ascontiguousarray(blocks[..., :2]).view(np.float16)[..., 0].astype(np.float32)
    raw = blocks[..., 2:]
    if bits == 4:
        # GGUF 一个字节保存第 j 和 j+16 个值，MLX 一个字节保存相邻两个值。
        # 直接在 uint8 上重排，避免把整个专家张量展开成 uint32。
        pairs = np.empty(raw.shape, dtype=np.uint8)
        a, b = raw[..., ::2], raw[..., 1::2]
        pairs[..., :8] = (a & 15) | (b << 4)
        pairs[..., 8:] = (a >> 4) | (b & 240)
    else:
        pairs = raw ^ 128
    packed = np.ascontiguousarray(pairs).view("<u4").reshape(*shape[:-1], -1)
    return packed, scale, -(2 ** (bits - 1)) * scale, bits


@dataclass
class Packed:
    tensor: object
    scales: object
    biases: object
    bits: int


class Ops:
    def __init__(self, metal):
        self.metal = metal
        if metal:
            from ...backends.apple import require_metal

            self.xp = require_metal()
            self.erf = self.xp.erf
            self.softmax = self.xp.softmax
            self.sigmoid = self.xp.sigmoid
        else:
            from scipy.special import erf, expit, softmax

            self.xp = np
            self.erf, self.softmax, self.sigmoid = erf, softmax, expit

    def evaluate(self, *values):
        if self.metal:
            self.xp.eval(*values)

    def matrix(self, ckpt, name, *, head=False):
        t = ckpt.tensors[name]
        data, kind = t.data, t.tensor_type
        shape = tuple(map(int, t.shape[::-1]))
        if head and kind == Kind.F16 and self.metal:
            kind = Kind.Q8_0
            data = quants.quantize(data.astype(np.float32), kind)
        if kind in (Kind.F32, Kind.F16):
            return self.xp.array(data, dtype=None if self.metal else np.float32).reshape(shape)
        if not self.metal:
            return quants.dequantize(data, kind).reshape(shape)
        packed, scale, bias, bits = repack(data, shape, kind)
        return Packed(self.xp.array(packed), self.xp.array(scale), self.xp.array(bias), bits)

    def matmul(self, x, w, experts=None):
        xp = self.xp
        if isinstance(w, Packed):
            if experts is not None:
                return xp.gather_qmm(
                    x,
                    w.tensor,
                    w.scales,
                    w.biases,
                    rhs_indices=experts,
                    transpose=True,
                    group_size=32,
                    bits=w.bits,
                )
            return xp.quantized_matmul(
                x, w.tensor, w.scales, w.biases, transpose=True, group_size=32, bits=w.bits
            )
        if experts is not None:
            if self.metal and experts.size >= w.shape[0]:
                return xp.gather_mm(x, w.astype(xp.float32).swapaxes(-1, -2), rhs_indices=experts)
            w = w[experts]
        if self.metal:
            w = w.astype(xp.float32)
        return x @ w.swapaxes(-1, -2)

    def norm(self, x, weight, bias, eps):
        if self.metal:
            return self.xp.fast.layer_norm(x, weight, bias, eps)
        y = x - x.mean(axis=-1, keepdims=True)
        return y / np.sqrt((y * y).mean(axis=-1, keepdims=True) + eps) * weight + bias

    def rms(self, x, weight, eps):
        if self.metal:
            return self.xp.fast.rms_norm(x, weight, eps)
        y = x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
        return y if weight is None else y * weight

    def rope(self, x, offset):
        width = x.shape[-1]
        if self.metal:
            return self.xp.fast.rope(x, width, traditional=True, base=10000.0, scale=1.0, offset=offset)
        loc = np.arange(offset, offset + x.shape[-2], dtype=np.float32)
        freq = np.power(10000.0, np.arange(0, width, 2, dtype=np.float32) / width)
        theta = loc[:, None] / freq
        c, s = np.cos(theta), np.sin(theta)
        a, b = x[..., ::2], x[..., 1::2]
        return np.stack([a * c - b * s, a * s + b * c], axis=-1).reshape(x.shape)

    def attention(self, q, k, v, scale, mask=None):
        if self.metal:
            return self.xp.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        if q.shape[1] != k.shape[1]:
            repeat = q.shape[1] // k.shape[1]
            k, v = np.repeat(k, repeat, axis=1), np.repeat(v, repeat, axis=1)
        # 在 CPU 上限制长参考录音的临时注意力矩阵大小。
        chunks = []
        for i in range(0, q.shape[2], 256):
            score = (q[:, :, i : i + 256] @ k.swapaxes(-1, -2)) * scale
            if mask is not None:
                score = np.where(mask[i : i + 256], score, -np.inf)
            chunks.append(self.softmax(score, axis=-1) @ v)
        return np.concatenate(chunks, axis=2)
