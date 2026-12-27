# Adapted from Zyphra ZONOS3-Mini models/codec_encoder.py and models/ssl_teacher.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""ZONOS3-Mini 原声参考编码。

语义分支需要完整的 20 秒窗口。因果卷积只计算当前录音真正占用的帧。
两份编码器只在建音色时打开，生成及已保存音色的重载无需此处的权重。
"""

from __future__ import annotations

import math

import numpy as np

from ..embedding import load_array
from .sampling import CODEBOOKS, EOS, PAD, TEXT_PAD
from .weights import Checkpoint, Ops

LANE, CONTEXT, HOP, INTERNAL = 300, 150, 2940, 2944
MAX_FRAMES = 900


def validate_codes(value):
    data = load_array(value, name="speaker_reference_codes")
    if (
        data.ndim != 2
        or data.shape[1] != CODEBOOKS
        or not len(data)
        or data.dtype.kind not in "iu"
        or data.min() < 0
        or data.max() >= EOS
    ):
        raise ValueError("speaker_reference_codes 应为非空的 [帧数, 10] 整数数组，范围 0 到 4095")
    return np.ascontiguousarray(data[:MAX_FRAMES], dtype=np.int32)


def reference_prefix(codes):
    rows = np.full((len(codes) + CODEBOOKS - 1, CODEBOOKS + 1), PAD, np.int32)
    rows[:, -1] = TEXT_PAD
    for i in range(CODEBOOKS):
        rows[i : i + len(codes), i] = codes[:, i]
    return rows


def resample(x, kernel, orig, new, width):
    """按随权重发布的多相滤波器做重采样，累加使用 float64。"""
    count = -(-len(x) * new // orig)
    padded = np.pad(x.astype(np.float64), (width, width + orig))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * width + orig)[::orig]
    return (windows @ kernel.astype(np.float64).T).reshape(-1)[:count].astype(np.float32)


def lane_inputs(original, internal):
    frames = min(MAX_FRAMES, -(-len(original) // HOP))
    start = 0
    while start < frames:
        past = CONTEXT if start else 0
        first = start - past
        count = min(frames - start, LANE - past)
        teacher = np.zeros(LANE * HOP, np.float32)
        audio = original[first * HOP : (start + count) * HOP]
        teacher[: len(audio)] = audio
        acoustic = internal[first * INTERNAL : (start + count) * INTERNAL]
        yield start, past, count, teacher, acoustic
        start += count


def pool_ssl(features, ratio):
    """在 SSL 特征上按小数帧边界积分得到 15 Hz 语义特征。"""
    n, d = features.shape
    prefix = np.zeros((n + 1, d), np.float32)
    np.cumsum(features, axis=0, out=prefix[1:])
    step = np.float32(n / LANE)
    half = np.float32(ratio * 0.5) * step
    centers = (np.arange(LANE, dtype=np.float32) + 0.5) * step
    left, right = np.clip(centers - half, 0, n), np.clip(centers + half, 0, n)

    def area(points):
        ids = points.astype(np.int64)
        return prefix[ids] + features[np.minimum(ids, n - 1)] * (points - ids)[:, None]

    return ((area(right) - area(left)) / (right - left)[:, None]).astype(np.float32)


def frontend(f, pcm):
    """SeamlessM4T 80 维特征，按相邻两帧合并。"""
    audio = resample(pcm, f.array("frontend.resample_44100"), 441, 160, 17)
    frames = np.lib.stride_tricks.sliding_window_view(audio, 400)[::160].astype(np.float64)
    frames *= 32768
    frames -= frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 1 - 0.97
    spec = np.fft.fft(frames * f.array("frontend.window"), n=512, axis=-1)[:, :257]
    real = spec.real.astype(np.float32).astype(np.float64)
    imag = spec.imag.astype(np.float32).astype(np.float64)
    banks = (real * real + imag * imag) @ f.array("frontend.mel_filters").astype(np.float64)
    mel = np.log(np.maximum(banks, f.meta("mel_floor"))).astype(np.float32)
    cols = np.ascontiguousarray(mel.T)
    centered = cols - cols.mean(axis=1, keepdims=True)
    std = np.sqrt(np.sum(centered * centered, axis=1) / np.float32(len(mel) - 1) + np.float32(1e-7))
    out = (centered.T / std).reshape(-1, 160)
    return np.ascontiguousarray(out)


class ReferenceMath(Ops):
    """按上游 autocast 的位置舍入到 BF16，GEMM 累加及残差仍用 FP32。"""

    def round(self, x):
        if self.metal:
            return x.astype(self.xp.bfloat16).astype(self.xp.float32)
        bits = np.asarray(x, dtype=np.float32).view(np.uint32)
        return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).view(np.float32)

    def causal(self, x, weight, stride, dilation):
        xp = self.xp
        taps, channels, width = weight.shape
        left = (taps - 1) * dilation + 1 - stride
        if left:
            x = xp.concatenate([xp.zeros((left, width), dtype=x.dtype), x])
        if self.metal:
            return xp.conv1d(x[None], weight.transpose(1, 0, 2), stride=stride, dilation=dilation)[0]
        if taps == 1:
            return x @ weight[0].T
        kernel = np.ascontiguousarray(weight.transpose(1, 0, 2)).reshape(channels, -1)
        windows = np.lib.stride_tricks.sliding_window_view(x, 1 + (taps - 1) * dilation, axis=0)
        windows = windows[::stride, :, ::dilation].transpose(0, 2, 1)
        y = np.empty((len(windows), channels), np.float32)
        for start in range(0, len(windows), 8192):
            block = windows[start : start + 8192]
            y[start : start + len(block)] = block.reshape(len(block), -1) @ kernel.T
        return y

    def depthwise(self, x, weight):
        xp = self.xp
        dim, taps = weight.shape
        padded = xp.concatenate((xp.zeros((taps - 1, dim), dtype=x.dtype), x))
        if self.metal:
            return xp.conv1d(padded[None], weight[:, :, None], groups=dim)[0]
        return sum(padded[i : i + len(x)] * weight[:, i] for i in range(taps))

    def gelu(self, x):
        return 0.5 * x * (1 + self.erf(x * (1 / math.sqrt(2))))


class _EncoderWeights(Checkpoint):
    """超大张量按层顺序读取，避免 Metal 上传时给文件映射逐页触发缺页。"""

    def __init__(self, path, arch):
        super().__init__(path, arch)
        self.path = path

    def array(self, name, *, scratch=None):
        view = super().array(name)
        if view.size < 2048:
            return view
        if scratch is None or scratch.nbytes < view.nbytes:
            value = np.empty_like(view)
        else:
            value = scratch[: view.nbytes].view(view.dtype).reshape(view.shape)
        with self.path.open("rb", buffering=0) as handle:
            handle.seek(self.tensors[name].data_offset)
            if handle.readinto(value) != view.nbytes:
                raise ValueError(f"参考编码器权重数据不完整 {name}")
        return value


class ReferenceEncoder:
    def __init__(self, root, metal=False):
        self.ops = ReferenceMath(metal)
        self.xp = self.ops.xp
        self.r = self.ops.round
        self.encoder = _EncoderWeights(root / "zac-encoder.gguf", "mossdual_encoder")
        self.teacher = _EncoderWeights(root / "ssl-teacher.gguf", "w2vbert_ssl")
        enc, ssl = self.encoder.meta, self.teacher.meta
        if (enc("lane_frames"), enc("context_frames"), enc("hop"), enc("internal_hop")) != (
            LANE,
            CONTEXT,
            HOP,
            INTERNAL,
        ):
            raise ValueError("参考编码器的窗口与 ZONOS3-Mini 不匹配")
        if (ssl("n_layer"), ssl("n_head"), ssl("n_embd"), ssl("stride")) != (16, 16, 1024, 2):
            raise ValueError("SSL teacher 的维度与 ZONOS3-Mini 不匹配")
        self.stages = list(
            zip(*(enc("stage." + key) for key in ("patch", "n_head", "context", "n_layer")), strict=True)
        )

    def param(self, name):
        return self.xp.array(self.encoder.array(name), dtype=self.xp.float32)

    def norm(self, x, p, *, eps=None):
        return self.ops.norm(
            x, self.param(p + ".weight"), self.param(p + ".bias"), eps or self.encoder.meta("ln_eps")
        )

    def linear(self, x, p, *, bias=False):
        y = self.r(x) @ self.r(self.param(p + ".weight")).T
        if bias:
            y = y + self.r(self.param(p + ".bias"))
        return self.r(y)

    def ssl(self, features):
        f, xp, r = self.teacher, self.xp, self.r
        t = len(features)
        left, right = f.meta("rel_left"), f.meta("rel_right")
        pos = np.arange(t, dtype=np.int32)
        index = xp.array(np.clip(pos[None] - pos[:, None], -left, right) + left)
        index = xp.broadcast_to(index[None], (16, t, t))

        def get(name):
            return xp.array(f.array(name), dtype=xp.float32)

        def norm(x, name):
            return self.ops.norm(x, get(name + ".weight"), get(name + ".bias"), f.meta("eps"))

        def lin(x, name, bias=True):
            y = r(x) @ r(get(name + ".weight")).T
            return r(y + get(name + ".bias") if bias else y)

        def feed(x, p):
            a = lin(norm(x, p + "_ln"), p + ".up")
            return r(0.5 * lin(r(a * self.ops.sigmoid(a)), p + ".down"))

        x = lin(norm(r(xp.array(features)), "fp.ln"), "fp.proj")
        # 每条语音都已补齐完整窗口，999 行均有效，无需传入 padding mask。
        for i in range(16):
            p = f"enc.{i}."
            add = r if i == 0 else lambda value: value
            x = add(x + feed(x, p + "ffn1"))
            h = norm(x, p + "attn_ln")
            q, k, v = (lin(h, p + "attn." + k).reshape(t, 16, 64).transpose(1, 0, 2) for k in "qkv")
            score = r(r(q @ k.swapaxes(-1, -2)) * 0.125)
            relative = r(r(q @ r(get(p + "attn.dist")).T) * 0.125)
            prob = self.ops.softmax(r(score + xp.take_along_axis(relative, index, axis=-1)), axis=-1)
            a = r(r(prob) @ v).transpose(1, 0, 2).reshape(t, 1024)
            x = add(x + lin(a, p + "attn.o"))
            h = lin(norm(x, p + "conv_ln"), p + "conv.pw1", False)
            h = r(h[:, :1024] * self.ops.sigmoid(h[:, 1024:]))
            h = r(self.ops.depthwise(h, get(p + "conv.dw.weight")))
            h = norm(h, p + "conv.dw_ln")
            x = add(x + lin(h * self.ops.sigmoid(h), p + "conv.pw2", False))
            x = norm(add(x + feed(x, p + "ffn2")), p + "final_ln")
            self.ops.evaluate(x)
        return np.asarray(x, dtype=np.float32)

    def _moss(self, x, name, heads, context):
        xp, r = self.xp, self.r
        rows, width = x.shape
        size = width // heads
        h = self.norm(x, name + ".norm1")
        qkv = self.linear(h, name + ".qkv").reshape(rows, 3, heads, size).transpose(1, 2, 0, 3)
        q = r(self.ops.rope(qkv[0], 0))
        k = r(self.ops.rope(qkv[1], 0))
        out = []
        for i in range(0, rows, 512):
            end = min(i + 512, rows)
            start = max(0, i - context + 1)
            delta = xp.arange(i, end)[:, None] - xp.arange(start, end)
            mask = (delta >= 0) & (delta < context)
            out.append(
                self.ops.attention(
                    q[None, :, i:end], k[None, :, start:end], qkv[2, None, :, start:end], size**-0.5, mask
                )[0]
            )
        y = xp.concatenate(out, axis=1).transpose(1, 0, 2).reshape(rows, width)
        x = x + self.linear(y, name + ".wo") * self.param(name + ".attn_scale")
        h = self.linear(self.norm(x, name + ".norm2"), name + ".ffn1")
        return x + self.linear(self.ops.gelu(h), name + ".ffn2") * self.param(name + ".ffn_scale")

    def acoustic(self, audio):
        r, xp = self.r, self.xp

        def snake(x, p):
            y = xp.sin(x * self.param(p + ".alpha").reshape(-1))
            return x + self.param(p + ".inv_alpha").reshape(-1) * y * y

        def conv(x, p, stride=1, dilation=1):
            y = self.ops.causal(r(x), r(self.param(p + ".weight")), stride, dilation)
            return r(r(y) + r(self.param(p + ".bias")).reshape(-1))

        x = conv(xp.array(audio.reshape(-1, 1)), "enc.in")
        for b, stride in enumerate((2, 4)):
            p = f"enc.b{b}"
            for index, dilation in enumerate((1, 3, 9)):
                name = p + f".res{index}"
                h = conv(snake(x, name + ".snake1"), name + ".conv1", dilation=dilation)
                x = r(x + conv(snake(h, name + ".snake2"), name + ".conv2"))
                self.ops.evaluate(x)
            x = conv(snake(x, p + ".snake"), p + ".conv", stride=stride)
            self.ops.evaluate(x)
        frames = len(audio) // INTERNAL
        # MLX 按不同矩阵尺寸选择不同归约顺序。恢复官方的窗口尺寸，
        # 保留卷积裁剪带来的收益，同时避免微小误差改变后几层残差码。
        if self.ops.metal and frames < LANE:
            x = xp.pad(x, ((0, (LANE - frames) * (INTERNAL // 8)), (0, 0)))
        for i, (patch, heads, context, depth) in enumerate(self.stages):
            name = f"stage.{i}"
            rows, width = x.shape
            x = x.reshape(rows // patch, patch, width).transpose(0, 2, 1).reshape(rows // patch, -1)
            x = self.linear(x, name + ".in")
            for j in range(depth):
                x = self._moss(x, name + f".l{j}", heads, context)
                self.ops.evaluate(x)
            x = self.linear(x, name + ".out")
        return x[:frames]

    def semantic(self, x, *, encode):
        r = self.r

        def project(x, p):
            return r(self.linear(x, p) + r(self.param(p + ".bias")))

        if encode:
            x = project(x, "sem_enc.in")
        for j in range(self.encoder.meta("semantic_depth")):
            p = ("sem_enc." if encode else "sem_head.") + str(j)
            h = self.ops.depthwise(r(x), r(self.param(p + ".dw.weight")).T)
            h = r(r(h) + r(self.param(p + ".dw.bias")))
            h = self.norm(h, p + ".norm", eps=self.encoder.meta("convnext_eps"))
            h = self.ops.gelu(self.linear(h, p + ".pw1", bias=True))
            x = x + self.linear(h, p + ".pw2", bias=True)
            if encode:
                x = r(x)
        return x if encode else project(x, "sem_head.out")

    def quantize(self, x, book):
        xp, p = self.xp, f"rvq.{book}."
        z = x @ self.param(p + "in_proj.weight").T + self.param(p + "in_proj.bias")
        vectors = self.encoder.array(p + "codebook").astype(np.float32)
        scaled = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        unit = z / xp.maximum(xp.sqrt((z * z).sum(axis=1, keepdims=True)), 1e-12)
        dist = (unit * unit).sum(axis=1, keepdims=True) - 2.0 * (unit @ xp.array(scaled).T)
        ids = xp.argmin(dist + xp.array((scaled * scaled).sum(axis=1)), axis=1)
        lookup = z + (xp.array(vectors)[ids] - z)
        return lookup @ self.param(p + "out_proj.weight").T + self.param(p + "out_proj.bias"), ids

    def encode(self, pcm):
        audio = np.asarray(pcm[: MAX_FRAMES * HOP], dtype=np.float32)
        if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError("需要非空的 44.1 kHz 单声道录音")
        frames = -(-len(audio) // HOP)
        e = self.encoder
        signal = resample(
            audio, e.array("resample.kernel"), *(e.meta("resample." + k) for k in ("orig", "new", "width"))
        )
        signal = np.pad(signal, (0, frames * INTERNAL - len(signal)))
        result = np.empty((frames, CODEBOOKS), np.int32)
        for start, past, count, teacher, acoustic in lane_inputs(audio, signal):
            ssl = pool_ssl(self.ssl(frontend(self.teacher, teacher)), e.meta("window_ratio"))
            hidden = self.semantic(self.xp.array(ssl[: past + count]), encode=True)
            head, first = self.quantize(hidden, 0)
            residual = self.acoustic(acoustic) - self.semantic(head, encode=False)
            ids = [first]
            for book in range(1, CODEBOOKS):
                q, column = self.quantize(residual, book)
                ids.append(column)
                residual = residual - q
            result[start : start + count] = np.asarray(self.xp.stack(ids, axis=1))[past:]
        return result
