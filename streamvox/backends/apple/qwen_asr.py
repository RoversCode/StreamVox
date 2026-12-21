"""Qwen3-ASR 0.6B 的 Apple Silicon 编码器，支持离线融合的 MLX 参数与原始 FP16 ONNX。"""

from __future__ import annotations

from pathlib import Path
from weakref import finalize

import mlx.core as mx
import numpy as np
from mlx import nn

from .checkpoint import is_checkpoint, load_component
from .inference_thread import MetalCache
from .weights import read_weights

_FRONTEND = "1af3fe7e8d69975fa2beaf5cdc7b14d591720c49e7e0424abe6491a0be0aa95d"
_BACKEND = "6bee792118366d9ce568befc1c6bb0e5439648be173e68259166dac700e856d9"


def valid_frames(frames: int) -> int:
    """一秒内三次步长为二的卷积向上取整，每个完整秒块固定十三帧。"""
    blocks, remainder = divmod(frames, 100)
    return 13 * blocks + (remainder + 7) // 8


def mel_chunks(mel: np.ndarray) -> np.ndarray:
    """Follow upstream pad_sequence. A single short block needs no padding.

    For multiple blocks, pad only the last to the common length of 100.
    Right-padding a lone short input changes intermediate convolution values
    even if the final hidden states are trimmed to their valid frame count.
    """
    if mel.ndim != 2 or mel.shape[0] != 128 or mel.shape[1] < 1:
        raise ValueError("ASR 输入必须为非空 128 通道梅尔谱")
    frames = mel.shape[1]
    if frames <= 100:
        return mel[None]
    padded = np.pad(mel, ((0, 0), (0, -frames % 100))) if frames % 100 else mel
    return padded.reshape(128, -1, 100).transpose(1, 0, 2)


class AppleQwenEncoder:
    """保留原始卷积、18 层全注意力、归一化精度、GELU 和有效帧裁剪。"""

    def __init__(self, frontend: str, backend: str):
        if not mx.metal.is_available():
            raise RuntimeError("Metal 设备不可用")
        if is_checkpoint(frontend) != is_checkpoint(backend):
            raise ValueError("ASR 前后端不得混用不同格式的检查点")
        self.fused = is_checkpoint(frontend)
        if self.fused:
            front = load_component(frontend, "asr_front", {"conv", "projection", "position"})
            back = load_component(backend, "asr_back", {"weights", "matrices"})
            self.conv, self.projection, self.position = front["conv"], front["projection"], front["position"]
            self.weights, self.matrices = back["weights"], back["matrices"]
            if len(self.conv) != 3 or len(self.matrices) != 18 * 4 + 2:
                raise ValueError("ASR 编码器层数不匹配")
        else:
            self._from_onnx(frontend, backend)
        self.clear_prefix()
        self._front = mx.compile(self._frontend)
        self._back = mx.compile(self._backend)
        # 分块宽度不同会产生不同大小的临时缓冲区。与 TTS 共用已有的
        # 分配器预算，避免在只有识别器的进程里长期保留大块空闲内存。
        self._release_cache = finalize(self, MetalCache().close)
        self._release_cache.atexit = False

    def _from_onnx(self, frontend, backend):
        front, projections = read_weights(Path(frontend), _FRONTEND)
        self.conv = [
            (front[f"conv2d{i}.weight"].transpose(0, 2, 3, 1), front[f"conv2d{i}.bias"]) for i in range(1, 4)
        ]
        self.projection = front[projections[0]]
        self.position = front["unsqueeze_1"]
        self.weights, keys = read_weights(Path(backend), _BACKEND)
        if len(keys) != 18 * 6 + 2:
            raise ValueError("ASR 注意力权重数量不符")
        # 原图的矩阵初始化器按拓扑顺序排列，每层分别是 K、Q、V、输出、两层全连接。
        self.matrices = [self.weights[name] for name in keys]
        mx.eval(self.conv, self.weights, self.projection, self.position)

    def close(self) -> None:
        """断开编译函数对实例的引用，让切换模型和 CPU 回退即时释放权重。"""
        self.clear_prefix()
        self._front = self._back = None
        self.position = self.projection = None
        self.conv.clear()
        self.matrices.clear()
        self.weights.clear()
        self._release_cache()

    def _frontend(self, mel):
        # 一次执行一批独立 1 秒块，卷积不会跨越原模型的块边界。
        x = mel[..., None]
        for kernel, bias in self.conv:
            x = nn.gelu(mx.conv2d(x, kernel, stride=2, padding=1) + bias)
        steps = x.shape[2]
        x = x.transpose(0, 2, 3, 1).reshape(x.shape[0], steps, -1)
        return x @ self.projection + self.position[:, :steps]

    def _norm(self, x, name):
        return mx.fast.layer_norm(
            x.astype(mx.float32),
            self.weights[name + ".weight"],
            self.weights[name + ".bias"],
            1e-5,
        ).astype(mx.float16)

    def _backend(self, x):
        length = x.shape[1]
        for index in range(18):
            prefix = f"layers.{index}."
            attn = prefix + "self_attn."
            normalized = self._norm(x, prefix + "self_attn_layer_norm")
            if self.fused:
                qkv, out, up, down = self.matrices[index * 4 : index * 4 + 4]
                z = normalized @ qkv + self.weights[attn + "qkv.bias"]
                heads = mx.split(z.reshape(1, length, 42, 64).transpose(0, 2, 1, 3), 3, axis=1)
            else:
                k, q, v, out, up, down = self.matrices[index * 6 : index * 6 + 6]
                heads = [
                    (normalized @ weight + self.weights[attn + name + "_proj.bias"])
                    .reshape(1, length, 14, 64)
                    .transpose(0, 2, 1, 3)
                    for name, weight in (("q", q), ("k", k), ("v", v))
                ]
            # 输入已经裁剪到真实帧数，原图的加性 mask 在这里全为零。
            y = mx.fast.scaled_dot_product_attention(*heads, scale=0.125)
            y = y.transpose(0, 2, 1, 3).reshape(1, length, 896)
            x = x + (y @ out + self.weights[attn + "out_proj.bias"])
            y = self._norm(x, prefix + "final_layer_norm")
            y = nn.gelu(y @ up + self.weights[prefix + "fc1.bias"])
            x = x + (y @ down + self.weights[prefix + "fc2.bias"])
        x = self._norm(x, "ln_post")
        x = nn.gelu(x @ self.matrices[-2] + self.weights["proj1.bias"])
        return x @ self.matrices[-1] + self.weights["proj2.bias"]

    def clear_prefix(self):
        """清除当前语音特征，不复用尾部不完整的 1 秒卷积块。"""
        self._prefix = None
        self.reused_chunks = 0

    @property
    def cached_chunks(self):
        """当前缓存的完整块数。不会跨模型或跨实例共享。"""
        return len(self._prefix[0]) if self._prefix is not None else 0

    def encode(self, mel: np.ndarray) -> np.ndarray:
        chunks = mel_chunks(mel)
        frames = mel.shape[1]
        # A later peak can change normalization of *all* earlier mel frames.
        # Compare actual values and dtype, not recording IDs or lengths.
        complete = frames // 100
        self.reused_chunks = 0
        prefix = self._prefix
        blocks = []
        if prefix is not None and prefix[0].dtype == chunks.dtype:
            old, features = prefix
            for j in range(min(len(old), complete)):
                if not np.array_equal(chunks[j], old[j]):
                    break
                self.reused_chunks += 1
            if self.reused_chunks:
                blocks.append(features[: self.reused_chunks])
        for offset in range(self.reused_chunks, len(chunks), 8):
            features = self._front(mx.array(chunks[offset : offset + 8]))
            # Limit peak memory on long recordings. For the common single batch,
            # submit the front end together with the transformer and cache view.
            if offset + 8 < len(chunks):
                mx.eval(features)
            blocks.append(features)
        encoded = blocks[0] if len(blocks) == 1 else mx.concatenate(blocks, axis=0)
        # Cache at most 16s of this utterance, never an unbounded view or a
        # Transformer KV cache: every attention layer remains bidirectional.
        next_prefix = None
        if 0 < complete <= 16:
            if self.reused_chunks == complete and self.cached_chunks == complete:
                next_prefix = prefix
            else:
                next_prefix = (chunks[:complete].copy(), encoded[:complete])
        values = encoded.reshape(1, -1, 896)[:, : valid_frames(frames)]
        result = self._back(values)
        if next_prefix is not None and next_prefix is not prefix:
            # A slice is its own lazy operation. Materialize it on this thread's
            # Metal stream before a later partial/final call can reuse it.
            mx.eval(result, next_prefix[1])
        output = np.asarray(result)[0]
        self._prefix = next_prefix
        return output
