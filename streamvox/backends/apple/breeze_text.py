"""Breeze 的 T5Gemma2 文本编码。只读取命中的词向量，局部和全局层保持双向注意力。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import mlx.core as mx
import numpy as np

from ...assets.bfloat import open_table
from .checkpoint import is_checkpoint, load_component
from .onnx_graph import model_type
from .voice_transformer import _linear

_GRAPH_SHA256 = "6c45146790dbb40f4ef489967cbfb8978a9806a5c26b4615eb90e866f5166b61"
_SPECIAL_TOKEN = 256000
_LAYERS = 26


def _weights(path: Path):
    """映射官方 ONNX 使用的独立权重，拒绝外部目录、未识别版本和不匹配的长度。"""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != _GRAPH_SHA256:
        raise ValueError("Breeze 文本编码器版本不匹配")
    model = model_type()()
    model.ParseFromString(data)
    if len(model.graph.initializer) != 342:
        raise ValueError("Breeze 文本权重数量不符")
    root = path.parent.resolve()
    for index, tensor in enumerate(model.graph.initializer):
        shape = tuple(tensor.dims)
        if tensor.data_type != 1:
            raise ValueError("Breeze 文本权重应为 float32")
        if not tensor.external_data:
            yield np.frombuffer(tensor.raw_data, dtype=np.float32).reshape(shape)
            continue
        external = {entry.key: entry.value for entry in tensor.external_data}
        file = (root / external["location"]).resolve(strict=True)
        if not file.is_relative_to(root) or file.stat().st_size != 4 * int(np.prod(shape)):
            raise ValueError(f"Breeze 文本权重不完整或路径无效 {tensor.name}")
        # 第一项是大型词表，只读取命中的行。其余权重逐项完整使用，连续读更快。
        if index == 0:
            yield np.memmap(file, dtype=np.float32, mode="r", shape=shape)
        else:
            yield np.fromfile(file, dtype=np.float32).reshape(shape)


class BreezeTextEncoder:
    """单段、带填充的条件与无条件分支共用同一套权重。归一化和残差保留 FP32。"""

    providers = ()
    uses_bf16 = False

    def __init__(self, path: Path, worker):
        self.worker = worker
        if is_checkpoint(path):
            state = load_component(path, "breeze_text", {"special", "layers", "final_norm", "projection"})
            self.lookup = open_table(path.with_name("breeze_lookup.npy"), shape=(262158, 1152))
            self.special, self.layers = state["special"], state["layers"]
            self.final_norm, self.projection = state["final_norm"], state["projection"]
            self.dtype = self.projection.dtype
            if len(self.layers) != _LAYERS or self.projection.shape != (1152, 2048):
                raise ValueError("Breeze 原生文本编码器参数不符")
            return
        self.dtype = mx.float16
        weights = _weights(path)
        self.lookup = next(weights)
        self.special = mx.array(next(weights))
        self.layers = []

        def take():
            value = next(weights)
            return mx.array(value).astype(mx.float16 if value.ndim == 2 else mx.float32)

        for _ in range(_LAYERS):
            pre, q, k, v, qn, kn, out, post, pre_ffn, gate, up, down, post_ffn = (take() for _ in range(13))
            layer = (
                pre,
                mx.concatenate([q, k, v], axis=1),
                qn,
                kn,
                out,
                post,
                pre_ffn,
                (mx.contiguous(mx.concatenate([gate, up], axis=1).T),),
                (mx.contiguous(down.T),),
                post_ffn,
            )
            # 每次只保留一层的临时 FP32 副本。
            mx.eval(layer)
            self.layers.append(layer)
        self.final_norm, self.projection = take(), take()
        mx.eval(self.special, self.final_norm, self.projection)

    def run(self, feeds):
        return self.worker.call(self._encode, feeds)

    def _encode(self, feeds):
        ids = feeds["input_ids"]
        batch, length = ids.shape
        if length == 0 or np.min(ids) < 0 or np.max(ids) >= len(self.lookup):
            raise ValueError("Breeze 文本输入超出词表")
        x = mx.array(self.lookup[ids]) * np.sqrt(1152.0).item()
        x = mx.where(mx.array(ids == _SPECIAL_TOKEN)[:, :, None], self.special, x)
        padding = mx.array(feeds["attention_mask"].astype(bool))[:, None, None, :]
        local = padding
        if length > 256:
            # 原始 512 位置窗口两侧不对称。保留当前帧左边 255、右边 256 个位置。
            delta = mx.arange(length)[:, None] - mx.arange(length)[None, :]
            local = padding & ((delta >= -256) & (delta < 256))[None, None, :, :]

        def rms(value, weight):
            return mx.fast.rms_norm(value.astype(mx.float32), weight, 1e-6)

        def rotary(value, global_layer):
            return mx.fast.rope(
                value,
                256,
                traditional=False,
                base=1e6 if global_layer else 1e4,
                scale=0.125 if global_layer else 1.0,
                offset=0,
            ).astype(self.dtype)

        for i, (pre, qkv, qn, kn, out, post, pre_ffn, gate_up, down, post_ffn) in enumerate(self.layers):
            y = rms(x, pre).astype(self.dtype)
            q, k, v = mx.split(_linear(y, qkv) if isinstance(qkv, tuple) else y @ qkv, [1024, 1280], axis=-1)
            q, k, v = (a.reshape(batch, length, -1, 256).transpose(0, 2, 1, 3) for a in (q, k, v))
            full = (i + 1) % 6 == 0
            q = rotary(rms(q, qn), full)
            k = rotary(rms(k, kn), full)
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=1 / 16, mask=padding if full else local)
            y = y.transpose(0, 2, 1, 3).reshape(batch, length, -1)
            x = x + rms(_linear(y, out) if isinstance(out, tuple) else y @ out, post)
            y = _linear(rms(x, pre_ffn).astype(self.dtype), gate_up)
            gate, up = mx.split(y, 2, axis=-1)
            gate = gate.astype(mx.float32)
            # T5Gemma2 使用 tanh 形式的 GELU。先转回 FP32，避免立方项溢出。
            gate = gate * (1 + mx.tanh(0.7978845608028654 * (gate + 0.044715 * gate**3))) * 0.5
            y = _linear((gate * up).astype(self.dtype), down)
            x = x + rms(y, post_ffn)
        x = rms(x, self.final_norm).astype(self.dtype)
        if isinstance(self.layers[0][1], tuple):
            from .precise import product

            result = product(x, self.projection)
        else:
            result = x @ self.projection
        value = np.asarray(result.astype(mx.float32))
        if not np.isfinite(value).all():
            raise RuntimeError("Breeze 文本编码结果包含非有限值")
        return {"embeddings": value}

    def close(self):
        self.layers.clear()
        self.lookup = self.special = self.final_norm = self.projection = None
