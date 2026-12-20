"""在 Metal 上运行 Smart Turn v3.2 原始 FP32 图。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from .weights import read_weights

_MODEL = "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be"


class AppleSmartTurn:
    """8 秒输入，4 层 Whisper 编码器，注意力池化和二分类头。"""

    def __init__(self, model: Path):
        if not mx.metal.is_available():
            raise RuntimeError("Metal 不可用")
        self.weights, keys = read_weights(model, _MODEL)
        if len(keys) != 26:
            raise ValueError("Smart Turn 矩阵数量不符")
        self.matrices = [self.weights[name] for name in keys]
        # Retain the original FP32 graph for the turn decision threshold.
        # These two small kernels are views, not a new checkpoint.
        for i in (1, 2):
            name = f"inner.encoder.conv{i}.weight"
            self.weights[name] = self.weights[name].transpose(0, 2, 1)
        mx.eval(self.weights)
        self._predict = mx.compile(self._forward)

    def predict(self, features: np.ndarray) -> float:
        """与官方输出一致，直接返回已通过 sigmoid 的概率。"""
        if features.shape != (1, 80, 800):
            raise ValueError("Smart Turn 需要固定的 8 秒语音特征")
        probability = float(self._predict(mx.array(features, dtype=mx.float32)).item())
        if not 0.0 <= probability <= 1.0:
            raise RuntimeError("Smart Turn 输出概率无效")
        return probability

    def close(self):
        """清除图和权重引用。"""
        self._predict = None
        self.matrices.clear()
        self.weights.clear()

    def _forward(self, features):
        w = self.weights

        def norm(x, name):
            return mx.fast.layer_norm(x, w[name + ".weight"], w[name + ".bias"], 1e-5)

        def head(x, index):
            name = f"inner.classifier.{index}"
            return x @ w[name + ".weight"].T + w[name + ".bias"]

        x = features.transpose(0, 2, 1)
        for stride in (1, 2):
            name = f"inner.encoder.conv{stride}"
            kernel = w[name + ".weight"]
            x = nn.gelu(mx.conv1d(x, kernel, stride=stride, padding=1) + w[name + ".bias"])
        x = x + w["inner.encoder.embed_positions.weight"]
        for i in range(4):
            layer = f"inner.encoder.layers.{i}."
            attn = layer + "self_attn."
            q, k, v, out, up, down = self.matrices[6 * i : 6 * i + 6]
            h = norm(x, layer + "self_attn_layer_norm")
            q, k, v = (
                a.reshape(1, 400, 6, 64).transpose(0, 2, 1, 3)
                for a in (
                    h @ q + w[attn + "q_proj.bias"],
                    h @ k,
                    h @ v + w[attn + "v_proj.bias"],
                )
            )
            y = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125)
            x = x + (y.transpose(0, 2, 1, 3).reshape(1, 400, 384) @ out + w[attn + "out_proj.bias"])
            y = norm(x, layer + "final_layer_norm")
            y = nn.gelu(y @ up + w[layer + "fc1.bias"])
            x = x + (y @ down + w[layer + "fc2.bias"])

        x = norm(x, "inner.encoder.layer_norm")
        scores = mx.tanh(x @ self.matrices[-2] + w["inner.pool_attention.0.bias"])
        scores = mx.softmax(scores @ self.matrices[-1] + w["inner.pool_attention.2.bias"], axis=1)
        pooled = mx.sum(x * scores, axis=1)
        result = nn.gelu(norm(head(pooled, 0), "inner.classifier.1"))
        return mx.sigmoid(head(nn.gelu(head(result, 4)), 6))
