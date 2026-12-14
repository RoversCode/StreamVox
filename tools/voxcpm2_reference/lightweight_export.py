"""从开发环境的 Torch 模型抽取 NumPy 轻量投影权重，发行包不包含本模块。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from streamvox.families.voxcpm2.assets import apply_fsq, predict_stop_logits


@dataclass(frozen=True, slots=True)
class LinearLayerRuntime:
    """描述离线导出的单层线性投影权重与偏置。"""

    weight: np.ndarray
    bias: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """执行 ``x @ weight.T + bias`` 线性变换。"""
        out = np.asarray(x, dtype=np.float32) @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return np.asarray(out, dtype=np.float32)


@dataclass(frozen=True, slots=True)
class ScalarQuantizationLayerRuntime:
    """描述离线导出的 FSQ 标量量化层权重。"""

    in_proj: LinearLayerRuntime
    out_proj: LinearLayerRuntime
    scale: float

    def forward(self, x: np.ndarray) -> np.ndarray:
        """执行 ``in_proj -> tanh -> round -> out_proj`` 量化前向。"""
        hidden = self.in_proj.forward(x)
        quantized = apply_fsq(hidden, self.scale)
        return self.out_proj.forward(quantized)


@dataclass(frozen=True, slots=True)
class StopPredictorRuntime:
    """描述离线导出的停止预测头权重。"""

    stop_proj: LinearLayerRuntime
    stop_head: LinearLayerRuntime

    def forward(self, hidden: np.ndarray) -> np.ndarray:
        """执行 ``SiLU(stop_proj(hidden)) -> stop_head`` 前向。"""
        projected = self.stop_proj.forward(hidden)
        activated = projected / (1.0 + np.exp(-projected))
        return self.stop_head.forward(activated)


def export_linear(module: nn.Linear) -> LinearLayerRuntime:
    """复制线性层权重，让导出资源与训练模型互不影响。

    Args:
        module: 开发环境中的线性层。

    Returns:
        使用独立 float32 数组的运行层。
    """
    weight = module.weight.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    bias = None if module.bias is None else module.bias.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    return LinearLayerRuntime(weight=weight, bias=bias)


def export_scalar_quantization(module: nn.Module) -> ScalarQuantizationLayerRuntime:
    """抽取标量量化层的两次投影与缩放值。

    Args:
        module: 官方模型中的标量量化层。

    Returns:
        保留原始缩放规则的 NumPy 运行层。
    """
    return ScalarQuantizationLayerRuntime(
        in_proj=export_linear(module.in_proj),
        out_proj=export_linear(module.out_proj),
        scale=float(module.scale),
    )


def export_stop_predictor(stop_proj: nn.Linear, stop_head: nn.Linear) -> StopPredictorRuntime:
    """抽取停止预测器的两层权重。

    Args:
        stop_proj: 输入投影层。
        stop_head: 输出投影层。

    Returns:
        保留原有激活计算的 NumPy 停止预测器。
    """
    return StopPredictorRuntime(stop_proj=export_linear(stop_proj), stop_head=export_linear(stop_head))


__all__ = [
    "LinearLayerRuntime",
    "ScalarQuantizationLayerRuntime",
    "StopPredictorRuntime",
    "export_linear",
    "export_scalar_quantization",
    "export_stop_predictor",
    "predict_stop_logits",
]
