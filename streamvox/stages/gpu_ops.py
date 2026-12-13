"""提供轻量线性投影与嵌入查表求和原语，取代低效 CPU ORT 壳与重复转置拷贝。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np


@dataclass(slots=True)
class _LinearEntry:
    """保存单个线性层的预转置连续权重与可选偏置。"""

    weight_t: np.ndarray
    bias: np.ndarray | None
    in_features: int
    out_features: int


class GpuLinearOps:
    """轻量嵌入查表与矩阵乘算子管理器。

    设计意图：
    1. 取代 Breeze 中把单层 MatMul/Gather 包装成独立 CPU ONNX 会话的调度税；
    2. 取代 VoxCPM2 每帧对只读权重重复转置与碎片化 NumPy 分配的开销；
    3. 统一在注册阶段预转置为连续 ``float32`` 矩阵，并显式记录 ``backend`` 与 ``use_tf32``
       意图，供 Phase 2 纯 C-ABI ``streamvox_core`` 无缝接管显存常驻矩阵乘。

    Args:
        backend: 目标执行后端（``cpu`` / ``cuda`` / ``dml``）。
        device_id: GPU 设备编号。
        use_tf32: CUDA 路径下是否允许 TF32 加速；严格 FP32 守卫必须传 ``False``。
    """

    def __init__(
        self,
        *,
        backend: Literal["cpu", "cuda", "dml"] = "cpu",
        device_id: int = 0,
        use_tf32: bool = False,
    ) -> None:
        if backend not in {"cpu", "cuda", "dml"}:
            raise ValueError(f"不支持的 GpuLinearOps 后端：{backend!r}")
        self.backend = backend
        self.device_id = int(device_id)
        self.use_tf32 = bool(use_tf32)
        self._linears: dict[str, _LinearEntry] = {}
        self._closed = False

    def register_linear(
        self,
        name: str,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> None:
        """注册单个线性层权重 ``[out_features, in_features]`` 并预转置为连续布局。

        Args:
            name: 线性层唯一名称。
            weight: 二维权重矩阵，约定形状为 ``[out_features, in_features]``。
            bias: 可选一维偏置向量，长度为 ``out_features``。
        """
        if self._closed:
            raise RuntimeError("GpuLinearOps 已关闭，无法注册新线性层。")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("线性层名称必须为非空字符串。")
        w = np.asarray(weight, dtype=np.float32)
        if w.ndim != 2 or 0 in w.shape:
            raise ValueError(f"线性层权重 {name!r} 必须为非空二维数组，实际形状为 {w.shape}。")
        out_features, in_features = int(w.shape[0]), int(w.shape[1])

        bias_arr: np.ndarray | None = None
        if bias is not None:
            bias_arr = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
            if bias_arr.size != out_features:
                raise ValueError(
                    f"线性层 {name!r} 偏置长度 {bias_arr.size} 与输出维度 {out_features} 不一致。"
                )

        # 注册阶段一次性转置成 C 连续矩阵，避免每帧 GEMV 触发非连续内存拷贝。
        weight_t = np.ascontiguousarray(w.T, dtype=np.float32)
        self._linears[name] = _LinearEntry(
            weight_t=weight_t,
            bias=bias_arr,
            in_features=in_features,
            out_features=out_features,
        )

    def has_linear(self, name: str) -> bool:
        """判断是否已注册指定名称的线性层。"""
        return name in self._linears

    def linear(self, name: str, x: np.ndarray) -> np.ndarray:
        """执行已注册线性层的矩阵乘与可选偏置加法。

        Args:
            name: 已注册线性层名称。
            x: 末维等于 ``in_features`` 的输入数组（支持 1D/2D/3D）。

        Returns:
            ``float32`` 连续输出数组，末维为 ``out_features``。
        """
        if self._closed:
            raise RuntimeError("GpuLinearOps 已关闭。")
        entry = self._linears.get(name)
        if entry is None:
            raise KeyError(f"未注册的线性层：{name!r}")
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 0 or arr.shape[-1] != entry.in_features:
            raise ValueError(
                f"线性层 {name!r} 期望输入末维为 {entry.in_features}，实际为 {arr.shape}。"
            )
        out = np.matmul(arr, entry.weight_t)
        if entry.bias is not None:
            out = out + entry.bias
        return np.ascontiguousarray(out, dtype=np.float32)

    def gather_sum(
        self,
        table: np.ndarray,
        indices: np.ndarray,
        *,
        scale: float = 1.0,
    ) -> np.ndarray:
        """从嵌入表（支持 ``np.memmap`` 零复制直查）按索引查表并在末索引轴求和。

        Args:
            table: 二维嵌入表 ``[num_embeddings, hidden_dim]``。
            indices: 整数索引数组（如单帧 ``[num_codebooks]`` 或多帧 ``[T, num_codebooks]``）。
            scale: 可选求和缩放系数（如 S2-Pro 除以 ``sqrt(11)``）。

        Returns:
            求和后的 ``float32`` 向量或矩阵（沿 ``indices`` 末轴归约）。
        """
        if self._closed:
            raise RuntimeError("GpuLinearOps 已关闭。")
        idx = np.asarray(indices, dtype=np.intp)
        if idx.ndim == 0:
            vec = np.asarray(table[int(idx)], dtype=np.float32)
            return np.ascontiguousarray(vec * float(scale), dtype=np.float32)

        # 直接使用高级索引切片再规约，避免在 Python 循环中构造大量临时向量与 list。
        gathered = np.asarray(table[idx], dtype=np.float32)
        summed = np.sum(gathered, axis=-2, dtype=np.float32)
        if scale != 1.0:
            summed = summed * float(scale)
        return np.ascontiguousarray(summed, dtype=np.float32)

    def close(self) -> None:
        """幂等释放已注册的权重引用。"""
        if self._closed:
            return
        self._closed = True
        self._linears.clear()
