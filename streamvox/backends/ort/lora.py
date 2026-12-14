"""ONNX Runtime Stage 的动态 LoRA 管理器（支持原生 ort.LoraAdapter 与 Fixed-Slot CUDA Graph 槽位）。"""

from __future__ import annotations

from collections import OrderedDict
from enum import Enum
from pathlib import Path
from threading import RLock
from typing import Sequence

import numpy as np

from ..llama.lora import AdapterKey
from .graph_runner import StatefulCudaGraphRunner


class OrtLoraMode(str, Enum):
    """ONNX Stage 动态 LoRA 挂载模式。"""

    NONE = "none"
    ORT_ADAPTER = "ort_adapter"
    FIXED_SLOT = "fixed_slot"


def _pad_to_slot_shape(tensor: np.ndarray, target_shape: tuple[int, ...], target_dtype: np.dtype) -> np.ndarray:
    """将实际低秩 LoRA 权重零填充对齐到 Fixed-Slot 的最大秩形状。"""
    arr = np.asarray(tensor, dtype=target_dtype)
    if arr.ndim != len(target_shape):
        raise ValueError(f"Fixed-Slot 张量维度数不匹配：预期 {len(target_shape)}D，实际 {arr.ndim}D。")
    if tuple(arr.shape) == target_shape:
        return np.ascontiguousarray(arr)
    for axis, (actual, limit) in enumerate(zip(arr.shape, target_shape, strict=True)):
        if actual > limit:
            raise ValueError(f"Fixed-Slot 第 {axis} 维长度 {actual} 超出预分配最大秩上限 {limit}。")
    padded = np.zeros(target_shape, dtype=target_dtype)
    slices = tuple(slice(0, dim) for dim in arr.shape)
    padded[slices] = arr
    return padded


class OrtLoraManager:
    """管理 ONNX Stage 的 LoRA 句柄 LRU 缓存、RunOptions 组装与 Fixed-Slot 原地更新。"""

    def __init__(self, *, mode: OrtLoraMode, max_bytes: int = 256 * 1024 * 1024) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes 必须为正整数。")
        self.mode = mode
        self._max_bytes = int(max_bytes)
        self._lock = RLock()
        self._adapters: OrderedDict[AdapterKey, tuple[object, int]] = OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        """返回当前缓存的 ORT LoRA 适配器总字节数。"""
        with self._lock:
            return self._total_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._adapters)

    def load_ort_adapter(self, key: AdapterKey, adapter_path: Path) -> object:
        """以模式 2A 加载 ``ort.LoraAdapter`` 并纳入 LRU 池管理。

        Args:
            key: 适配器唯一缓存键。
            adapter_path: ``.onnx_adapter`` 文件路径。

        Returns:
            已完成内存映射加载的 ``onnxruntime.LoraAdapter`` 对象。
        """
        if self.mode != OrtLoraMode.ORT_ADAPTER:
            raise RuntimeError(f"当前 OrtLoraManager 模式为 {self.mode.value}，不能加载 ort.LoraAdapter。")
        resolved = Path(adapter_path).resolve(strict=True)
        size_bytes = int(resolved.stat().st_size)

        with self._lock:
            existing = self._adapters.get(key)
            if existing is not None:
                self._adapters.move_to_end(key)
                return existing[0]

            import onnxruntime as ort

            adapter = ort.LoraAdapter()
            adapter.Load(str(resolved))
            self._adapters[key] = (adapter, size_bytes)
            self._total_bytes += size_bytes
            self._evict_if_needed(protected=key)
            return adapter

    def _evict_if_needed(self, *, protected: AdapterKey) -> None:
        """超出内存预算时淘汰最久未使用的非保护适配器。"""
        while self._total_bytes > self._max_bytes and len(self._adapters) > 1:
            oldest_key = next(iter(self._adapters))
            if oldest_key == protected:
                break
            _, sz = self._adapters.pop(oldest_key)
            self._total_bytes -= sz

    def build_run_options(
        self,
        active_keys: Sequence[AdapterKey],
        base_options: object | None = None,
    ) -> object:
        """将当前请求激活的 ``ort.LoraAdapter`` 绑定到 ``ort.RunOptions``。

        Args:
            active_keys: 已加载的适配器缓存键序列。
            base_options: 可选基础 ``RunOptions``，为空时新建实例。

        Returns:
            可直接传给 ``OrtGraphRunner.run(..., run_options=...)`` 的 ``RunOptions``。
        """
        if self.mode != OrtLoraMode.ORT_ADAPTER:
            raise RuntimeError(f"当前 OrtLoraManager 模式为 {self.mode.value}，不支持 build_run_options。")
        import onnxruntime as ort

        options = ort.RunOptions() if base_options is None else base_options
        with self._lock:
            for key in active_keys:
                entry = self._adapters.get(key)
                if entry is None:
                    raise KeyError(f"尚未加载指定的 ORT LoRA 适配器：{key}")
                self._adapters.move_to_end(key)
                options.add_active_adapter(entry[0])  # type: ignore[attr-defined]
        return options

    def apply_fixed_slots(
        self,
        runner: StatefulCudaGraphRunner,
        slot_tensors: dict[str, np.ndarray] | None,
        scale: float,
    ) -> None:
        """以模式 2B 按最大秩零填充并原地覆写 CUDA Graph 绑定的 Fixed-Slot GPU 槽位。

        当 ``slot_tensors`` 为 None 或 ``scale == 0.0`` 时，将所有缩放槽位置零以禁用增量；
        所有显存地址保持不变，避免重捕 CUDA Graph。

        Args:
            runner: 已声明 ``fixed_slot_lora_specs`` 的 ``StatefulCudaGraphRunner``。
            slot_tensors: 槽位名到 LoRA A/B 权重数组的映射；None 表示卸载 LoRA。
            scale: 全局 LoRA 缩放系数。
        """
        if self.mode != OrtLoraMode.FIXED_SLOT:
            raise RuntimeError(f"当前 OrtLoraManager 模式为 {self.mode.value}，不支持 apply_fixed_slots。")

        slot_specs = runner.fixed_slot_specs
        if not slot_specs:
            raise ValueError("目标 StatefulCudaGraphRunner 未声明任何 fixed_slot_lora_specs。")

        payload: dict[str, np.ndarray | int] = {}
        disable = slot_tensors is None or float(scale) == 0.0
        has_scale_slot = False
        for name, (shape, dtype) in slot_specs.items():
            is_scale_slot = name == "scale" or name.endswith("_scale") or name.endswith(".scale")
            if is_scale_slot:
                has_scale_slot = True
                fill_value = 0.0 if disable else float(scale)
                payload[name] = np.full(shape, fill_value, dtype=dtype)
                continue
            if disable:
                payload[name] = np.zeros(shape, dtype=dtype)
                continue
            assert slot_tensors is not None
            if name not in slot_tensors:
                raise KeyError(f"slot_tensors 缺少必需的 Fixed-Slot 张量：{name!r}")
            payload[name] = _pad_to_slot_shape(slot_tensors[name], shape, dtype)

        if not disable and not has_scale_slot and abs(float(scale) - 1.0) > 1e-6:
            raise ValueError(f"Fixed-Slot 图未声明 scale 槽位，无法静默忽略非 1.0 缩放系数 scale={scale}。")

        runner.update_fixed_slot_buffers(payload)

    def clear(self) -> None:
        """释放池内全部 ORT LoRA 适配器引用。"""
        with self._lock:
            self._adapters.clear()
            self._total_bytes = 0


__all__ = [
    "OrtLoraManager",
    "OrtLoraMode",
]
