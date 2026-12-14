"""提供轻量线性投影与嵌入查表求和原语，支持 CUDA cuBLAS 常驻显存执行与 CPU 预转置回退。"""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Literal

import numpy as np

from ..backends.cuda import CublasRuntime, CudaRuntime, CudaStream, PinnedBuffer
from ..utils.log import logger

# 低于 512K 元素（2 MiB FP32）的极小投影留在 CPU L1/L2 缓存直接计算，避免 CUDA 启动开销反超。
_DEFAULT_CUDA_MIN_ELEMENTS = 524_288


@dataclass(slots=True)
class _LinearEntry:
    """保存单个线性层的预转置 CPU 权重或常驻显存指针及可选偏置。"""

    weight_t: np.ndarray | None
    bias: np.ndarray | None
    in_features: int
    out_features: int
    device_weight_ptr: int = 0


class GpuLinearOps:
    """轻量嵌入查表与矩阵乘算子管理器。

    设计意图：
    1. 取代 Breeze 中把单层 MatMul/Gather 包装成独立 CPU ONNX 会话的调度税；
    2. 在 ``backend="cuda"`` 下复用 ``streamvox[llama-cuda]`` 已有的 ``cublas64_12`` 与锁页缓冲，
       将 Qwen3/Breeze/MOSS 拆头投影（15–16 组大矩阵）留在 GPU 显存中以严格 FP32 执行，
       消除每帧 126 MiB CPU DDR5 带宽搬运与 OpenBLAS 线程争抢；
    3. 小于阈值或在 CPU/DML 后端下自动回退至预转置连续 ``float32`` 矩阵乘，零额外依赖。

    Args:
        backend: 目标执行后端（``cpu`` / ``cuda`` / ``dml``）。
        device_id: GPU 设备编号。
        use_tf32: CUDA 路径下是否允许 TF32 加速；严格 FP32 守卫必须传 ``False``。
        cuda_min_elements: 启用 cuBLAS 常驻显存投影的最小权重元素数阈值。
    """

    def __init__(
        self,
        *,
        backend: Literal["cpu", "cuda", "dml"] = "cpu",
        device_id: int = 0,
        use_tf32: bool = False,
        cuda_min_elements: int = _DEFAULT_CUDA_MIN_ELEMENTS,
    ) -> None:
        if backend not in {"cpu", "cuda", "dml"}:
            raise ValueError(f"不支持的 GpuLinearOps 后端：{backend!r}")
        self.backend = backend
        self.device_id = int(device_id)
        self.use_tf32 = bool(use_tf32)
        self._cuda_min_elements = max(1, int(cuda_min_elements))
        self._linears: dict[str, _LinearEntry] = {}
        self._closed = False

        self._cuda_lock = Lock()
        self._cublas_unavailable = backend != "cuda"
        self._cuda_rt: CudaRuntime | None = None
        self._cublas_rt: CublasRuntime | None = None
        self._stream: CudaStream | None = None
        self._cublas_handle: int = 0
        self._x_pin: PinnedBuffer | None = None
        self._y_pin: PinnedBuffer | None = None
        self._x_dev_ptr: int = 0
        self._y_dev_ptr: int = 0
        self._x_cap_elems: int = 0
        self._y_cap_elems: int = 0

    @property
    def uses_cublas(self) -> bool:
        """返回当前实例是否已激活 cuBLAS 显存常驻矩阵乘。"""
        return bool(self._cublas_handle) and any(entry.device_weight_ptr for entry in self._linears.values())

    @property
    def gpu_linear_count(self) -> int:
        """返回已常驻显存并由 cuBLAS 托管的线性层数量。"""
        return sum(1 for entry in self._linears.values() if entry.device_weight_ptr)

    def _ensure_cublas_ready(self) -> bool:
        """按需初始化非阻塞 CUDA 流与 cuBLAS 句柄；缺少运行库时降级回 CPU 并仅告警一次。"""
        if self._cublas_handle:
            return True
        if self._cublas_unavailable:
            return False
        try:
            cuda_rt = CudaRuntime.get()
            cublas_rt = CublasRuntime.get()
            stream = CudaStream(device_id=self.device_id, runtime=cuda_rt)
            try:
                handle = cublas_rt.create_handle(stream_ptr=stream.address, use_tf32=self.use_tf32)
            except BaseException:
                stream.close()
                raise
            self._cuda_rt = cuda_rt
            self._cublas_rt = cublas_rt
            self._stream = stream
            self._cublas_handle = handle
            return True
        except Exception as exc:
            self._cublas_unavailable = True
            logger.warning("[GpuLinearOps] cuBLAS 初始化不可用，线性投影降级为 CPU NumPy：%s", exc)
            return False

    def _ensure_staging_capacity(self, x_elems: int, y_elems: int) -> None:
        """确保锁页主机中转缓冲与设备输入/输出中转显存容量足够（仅在扩容时重建）。"""
        assert self._cuda_rt is not None and self._stream is not None
        if x_elems > self._x_cap_elems:
            if self._x_dev_ptr:
                self._cuda_rt.device_free(self.device_id, self._x_dev_ptr)
                self._x_dev_ptr = 0
            if self._x_pin is not None:
                self._x_pin.close()
                self._x_pin = None
            new_cap = max(x_elems, self._x_cap_elems * 2, 4096)
            self._x_pin = PinnedBuffer((new_cap,), np.float32, runtime=self._cuda_rt)
            self._x_dev_ptr = self._cuda_rt.device_malloc(self.device_id, new_cap * 4)
            self._x_cap_elems = new_cap

        if y_elems > self._y_cap_elems:
            if self._y_dev_ptr:
                self._cuda_rt.device_free(self.device_id, self._y_dev_ptr)
                self._y_dev_ptr = 0
            if self._y_pin is not None:
                self._y_pin.close()
                self._y_pin = None
            new_cap = max(y_elems, self._y_cap_elems * 2, 4096)
            self._y_pin = PinnedBuffer((new_cap,), np.float32, runtime=self._cuda_rt)
            self._y_dev_ptr = self._cuda_rt.device_malloc(self.device_id, new_cap * 4)
            self._y_cap_elems = new_cap

    def _upload_weight_to_gpu(self, weight_row_major: np.ndarray) -> int:
        """将行主序连续 ``float32`` 权重矩阵一次性拷贝至 GPU 常驻显存。"""
        assert self._cuda_rt is not None and self._stream is not None
        contiguous = np.ascontiguousarray(weight_row_major, dtype=np.float32)
        dev_ptr = self._cuda_rt.device_malloc(self.device_id, contiguous.nbytes)
        try:
            self._stream.copy_h2d_async(dev_ptr, int(contiguous.ctypes.data), contiguous.nbytes)
            self._stream.synchronize()
        except BaseException:
            self._cuda_rt.device_free(self.device_id, dev_ptr)
            raise
        return dev_ptr

    def register_linear(
        self,
        name: str,
        weight: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> None:
        """注册单个线性层权重 ``[out_features, in_features]``，大矩阵在 CUDA 下常驻显存。

        Args:
            name: 线性层唯一名称。
            weight: 二维权重矩阵，约定形状为 ``[out_features, in_features]``。
            bias: 可选一维偏置向量，长度为 ``out_features``。
        """
        if self._closed:
            raise RuntimeError("GpuLinearOps 已关闭，无法注册新线性层。")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("线性层名称必须为非空字符串。")
        w = np.ascontiguousarray(weight, dtype=np.float32)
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

        # 若同名层已存在且持有旧显存权重，先回收旧显存防止重复注册泄漏。
        prev = self._linears.pop(name, None)
        if prev is not None and prev.device_weight_ptr and self._cuda_rt is not None:
            self._cuda_rt.device_free(self.device_id, prev.device_weight_ptr)

        should_offload = self.backend == "cuda" and (out_features * in_features) >= self._cuda_min_elements
        if should_offload and self._ensure_cublas_ready():
            with self._cuda_lock:
                dev_ptr = self._upload_weight_to_gpu(w)
            self._linears[name] = _LinearEntry(
                weight_t=None,
                bias=bias_arr,
                in_features=in_features,
                out_features=out_features,
                device_weight_ptr=dev_ptr,
            )
            return

        # CPU / 小矩阵分支：注册阶段一次性转置成 C 连续矩阵，避免每帧 GEMV 非连续拷贝。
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

    def _cublas_linear(self, entry: _LinearEntry, arr: np.ndarray) -> np.ndarray:
        """经由锁页主机缓冲与常驻显存权重执行严格 FP32 cuBLAS 矩阵乘。"""
        leading_shape = arr.shape[:-1]
        batch_rows = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
        out_shape = (*leading_shape, entry.out_features)
        if batch_rows == 0:
            return np.empty(out_shape, dtype=np.float32)

        x_elems = batch_rows * entry.in_features
        y_elems = batch_rows * entry.out_features
        flat_x = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)

        with self._cuda_lock:
            assert self._stream is not None and self._cublas_rt is not None
            self._ensure_staging_capacity(x_elems, y_elems)
            assert self._x_pin is not None and self._y_pin is not None

            np.copyto(self._x_pin.array[:x_elems], flat_x)
            self._stream.copy_h2d_async(self._x_dev_ptr, self._x_pin.data_ptr, x_elems * 4)
            self._cublas_rt.sgemm_tn(
                self._cublas_handle,
                out_features=entry.out_features,
                batch_rows=batch_rows,
                in_features=entry.in_features,
                weight_dev_ptr=entry.device_weight_ptr,
                input_dev_ptr=self._x_dev_ptr,
                output_dev_ptr=self._y_dev_ptr,
            )
            self._stream.copy_d2h_async(self._y_pin.data_ptr, self._y_dev_ptr, y_elems * 4)
            self._stream.synchronize()
            out = self._y_pin.array[:y_elems].reshape(out_shape).copy()

        if entry.bias is not None:
            out += entry.bias
        return out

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
        if entry.device_weight_ptr:
            return self._cublas_linear(entry, arr)

        assert entry.weight_t is not None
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

    def _release_cuda_resources_locked(self) -> None:
        """在持锁前提下按严格逆序释放流同步、cuBLAS 句柄、显存权重、锁页缓冲与 CUDA 流。"""
        if self._stream is not None:
            try:
                self._stream.synchronize()
            except Exception:
                pass
        if self._cublas_handle and self._cublas_rt is not None:
            handle = self._cublas_handle
            self._cublas_handle = 0
            try:
                self._cublas_rt.destroy_handle(handle)
            except Exception:
                pass
        if self._cuda_rt is not None:
            for entry in self._linears.values():
                if entry.device_weight_ptr:
                    ptr = entry.device_weight_ptr
                    entry.device_weight_ptr = 0
                    self._cuda_rt.device_free(self.device_id, ptr)
            if self._x_dev_ptr:
                self._cuda_rt.device_free(self.device_id, self._x_dev_ptr)
                self._x_dev_ptr = 0
            if self._y_dev_ptr:
                self._cuda_rt.device_free(self.device_id, self._y_dev_ptr)
                self._y_dev_ptr = 0
        if self._x_pin is not None:
            self._x_pin.close()
            self._x_pin = None
        if self._y_pin is not None:
            self._y_pin.close()
            self._y_pin = None
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self._x_cap_elems = 0
        self._y_cap_elems = 0

    def close(self) -> None:
        """幂等释放已注册的显存/主机权重引用、cuBLAS 句柄与 CUDA 流。"""
        if self._closed:
            return
        self._closed = True
        with self._cuda_lock:
            self._release_cuda_resources_locked()
            self._linears.clear()
