"""跨引擎设备张量零拷贝视图与 Phase 2 纯 C-ABI 原生核心扩展点。"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from .core_native import NativeCoreBridge, load_native_core
from .cuda import CudaStream, PinnedBuffer


_ORT_TYPE_TO_DTYPE: dict[str, np.dtype] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
    "tensor(int16)": np.dtype(np.int16),
    "tensor(int8)": np.dtype(np.int8),
    "tensor(uint8)": np.dtype(np.uint8),
    "tensor(uint16)": np.dtype(np.uint16),
    "tensor(bool)": np.dtype(np.bool_),
    # ORT bfloat16 在纯 NumPy 中以等宽 uint16 原始位模式承载，避免引入第三方扩展。
    "tensor(bfloat16)": np.dtype(np.uint16),
}


@dataclass(frozen=True, slots=True)
class DeviceBufferView:
    """轻量零依赖设备/主机张量视图，替代重型框架张量进行跨引擎指针传递。"""

    data_ptr: int
    shape: tuple[int, ...]
    dtype: np.dtype
    device: Literal["cpu", "cuda"]
    device_id: int = 0
    nbytes: int = 0
    owner: object | None = None

    def __post_init__(self) -> None:
        normalized_dtype = np.dtype(self.dtype)
        normalized_shape = tuple(int(dim) for dim in self.shape)
        object.__setattr__(self, "dtype", normalized_dtype)
        object.__setattr__(self, "shape", normalized_shape)
        if self.nbytes == 0:
            elems = int(np.prod(normalized_shape, dtype=np.int64)) if normalized_shape else 1
            object.__setattr__(self, "nbytes", elems * normalized_dtype.itemsize)

    @classmethod
    def from_numpy(cls, array: np.ndarray) -> DeviceBufferView:
        """从连续 NumPy 数组构造主机端 ``DeviceBufferView``。

        Args:
            array: 源主机数组；非连续时自动转为 C 连续副本。

        Returns:
            持有源数组引用的 ``DeviceBufferView``。
        """
        contiguous = np.ascontiguousarray(array)
        return cls(
            data_ptr=int(contiguous.ctypes.data),
            shape=contiguous.shape,
            dtype=contiguous.dtype,
            device="cpu",
            device_id=0,
            nbytes=int(contiguous.nbytes),
            owner=contiguous,
        )

    @classmethod
    def from_ortvalue(cls, value: object, *, device_id: int = 0) -> DeviceBufferView:
        """从 ONNX Runtime ``OrtValue`` 构造零拷贝视图并保活底层对象。

        Args:
            value: ONNX Runtime ``OrtValue`` 实例。
            device_id: 当 ``OrtValue`` 位于 CUDA 时对应的 GPU 索引。

        Returns:
            指向同一底层指针的 ``DeviceBufferView``。

        Raises:
            ValueError: 不支持的设备类型或张量数据类型。
        """
        device_name = str(value.device_name()).lower()  # type: ignore[attr-defined]
        if device_name not in {"cpu", "cuda"}:
            raise ValueError(f"unsupported OrtValue device for DeviceBufferView: {device_name!r}")
        raw_type = str(value.data_type()).lower()  # type: ignore[attr-defined]
        dtype = _ORT_TYPE_TO_DTYPE.get(raw_type)
        if dtype is None:
            raise ValueError(f"unsupported OrtValue data type: {raw_type!r}")
        shape = tuple(int(dim) for dim in value.shape())  # type: ignore[attr-defined]
        data_ptr = int(value.data_ptr())  # type: ignore[attr-defined]
        return cls(
            data_ptr=data_ptr,
            shape=shape,
            dtype=dtype,
            device=device_name,  # type: ignore[arg-type]
            device_id=0 if device_name == "cpu" else int(device_id),
            owner=value,
        )

    def to_numpy(self, stream: CudaStream | None = None) -> np.ndarray:
        """将视图内容同步读取为独立主机 NumPy 数组。

        Args:
            stream: 可选 CUDA 流；位于 CUDA 且未提供流时优先走底层 owner 的 ``numpy()``。

        Returns:
            独立拥有的主机 ``np.ndarray`` 副本。
        """
        if self.nbytes == 0:
            return np.empty(self.shape, dtype=self.dtype)

        if self.device == "cpu":
            if isinstance(self.owner, np.ndarray):
                return self.owner.copy()
            storage = (ctypes.c_ubyte * self.nbytes).from_address(self.data_ptr)
            return np.ctypeslib.as_array(storage).view(self.dtype).reshape(self.shape).copy()

        if stream is None:
            numpy_getter = getattr(self.owner, "numpy", None)
            if callable(numpy_getter):
                return np.asarray(numpy_getter()).copy()
            temp_stream = CudaStream(self.device_id)
            try:
                return self._copy_cuda_to_host(temp_stream)
            finally:
                temp_stream.close()
        return self._copy_cuda_to_host(stream)

    def _copy_cuda_to_host(self, stream: CudaStream) -> np.ndarray:
        """通过一次性锁页主机缓冲异步拉取设备张量，不向持久流注册残留引用。"""
        stream.activate()
        pinned = PinnedBuffer(self.shape, self.dtype, runtime=stream.runtime)
        try:
            stream.copy_d2h_async(pinned.data_ptr, self.data_ptr, self.nbytes)
            stream.synchronize()
            return pinned.array.copy()
        finally:
            pinned.close()


class NativeCoreHook(Protocol):
    """Phase 2 纯 C-ABI ``streamvox_core.dll/.so`` 扩展协议。"""

    api_version: int

    def bind_llama(self, llama_handle: object | int | None = None) -> None:
        """绑定宿主机已加载的 ``llama.cpp`` 原生库句柄。"""
        ...

    def bind_cublas(
        self,
        cudart_handle: object | int | None = None,
        cublas_handle: object | int | None = None,
    ) -> None:
        """按需绑定宿主机已加载的 CUDA/cuBLAS 原生库句柄。"""
        ...

    def run_depth_frame(self, *args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray | None, int]:
        """执行单帧原生深度码本紧循环。"""
        ...

    def run_dit_patch(self, *args: object, **kwargs: object) -> object:
        """执行单个原生扩散步进块。"""
        ...


__all__ = [
    "DeviceBufferView",
    "NativeCoreBridge",
    "NativeCoreHook",
    "load_native_core",
]
