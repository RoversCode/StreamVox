"""全 SDK 共享的 CUDA Runtime 绑定、非阻塞流、同步事件与锁页主机内存管理。"""

from __future__ import annotations

import ctypes
import os
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Condition, RLock

import numpy as np

from streamvox_runtime import initialize_nvidia_runtime
from streamvox_runtime.native_loader import nvidia_library_directories

CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CUDA_MEMCPY_DEVICE_TO_DEVICE = 3

CUBLAS_OP_N = 0
CUBLAS_OP_T = 1
CUBLAS_DEFAULT_MATH = 0
CUBLAS_TF32_TENSOR_OP_MATH = 3

_CUDA_STREAM_NON_BLOCKING = 1
_CUDA_EVENT_DISABLE_TIMING = 2
_CUDA_HOST_ALLOC_PORTABLE = 1


class CudaGraphGuard:
    """同卡 CUDA 图捕获与上下文同步互斥。

    GGML 可能在任意一次解码中捕获新图。允许多个引擎同时解码，直到有线程
    请求设备同步。此时先排空已有解码，暂缓新解码。调用原生库期间不持有条件锁。
    """

    def __init__(self) -> None:
        self._condition = Condition()
        # 独立标记使登记前后发生中断时都能安全清理，避免误减其他线程的计数。
        self._captures: set[object] = set()
        self._syncs: set[object] = set()

    @contextmanager
    def may_capture(self) -> Iterator[None]:
        token = object()
        try:
            with self._condition:
                while self._syncs:
                    self._condition.wait()
                self._captures.add(token)
            yield
        finally:
            with self._condition:
                self._captures.discard(token)
                if not self._captures and self._syncs:
                    self._condition.notify_all()

    @contextmanager
    def may_synchronize(self) -> Iterator[None]:
        token = object()
        try:
            with self._condition:
                self._syncs.add(token)
                while self._captures:
                    self._condition.wait()
            yield
        finally:
            with self._condition:
                self._syncs.discard(token)
                if not self._syncs:
                    self._condition.notify_all()


_graph_guards: dict[int, CudaGraphGuard] = {}
_graph_guards_lock = RLock()


def cuda_graph_guard(device_id: int) -> CudaGraphGuard:
    """同进程共享 CUDA 主上下文的引擎必须按设备协调。"""
    with _graph_guards_lock:
        if device_id not in _graph_guards:
            _graph_guards[device_id] = CudaGraphGuard()
        return _graph_guards[device_id]


class CudaRuntime:
    """进程级共享的 cudart64_12 / libcudart.so.12 动态绑定。"""

    _instance: CudaRuntime | None = None
    _lock = RLock()

    def __init__(self, library: ctypes.CDLL | None = None) -> None:
        if library is None:
            # CudaRuntime 仅需加载 cudart64_12/libcudart.so.12，走 consumer="llama"
            # 既满足依赖隔离红线，也同时兼容 llama-cuda 与完整 onnx_cuda 环境。
            initialize_nvidia_runtime(consumer="llama", required=True)
            filename = "cudart64_12.dll" if os.name == "nt" else "libcudart.so.12"
            path = next(
                (
                    directory / filename
                    for directory in nvidia_library_directories(consumer="llama")
                    if (directory / filename).is_file()
                ),
                None,
            )
            if path is None:
                raise RuntimeError(f"未找到 CUDA 运行库：{filename}")
            if os.name == "nt":
                library = ctypes.WinDLL(str(path), winmode=0x00000100 | 0x00000800)
            else:
                library = ctypes.CDLL(str(path))
        self._lib = library
        self._bind()

    @classmethod
    def get(cls) -> CudaRuntime:
        """获取进程级线程安全的 ``CudaRuntime`` 单例。

        Returns:
            已完成函数签名绑定的 ``CudaRuntime`` 实例。
        """
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _bind(self) -> None:
        """声明 CUDA Runtime C 函数签名，防止 64 位指针截断。"""
        signatures: dict[str, list[object]] = {
            "cudaSetDevice": [ctypes.c_int],
            "cudaStreamCreateWithFlags": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
            "cudaStreamSynchronize": [ctypes.c_void_p],
            "cudaStreamDestroy": [ctypes.c_void_p],
            "cudaEventCreateWithFlags": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint],
            "cudaEventRecord": [ctypes.c_void_p, ctypes.c_void_p],
            "cudaStreamWaitEvent": [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint],
            "cudaEventDestroy": [ctypes.c_void_p],
            "cudaHostAlloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint],
            "cudaFreeHost": [ctypes.c_void_p],
            "cudaMalloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],
            "cudaFree": [ctypes.c_void_p],
            "cudaMemcpyAsync": [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_void_p,
            ],
            "cudaMemsetAsync": [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p],
        }
        for name, argtypes in signatures.items():
            func = getattr(self._lib, name)
            func.argtypes = argtypes
            func.restype = ctypes.c_int
        self._lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self._lib.cudaGetErrorString.restype = ctypes.c_char_p

    def _check(self, status: int, op: str) -> None:
        """检查 CUDA 返回码，非零时附带驱动可读错误信息抛错。"""
        if status == 0:
            return
        raw = self._lib.cudaGetErrorString(status)
        message = raw.decode("utf-8", errors="replace") if raw else "unknown error"
        raise RuntimeError(f"CUDA 调用 {op} 失败，错误码 {status}：{message}")

    def set_device(self, device_id: int) -> None:
        """将当前线程绑定到指定 CUDA 设备。

        Args:
            device_id: 目标 GPU 索引。
        """
        self._check(self._lib.cudaSetDevice(int(device_id)), "cudaSetDevice")

    def stream_create_non_blocking(self, device_id: int) -> int:
        """在指定设备上创建非阻塞 CUDA 流（不与默认流隐式同步）。

        Args:
            device_id: 目标 GPU 索引。

        Returns:
            原生 ``cudaStream_t`` 整数指针。
        """
        self.set_device(device_id)
        handle = ctypes.c_void_p()
        self._check(
            self._lib.cudaStreamCreateWithFlags(ctypes.byref(handle), _CUDA_STREAM_NON_BLOCKING),
            "cudaStreamCreateWithFlags",
        )
        return int(handle.value or 0)

    def stream_synchronize(self, device_id: int, stream_ptr: int) -> None:
        """仅等待指定流中的内核与传输完成，避免整卡阻塞。

        Args:
            device_id: 流所属设备索引。
            stream_ptr: 流句柄整数地址。
        """
        self.set_device(device_id)
        self._check(self._lib.cudaStreamSynchronize(ctypes.c_void_p(stream_ptr)), "cudaStreamSynchronize")

    def stream_destroy(self, device_id: int, stream_ptr: int) -> None:
        """销毁指定非阻塞 CUDA 流。

        Args:
            device_id: 流所属设备索引。
            stream_ptr: 流句柄整数地址。
        """
        self.set_device(device_id)
        self._check(self._lib.cudaStreamDestroy(ctypes.c_void_p(stream_ptr)), "cudaStreamDestroy")

    def event_create_disable_timing(self, device_id: int) -> int:
        """创建禁用计时开销的轻量同步事件。

        Args:
            device_id: 目标 GPU 索引。

        Returns:
            原生 ``cudaEvent_t`` 整数指针。
        """
        self.set_device(device_id)
        handle = ctypes.c_void_p()
        self._check(
            self._lib.cudaEventCreateWithFlags(ctypes.byref(handle), _CUDA_EVENT_DISABLE_TIMING),
            "cudaEventCreateWithFlags",
        )
        return int(handle.value or 0)

    def event_record(self, event_ptr: int, stream_ptr: int) -> None:
        """在指定流上记录同步事件。

        Args:
            event_ptr: 事件句柄整数地址。
            stream_ptr: 流句柄整数地址。
        """
        self._check(
            self._lib.cudaEventRecord(ctypes.c_void_p(event_ptr), ctypes.c_void_p(stream_ptr)),
            "cudaEventRecord",
        )

    def stream_wait_event(self, stream_ptr: int, event_ptr: int) -> None:
        """令指定流等待目标事件完成，实现零主机阻塞的跨流同步。

        Args:
            stream_ptr: 等待方流句柄地址。
            event_ptr: 待等待事件句柄地址。
        """
        self._check(
            self._lib.cudaStreamWaitEvent(ctypes.c_void_p(stream_ptr), ctypes.c_void_p(event_ptr), 0),
            "cudaStreamWaitEvent",
        )

    def event_destroy(self, event_ptr: int) -> None:
        """销毁 CUDA 同步事件。

        Args:
            event_ptr: 事件句柄整数地址。
        """
        self._check(self._lib.cudaEventDestroy(ctypes.c_void_p(event_ptr)), "cudaEventDestroy")

    def host_alloc(self, nbytes: int) -> int:
        """分配可跨设备共享的锁页主机内存（Pinned Memory）。

        Args:
            nbytes: 申请字节数。

        Returns:
            主机内存整数地址。
        """
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        pointer = ctypes.c_void_p()
        self._check(
            self._lib.cudaHostAlloc(ctypes.byref(pointer), int(nbytes), _CUDA_HOST_ALLOC_PORTABLE),
            "cudaHostAlloc",
        )
        return int(pointer.value or 0)

    def free_host(self, ptr: int) -> None:
        """释放锁页主机内存。

        Args:
            ptr: ``host_alloc`` 返回的主机地址。
        """
        self._check(self._lib.cudaFreeHost(ctypes.c_void_p(ptr)), "cudaFreeHost")

    def device_malloc(self, device_id: int, nbytes: int) -> int:
        """在指定 GPU 上分配显存块。

        Args:
            device_id: 目标 GPU 索引。
            nbytes: 申请字节数。

        Returns:
            设备显存整数地址。
        """
        if nbytes <= 0:
            raise ValueError("nbytes must be positive")
        self.set_device(device_id)
        pointer = ctypes.c_void_p()
        self._check(self._lib.cudaMalloc(ctypes.byref(pointer), int(nbytes)), "cudaMalloc")
        return int(pointer.value or 0)

    def device_free(self, device_id: int, ptr: int) -> None:
        """释放指定 GPU 上的显存块。

        Args:
            device_id: 目标 GPU 索引。
            ptr: ``device_malloc`` 返回的显存地址。
        """
        self.set_device(device_id)
        self._check(self._lib.cudaFree(ctypes.c_void_p(ptr)), "cudaFree")

    def memcpy_async(self, dst: int, src: int, nbytes: int, kind: int, stream_ptr: int) -> None:
        """将异步内存复制排入指定 CUDA 流。

        Args:
            dst: 目标内存地址。
            src: 来源内存地址。
            nbytes: 复制字节数。
            kind: 复制方向常量（H2D / D2H / D2D）。
            stream_ptr: 执行复制的流句柄地址。
        """
        if nbytes == 0:
            return
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst),
                ctypes.c_void_p(src),
                int(nbytes),
                int(kind),
                ctypes.c_void_p(stream_ptr),
            ),
            "cudaMemcpyAsync",
        )

    def memset_async(self, dst: int, value: int, nbytes: int, stream_ptr: int) -> None:
        """在指定流上异步填充显存字节（如帧 0 状态纯 GPU 清零）。

        Args:
            dst: 目标显存地址。
            value: 填充字节值（0..255）。
            nbytes: 填充字节数。
            stream_ptr: 执行填充的流句柄地址。
        """
        if nbytes == 0:
            return
        self._check(
            self._lib.cudaMemsetAsync(
                ctypes.c_void_p(dst),
                int(value),
                int(nbytes),
                ctypes.c_void_p(stream_ptr),
            ),
            "cudaMemsetAsync",
        )


class PinnedBuffer:
    """持有锁页主机内存并暴露零拷贝 NumPy 视图。"""

    def __init__(
        self,
        shape: tuple[int, ...] | list[int],
        dtype: np.dtype | type,
        *,
        runtime: CudaRuntime,
    ) -> None:
        self.shape = tuple(int(dim) for dim in shape)
        self.dtype = np.dtype(dtype)
        self._runtime = runtime
        self._closed = False
        total_elements = int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1
        self.nbytes = total_elements * self.dtype.itemsize
        if self.nbytes == 0:
            self.data_ptr = 0
            self.array = np.empty(self.shape, dtype=self.dtype)
            return
        ptr = runtime.host_alloc(self.nbytes)
        self.data_ptr = ptr
        storage = (ctypes.c_ubyte * self.nbytes).from_address(ptr)
        self.array = np.ctypeslib.as_array(storage).view(self.dtype).reshape(self.shape)

    def close(self) -> None:
        """释放锁页主机内存，允许幂等重复调用。"""
        if self._closed:
            return
        self._closed = True
        ptr = self.data_ptr
        self.data_ptr = 0
        self.array = np.empty((0,), dtype=self.dtype)
        if ptr:
            self._runtime.free_host(ptr)


class CudaEvent:
    """非计时轻量 CUDA 同步事件，用于跨流零整卡阻塞协调。"""

    def __init__(self, device_id: int = 0, *, runtime: CudaRuntime | None = None) -> None:
        self.device_id = int(device_id)
        self._runtime = CudaRuntime.get() if runtime is None else runtime
        self.address = self._runtime.event_create_disable_timing(self.device_id)
        self._closed = False

    def record(self, stream: CudaStream) -> None:
        """在目标流上记录当前事件点。

        Args:
            stream: 触发记录的 ``CudaStream``。
        """
        if self._closed or not self.address:
            raise RuntimeError("CUDA 事件已经关闭")
        stream.record_event(self)

    def close(self) -> None:
        """销毁底层 CUDA 事件，允许重复调用。"""
        if self._closed:
            return
        self._closed = True
        addr = self.address
        self.address = 0
        if addr:
            self._runtime.event_destroy(addr)


class CudaStream:
    """独立非阻塞 CUDA 流及关联锁页缓冲生命周期管理器。"""

    def __init__(self, device_id: int = 0, *, runtime: CudaRuntime | None = None) -> None:
        self.device_id = int(device_id)
        self._runtime = CudaRuntime.get() if runtime is None else runtime
        self._address = 0
        self._buffers: list[PinnedBuffer] = []
        self._closed = False
        try:
            self._address = self._runtime.stream_create_non_blocking(self.device_id)
        except BaseException as error:
            try:
                self.close()
            except Exception as cleanup_error:
                error.add_note(f"CUDA 流初始化失败后的清理发生异常：{cleanup_error}")
            raise

    @property
    def address(self) -> int:
        """返回供 ONNX Runtime ``user_compute_stream`` 使用的整数流句柄地址。"""
        return self._address

    @property
    def runtime(self) -> CudaRuntime:
        """返回本流绑定的只读 ``CudaRuntime`` 实例。"""
        return self._runtime

    def _require_open(self) -> None:
        """确认流处于打开状态。"""
        if self._closed or not self._address:
            raise RuntimeError("CUDA 流已经关闭")

    def activate(self) -> None:
        """将当前调用线程切换到本流所属 GPU 设备。"""
        self._runtime.set_device(self.device_id)

    def allocate_host(self, shape: tuple[int, ...] | list[int], dtype: np.dtype | type) -> PinnedBuffer:
        """分配并托管随流生命周期释放的锁页主机缓冲。

        Args:
            shape: 张量形状。
            dtype: NumPy 数据类型。

        Returns:
            已注册到当前流的 ``PinnedBuffer`` 对象。
        """
        self._require_open()
        buf = PinnedBuffer(shape, dtype, runtime=self._runtime)
        self._buffers.append(buf)
        return buf

    def copy_h2d_async(self, dst_device_ptr: int, src_host_ptr: int, nbytes: int) -> None:
        """将主机到设备异步复制排入本流。"""
        self._require_open()
        self._runtime.memcpy_async(
            dst_device_ptr, src_host_ptr, nbytes, CUDA_MEMCPY_HOST_TO_DEVICE, self._address
        )

    def copy_d2h_async(self, dst_host_ptr: int, src_device_ptr: int, nbytes: int) -> None:
        """将设备到主机异步复制排入本流。"""
        self._require_open()
        self._runtime.memcpy_async(
            dst_host_ptr, src_device_ptr, nbytes, CUDA_MEMCPY_DEVICE_TO_HOST, self._address
        )

    def copy_d2d_async(self, dst_device_ptr: int, src_device_ptr: int, nbytes: int) -> None:
        """将设备到设备异步复制排入本流。"""
        self._require_open()
        self._runtime.memcpy_async(
            dst_device_ptr, src_device_ptr, nbytes, CUDA_MEMCPY_DEVICE_TO_DEVICE, self._address
        )

    def memset_async(self, dst_device_ptr: int, value: int, nbytes: int) -> None:
        """将设备显存异步填充排入本流（如状态张量零初始化）。"""
        self._require_open()
        self._runtime.memset_async(dst_device_ptr, value, nbytes, self._address)

    def record_event(self, event: CudaEvent) -> None:
        """在本流当前位置记录同步事件。"""
        self._require_open()
        if not event.address:
            raise RuntimeError("无法在已关闭的事件上记录同步点")
        self._runtime.event_record(event.address, self._address)

    def wait_event(self, event: CudaEvent) -> None:
        """令本流等待目标事件，无主机端忙等。"""
        self._require_open()
        if not event.address:
            raise RuntimeError("无法等待已关闭的 CUDA 事件")
        self._runtime.stream_wait_event(self._address, event.address)

    def synchronize(self) -> None:
        """仅同步本流中的计算与复制，不阻塞其他流。"""
        if self._address:
            self._runtime.stream_synchronize(self.device_id, self._address)

    def close(self) -> None:
        """幂等释放：先同步排空流，再释放全部托管锁页缓冲，最后销毁流。"""
        if self._closed and not self._address and not self._buffers:
            return
        self._closed = True
        if self._address:
            self._runtime.stream_synchronize(self.device_id, self._address)
        while self._buffers:
            buf = self._buffers[-1]
            buf.close()
            self._buffers.pop()
        if self._address:
            addr = self._address
            self._address = 0
            self._runtime.stream_destroy(self.device_id, addr)


class CublasRuntime:
    """进程级共享的 cublas64_12 / libcublas.so.12 动态绑定。

    业务意图：
    复用 ``streamvox[llama-cuda]`` 已声明的 cuBLAS 12 运行库执行常驻显存线性投影，
    避免拆头小输出头（如 Qwen3/Breeze 15×2,048）回落 CPU 引发 DDR5 带宽瓶颈与线程争抢。
    """

    _instance: CublasRuntime | None = None
    _lock = RLock()

    def __init__(self, library: ctypes.CDLL | None = None) -> None:
        if library is None:
            initialize_nvidia_runtime(consumer="llama", required=True)
            filename = "cublas64_12.dll" if os.name == "nt" else "libcublas.so.12"
            path = next(
                (
                    directory / filename
                    for directory in nvidia_library_directories(consumer="llama")
                    if (directory / filename).is_file()
                ),
                None,
            )
            if path is None:
                raise RuntimeError(f"未找到 cuBLAS 运行库：{filename}")
            if os.name == "nt":
                library = ctypes.WinDLL(str(path), winmode=0x00000100 | 0x00000800)
            else:
                library = ctypes.CDLL(str(path))
        self._lib = library
        self._alpha_one = ctypes.c_float(1.0)
        self._beta_zero = ctypes.c_float(0.0)
        self._bind()

    @classmethod
    def get(cls) -> CublasRuntime:
        """获取进程级线程安全的 ``CublasRuntime`` 单例。

        Returns:
            已完成函数签名绑定的 ``CublasRuntime`` 实例。
        """
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    def _bind(self) -> None:
        """声明 cuBLAS C 函数签名，防止 64 位句柄与显存地址截断。"""
        self._lib.cublasCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self._lib.cublasCreate_v2.restype = ctypes.c_int
        self._lib.cublasDestroy_v2.argtypes = [ctypes.c_void_p]
        self._lib.cublasDestroy_v2.restype = ctypes.c_int
        self._lib.cublasSetStream_v2.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self._lib.cublasSetStream_v2.restype = ctypes.c_int
        self._lib.cublasSetMathMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._lib.cublasSetMathMode.restype = ctypes.c_int
        self._lib.cublasSgemm_v2.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        self._lib.cublasSgemm_v2.restype = ctypes.c_int

    @staticmethod
    def _check(status: int, op: str) -> None:
        """校验 cuBLAS 状态码，非零时抛出可读异常。"""
        if status != 0:
            raise RuntimeError(f"cuBLAS 调用 {op} 失败，错误码 {status}")

    def create_handle(self, *, stream_ptr: int, use_tf32: bool = False) -> int:
        """创建绑定指定 CUDA 流并设定数学精度模式的 cuBLAS 句柄。

        Args:
            stream_ptr: 目标非阻塞 CUDA 流句柄地址。
            use_tf32: 是否启用 TF32 张量核加速；严格 FP32 必须传 False。

        Returns:
            原生 ``cublasHandle_t`` 整数指针。
        """
        handle = ctypes.c_void_p()
        self._check(self._lib.cublasCreate_v2(ctypes.byref(handle)), "cublasCreate_v2")
        addr = int(handle.value or 0)
        try:
            self._check(self._lib.cublasSetStream_v2(ctypes.c_void_p(addr), ctypes.c_void_p(stream_ptr)), "cublasSetStream_v2")
            mode = CUBLAS_TF32_TENSOR_OP_MATH if use_tf32 else CUBLAS_DEFAULT_MATH
            self._check(self._lib.cublasSetMathMode(ctypes.c_void_p(addr), int(mode)), "cublasSetMathMode")
        except BaseException:
            self.destroy_handle(addr)
            raise
        return addr

    def destroy_handle(self, handle: int) -> None:
        """销毁 cuBLAS 句柄。

        Args:
            handle: ``create_handle`` 返回的句柄整数地址。
        """
        if handle:
            self._check(self._lib.cublasDestroy_v2(ctypes.c_void_p(handle)), "cublasDestroy_v2")

    def sgemm_tn(
        self,
        handle: int,
        *,
        out_features: int,
        batch_rows: int,
        in_features: int,
        weight_dev_ptr: int,
        input_dev_ptr: int,
        output_dev_ptr: int,
    ) -> None:
        """执行行主序 FP32 线性投影 ``Y[B, M] = X[B, K] @ W[M, K]^T``。

        列主序视角下 ``Y^T[M, B] = W_col[K, M]^T @ X_col[K, B]``，无需显式转置权重。

        Args:
            handle: 已绑定流的 cuBLAS 句柄地址。
            out_features: 输出特征维度 ``M``。
            batch_rows: 展平后的输入批行数 ``B``。
            in_features: 输入特征维度 ``K``。
            weight_dev_ptr: 行主序权重矩阵 ``[M, K]`` 的设备显存地址。
            input_dev_ptr: 行主序输入矩阵 ``[B, K]`` 的设备显存地址。
            output_dev_ptr: 行主序输出矩阵 ``[B, M]`` 的设备显存地址。
        """
        status = self._lib.cublasSgemm_v2(
            ctypes.c_void_p(handle),
            CUBLAS_OP_T,
            CUBLAS_OP_N,
            int(out_features),
            int(batch_rows),
            int(in_features),
            ctypes.byref(self._alpha_one),
            ctypes.c_void_p(weight_dev_ptr),
            int(in_features),
            ctypes.c_void_p(input_dev_ptr),
            int(in_features),
            ctypes.byref(self._beta_zero),
            ctypes.c_void_p(output_dev_ptr),
            int(out_features),
        )
        self._check(status, "cublasSgemm_v2")


__all__ = [
    "CUBLAS_DEFAULT_MATH",
    "CUBLAS_OP_N",
    "CUBLAS_OP_T",
    "CUBLAS_TF32_TENSOR_OP_MATH",
    "CUDA_MEMCPY_DEVICE_TO_DEVICE",
    "CUDA_MEMCPY_DEVICE_TO_HOST",
    "CUDA_MEMCPY_HOST_TO_DEVICE",
    "CublasRuntime",
    "CudaEvent",
    "CudaRuntime",
    "CudaStream",
    "PinnedBuffer",
]
