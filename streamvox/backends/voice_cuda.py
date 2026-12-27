"""声纹模型的 CUDA 执行流。使用随 SDK 安装的 CUDA 12 运行库、cuBLAS 和 NVRTC。

每个执行流持有独立工作区和图，图只引用生命周期覆盖重放的显存。固定形状的
逐帧计算通过 CUDA Graph 重放，变长的文本预填充直接执行，不缓存任意文本形状。
"""

from __future__ import annotations

import ctypes as ct
import math
import os
from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from streamvox_runtime import initialize_nvidia_runtime, nvidia_library_directories

from .cuda import CublasRuntime, CudaRuntime, CudaStream, cuda_graph_guard

_PTR = ct.c_void_p
_INT = ct.c_int
_STR = ct.c_char_p
_OUT = ct.POINTER(_PTR)
_NVRTC = "nvrtc64_120_0.dll" if os.name == "nt" else "libnvrtc.so.12"


def _check(code: int, name: str):
    if code:
        raise RuntimeError(f"{name} 失败，CUDA 错误码 {code}")


def _bind(lib, name, *types):
    fn = getattr(lib, name)
    fn.argtypes = list(types)
    fn.restype = ct.c_int
    return fn


@lru_cache(maxsize=1)
def _driver():
    lib = ct.WinDLL("nvcuda.dll", winmode=0x800) if os.name == "nt" else ct.CDLL("libcuda.so.1")
    _check(_bind(lib, "cuInit", ct.c_uint)(0), "cuInit")
    _bind(lib, "cuDeviceGetCount", ct.POINTER(_INT))
    _bind(lib, "cuDeviceGetAttribute", ct.POINTER(_INT), _INT, _INT)
    _bind(lib, "cuModuleLoadData", _OUT, _PTR)
    _bind(lib, "cuModuleUnload", _PTR)
    _bind(lib, "cuModuleGetFunction", _OUT, _PTR, _STR)
    _bind(lib, "cuLaunchKernel", _PTR, *([ct.c_uint] * 7), _PTR, _OUT, _OUT)
    return lib


@lru_cache(maxsize=1)
def _fft():
    paths = initialize_nvidia_runtime(consumer="voice_fft", required=True)
    name = "cufft64_11.dll" if os.name == "nt" else "libcufft.so.11"
    path = next(root / name for root in paths if (root / name).is_file())
    lib = ct.WinDLL(str(path), winmode=0x900) if os.name == "nt" else ct.CDLL(str(path))
    _bind(lib, "cufftPlan1d", ct.POINTER(_INT), _INT, _INT, _INT)
    _bind(lib, "cufftSetStream", _INT, _PTR)
    _bind(lib, "cufftExecZ2D", _INT, _PTR, _PTR)
    _bind(lib, "cufftDestroy", _INT)
    return lib


def has_fft():
    name = "cufft64_11.dll" if os.name == "nt" else "libcufft.so.11"
    return any((folder / name).is_file() for folder in nvidia_library_directories(consumer="voice_fft"))


def device_count() -> int:
    directories = nvidia_library_directories(consumer="voice_cuda")
    names = (
        ("cudart64_12.dll", "cublas64_12.dll", _NVRTC)
        if os.name == "nt"
        else ("libcudart.so.12", "libcublas.so.12", _NVRTC)
    )
    if not all(any((root / name).is_file() for root in directories) for name in names):
        return 0
    try:
        count = _INT()
        _check(_driver().cuDeviceGetCount(ct.byref(count)), "cuDeviceGetCount")
        return count.value
    except (OSError, RuntimeError):
        return 0


def _attribute(device, code):
    value = _INT()
    _check(_driver().cuDeviceGetAttribute(ct.byref(value), code, device), "cuDeviceGetAttribute")
    return value.value


@lru_cache(maxsize=8)
def _compile(source: str, arch: int) -> bytes:
    """仅编译包内的固定算子。输入文本、权重、外部文件都不会作为代码传入。"""
    directories = initialize_nvidia_runtime(consumer="voice_cuda", required=True)
    (path,) = (root / _NVRTC for root in directories if (root / _NVRTC).is_file())
    rt = ct.WinDLL(str(path), winmode=0x900) if os.name == "nt" else ct.CDLL(str(path))
    create = _bind(rt, "nvrtcCreateProgram", _OUT, _STR, _STR, _INT, _PTR, _PTR)
    build = _bind(rt, "nvrtcCompileProgram", _PTR, _INT, ct.POINTER(_STR))
    destroy = _bind(rt, "nvrtcDestroyProgram", _OUT)
    prog = _PTR()
    _check(create(ct.byref(prog), source.encode(), b"streamvox.cu", 0, None, None), "nvrtcCreateProgram")
    try:
        options = (_STR * 2)(f"--gpu-architecture=compute_{min(arch, 90)}".encode(), b"--std=c++17")
        result = build(prog, len(options), options)
        part = "ProgramLog" if result else "PTX"
        size = ct.c_size_t()
        size_fn = _bind(rt, f"nvrtcGet{part}Size", _PTR, ct.POINTER(ct.c_size_t))
        _check(size_fn(prog, ct.byref(size)), f"nvrtcGet{part}Size")
        data = ct.create_string_buffer(size.value)
        _check(_bind(rt, f"nvrtcGet{part}", _PTR, _PTR)(prog, data), f"nvrtcGet{part}")
        if result:
            raise RuntimeError("CUDA 算子编译失败\n" + data.value.decode(errors="replace"))
        return data.raw
    finally:
        destroy(ct.byref(prog))


@dataclass(frozen=True, slots=True)
class Buffer:
    ptr: int
    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def nbytes(self):
        return self.size * self.dtype.itemsize

    def view(self, shape, offset=0):
        if offset < 0 or any(n <= 0 for n in shape) or offset + math.prod(shape) > self.size:
            raise ValueError("显存视图越界")
        return Buffer(self.ptr + self.dtype.itemsize * offset, tuple(shape), self.dtype)


class Lane:
    """串行使用的独立非阻塞流。输入输出可跨请求复用，改变条件只写数据。"""

    def __init__(self, index: int):
        self.index = index
        self.guard = cuda_graph_guard(index)
        self._resources = ExitStack()
        self._closed = False
        self._buffers = {}
        self._weights = {}
        self._functions = {}
        self._record = None
        self.graphs = OrderedDict()
        self._fft_plans = {}
        self.bytes = 0
        with self.guard.may_synchronize(), ExitStack() as resources:
            initialize_nvidia_runtime(consumer="voice_cuda", required=True)
            self.stream = CudaStream(index)
            resources.callback(self.stream.close)
            self.stream.activate()
            self.driver = _driver()
            self.arch = _attribute(index, 75) * 10 + _attribute(index, 76)
            self.rt = CudaRuntime.get()
            self.blas = CublasRuntime.get()
            self.handle = self.blas.create_handle(stream_ptr=self.stream.address)
            resources.callback(self.blas.destroy_handle, self.handle)
            lib = self.rt._lib
            self._begin = _bind(lib, "cudaStreamBeginCapture", _PTR, _INT)
            self._end = _bind(lib, "cudaStreamEndCapture", _PTR, _OUT)
            self._instantiate = _bind(lib, "cudaGraphInstantiateWithFlags", _OUT, _PTR, ct.c_ulonglong)
            self._destroy = _bind(lib, "cudaGraphDestroy", _PTR)
            self._dispose = _bind(lib, "cudaGraphExecDestroy", _PTR)
            self._launch = _bind(lib, "cudaGraphLaunch", _PTR, _PTR)
            self._resources = resources.pop_all()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        with self.guard.may_synchronize(), self._resources:
            self.stream.synchronize()
            for handle in self.graphs.values():
                _check(self._dispose(handle), "cudaGraphExecDestroy")
            self.graphs.clear()

    def load(self, source: str, names):
        if all(name in self._functions for name in names):
            return
        with self.guard.may_synchronize():
            self.stream.activate()
            ptx = _compile(source, self.arch)
            module = _PTR()
            _check(self.driver.cuModuleLoadData(ct.byref(module), ptx), "cuModuleLoadData")
            self._resources.callback(self.driver.cuModuleUnload, module)
            for name in names:
                ptr = _PTR()
                _check(self.driver.cuModuleGetFunction(ct.byref(ptr), module, name.encode()), name)
                self._functions[name] = ptr

    def tensor(self, name: str, shape, dtype=np.float32) -> Buffer:
        shape = tuple(int(n) for n in shape)
        if not shape or min(shape) < 1 or self._closed:
            raise ValueError(f"无效的 CUDA 工作区 {name} {shape}")
        dtype = np.dtype(dtype)
        length = math.prod(shape)
        # 在不同长度的预填充之间复用临时显存，图缓存只保留固定的短块。
        capacity = length if name.startswith("w:") else 1 << (length - 1).bit_length()
        key = (name, capacity, dtype)
        if key not in self._buffers:
            with self.guard.may_synchronize():
                nbytes = capacity * dtype.itemsize
                address = self.rt.device_malloc(self.index, nbytes)
                self._resources.callback(self.rt.device_free, self.index, address)
                self._buffers[key] = address
                self.bytes += nbytes
        return Buffer(self._buffers[key], shape, dtype)

    @contextmanager
    def scratch(self):
        """可变长声纹特征只活到本次提取结束，不进入可重放的图。"""
        with ExitStack() as resources:

            def alloc(shape):
                if self._record is not None or any(n <= 0 for n in shape):
                    raise ValueError("无效的 CUDA 临时工作区")
                length = math.prod(shape) * 4
                with self.guard.may_synchronize():
                    ptr = self.rt.device_malloc(self.index, length)
                resources.callback(release, ptr, length)
                self.bytes += length
                return Buffer(ptr, tuple(shape), np.dtype(np.float32))

            def release(ptr, length):
                with self.guard.may_synchronize():
                    self.rt.device_free(self.index, ptr)
                self.bytes -= length

            try:
                yield alloc
            finally:
                self.stream.synchronize()

    def write(self, target: Buffer, array):
        src = np.ascontiguousarray(array, dtype=target.dtype)
        if src.shape != target.shape or self._closed or self._record is not None:
            raise ValueError(f"显存输入形状不符 {src.shape} / {target.shape}")
        self.stream.activate()
        self.stream.copy_h2d_async(target.ptr, src.ctypes.data, target.nbytes)
        # 放行 Python 释放临时数组前确保复制完成，不引入设备级同步。
        self.stream.synchronize()

    def read(self, source: Buffer) -> np.ndarray:
        if self._closed or self._record is not None:
            raise RuntimeError("CUDA 执行流已关闭或正在构建计算图")
        out = np.empty(source.shape, source.dtype)
        self.stream.activate()
        self.stream.copy_d2h_async(out.ctypes.data, source.ptr, source.nbytes)
        self.stream.synchronize()
        return out

    def weight(self, name, value):
        if name in self._weights:
            raise ValueError(f"重复的 CUDA 权重 {name}")
        data = np.ascontiguousarray(value)
        if data.dtype not in (np.float32, np.uint16, np.int32, np.uint8, np.float16):
            raise ValueError(f"无法载入 {name}，dtype={data.dtype}")
        target = self.tensor("w:" + name, data.shape, data.dtype)
        self.write(target, data)
        self._weights[name] = target
        return target

    def __getitem__(self, name):
        return self._weights[name]

    def _submit(self, function, *args):
        if self._record is None:
            function(*args)
        else:
            self._record.append((function, args))

    def _capture(self, commands):
        graph = _PTR()
        executable = _PTR()
        try:
            with self.guard.may_capture():
                _check(self._begin(self.stream.address, 1), "cudaStreamBeginCapture")
                try:
                    for function, args in commands:
                        function(*args)
                finally:
                    status = self._end(self.stream.address, ct.byref(graph))
            _check(status, "cudaStreamEndCapture")
            _check(self._instantiate(ct.byref(executable), graph, 0), "cudaGraphInstantiateWithFlags")
            return executable
        finally:
            if graph.value:
                self._destroy(graph)

    def run(self, key, build: Callable[[], None]):
        if self._closed or self._record is not None:
            raise RuntimeError("CUDA 执行流已关闭或正在构建计算图")
        self.stream.activate()
        if key is None:
            build()
            return
        cached = self.graphs.get(key)
        if cached is None:
            # 先准备所有 CUDA 指针，再进捕获区域。捕获期间不得分配显存或同步。
            commands = []
            self._record = commands
            try:
                build()
            finally:
                self._record = None
            if len(self.graphs) >= 12:
                _, old = self.graphs.popitem(last=False)
                _check(self._dispose(old), "cudaGraphExecDestroy")
            cached = self.graphs[key] = self._capture(commands)
        else:
            self.graphs.move_to_end(key)
        _check(self._launch(cached, self.stream.address), "cudaGraphLaunch")

    def _kernel(self, name, grid, threads, raw, args):
        # args 保证 ctypes 标量的生命期覆盖驱动读取内核实参的整个调用。
        _check(
            self.driver.cuLaunchKernel(
                self._functions[name],
                *grid,
                threads,
                1,
                1,
                0,
                self.stream.address,
                raw,
                None,
            ),
            name,
        )

    def kernel(self, name, grid, threads, *params):
        if isinstance(grid, int):
            grid = (grid, 1, 1)
        else:
            grid = (*grid, *([1] * (3 - len(grid))))
        if min(grid) <= 0 or not 0 < threads <= 1024:
            raise ValueError(f"无效的 CUDA 内核维度 {name}")
        args = [
            _PTR(v.ptr)
            if isinstance(v, Buffer)
            else _PTR()
            if v is None
            else ct.c_float(v)
            if isinstance(v, float)
            else _INT(v)
            for v in params
        ]
        raw = (_PTR * len(args))(*(ct.addressof(v) for v in args))
        self._submit(self._kernel, name, grid, threads, raw, args)

    def irfft(self, spectrum: Buffer, target: Buffer):
        """批量逆实 FFT。cuFFT 不归一化，输入频谱已乘以 1/n。"""
        batch, n = target.shape
        if (
            spectrum.shape != (batch, n // 2 + 1)
            or spectrum.dtype != np.complex128
            or target.dtype != np.float64
            or not 1 <= batch <= 512
            or n not in (736, 2208)
        ):
            raise ValueError("ZAC iFFT 形状或精度错误")
        key = batch, n
        if key not in self._fft_plans:
            with self.guard.may_synchronize():
                lib = _fft()
                plan = _INT()
                # CUFFT_Z2D, double complex to real.
                _check(lib.cufftPlan1d(ct.byref(plan), n, 0x6C, batch), "cufftPlan1d")
                self._resources.callback(lib.cufftDestroy, plan.value)
                _check(lib.cufftSetStream(plan.value, self.stream.address), "cufftSetStream")
                self._fft_plans[key] = plan.value
        self._submit(self._ifft, self._fft_plans[key], spectrum.ptr, target.ptr)

    @staticmethod
    def _ifft(plan, src, dst):
        _check(_fft().cufftExecZ2D(plan, src, dst), "cufftExecZ2D")

    def _gemm(self, x, w, y):
        self.blas.sgemm_tn(
            self.handle,
            out_features=w.shape[0],
            batch_rows=x.shape[0],
            in_features=w.shape[1],
            weight_dev_ptr=w.ptr,
            input_dev_ptr=x.ptr,
            output_dev_ptr=y.ptr,
        )

    def linear(self, x, weight, y):
        w = weight if isinstance(weight, Buffer) else self[weight]
        if (
            len(x.shape) != 2
            or len(w.shape) != 2
            or x.shape[1] != w.shape[1]
            or y.shape != (x.shape[0], w.shape[0])
            or w.dtype not in (np.float32, np.uint16)
            or any(a.dtype != np.float32 for a in (x, y))
        ):
            raise ValueError(f"{weight}: {x.shape} × {w.shape} -> {y.shape}")
        if w.dtype == np.uint16:
            rows, d = w.shape
            n = x.shape[0]
            if n in (1, 2, 6) and rows % 4 == 0 and d % 128 == 0:
                warps = 4 if rows <= 1024 and d >= 2048 and d % 256 == 0 else 2 if rows <= 1536 else 1
                self.kernel(f"vector_{n}_{warps}", rows * warps // 4, 128, w, x, y, rows, d)
                return y
            fp32 = self.tensor("bf16.expanded", w.shape)
            self.kernel("expand_bf16", (w.size + 255) // 256, 256, w, fp32, w.size)
            w = fp32
        self._submit(self._gemm, x, w, y)
        return y


class VoiceDevice:
    """一个引擎持有生成和声码器两条流，按构造逆序释放所有资源。"""

    def __init__(self, index, precision):
        self.index = index
        self.precision = precision
        with ExitStack() as resources:
            self.main = resources.enter_context(Lane(index))
            self.codec = resources.enter_context(Lane(index))
            self._resources = resources.pop_all()

    def close(self):
        self._resources.close()
