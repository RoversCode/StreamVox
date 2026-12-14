"""Phase 2 纯 C-ABI 原生加速库 ``streamvox_core`` 的 ``ctypes`` 绑定与安全桥接层。"""

from __future__ import annotations

import ctypes as ct
import os
from pathlib import Path
from threading import RLock
from typing import Sequence

import numpy as np

from ..native_assets import (
    STREAMVOX_CORE_LIB_ENV,
    find_streamvox_core_library,
    streamvox_core_filename,
)
from ..utils.log import logger


# 冻结 C-ABI v1 版本与错误码常量（与 native/streamvox_core/include/streamvox_core.h 逐项对齐）。
SVX_ABI_VERSION = 1

SVX_OK = 0
SVX_ERR_INVALID_ARG = -1
SVX_ERR_NOT_BOUND = -2
SVX_ERR_ABI_MISMATCH = -3
SVX_ERR_DECODE_FAILED = -4
SVX_ERR_NAN = -5
SVX_ERR_OOM = -6
SVX_ERR_UNSUPPORTED = -7

# 深度解码器输出头模式枚举。
SVX_HEAD_MODE_LLAMA_SLICE = 0
SVX_HEAD_MODE_SPLIT_F32 = 1
SVX_HEAD_MODE_SPLIT_Q8_0 = 2

# 深度解码器步进输入模式枚举（0=查外置嵌入表，1=原生 token ID）。
SVX_STEP_INPUT_EMBED = 0
SVX_STEP_INPUT_TOKEN = 1

# GGML Q8_0 块布局常量：每 32 个 int8 权重前置 2 字节 FP16 缩放因子，共 34 字节/块。
GGML_Q8_0_BLOCK_SIZE = 32
GGML_Q8_0_BLOCK_BYTES = 34

_SHARED_LIB_SUFFIXES = frozenset({".dll", ".so", ".dylib"})

_ERROR_MESSAGES: dict[int, str] = {
    SVX_ERR_INVALID_ARG: "参数非法 (SVX_ERR_INVALID_ARG)",
    SVX_ERR_NOT_BOUND: "尚未绑定底层原生运行库句柄 (SVX_ERR_NOT_BOUND)",
    SVX_ERR_ABI_MISMATCH: "C-ABI 版本不匹配 (SVX_ERR_ABI_MISMATCH)",
    SVX_ERR_DECODE_FAILED: "原生解码失败 (SVX_ERR_DECODE_FAILED)",
    SVX_ERR_NAN: "检测到 NaN 或非有限数值 (SVX_ERR_NAN)",
    SVX_ERR_OOM: "原生内存分配失败 (SVX_ERR_OOM)",
    SVX_ERR_UNSUPPORTED: "请求的功能模式不受支持 (SVX_ERR_UNSUPPORTED)",
}


class SvxSamplerConfig(ct.Structure):
    """与 ``streamvox_core.h`` 逐字节对齐的原生采样配置结构体（72 字节，全自然对齐）。"""

    _fields_ = [
        ("temperature", ct.c_float),
        ("top_p", ct.c_float),
        ("min_p", ct.c_float),
        ("repeat_penalty", ct.c_float),
        ("cfg_scale", ct.c_float),
        ("ras_threshold", ct.c_float),
        ("top_k", ct.c_int32),
        ("do_sample", ct.c_int32),
        ("cfg_depth_order", ct.c_int32),
        ("ras_enabled", ct.c_int32),
        ("slice_offset", ct.c_int32),
        ("slice_len", ct.c_int32),
        ("rng_state", ct.c_uint64),
        ("external_u01", ct.c_double),
        ("use_external_u01", ct.c_int32),
        ("_pad0", ct.c_int32),
    ]


class SvxDepthFrameConfig(ct.Structure):
    """与 ``streamvox_core.h`` 逐字节对齐的单帧深度解码配置结构体（64 字节）。"""

    _fields_ = [
        ("n_steps", ct.c_int32),
        ("n_prefill_tokens", ct.c_int32),
        ("n_branches", ct.c_int32),
        ("hidden_dim", ct.c_int32),
        ("head_vocab_size", ct.c_int32),
        ("full_vocab_size", ct.c_int32),
        ("clear_kv_data", ct.c_int32),
        ("head_mode", ct.c_int32),
        ("step_input_mode", ct.c_int32),
        ("token_id_stride", ct.c_int32),
        ("accumulate_embed", ct.c_int32),
        ("eos_step0_token_id", ct.c_int32),
        ("head_stride_bytes", ct.c_int32),
        ("embed_stride_elems", ct.c_int32),
        ("embed_table_vocab", ct.c_int32),
        ("_pad0", ct.c_int32),
    ]


class SvxDepthFrameIO(ct.Structure):
    """与 ``streamvox_core.h`` 逐字节对齐的单帧深度解码输入输出指针结构体（96 字节）。"""

    _fields_ = [
        ("llama_ctx", ct.c_void_p),
        ("prefill_embd", ct.c_void_p),
        ("split_heads_ptr", ct.c_void_p),
        ("split_head_biases", ct.c_void_p),
        ("embed_tables_f32", ct.c_void_p),
        ("base_accum_embed_f32", ct.c_void_p),
        ("head_vocab_offsets", ct.c_void_p),
        ("suppressed_tokens", ct.c_void_p),
        ("n_suppressed_tokens", ct.c_int32),
        ("_pad0", ct.c_int32),
        ("out_codes", ct.c_void_p),
        ("out_accum_embed_f32", ct.c_void_p),
        ("out_steps_executed", ct.c_void_p),
    ]


def _check_status(status: int, op: str) -> None:
    """将原生 C-ABI 返回码转换为语义清晰的 Python 异常。

    Args:
        status: 原生函数返回的 ``int32`` 状态码。
        op: 对应原生符号名，用于定位错误来源。
    """
    code = int(status)
    if code == SVX_OK:
        return
    detail = _ERROR_MESSAGES.get(code, f"未知错误码 ({code})")
    message = f"streamvox_core.{op} 执行失败：{detail}"
    if code == SVX_ERR_INVALID_ARG:
        raise ValueError(message)
    if code == SVX_ERR_OOM:
        raise MemoryError(message)
    raise RuntimeError(message)


def _extract_module_handle(handle_obj: object | int | None) -> int:
    """从整数地址、``ctypes.CDLL`` 或运行库包装对象中提取原生动态库模块句柄。"""
    if handle_obj is None:
        return 0
    if isinstance(handle_obj, bool):
        raise TypeError("原生库句柄不能为布尔值。")
    if isinstance(handle_obj, int):
        if handle_obj < 0:
            raise ValueError("原生库句柄不能为负整数。")
        return handle_obj
    if isinstance(handle_obj, ct.c_void_p):
        return int(handle_obj.value or 0)
    # 兼容 NativeLibrary（含 .llama）与 CudaRuntime/CublasRuntime（含 ._lib）包装器。
    inner_llama = getattr(handle_obj, "llama", None)
    if inner_llama is not None and hasattr(inner_llama, "_handle"):
        return int(inner_llama._handle)
    inner_lib = getattr(handle_obj, "_lib", None)
    if inner_lib is not None and hasattr(inner_lib, "_handle"):
        return int(inner_lib._handle)
    if hasattr(handle_obj, "_handle"):
        return int(getattr(handle_obj, "_handle"))
    raise TypeError(f"无法从类型 {type(handle_obj).__name__} 提取原生库模块句柄。")


def _as_optional_int32(values: np.ndarray | Sequence[int] | None) -> np.ndarray | None:
    """将可选整型序列规整为 C 连续 ``int32`` 一维数组；空序列返回 None。"""
    if values is None:
        return None
    arr = np.ascontiguousarray(values, dtype=np.int32).reshape(-1)
    if arr.size == 0:
        return None
    return arr


def _as_contiguous_uint8(buffer: np.ndarray | bytes | bytearray | memoryview) -> np.ndarray:
    """将原始字节缓冲区零拷贝或连续规整为只读/可寻址的一维 ``uint8`` NumPy 视图。"""
    if isinstance(buffer, np.ndarray):
        return np.ascontiguousarray(buffer).view(np.uint8).reshape(-1)
    if isinstance(buffer, memoryview):
        view = buffer if buffer.c_contiguous else memoryview(buffer.tobytes())
        return np.frombuffer(view, dtype=np.uint8)
    if isinstance(buffer, (bytes, bytearray)):
        return np.frombuffer(buffer, dtype=np.uint8)
    raise TypeError(f"不支持的原始权重缓冲区类型：{type(buffer).__name__}")


def _array_ptr(array: np.ndarray | None) -> int | None:
    """返回非空连续 NumPy 数组的底层内存地址；为空时返回 None。"""
    if array is None or array.nbytes == 0:
        return None
    return int(array.ctypes.data)


class NativeDepthWorkspace:
    """线程安全且幂等释放的原生深度循环复用工作区（封装 ``SvxDepthWorkspace*``）。

    Args:
        bridge: 所属 ``NativeCoreBridge`` 实例。
        max_tokens: 单次解码批次允许的最大 token 容量（覆盖预填充批与 CFG 分支）。
        hidden_dim: 深度模型隐藏维度。
        max_vocab: 单步最大词表/输出头维度。
    """

    def __init__(
        self,
        bridge: NativeCoreBridge,
        *,
        max_tokens: int,
        hidden_dim: int,
        max_vocab: int,
    ) -> None:
        if max_tokens <= 0 or hidden_dim <= 0 or max_vocab <= 0:
            raise ValueError("max_tokens、hidden_dim 与 max_vocab 必须均为正整数。")
        self._bridge = bridge
        self._lock = RLock()
        self._closed = False
        self.max_tokens = int(max_tokens)
        self.hidden_dim = int(hidden_dim)
        self.max_vocab = int(max_vocab)
        raw = bridge._svx_depth_workspace_create(self.max_tokens, self.hidden_dim, self.max_vocab)
        handle = int(raw or 0)
        if not handle:
            raise MemoryError(
                f"无法创建 streamvox_core 深度工作区（max_tokens={self.max_tokens}, "
                f"hidden_dim={self.hidden_dim}, max_vocab={self.max_vocab}）。"
            )
        self._handle = handle

    @property
    def handle(self) -> int:
        """返回底层原生工作区指针地址；已关闭时返回 0。"""
        return self._handle

    @property
    def closed(self) -> bool:
        """返回当前工作区是否已经释放。"""
        return self._closed

    def close(self) -> None:
        """线程安全地幂等释放底层 ``SvxDepthWorkspace*`` 内存。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self._handle
            self._handle = 0
            if handle:
                self._bridge._svx_depth_workspace_destroy(handle)

    def __enter__(self) -> NativeDepthWorkspace:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class NativeCoreBridge:
    """``streamvox_core`` 纯 C-ABI v1 统一桥接器。

    提供 ABI 版本强校验、幂等 ``llama`` / ``cuBLAS`` 句柄绑定、采样、FP32/Q8_0 线性投影、
    嵌入查表累加以及整帧深度码本解码循环接口，并严格保活所有跨 C 边界指针。

    Args:
        library: 已加载的 ``ctypes.CDLL`` 动态库或符合 C-ABI v1 符号表的测试桩对象。
        path: 可选动态库来源路径，仅用于诊断日志与状态展示。
    """

    def __init__(self, library: object, *, path: Path | None = None) -> None:
        self._lib = library
        self.path = path
        self._lock = RLock()
        self._bind_symbols()

        detected_version = int(self._svx_abi_version())
        if detected_version != SVX_ABI_VERSION:
            raise RuntimeError(
                f"streamvox_core C-ABI 版本不匹配：期望 {SVX_ABI_VERSION}，实际为 {detected_version}。"
            )
        self.abi_version: int = detected_version
        self.api_version: int = detected_version

        raw_info = self._svx_build_info()
        if isinstance(raw_info, bytes):
            self.build_info = raw_info.decode("utf-8", errors="replace")
        elif raw_info is None:
            self.build_info = ""
        else:
            self.build_info = str(raw_info)

        self._llama_bound = False
        self._bound_llama_handle: int | None = None
        self._cublas_bound = False
        self._bound_cublas_pair: tuple[int, int] | None = None

    def _bind_symbols(self) -> None:
        """声明并绑定 C-ABI v1 全部 11 个导出符号签名，防止 64 位指针截断。"""
        declarations: dict[str, tuple[object, list[object]]] = {
            "svx_abi_version": (ct.c_uint32, []),
            "svx_build_info": (ct.c_char_p, []),
            "svx_bind_llama": (ct.c_int32, [ct.c_void_p]),
            "svx_bind_cublas": (ct.c_int32, [ct.c_void_p, ct.c_void_p]),
            "svx_sample_logits_f32": (
                ct.c_int32,
                [
                    ct.c_void_p,
                    ct.c_int32,
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_int32,
                    ct.c_void_p,
                    ct.c_int32,
                    ct.c_void_p,
                    ct.c_int32,
                    ct.POINTER(SvxSamplerConfig),
                    ct.POINTER(ct.c_int32),
                ],
            ),
            "svx_linear_f32": (
                ct.c_int32,
                [
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_int32,
                    ct.c_int32,
                    ct.c_int32,
                ],
            ),
            "svx_dequant_q8_0_gemv": (
                ct.c_int32,
                [
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_int32,
                    ct.c_int32,
                    ct.c_int32,
                ],
            ),
            "svx_gather_sum_f32": (
                ct.c_int32,
                [
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_void_p,
                    ct.c_int32,
                    ct.c_int32,
                    ct.c_void_p,
                    ct.c_void_p,
                ],
            ),
            "svx_depth_workspace_create": (ct.c_void_p, [ct.c_int32, ct.c_int32, ct.c_int32]),
            "svx_depth_workspace_destroy": (None, [ct.c_void_p]),
            "svx_depth_decode_frame": (
                ct.c_int32,
                [
                    ct.c_void_p,
                    ct.POINTER(SvxDepthFrameConfig),
                    ct.POINTER(SvxSamplerConfig),
                    ct.POINTER(SvxDepthFrameIO),
                ],
            ),
        }
        for name, (restype, argtypes) in declarations.items():
            func = getattr(self._lib, name)
            # 仅对真实 ctypes 函数指针或支持属性赋值的模拟对象写入签名，兼容纯 Python 方法桩。
            if isinstance(func, ct._CFuncPtr) or hasattr(func, "argtypes"):
                func.restype = restype
                func.argtypes = argtypes
            setattr(self, f"_{name}", func)

    @property
    def is_llama_bound(self) -> bool:
        """返回当前桥接器是否已完成 ``llama`` 符号表绑定。"""
        return self._llama_bound

    @property
    def is_cublas_bound(self) -> bool:
        """返回当前桥接器是否已完成可选 ``cuBLAS`` 符号表绑定。"""
        return self._cublas_bound

    def bind_llama(self, llama_handle: object | int | None = None) -> None:
        """幂等绑定宿主机已加载的 ``llama.dll/.so`` 句柄，解析 b8683 运行期符号。

        Args:
            llama_handle: 整数句柄、``ctypes.CDLL``、``NativeLibrary`` 或 None（由 C 侧自动查找）。
        """
        raw_handle = _extract_module_handle(llama_handle)
        with self._lock:
            if self._llama_bound and self._bound_llama_handle == raw_handle:
                return
            status = int(self._svx_bind_llama(raw_handle or None))
            _check_status(status, "svx_bind_llama")
            self._llama_bound = True
            self._bound_llama_handle = raw_handle

    def bind_cublas(
        self,
        cudart_handle: object | int | None = None,
        cublas_handle: object | int | None = None,
    ) -> None:
        """幂等绑定宿主机已加载的 ``cudart`` 与 ``cublas`` 动态库句柄。

        Args:
            cudart_handle: ``cudart`` 句柄、``CudaRuntime`` 或 None。
            cublas_handle: ``cublas`` 句柄、``CublasRuntime`` 或 None。
        """
        raw_cudart = _extract_module_handle(cudart_handle)
        raw_cublas = _extract_module_handle(cublas_handle)
        pair = (raw_cudart, raw_cublas)
        with self._lock:
            if self._cublas_bound and self._bound_cublas_pair == pair:
                return
            status = int(self._svx_bind_cublas(raw_cudart or None, raw_cublas or None))
            _check_status(status, "svx_bind_cublas")
            self._cublas_bound = True
            self._bound_cublas_pair = pair

    def sample_logits_f32(
        self,
        logits: np.ndarray,
        config: SvxSamplerConfig,
        *,
        cfg_uncond_logits: np.ndarray | None = None,
        history_tokens: np.ndarray | Sequence[int] | None = None,
        suppressed_tokens: np.ndarray | Sequence[int] | None = None,
        ras_window_tokens: np.ndarray | Sequence[int] | None = None,
    ) -> int:
        """调用原生 ``svx_sample_logits_f32`` 从单步 logits 中采样一个全局 token ID。

        Args:
            logits: 一维（或可展平为一维）的 ``float32`` 条件分支 logits。
            config: 原生采样配置结构体（调用期间由 C 侧按需推进 ``rng_state``）。
            cfg_uncond_logits: 可选无条件分支 logits，用于 CFG 引导。
            history_tokens: 可选历史已生成全局 token 序列，用于重复惩罚。
            suppressed_tokens: 可选强制屏蔽的全局 token 序列。
            ras_window_tokens: 可选 RAS 重复检测滑动窗口全局 token 序列。

        Returns:
            选中的全局词表 token 编号。
        """
        logits_arr = np.ascontiguousarray(logits, dtype=np.float32).reshape(-1)
        if logits_arr.size == 0:
            raise ValueError("logits 不能为空。")

        uncond_arr: np.ndarray | None = None
        if cfg_uncond_logits is not None:
            uncond_arr = np.ascontiguousarray(cfg_uncond_logits, dtype=np.float32).reshape(-1)
            if uncond_arr.size != logits_arr.size:
                raise ValueError("cfg_uncond_logits 长度必须与 logits 一致。")

        hist_arr = _as_optional_int32(history_tokens)
        supp_arr = _as_optional_int32(suppressed_tokens)
        ras_arr = _as_optional_int32(ras_window_tokens)
        out_token = ct.c_int32(-1)

        # 显式保活所有临时连续数组，防止 ctypes 裸指针在 C 调用期间被 GC 回收悬垂。
        keepalive = (logits_arr, uncond_arr, hist_arr, supp_arr, ras_arr, config, out_token)
        status = int(
            self._svx_sample_logits_f32(
                _array_ptr(logits_arr),
                int(logits_arr.size),
                _array_ptr(uncond_arr),
                _array_ptr(hist_arr),
                0 if hist_arr is None else int(hist_arr.size),
                _array_ptr(supp_arr),
                0 if supp_arr is None else int(supp_arr.size),
                _array_ptr(ras_arr),
                0 if ras_arr is None else int(ras_arr.size),
                ct.byref(config),
                ct.byref(out_token),
            )
        )
        del keepalive
        _check_status(status, "svx_sample_logits_f32")
        return int(out_token.value)

    def linear_f32(
        self,
        x: np.ndarray,
        weight_out_in: np.ndarray,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        """调用原生 ``svx_linear_f32`` 执行 ``Y = X @ W^T + b``。

        Args:
            x: 末维为 ``in_dim`` 的输入数组（支持 1D/2D/3D）。
            weight_out_in: 行主序二维权重 ``[out_dim, in_dim]``。
            bias: 可选一维偏置 ``[out_dim]``。

        Returns:
            连续 ``float32`` 输出数组，形状为 ``(*x.shape[:-1], out_dim)``。
        """
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        w_arr = np.ascontiguousarray(weight_out_in, dtype=np.float32)
        if w_arr.ndim != 2 or 0 in w_arr.shape:
            raise ValueError(f"weight_out_in 必须为非空二维矩阵，实际形状为 {w_arr.shape}。")
        out_dim, in_dim = int(w_arr.shape[0]), int(w_arr.shape[1])
        if x_arr.ndim == 0 or x_arr.shape[-1] != in_dim:
            raise ValueError(f"输入末维必须为 {in_dim}，实际形状为 {x_arr.shape}。")

        bias_arr: np.ndarray | None = None
        if bias is not None:
            bias_arr = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
            if bias_arr.size != out_dim:
                raise ValueError(f"bias 长度必须为 {out_dim}，实际为 {bias_arr.size}。")

        leading_shape = x_arr.shape[:-1]
        batch = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
        out_shape = (*leading_shape, out_dim)
        if batch == 0:
            return np.empty(out_shape, dtype=np.float32)

        flat_x = x_arr.reshape(batch, in_dim)
        out = np.empty(out_shape, dtype=np.float32)
        keepalive = (flat_x, w_arr, bias_arr, out)
        status = int(
            self._svx_linear_f32(
                _array_ptr(flat_x),
                _array_ptr(w_arr),
                _array_ptr(bias_arr),
                _array_ptr(out),
                batch,
                in_dim,
                out_dim,
            )
        )
        del keepalive
        _check_status(status, "svx_linear_f32")
        return out

    def dequant_q8_0_gemv(
        self,
        x: np.ndarray,
        q8_0_weights: np.ndarray | bytes | bytearray | memoryview,
        out_dim: int,
        *,
        bias: np.ndarray | None = None,
    ) -> np.ndarray:
        """调用原生 ``svx_dequant_q8_0_gemv`` 直接在 GGML Q8_0 原始块上计算 GEMV，零 FP32 展开。

        Args:
            x: 末维为 ``in_dim``（须为 32 的正整数倍）的输入数组。
            q8_0_weights: 原始 Q8_0 连续字节缓冲，字节数须精确等于 ``out_dim * (in_dim // 32) * 34``。
            out_dim: 输出维度。
            bias: 可选一维 ``float32`` 偏置 ``[out_dim]``。

        Returns:
            连续 ``float32`` 输出数组，形状为 ``(*x.shape[:-1], out_dim)``。
        """
        x_arr = np.ascontiguousarray(x, dtype=np.float32)
        if x_arr.ndim == 0 or x_arr.shape[-1] <= 0:
            raise ValueError(f"输入必须至少为一维且末维大于 0，实际形状为 {x_arr.shape}。")
        in_dim = int(x_arr.shape[-1])
        out_features = int(out_dim)
        if out_features <= 0:
            raise ValueError("out_dim 必须为正整数。")
        if in_dim % GGML_Q8_0_BLOCK_SIZE != 0:
            raise ValueError(f"Q8_0 GEMV 要求 in_dim 为 {GGML_Q8_0_BLOCK_SIZE} 的整数倍，实际为 {in_dim}。")

        weight_buf = _as_contiguous_uint8(q8_0_weights)
        expected_bytes = out_features * (in_dim // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
        if weight_buf.nbytes != expected_bytes:
            raise ValueError(
                f"Q8_0 权重字节数不匹配：期望 {expected_bytes} 字节，实际为 {weight_buf.nbytes} 字节。"
            )

        bias_arr: np.ndarray | None = None
        if bias is not None:
            bias_arr = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
            if bias_arr.size != out_features:
                raise ValueError(f"bias 长度必须为 {out_features}，实际为 {bias_arr.size}。")

        leading_shape = x_arr.shape[:-1]
        batch = int(np.prod(leading_shape, dtype=np.int64)) if leading_shape else 1
        out_shape = (*leading_shape, out_features)
        if batch == 0:
            return np.empty(out_shape, dtype=np.float32)

        flat_x = x_arr.reshape(batch, in_dim)
        out = np.empty(out_shape, dtype=np.float32)
        keepalive = (flat_x, weight_buf, bias_arr, out, q8_0_weights)
        status = int(
            self._svx_dequant_q8_0_gemv(
                _array_ptr(flat_x),
                _array_ptr(weight_buf),
                _array_ptr(bias_arr),
                _array_ptr(out),
                batch,
                in_dim,
                out_features,
            )
        )
        del keepalive
        _check_status(status, "svx_dequant_q8_0_gemv")
        return out

    def gather_sum_f32(
        self,
        tables_concat: np.ndarray,
        table_row_offsets: np.ndarray | Sequence[int],
        token_ids: np.ndarray | Sequence[int],
        *,
        base_add: np.ndarray | None = None,
    ) -> np.ndarray:
        """调用原生 ``svx_gather_sum_f32`` 从拼接嵌入表中按偏移查表并求和。

        Args:
            tables_concat: 二维连续嵌入表 ``[total_rows, dim]``。
            table_row_offsets: 每张表在 ``tables_concat`` 中的行起始偏移，长度 ``n_tables``。
            token_ids: 每张表待查 token 编号，长度 ``n_tables``。
            base_add: 可选初始累加向量 ``[dim]``。

        Returns:
            长度为 ``dim`` 的连续 ``float32`` 求和向量。
        """
        tables_arr = np.ascontiguousarray(tables_concat, dtype=np.float32)
        if tables_arr.ndim != 2 or 0 in tables_arr.shape:
            raise ValueError(f"tables_concat 必须为非空二维数组，实际形状为 {tables_arr.shape}。")
        total_rows, dim = int(tables_arr.shape[0]), int(tables_arr.shape[1])

        offsets_arr = np.ascontiguousarray(table_row_offsets, dtype=np.int32).reshape(-1)
        tokens_arr = np.ascontiguousarray(token_ids, dtype=np.int32).reshape(-1)
        if offsets_arr.size == 0 or offsets_arr.size != tokens_arr.size:
            raise ValueError("table_row_offsets 与 token_ids 必须非空且长度一致。")

        # 在跨 C 边界前校验行号边界，防止越界访存触发进程崩溃。
        row_indices = offsets_arr.astype(np.int64) + tokens_arr.astype(np.int64)
        if np.any(row_indices < 0) or np.any(row_indices >= total_rows):
            raise ValueError(f"gather_sum_f32 行索引超出嵌入表行数范围 0..{total_rows - 1}。")

        base_arr: np.ndarray | None = None
        if base_add is not None:
            base_arr = np.ascontiguousarray(base_add, dtype=np.float32).reshape(-1)
            if base_arr.size != dim:
                raise ValueError(f"base_add 长度必须为 {dim}，实际为 {base_arr.size}。")

        out = np.empty((dim,), dtype=np.float32)
        keepalive = (tables_arr, offsets_arr, tokens_arr, base_arr, out)
        status = int(
            self._svx_gather_sum_f32(
                _array_ptr(tables_arr),
                _array_ptr(offsets_arr),
                _array_ptr(tokens_arr),
                int(offsets_arr.size),
                dim,
                _array_ptr(base_arr),
                _array_ptr(out),
            )
        )
        del keepalive
        _check_status(status, "svx_gather_sum_f32")
        return out

    def create_depth_workspace(
        self,
        max_tokens: int,
        hidden_dim: int,
        max_vocab: int,
    ) -> NativeDepthWorkspace:
        """创建可供多帧复用的原生深度解码工作区。

        Args:
            max_tokens: 单批最大 token 容量。
            hidden_dim: 隐藏态维度。
            max_vocab: 单步最大词表宽度。

        Returns:
            新建的 ``NativeDepthWorkspace`` 实例。
        """
        return NativeDepthWorkspace(
            self,
            max_tokens=max_tokens,
            hidden_dim=hidden_dim,
            max_vocab=max_vocab,
        )

    def decode_depth_frame(
        self,
        workspace: NativeDepthWorkspace,
        frame_cfg: SvxDepthFrameConfig,
        step_sampler_cfgs: Sequence[SvxSamplerConfig],
        *,
        llama_ctx: int,
        prefill_embd: np.ndarray,
        split_heads_buf: np.ndarray | bytes | bytearray | memoryview | None = None,
        split_head_biases: np.ndarray | None = None,
        embed_tables_f32: np.ndarray | None = None,
        base_accum_embed_f32: np.ndarray | None = None,
        head_vocab_offsets: np.ndarray | Sequence[int] | None = None,
        suppressed_tokens: np.ndarray | Sequence[int] | None = None,
        out_codes: np.ndarray | None = None,
        out_accum_embed_f32: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """单次跨 C 边界执行整帧深度码本紧循环（``svx_depth_decode_frame``）。

        Args:
            workspace: 已创建的 ``NativeDepthWorkspace`` 复用工作区。
            frame_cfg: 单帧解码配置结构体。
            step_sampler_cfgs: 长度精确等于 ``frame_cfg.n_steps`` 的每步采样配置序列。
            llama_ctx: 原生 ``llama_context*`` 整数句柄。
            prefill_embd: 预填充嵌入数组，元素数须等于 ``n_branches * n_prefill_tokens * hidden_dim``。
            split_heads_buf: 可选外置拆头权重连续缓冲（FP32 或原始 Q8_0 字节）。
            split_head_biases: 可选外置拆头偏置数组（长度至少 ``n_steps * head_vocab_size``）。
            embed_tables_f32: 可选步进查表与累加嵌入表。
            base_accum_embed_f32: 可选初始累加嵌入向量 ``[hidden_dim]``。
            head_vocab_offsets: 可选 ``head_mode=0`` 每步词表切片偏移数组。
            suppressed_tokens: 可选帧级屏蔽 token 序列。
            out_codes: 可选预分配 ``int32`` 输出码本缓冲（长度至少 ``n_steps``）。
            out_accum_embed_f32: 可选预分配 ``float32`` 输出累加嵌入缓冲（长度 ``hidden_dim``）。

        Returns:
            三元组 ``(codes, accum_embed, steps_executed)``。
        """
        n_steps = int(frame_cfg.n_steps)
        n_prefill = int(frame_cfg.n_prefill_tokens)
        n_branches = int(frame_cfg.n_branches)
        hidden_dim = int(frame_cfg.hidden_dim)
        if not llama_ctx or int(llama_ctx) <= 0:
            raise ValueError("llama_ctx 必须为有效的非零原生指针。")
        if n_steps <= 0 or n_prefill <= 0 or n_branches <= 0 or hidden_dim <= 0:
            raise ValueError("n_steps、n_prefill_tokens、n_branches 与 hidden_dim 必须均为正整数。")
        if len(step_sampler_cfgs) != n_steps:
            raise ValueError(f"step_sampler_cfgs 长度必须为 {n_steps}，实际为 {len(step_sampler_cfgs)}。")

        prefill_arr = np.ascontiguousarray(prefill_embd, dtype=np.float32)
        expected_prefill = n_branches * n_prefill * hidden_dim
        if prefill_arr.size != expected_prefill:
            raise ValueError(f"prefill_embd 元素数必须为 {expected_prefill}，实际为 {prefill_arr.size}。")

        heads_arr: np.ndarray | None = None
        head_mode = int(frame_cfg.head_mode)
        head_vocab_size = int(frame_cfg.head_vocab_size)
        full_vocab_size = int(frame_cfg.full_vocab_size)
        if workspace._bridge is not self:
            raise ValueError("NativeDepthWorkspace 不属于当前 NativeCoreBridge 实例，禁止跨桥接器复用句柄。")
        if head_vocab_size <= 0:
            raise ValueError("head_vocab_size 必须为正整数。")
        if head_mode == SVX_HEAD_MODE_LLAMA_SLICE and full_vocab_size < head_vocab_size:
            raise ValueError(
                f"head_mode=0 (LLAMA_SLICE) 要求 full_vocab_size ({full_vocab_size}) >= head_vocab_size ({head_vocab_size})。"
            )
        if head_mode in (SVX_HEAD_MODE_SPLIT_F32, SVX_HEAD_MODE_SPLIT_Q8_0):
            if int(frame_cfg.head_stride_bytes) <= 0:
                raise ValueError(
                    f"head_mode={head_mode} 要求 head_stride_bytes 为正整数，实际为 {frame_cfg.head_stride_bytes}。"
                )
            if split_heads_buf is None:
                raise ValueError(f"head_mode={head_mode} 必须提供 split_heads_buf。")
        if split_heads_buf is not None:
            heads_arr = _as_contiguous_uint8(split_heads_buf)
            required_bytes = n_steps * int(frame_cfg.head_stride_bytes)
            if frame_cfg.head_stride_bytes > 0 and heads_arr.nbytes < required_bytes:
                raise ValueError(f"split_heads_buf 字节数不足：需要至少 {required_bytes}，实际 {heads_arr.nbytes}。")

        biases_arr: np.ndarray | None = None
        if split_head_biases is not None:
            biases_arr = np.ascontiguousarray(split_head_biases, dtype=np.float32)
            required_biases = n_steps * head_vocab_size
            if biases_arr.size < required_biases:
                raise ValueError(
                    f"split_head_biases 元素数不足：需要至少 {required_biases}，实际为 {biases_arr.size}。"
                )
        embed_arr = None if embed_tables_f32 is None else np.ascontiguousarray(embed_tables_f32, dtype=np.float32)
        base_accum_arr: np.ndarray | None = None
        if base_accum_embed_f32 is not None:
            base_accum_arr = np.ascontiguousarray(base_accum_embed_f32, dtype=np.float32).reshape(-1)
            if base_accum_arr.size != hidden_dim:
                raise ValueError(f"base_accum_embed_f32 长度必须为 {hidden_dim}，实际为 {base_accum_arr.size}。")

        offsets_arr = _as_optional_int32(head_vocab_offsets)
        if offsets_arr is not None and offsets_arr.size < n_steps:
            raise ValueError(f"head_vocab_offsets 长度不能小于 n_steps={n_steps}。")
        supp_arr = _as_optional_int32(suppressed_tokens)

        codes_arr = self._prepare_out_codes(out_codes, n_steps)
        accum_arr = self._prepare_out_accum(out_accum_embed_f32, hidden_dim, bool(frame_cfg.accumulate_embed))
        out_steps = ct.c_int32(0)
        cfgs_arr = (SvxSamplerConfig * n_steps)(*step_sampler_cfgs)

        io = SvxDepthFrameIO(
            llama_ctx=int(llama_ctx),
            prefill_embd=_array_ptr(prefill_arr),
            split_heads_ptr=_array_ptr(heads_arr),
            split_head_biases=_array_ptr(biases_arr),
            embed_tables_f32=_array_ptr(embed_arr),
            base_accum_embed_f32=_array_ptr(base_accum_arr),
            head_vocab_offsets=_array_ptr(offsets_arr),
            suppressed_tokens=_array_ptr(supp_arr),
            n_suppressed_tokens=0 if supp_arr is None else int(supp_arr.size),
            _pad0=0,
            out_codes=_array_ptr(codes_arr),
            out_accum_embed_f32=_array_ptr(accum_arr),
            out_steps_executed=ct.addressof(out_steps),
        )

        # 显式保活全部跨 C 边界缓冲对象，并在工作区锁内执行，杜绝并发篡改与悬垂指针。
        keepalive = (
            prefill_arr,
            split_heads_buf,
            heads_arr,
            biases_arr,
            embed_arr,
            base_accum_arr,
            offsets_arr,
            supp_arr,
            codes_arr,
            accum_arr,
            cfgs_arr,
            out_steps,
            frame_cfg,
            io,
        )
        with workspace._lock:
            if workspace.closed or not workspace.handle:
                raise RuntimeError("NativeDepthWorkspace 已经关闭，无法执行 decode_depth_frame。")
            status = int(
                self._svx_depth_decode_frame(
                    workspace.handle,
                    ct.byref(frame_cfg),
                    cfgs_arr,
                    ct.byref(io),
                )
            )
        del keepalive
        _check_status(status, "svx_depth_decode_frame")
        return codes_arr, accum_arr, int(out_steps.value)

    @staticmethod
    def _prepare_out_codes(out_codes: np.ndarray | None, n_steps: int) -> np.ndarray:
        """校验或分配连续 ``int32`` 码本输出缓冲。"""
        if out_codes is None:
            return np.empty((n_steps,), dtype=np.int32)
        if out_codes.dtype != np.int32 or not out_codes.flags["C_CONTIGUOUS"] or out_codes.size < n_steps:
            raise ValueError(f"out_codes 必须为长度不少于 {n_steps} 的 C 连续 int32 数组。")
        return out_codes

    @staticmethod
    def _prepare_out_accum(
        out_accum: np.ndarray | None,
        hidden_dim: int,
        accumulate: bool,
    ) -> np.ndarray | None:
        """按是否启用累加校验或分配连续 ``float32`` 累加输出缓冲。"""
        if not accumulate:
            return None
        if out_accum is None:
            return np.empty((hidden_dim,), dtype=np.float32)
        if out_accum.dtype != np.float32 or not out_accum.flags["C_CONTIGUOUS"] or out_accum.size != hidden_dim:
            raise ValueError(f"out_accum_embed_f32 必须为长度等于 {hidden_dim} 的 C 连续 float32 数组。")
        return out_accum

    def run_depth_frame(self, *args: object, **kwargs: object) -> tuple[np.ndarray, np.ndarray | None, int]:
        """满足 ``NativeCoreHook`` 协议的整帧深度解码入口。"""
        return self.decode_depth_frame(*args, **kwargs)  # type: ignore[arg-type]

    def run_dit_patch(self, *args: object, **kwargs: object) -> object:
        """保留扩展点：C-ABI v1 聚焦采样与深度循环，DiT 仍走 ORT CUDA Graph。"""
        raise NotImplementedError("streamvox_core C-ABI v1 尚未提供 run_dit_patch 原生实现。")


def _normalize_search_args(
    bin_dir: str | Path | None,
    explicit_path: str | Path | None,
) -> tuple[str | Path | None, str | Path | None]:
    """兼容位置参数传入动态库文件路径或目录路径的调用方式。"""
    if explicit_path is not None or bin_dir is None:
        return bin_dir, explicit_path
    candidate = Path(bin_dir)
    if candidate.suffix.lower() in _SHARED_LIB_SUFFIXES:
        return None, candidate
    return bin_dir, None


def load_native_core(
    bin_dir: str | Path | None = None,
    *,
    explicit_path: str | Path | None = None,
) -> NativeCoreBridge | None:
    """按固定顺序探测、加载并校验可选的 Phase 2 纯 C-ABI 原生核心库。

    查找顺序：``explicit_path`` → ``STREAMVOX_CORE_LIB`` 环境变量 →
    ``bin_dir``（缺省为 ``streamvox/bin``）下的平台动态库。
    未安装、路径非法、加载失败或 C-ABI 版本不匹配时安全降级返回 None，绝不抛出未捕获异常。

    Args:
        bin_dir: 可选默认搜索目录（或直接传入动态库文件路径），缺省为 ``streamvox/bin``。
        explicit_path: 可选显式动态库路径，优先级最高。

    Returns:
        校验通过的 ``NativeCoreBridge`` 实例；不可用时返回 None。
    """
    norm_dir, norm_explicit = _normalize_search_args(bin_dir, explicit_path)
    if norm_explicit is None:
        env_value = os.getenv(STREAMVOX_CORE_LIB_ENV)
        if env_value and find_streamvox_core_library(explicit_path=env_value) is None:
            logger.warning(
                "[streamvox_core] 环境变量 %s 指向不存在或非法路径，已安全降级：%r",
                STREAMVOX_CORE_LIB_ENV,
                env_value,
            )

    resolved = find_streamvox_core_library(explicit_path=norm_explicit, bin_dir=norm_dir)
    if resolved is None:
        return None

    try:
        lib = ct.CDLL(str(resolved))
        bridge = NativeCoreBridge(lib, path=resolved)
    except (AttributeError, OSError, RuntimeError) as exc:
        logger.warning(
            "[streamvox_core] 拒绝加载原生库 %s（期望 %s, ABI v%d），已安全降级：%s",
            resolved,
            streamvox_core_filename(),
            SVX_ABI_VERSION,
            exc,
        )
        return None

    logger.info(
        "[streamvox_core] 已加载原生核心=%s ABI=v%d 构建=%s",
        resolved,
        bridge.abi_version,
        bridge.build_info or "unknown",
    )
    return bridge


def is_native_core_available(
    bin_dir: str | Path | None = None,
    *,
    explicit_path: str | Path | None = None,
) -> bool:
    """检测当前环境是否可加载合法的 ``streamvox_core`` C-ABI v1 原生核心库。

    Args:
        bin_dir: 可选搜索目录，缺省为 ``streamvox/bin``。
        explicit_path: 可选显式动态库路径。

    Returns:
        成功加载且通过 C-ABI v1 校验时返回 True，否则返回 False。
    """
    return load_native_core(bin_dir=bin_dir, explicit_path=explicit_path) is not None


def bind_native_core_for_model(
    native_core: NativeCoreBridge | None,
    model: object,
) -> NativeCoreBridge | None:
    """将可选 ``streamvox_core`` 幂等绑定到模型持有的 ``llama`` 运行库句柄。

    Args:
        native_core: 已加载的 ``NativeCoreBridge`` 实例或 None。
        model: 持有底层 ``api`` 属性的 ``LlamaModel`` 或测试替身。

    Returns:
        绑定成功或无需绑定时返回 ``native_core``；底层符号解析失败时记录告警并返回 None 以安全降级。
    """
    if native_core is None:
        return None
    api = getattr(model, "api", None)
    if api is None:
        return native_core
    try:
        native_core.bind_llama(api)
    except TypeError:
        # 单元测试桩模型的伪 api 不含原生动态库句柄，保留桥接器实例供隔离验证。
        return native_core
    except (RuntimeError, ValueError) as exc:
        logger.warning("[streamvox_core] 绑定 llama 句柄失败，已安全降级至 Python 路径：%s", exc)
        return None
    return native_core


__all__ = [
    "GGML_Q8_0_BLOCK_BYTES",
    "GGML_Q8_0_BLOCK_SIZE",
    "NativeCoreBridge",
    "NativeDepthWorkspace",
    "SVX_ABI_VERSION",
    "SVX_ERR_ABI_MISMATCH",
    "SVX_ERR_DECODE_FAILED",
    "SVX_ERR_INVALID_ARG",
    "SVX_ERR_NAN",
    "SVX_ERR_NOT_BOUND",
    "SVX_ERR_OOM",
    "SVX_ERR_UNSUPPORTED",
    "SVX_HEAD_MODE_LLAMA_SLICE",
    "SVX_HEAD_MODE_SPLIT_F32",
    "SVX_HEAD_MODE_SPLIT_Q8_0",
    "SVX_OK",
    "SVX_STEP_INPUT_EMBED",
    "SVX_STEP_INPUT_TOKEN",
    "SvxDepthFrameConfig",
    "SvxDepthFrameIO",
    "SvxSamplerConfig",
    "bind_native_core_for_model",
    "is_native_core_available",
    "load_native_core",
]
