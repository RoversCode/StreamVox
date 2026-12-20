"""全局唯一的 llama.cpp b8683 动态库加载器与完整 C 符号绑定。"""

from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
import sys
from threading import RLock

from streamvox_runtime import initialize_nvidia_runtime

from ...utils.log import logger


LLAMA_TAG = "b8683"
LLAMA_COMMIT = "d0a6dfeb28a09831d904fc4d910ddb740da82834"

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

LLAMA_FLASH_ATTN_TYPE_AUTO = -1
LLAMA_FLASH_ATTN_TYPE_DISABLED = 0
LLAMA_FLASH_ATTN_TYPE_ENABLED = 1

LLAMA_NUMA_STRATEGIES: dict[str, int] = {
    "disabled": 0,
    "distribute": 1,
    "isolate": 2,
    "numactl": 3,
    "mirror": 4,
}

FloatPointer = ct.POINTER(ct.c_float)
IntPointer = ct.POINTER(ct.c_int32)
LogCallback = ct.CFUNCTYPE(None, ct.c_int, ct.c_char_p, ct.c_void_p)


class ModelKvOverrideValue(ct.Union):
    """与 b8683 头文件一致的模型 KV 覆盖联合体。"""

    _fields_ = [
        ("val_i64", ct.c_int64),
        ("val_f64", ct.c_double),
        ("val_bool", ct.c_bool),
        ("val_str", ct.c_char * 128),
    ]


class ModelKvOverride(ct.Structure):
    """与 b8683 头文件一致的模型元数据覆盖项。"""

    _anonymous_ = ("value",)
    _fields_ = [
        ("tag", ct.c_int32),
        ("key", ct.c_char * 128),
        ("value", ModelKvOverrideValue),
    ]


class ModelParams(ct.Structure):
    """与 b8683 头文件逐字段一致的模型加载参数结构体。"""

    _fields_ = [
        ("devices", ct.POINTER(ct.c_void_p)),
        ("tensor_buft_overrides", ct.c_void_p),
        ("n_gpu_layers", ct.c_int32),
        ("split_mode", ct.c_int32),
        ("main_gpu", ct.c_int32),
        ("tensor_split", FloatPointer),
        ("progress_callback", ct.c_void_p),
        ("progress_callback_user_data", ct.c_void_p),
        ("kv_overrides", ct.c_void_p),
        ("vocab_only", ct.c_bool),
        ("use_mmap", ct.c_bool),
        ("use_direct_io", ct.c_bool),
        ("use_mlock", ct.c_bool),
        ("check_tensors", ct.c_bool),
        ("use_extra_bufts", ct.c_bool),
        ("no_host", ct.c_bool),
        ("no_alloc", ct.c_bool),
    ]


class ContextParams(ct.Structure):
    """与 b8683 头文件逐字段一致的推理上下文参数结构体。"""

    _fields_ = [
        ("n_ctx", ct.c_uint32),
        ("n_batch", ct.c_uint32),
        ("n_ubatch", ct.c_uint32),
        ("n_seq_max", ct.c_uint32),
        ("n_threads", ct.c_int32),
        ("n_threads_batch", ct.c_int32),
        ("rope_scaling_type", ct.c_int32),
        ("pooling_type", ct.c_int32),
        ("attention_type", ct.c_int32),
        ("flash_attn_type", ct.c_int32),
        ("rope_freq_base", ct.c_float),
        ("rope_freq_scale", ct.c_float),
        ("yarn_ext_factor", ct.c_float),
        ("yarn_attn_factor", ct.c_float),
        ("yarn_beta_fast", ct.c_float),
        ("yarn_beta_slow", ct.c_float),
        ("yarn_orig_ctx", ct.c_uint32),
        ("defrag_thold", ct.c_float),
        ("cb_eval", ct.c_void_p),
        ("cb_eval_user_data", ct.c_void_p),
        ("type_k", ct.c_int32),
        ("type_v", ct.c_int32),
        ("abort_callback", ct.c_void_p),
        ("abort_callback_data", ct.c_void_p),
        ("embeddings", ct.c_bool),
        ("offload_kqv", ct.c_bool),
        ("no_perf", ct.c_bool),
        ("op_offload", ct.c_bool),
        ("swa_full", ct.c_bool),
        ("kv_unified", ct.c_bool),
        ("samplers", ct.c_void_p),
        ("n_samplers", ct.c_size_t),
    ]


class NativeBatch(ct.Structure):
    """由原生库分配和释放的推理批次结构体。"""

    _fields_ = [
        ("n_tokens", ct.c_int32),
        ("token", IntPointer),
        ("embd", FloatPointer),
        ("pos", IntPointer),
        ("n_seq_id", IntPointer),
        ("seq_id", ct.POINTER(IntPointer)),
        ("logits", ct.POINTER(ct.c_int8)),
    ]


class SamplerChainParams(ct.Structure):
    """原生采样器链配置结构体。"""

    _fields_ = [
        ("no_perf", ct.c_bool),
    ]


class LogitBias(ct.Structure):
    """原生采样器单个 token 偏置项。"""

    _fields_ = [
        ("token", ct.c_int32),
        ("bias", ct.c_float),
    ]


class NativeLibrary:
    """进程级共享的 llama.cpp b8683 原生库句柄，按需加载单一指定计算后端。"""

    def __init__(self, directory: Path, *, numa_strategy: str = "disabled") -> None:
        if numa_strategy not in LLAMA_NUMA_STRATEGIES:
            raise ValueError(f"不支持的 NUMA 策略：{numa_strategy!r}")
        self.directory = Path(directory).resolve(strict=True)
        self._lock = RLock()
        self._handles: list[object] = []
        self.selected_cpu_library: Path | None = None
        self._numa_initialized = False

        manifest_path = self.directory / "native-manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (manifest.get("llama_tag"), manifest.get("llama_commit")) != (LLAMA_TAG, LLAMA_COMMIT):
                raise RuntimeError("llama.cpp 原生资产与 b8683 接口版本不一致。")

        if os.name == "nt":
            # 不修改进程工作目录，仅通过 add_dll_directory 隔离 DLL 搜索路径。
            self._handles.append(os.add_dll_directory(str(self.directory)))

        prefix, suffix = ("", ".dll") if os.name == "nt" else ("lib", ".dylib" if sys.platform == "darwin" else ".so")
        self._prefix, self._suffix = prefix, suffix
        mode = getattr(ct, "RTLD_GLOBAL", 0)
        self.base = ct.CDLL(str(self.directory / f"{prefix}ggml-base{suffix}"), mode=mode)
        self.ggml = ct.CDLL(str(self.directory / f"{prefix}ggml{suffix}"), mode=mode)
        self.llama = ct.CDLL(str(self.directory / f"{prefix}llama{suffix}"), mode=mode)
        self._bind()

        self._log_callback = LogCallback(self._log)
        self.llama_log_set(self._log_callback, None)
        self._load_backend("cpu")
        self.llama_backend_init()
        if numa_strategy != "disabled":
            self.init_numa(numa_strategy)
        logger.info("[llama.cpp] 原生接口=%s 源码=%s 目录=%s", LLAMA_TAG, LLAMA_COMMIT, self.directory)

    def _bind(self) -> None:
        """声明固定版本 b8683 全部导出符号签名，严禁引用已移除的旧单数 LoRA/KV 符号。"""
        llama_declarations: dict[str, tuple[object, list[object]]] = {
            # 库与后端初始化
            "llama_log_set": (None, [LogCallback, ct.c_void_p]),
            "llama_backend_init": (None, []),
            "llama_backend_free": (None, []),
            "llama_numa_init": (None, [ct.c_int]),
            # 模型与词表
            "llama_model_default_params": (ModelParams, []),
            "llama_model_load_from_file": (ct.c_void_p, [ct.c_char_p, ModelParams]),
            "llama_model_free": (None, [ct.c_void_p]),
            "llama_model_n_embd": (ct.c_int32, [ct.c_void_p]),
            "llama_model_n_embd_inp": (ct.c_int32, [ct.c_void_p]),
            "llama_model_n_embd_out": (ct.c_int32, [ct.c_void_p]),
            "llama_model_n_layer": (ct.c_int32, [ct.c_void_p]),
            "llama_model_is_recurrent": (ct.c_bool, [ct.c_void_p]),
            "llama_model_rope_type": (ct.c_int32, [ct.c_void_p]),
            "llama_model_get_vocab": (ct.c_void_p, [ct.c_void_p]),
            "llama_vocab_n_tokens": (ct.c_int32, [ct.c_void_p]),
            "llama_vocab_eos": (ct.c_int32, [ct.c_void_p]),
            "llama_vocab_bos": (ct.c_int32, [ct.c_void_p]),
            "llama_tokenize": (
                ct.c_int32,
                [ct.c_void_p, ct.c_char_p, ct.c_int32, IntPointer, ct.c_int32, ct.c_bool, ct.c_bool],
            ),
            "llama_token_to_piece": (
                ct.c_int32,
                [ct.c_void_p, ct.c_int32, ct.c_char_p, ct.c_int32, ct.c_int32, ct.c_bool],
            ),
            # 上下文、批与解码
            "llama_context_default_params": (ContextParams, []),
            "llama_init_from_model": (ct.c_void_p, [ct.c_void_p, ContextParams]),
            "llama_free": (None, [ct.c_void_p]),
            "llama_n_ctx": (ct.c_uint32, [ct.c_void_p]),
            "llama_n_batch": (ct.c_uint32, [ct.c_void_p]),
            "llama_n_ubatch": (ct.c_uint32, [ct.c_void_p]),
            "llama_set_n_threads": (None, [ct.c_void_p, ct.c_int32, ct.c_int32]),
            "llama_set_embeddings": (None, [ct.c_void_p, ct.c_bool]),
            "llama_synchronize": (None, [ct.c_void_p]),
            "llama_batch_init": (NativeBatch, [ct.c_int32, ct.c_int32, ct.c_int32]),
            "llama_batch_free": (None, [NativeBatch]),
            "llama_decode": (ct.c_int32, [ct.c_void_p, NativeBatch]),
            "llama_get_logits_ith": (FloatPointer, [ct.c_void_p, ct.c_int32]),
            "llama_get_embeddings_ith": (FloatPointer, [ct.c_void_p, ct.c_int32]),
            # Memory / KV 序列操作
            "llama_get_memory": (ct.c_void_p, [ct.c_void_p]),
            "llama_memory_clear": (None, [ct.c_void_p, ct.c_bool]),
            "llama_memory_seq_rm": (ct.c_bool, [ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_int32]),
            "llama_memory_seq_cp": (None, [ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32]),
            "llama_memory_seq_keep": (None, [ct.c_void_p, ct.c_int32]),
            "llama_memory_seq_add": (None, [ct.c_void_p, ct.c_int32, ct.c_int32, ct.c_int32, ct.c_int32]),
            "llama_memory_seq_pos_min": (ct.c_int32, [ct.c_void_p, ct.c_int32]),
            "llama_memory_seq_pos_max": (ct.c_int32, [ct.c_void_p, ct.c_int32]),
            # 序列级状态快照
            "llama_state_seq_get_size": (ct.c_size_t, [ct.c_void_p, ct.c_int32]),
            "llama_state_seq_get_data": (ct.c_size_t, [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32]),
            "llama_state_seq_set_data": (ct.c_size_t, [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_int32]),
            # LoRA Adapter（b8683 使用复数批量接口 llama_set_adapters_lora）
            "llama_adapter_lora_init": (ct.c_void_p, [ct.c_void_p, ct.c_char_p]),
            "llama_adapter_lora_free": (None, [ct.c_void_p]),
            "llama_set_adapters_lora": (
                ct.c_int32,
                [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_size_t, FloatPointer],
            ),
            "llama_adapter_meta_count": (ct.c_int32, [ct.c_void_p]),
            "llama_adapter_meta_key_by_index": (ct.c_int32, [ct.c_void_p, ct.c_int32, ct.c_char_p, ct.c_size_t]),
            "llama_adapter_meta_val_str": (ct.c_int32, [ct.c_void_p, ct.c_char_p, ct.c_char_p, ct.c_size_t]),
            "llama_adapter_meta_val_str_by_index": (
                ct.c_int32,
                [ct.c_void_p, ct.c_int32, ct.c_char_p, ct.c_size_t],
            ),
            # 原生采样器链
            "llama_sampler_chain_default_params": (SamplerChainParams, []),
            "llama_sampler_chain_init": (ct.c_void_p, [SamplerChainParams]),
            "llama_sampler_chain_add": (None, [ct.c_void_p, ct.c_void_p]),
            "llama_sampler_init_greedy": (ct.c_void_p, []),
            "llama_sampler_init_dist": (ct.c_void_p, [ct.c_uint32]),
            "llama_sampler_init_temp": (ct.c_void_p, [ct.c_float]),
            "llama_sampler_init_top_k": (ct.c_void_p, [ct.c_int32]),
            "llama_sampler_init_top_p": (ct.c_void_p, [ct.c_float, ct.c_size_t]),
            "llama_sampler_init_min_p": (ct.c_void_p, [ct.c_float, ct.c_size_t]),
            "llama_sampler_init_penalties": (ct.c_void_p, [ct.c_int32, ct.c_float, ct.c_float, ct.c_float]),
            "llama_sampler_init_logit_bias": (
                ct.c_void_p,
                [ct.c_int32, ct.c_int32, ct.POINTER(LogitBias)],
            ),
            "llama_sampler_sample": (ct.c_int32, [ct.c_void_p, ct.c_void_p, ct.c_int32]),
            "llama_sampler_accept": (None, [ct.c_void_p, ct.c_int32]),
            "llama_sampler_reset": (None, [ct.c_void_p]),
            "llama_sampler_free": (None, [ct.c_void_p]),
        }
        for name, (restype, argtypes) in llama_declarations.items():
            func = getattr(self.llama, name)
            func.restype = restype
            func.argtypes = argtypes
            setattr(self, name, func)

        ggml_declarations = (
            ("ggml_backend_load", self.ggml, ct.c_void_p, [ct.c_char_p]),
            ("ggml_backend_reg_by_name", self.ggml, ct.c_void_p, [ct.c_char_p]),
            ("ggml_backend_reg_dev_count", self.base, ct.c_size_t, [ct.c_void_p]),
            ("ggml_backend_reg_dev_get", self.base, ct.c_void_p, [ct.c_void_p, ct.c_size_t]),
            ("ggml_backend_dev_name", self.base, ct.c_char_p, [ct.c_void_p]),
        )
        for name, owner, restype, argtypes in ggml_declarations:
            func = getattr(owner, name)
            func.restype = restype
            func.argtypes = argtypes
            setattr(self, name, func)

    @staticmethod
    def _log(level: int, message: bytes | None, _user_data: int) -> None:
        """将 llama.cpp 原生日志桥接到 StreamVox 日志系统。"""
        if not message:
            return
        text = message.decode("utf-8", errors="replace").rstrip()
        if not text:
            return
        if level == 4:
            logger.error("[llama.cpp] %s", text)
        elif level == 3:
            logger.warning("[llama.cpp] %s", text)
        else:
            logger.debug("[llama.cpp] %s", text)

    def init_numa(self, strategy: str) -> None:
        """按指定策略初始化 NUMA 亲和性（每个进程只执行一次）。

        Args:
            strategy: NUMA 策略名，见 ``LLAMA_NUMA_STRATEGIES``。
        """
        if strategy not in LLAMA_NUMA_STRATEGIES:
            raise ValueError(f"不支持的 NUMA 策略：{strategy!r}")
        if strategy == "disabled":
            return
        with self._lock:
            if self._numa_initialized:
                return
            self.llama_numa_init(LLAMA_NUMA_STRATEGIES[strategy])
            self._numa_initialized = True

    def _select_best_cpu_library(self, stem: str) -> Path:
        """通过各微架构库的 ggml_backend_score() 评分选出本机最优 CPU 指令集库。"""
        default_path = self.directory / f"{stem}{self._suffix}"
        best_path = default_path
        best_score = 0
        for candidate in sorted(self.directory.glob(f"{stem}-*{self._suffix}")):
            try:
                handle = ct.CDLL(str(candidate))
                score_fn = handle.ggml_backend_score
                score_fn.argtypes = []
                score_fn.restype = ct.c_int
                candidate_score = int(score_fn())
            except (AttributeError, OSError):
                continue
            self._handles.append(handle)
            if candidate_score > best_score:
                best_score = candidate_score
                best_path = candidate
        return best_path

    def _load_backend(self, backend: str) -> int:
        """按需加载并注册单个指定后端，禁止静默回退或加载无关后端。"""
        # b8683 在加载 libggml 时注册 Metal，注册名为 MTL。此 dylib 不导出插件入口。
        existing = self.ggml_backend_reg_by_name(b"MTL" if backend == "metal" else backend.encode("utf-8"))
        if existing:
            return int(existing)
        stem = f"{self._prefix}ggml-{backend}"
        path = self._select_best_cpu_library(stem) if backend == "cpu" else self.directory / f"{stem}{self._suffix}"
        if not path.is_file():
            raise RuntimeError(f"发行包缺少 llama.cpp {backend} 后端：{path}")
        registration = self.ggml_backend_load(str(path).encode("utf-8"))
        if not registration:
            raise RuntimeError(f"llama.cpp {backend} 后端加载失败：{path}")
        if backend == "cpu":
            self.selected_cpu_library = path
        logger.info("[llama.cpp] 已加载后端=%s 库=%s", backend, path.name)
        return int(registration)

    def device(self, backend: str, device_id: int) -> int:
        """只从指定后端枚举设备，拒绝借用其他已注册后端静默回退。

        Args:
            backend: 后端名称（``cpu``、``cuda``、``vulkan``、``metal``）。
            device_id: 目标设备在指定后端内的索引。

        Returns:
            原生 ``ggml_backend_dev_t`` 整数句柄。

        Raises:
            ValueError: 后端名称或设备索引非法。
            RuntimeError: 后端不可用、设备越界或设备初始化失败。
        """
        if backend not in {"cpu", "cuda", "vulkan", "metal"}:
            raise ValueError(f"不支持的 llama.cpp 后端：{backend!r}")
        if not isinstance(device_id, int) or isinstance(device_id, bool) or device_id < 0:
            raise ValueError("llama.cpp device_id 必须为非负整数。")
        with self._lock:
            if backend == "cuda":
                # 严守依赖隔离：llama 路径仅预加载 cudart/cublasLt/cublas，绝不拉入 cuDNN。
                initialize_nvidia_runtime(consumer="llama", required=True)
            registration = self._load_backend(backend)
            count = int(self.ggml_backend_reg_dev_count(registration))
            if device_id >= count:
                raise RuntimeError(f"llama.cpp {backend} 没有设备 {device_id}，可用设备数为 {count}，拒绝回退。")
            dev = self.ggml_backend_reg_dev_get(registration, device_id)
            if not dev:
                raise RuntimeError(f"llama.cpp {backend} 设备 {device_id} 初始化失败。")
            name = self.ggml_backend_dev_name(dev).decode("utf-8", errors="replace")
            logger.info("[llama.cpp] 实际后端=%s 设备=%s 索引=%s", backend, name, device_id)
            return int(dev)


_libraries: dict[Path, NativeLibrary] = {}
_libraries_lock = RLock()


def native_library(bin_dir: Path | None = None, *, numa_strategy: str = "disabled") -> NativeLibrary:
    """获取进程级共享的 llama.cpp 原生库单例。

    Args:
        bin_dir: 可选动态库目录，缺省为 ``streamvox/bin``。
        numa_strategy: 可选 CPU NUMA 策略名，默认 ``disabled``。

    Returns:
        已完成初始化的 ``NativeLibrary`` 实例。
    """
    resolved = (Path(__file__).resolve().parents[2] / "bin" if bin_dir is None else Path(bin_dir)).resolve(strict=True)
    with _libraries_lock:
        lib = _libraries.get(resolved)
        if lib is None:
            lib = NativeLibrary(resolved, numa_strategy=numa_strategy)
            _libraries[resolved] = lib
        elif numa_strategy != "disabled":
            lib.init_numa(numa_strategy)
        return lib


__all__ = [
    "ContextParams",
    "FloatPointer",
    "GGML_TYPE_BF16",
    "GGML_TYPE_F16",
    "GGML_TYPE_F32",
    "GGML_TYPE_Q8_0",
    "IntPointer",
    "LLAMA_COMMIT",
    "LLAMA_FLASH_ATTN_TYPE_AUTO",
    "LLAMA_FLASH_ATTN_TYPE_DISABLED",
    "LLAMA_FLASH_ATTN_TYPE_ENABLED",
    "LLAMA_NUMA_STRATEGIES",
    "LLAMA_TAG",
    "LogCallback",
    "LogitBias",
    "ModelKvOverride",
    "ModelKvOverrideValue",
    "ModelParams",
    "NativeBatch",
    "NativeLibrary",
    "SamplerChainParams",
    "native_library",
]
