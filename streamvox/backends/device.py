"""统一设备解析、后端选择、CPU 物理拓扑探测与静态后端状态快照。"""

from __future__ import annotations

import ctypes
from ctypes.util import find_library
from dataclasses import dataclass, field
from enum import Enum
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
from threading import RLock
from typing import Callable, Iterable, Literal

from ..utils.log import logger


LlamaBackendName = Literal["cpu", "cuda", "vulkan", "metal"]
OnnxProviderName = Literal["cpu", "cuda", "directml", "tensorrt"]
DeviceMode = Literal["auto", "cpu", "gpu"]

LLAMA_GPU_BACKEND_FILENAMES: dict[str, tuple[str, ...]] = {
    "cuda": ("libggml-cuda.so", "ggml-cuda.dll", "libggml-cuda.dylib"),
    "vulkan": ("libggml-vulkan.so", "ggml-vulkan.dll", "libggml-vulkan.dylib"),
    "metal": ("libggml-metal.dylib",),
}
LLAMA_GPU_BACKEND_PRIORITY: tuple[LlamaBackendName, ...] = ("cuda", "vulkan", "metal")
_VALID_LLAMA_BACKENDS: frozenset[str] = frozenset({"cpu", "cuda", "vulkan", "metal"})
_VALID_ONNX_PROVIDERS: frozenset[str] = frozenset({"cpu", "cuda", "directml", "tensorrt"})

_topology_lock = RLock()
_cached_topology: CpuTopology | None = None


class PrecisionPolicy(str, Enum):
    """统一声明运行时与资产的精度门禁等级，严禁混淆比特等价与门禁加速档。"""

    STRICT_FP32 = "strict_fp32"
    LOSSLESS = "lossless"
    NATIVE_BF16 = "native_bf16"
    APPLE_MIXED = "apple_mixed"


@dataclass(frozen=True, slots=True)
class DeviceSpec:
    """规范化后的用户设备意图。"""

    raw: str
    mode: DeviceMode
    device_index: int | None = None


@dataclass(slots=True)
class ExecutionTarget:
    """单个运行时家族（llama 或 onnx）的设备与后端偏好。"""

    family: Literal["llama", "onnx"]
    mode: DeviceMode
    device_index: int | None = None
    backend_preference: str | None = None


@dataclass(slots=True)
class ExecutionPlan:
    """跨组件统一执行计划。"""

    raw_device: str
    precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS
    targets: dict[str, ExecutionTarget] = field(default_factory=dict)

    def get(self, family: str) -> ExecutionTarget | None:
        """获取指定运行时家族的执行目标。

        Args:
            family: 运行时家族名称，如 ``llama`` 或 ``onnx``。

        Returns:
            对应的执行目标；不存在时返回 None。
        """
        return self.targets.get(family)


@dataclass(frozen=True, slots=True)
class CpuTopology:
    """宿主机 CPU 物理核心、性能核与逻辑线程拓扑。"""

    logical_cpus: int
    physical_cores: int
    sockets: int
    physical_cores_per_socket: int
    performance_cores: int


@dataclass(frozen=True, slots=True)
class ThreadPlan:
    """CPU 推理线程分配方案，避免跨能效核与超线程争抢。"""

    n_threads: int
    n_threads_batch: int
    source: str
    topology: CpuTopology


@dataclass(frozen=True, slots=True)
class LlamaBackendResolution:
    """llama.cpp 后端最终解析结果。"""

    backend: LlamaBackendName
    gpu_index: int | None
    packaged_backends: tuple[str, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class OnnxBackendResolution:
    """ONNX Runtime 后端最终解析结果。"""

    backend: Literal["cpu", "cuda", "dml", "tensorrt"]
    device_index: int | None
    reason: str


@dataclass(frozen=True, slots=True)
class BackendStatus:
    """运行时初始化完成后的静态后端事实快照，用于热路径 O(1) 查询。"""

    llama_backend: str | None = None
    llama_device_id: int | None = None
    onnx_backend: str | None = None
    onnx_device_id: int | None = None
    onnx_sessions: dict[str, tuple[str, ...]] = field(default_factory=dict)

    mlx_stages: tuple[str, ...] = ()
    numpy_stages: tuple[str, ...] = ()
    cuda_stages: tuple[str, ...] = ()
    cuda_device_id: int | None = None

    def to_public_dict(self) -> dict[str, object]:
        """转换为对外公开的后端状态字典。

        Returns:
            包含 llama、onnx 与全部进程内 onnx_sessions 的字典。
        """
        result: dict[str, object] = {}
        if self.llama_backend is not None:
            result["llama"] = str(self.llama_backend)
        if self.onnx_backend is not None:
            result["onnx"] = "directml" if self.onnx_backend == "dml" else str(self.onnx_backend)
        if self.mlx_stages:
            result["mlx"] = list(self.mlx_stages)
        if self.cuda_stages:
            result["cuda"] = list(self.cuda_stages)
            result["cuda_device_id"] = self.cuda_device_id
        if self.numpy_stages:
            result["numpy"] = list(self.numpy_stages)
        result["onnx_sessions"] = {name: list(providers) for name, providers in self.onnx_sessions.items()}
        return result


def parse_device_spec(device: str) -> DeviceSpec:
    """解析用户传入的通用设备字符串。

    Args:
        device: 设备描述，支持 ``auto``、``cpu``、``gpu``、``gpu:<N>``。

    Returns:
        规范化后的 ``DeviceSpec`` 对象。

    Raises:
        TypeError: ``device`` 不是字符串。
        ValueError: ``device`` 格式非法或设备索引为负数。
    """
    if not isinstance(device, str):
        raise TypeError("device must be a string")
    normalized = device.strip().lower()
    if not normalized:
        raise ValueError("device must not be empty")
    if normalized in {"auto", "cpu"}:
        return DeviceSpec(raw=device, mode=normalized, device_index=None)  # type: ignore[arg-type]
    if normalized == "gpu":
        return DeviceSpec(raw=device, mode="gpu", device_index=0)
    if not normalized.startswith("gpu:"):
        raise ValueError(f"unsupported device specification: {device!r}")
    index_text = normalized[4:]
    if not index_text or not index_text.isdigit():
        raise ValueError(f"invalid GPU device index in {device!r}")
    return DeviceSpec(raw=device, mode="gpu", device_index=int(index_text))


def normalize_llama_backend(backend: str | None) -> LlamaBackendName | None:
    """校验并规范化显式指定的 llama.cpp 后端名称。

    Args:
        backend: 用户指定的后端名称，None 表示自动选择。

    Returns:
        规范化后的后端名称或 None。

    Raises:
        TypeError: 参数不是字符串或 None。
        ValueError: 参数为空或不在允许的后端集合内。
    """
    if backend is None:
        return None
    if not isinstance(backend, str):
        raise TypeError("llama_backend must be a string or None")
    normalized = backend.strip().lower()
    if not normalized:
        raise ValueError("llama_backend must not be empty")
    if normalized not in _VALID_LLAMA_BACKENDS:
        raise ValueError("llama_backend must be one of: cpu, cuda, vulkan, metal")
    return normalized  # type: ignore[return-value]


def normalize_onnx_provider(provider: str | None) -> OnnxProviderName | None:
    """校验并规范化显式指定的 ONNX Runtime 提供程序名称。

    Args:
        provider: 用户指定的提供程序名称，None 表示自动选择。

    Returns:
        规范化后的提供程序名称或 None。

    Raises:
        TypeError: 参数不是字符串或 None。
        ValueError: 参数为空或不在允许集合内。
    """
    if provider is None:
        return None
    if not isinstance(provider, str):
        raise TypeError("onnx_provider must be a string or None")
    normalized = provider.strip().lower()
    if not normalized:
        raise ValueError("onnx_provider must not be empty")
    if normalized not in _VALID_ONNX_PROVIDERS:
        raise ValueError("onnx_provider must be one of: cpu, cuda, directml, tensorrt")
    return normalized  # type: ignore[return-value]


def normalize_precision_policy(precision: PrecisionPolicy | str) -> PrecisionPolicy:
    """将字符串或枚举规范化为 ``PrecisionPolicy``。

    Args:
        precision: 精度策略枚举或其小写字符串值。

    Returns:
        对应的 ``PrecisionPolicy`` 枚举值。

    Raises:
        TypeError: 参数既不是 ``PrecisionPolicy`` 也不是字符串。
        ValueError: 参数不是已知精度策略。
    """
    if isinstance(precision, PrecisionPolicy):
        return precision
    if not isinstance(precision, str):
        raise TypeError("precision must be a PrecisionPolicy or string")
    try:
        return PrecisionPolicy(precision.strip().lower())
    except ValueError as exc:
        valid = ", ".join(item.value for item in PrecisionPolicy)
        raise ValueError(f"precision must be one of: {valid}") from exc


def default_engine_precision(
    device: str,
    *,
    llama_backend: LlamaBackendName | None = None,
    onnx_provider: OnnxProviderName | None = None,
) -> PrecisionPolicy:
    """内置模型默认在原生 Apple Silicon 使用 Metal 和 MLX，尊重后端覆盖。"""
    if (
        sys.platform == "darwin"
        and platform.machine() == "arm64"
        and parse_device_spec(device).mode != "cpu"
        and llama_backend in (None, "metal")
        and onnx_provider in (None, "cpu")
    ):
        return PrecisionPolicy.APPLE_MIXED
    return PrecisionPolicy.LOSSLESS


def build_execution_plan(
    device: str,
    *,
    families: Iterable[Literal["llama", "onnx"]],
    llama_backend: str | None = None,
    onnx_provider: str | None = None,
    precision: PrecisionPolicy | str = PrecisionPolicy.LOSSLESS,
) -> ExecutionPlan:
    """根据用户设备意图和显式后端覆盖构建统一执行计划。

    Args:
        device: 顶层设备参数（``auto``/``cpu``/``gpu``/``gpu:<N>``）。
        families: 当前模型声明依赖的运行时家族集合。
        llama_backend: 可选的显式 llama.cpp 后端名称。
        onnx_provider: 可选的显式 ONNX Runtime 提供程序名称。
        precision: 运行期精度门禁等级。

    Returns:
        可直接传给模型家族的 ``ExecutionPlan`` 实例。

    Raises:
        ValueError: 包含未知运行时家族或非法设备/后端参数。
    """
    spec = parse_device_spec(device)
    llama_pref = normalize_llama_backend(llama_backend)
    onnx_pref = normalize_onnx_provider(onnx_provider)
    resolved_precision = normalize_precision_policy(precision)
    if resolved_precision is PrecisionPolicy.APPLE_MIXED:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            raise RuntimeError("apple_mixed 需要 Apple Silicon 原生 Python")
        if (spec.mode == "cpu" or spec.device_index not in (None, 0)
                or llama_pref not in (None, "metal") or onnx_pref not in (None, "cpu")):
            raise ValueError("apple_mixed 需要 Metal 设备 0 和 CPU ONNX 后端")
        llama_pref, onnx_pref = "metal", "cpu"

    targets: dict[str, ExecutionTarget] = {}
    for family in families:
        if family not in {"llama", "onnx"}:
            raise ValueError(f"unsupported runtime family: {family!r}")
        pref = llama_pref if family == "llama" else onnx_pref
        if pref == "cpu":
            mode: DeviceMode = "cpu"
            device_index = None
        elif pref is not None:
            mode = "gpu"
            device_index = spec.device_index if spec.device_index is not None else 0
        else:
            mode = spec.mode
            device_index = spec.device_index
        targets[family] = ExecutionTarget(
            family=family,
            mode=mode,
            device_index=device_index,
            backend_preference=pref,
        )
    return ExecutionPlan(raw_device=device, precision=resolved_precision, targets=targets)


def default_llama_bin_root() -> Path:
    """返回 StreamVox 包内 llama.cpp 动态库目录路径。

    Returns:
        ``streamvox/bin`` 的绝对路径。
    """
    return Path(__file__).resolve().parents[1] / "bin"


def packaged_llama_gpu_backends(bin_root: Path | None = None) -> tuple[str, ...]:
    """扫描包内已打包的 llama.cpp GPU 后端动态库。

    Args:
        bin_root: 可选的动态库目录，缺省为 ``streamvox/bin``。

    Returns:
        按 CUDA、Vulkan、Metal 优先级排列的已打包后端元组。
    """
    root = default_llama_bin_root() if bin_root is None else Path(bin_root)
    packaged: list[str] = []
    for backend in LLAMA_GPU_BACKEND_PRIORITY:
        if any((root / name).exists() for name in LLAMA_GPU_BACKEND_FILENAMES[backend]):
            packaged.append(backend)
    return tuple(packaged)


def _has_linux_nvidia_gpu() -> bool:
    """通过 Linux 驱动设备节点检测 NVIDIA 显卡。"""
    try:
        proc_root = Path("/proc/driver/nvidia/gpus")
        if proc_root.exists() and any(proc_root.iterdir()):
            return True
        return any(Path("/dev").glob("nvidia[0-9]*"))
    except OSError:
        return False


def _nvidia_smi_detects_gpu() -> bool:
    """调用 nvidia-smi 轻量探测是否存在可用 NVIDIA GPU。"""
    if shutil.which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=3,
        )
    except Exception:
        return False
    return bool(result.stdout.strip())


def _has_cuda_driver() -> bool:
    """检测宿主机是否具备 CUDA 驱动与 NVIDIA 显卡信号。"""
    if os.name == "nt":
        # 仅检查 cudart 会误判“装了 CUDA wheel 但无显卡驱动”的机器，必须查 nvcuda 或 nvidia-smi。
        return find_library("nvcuda") is not None or _nvidia_smi_detects_gpu()
    return (
        _has_linux_nvidia_gpu()
        or find_library("cuda") is not None
        or Path("/usr/lib/x86_64-linux-gnu/libcuda.so.1").exists()
        or _nvidia_smi_detects_gpu()
    )


def _has_vulkan_runtime() -> bool:
    """检测宿主机是否具备 Vulkan 加载器。"""
    try:
        if os.name == "nt":
            return find_library("vulkan-1") is not None
        if sys.platform == "darwin":
            return find_library("vulkan") is not None
        return find_library("vulkan") is not None or Path("/usr/lib/x86_64-linux-gnu/libvulkan.so.1").exists()
    except Exception:
        return False


def _has_linux_render_device() -> bool:
    """检测 Linux 是否暴露可供 Vulkan 使用的渲染设备节点。"""
    try:
        return any(Path("/dev/dri").glob("renderD*")) or _has_linux_nvidia_gpu()
    except OSError:
        return False


def llama_backend_available(backend: str) -> bool:
    """判断指定 llama.cpp 后端在当前宿主机是否具备运行条件。

    Args:
        backend: 后端名称，支持 ``cpu``/``cuda``/``vulkan``/``metal``。

    Returns:
        当前机器满足基础运行条件时返回 True，否则返回 False。
    """
    normalized = str(backend).strip().lower()
    if normalized == "cpu":
        return True
    if normalized == "cuda":
        return _has_cuda_driver()
    if normalized == "vulkan":
        if os.name == "nt":
            return _has_vulkan_runtime()
        return _has_vulkan_runtime() and _has_linux_render_device()
    if normalized == "metal":
        return sys.platform == "darwin"
    return False


def _ordered_unique_gpu_backends(backends: Iterable[str]) -> tuple[str, ...]:
    """将 GPU 后端集合按优先级去重排序。"""
    requested = {str(item).strip().lower() for item in backends}
    return tuple(item for item in LLAMA_GPU_BACKEND_PRIORITY if item in requested)


def _first_available_gpu_backend(
    packaged: tuple[str, ...],
    checker: Callable[[str], bool],
) -> LlamaBackendName | None:
    """按优先级返回第一个可用的已打包 GPU 后端。"""
    for backend in packaged:
        if checker(backend):
            return backend  # type: ignore[return-value]
    return None


def _log_llama_resolution(
    *,
    model_label: str,
    mode: str,
    resolution: LlamaBackendResolution,
    warning: bool,
) -> None:
    """统一打印 llama.cpp 后端解析结果。"""
    packaged_label = ",".join(resolution.packaged_backends) if resolution.packaged_backends else "none"
    gpu_label = "none" if resolution.gpu_index is None else str(resolution.gpu_index)
    template = "[GGUF后端] 模型=%s 请求模式=%s 打包后端=%s 最终后端=%s GPU索引=%s 原因=%s"
    args = (model_label, mode, packaged_label, resolution.backend, gpu_label, resolution.reason)
    if warning:
        logger.warning("[设备回退][重要] " + template, *args)
        return
    logger.info(template, *args)


def select_llama_backend(
    *,
    target: ExecutionTarget,
    model_label: str,
    strict_explicit: bool = True,
    packaged_backends: Iterable[str] | None = None,
    availability_checker: Callable[[str], bool] | None = None,
) -> LlamaBackendResolution:
    """按统一策略解析 llama.cpp GGUF 后端，默认严禁显式请求静默回退。

    Args:
        target: 模型执行计划中的 llama 执行目标。
        model_label: 用于日志与报错上下文的模型标签。
        strict_explicit: 为 True 时，显式后端偏好或 ``gpu`` 模式无法满足直接抛出 ``RuntimeError``。
        packaged_backends: 可选已打包后端列表，为空时扫描 ``streamvox/bin``。
        availability_checker: 可选后端可用性检测函数，便于测试注入。

    Returns:
        包含最终后端、GPU 索引与决策原因的 ``LlamaBackendResolution``。

    Raises:
        ValueError: ``target.mode`` 或显式后端名称非法。
        RuntimeError: ``strict_explicit=True`` 且请求的后端不可用或未打包。
    """
    mode = str(target.mode).strip().lower()
    if mode not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"unsupported llama target mode: {target.mode!r}")

    packaged = _ordered_unique_gpu_backends(
        packaged_llama_gpu_backends() if packaged_backends is None else packaged_backends
    )
    checker = llama_backend_available if availability_checker is None else availability_checker
    explicit = normalize_llama_backend(target.backend_preference)

    # 显式指定 llama_backend="cpu" 时独立生效，不受 ONNX 使用 GPU 的影响。
    if explicit == "cpu":
        resolution = LlamaBackendResolution("cpu", None, packaged, "用户显式指定 llama CPU 后端")
        _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=False)
        return resolution

    if mode == "cpu":
        if explicit is not None and strict_explicit:
            raise RuntimeError(
                f"llama 后端冲突：模型 {model_label!r} 处于 cpu 模式，但显式请求了 {explicit!r}，拒绝静默回退"
            )
        reason = "用户请求 CPU" if explicit is None else f"用户请求 CPU；已忽略显式 llama_backend={explicit}"
        resolution = LlamaBackendResolution("cpu", None, packaged, reason)
        _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=explicit is not None)
        return resolution

    gpu_index = 0 if target.device_index is None else target.device_index

    if explicit is not None:
        if explicit not in packaged:
            raise RuntimeError(f"llama 后端不可用：模型 {model_label!r} 请求 {explicit!r}，但当前发行包未打包该后端")
        if checker(explicit):
            resolution = LlamaBackendResolution(explicit, gpu_index, packaged, f"用户显式指定 llama_backend={explicit}")
            _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=False)
            return resolution
        if strict_explicit:
            raise RuntimeError(f"llama 后端不可用：模型 {model_label!r} 显式请求 {explicit!r}，当前宿主机不可用，拒绝回退")
        fallback_gpu = _first_available_gpu_backend(packaged, checker)
        if fallback_gpu is not None:
            resolution = LlamaBackendResolution(
                fallback_gpu, gpu_index, packaged, f"显式 {explicit} 不可用，已回退到 {fallback_gpu}"
            )
            _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=True)
            return resolution
        resolution = LlamaBackendResolution("cpu", None, packaged, f"显式 {explicit} 不可用，已回退到 cpu")
        _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=True)
        return resolution

    auto_gpu = _first_available_gpu_backend(packaged, checker)
    if auto_gpu is not None:
        resolution = LlamaBackendResolution(auto_gpu, gpu_index, packaged, f"自动选用已打包且可用的 {auto_gpu} 后端")
        _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=False)
        return resolution

    if mode == "gpu" and strict_explicit:
        raise RuntimeError(f"llama 后端回退被拒绝：模型 {model_label!r} 请求 GPU，但当前没有可用的已打包 GPU 后端")

    reason = "当前发行包未携带 GPU 后端" if not packaged else "已打包的 GPU 后端在当前宿主机不可用"
    resolution = LlamaBackendResolution("cpu", None, packaged, reason)
    _log_llama_resolution(model_label=model_label, mode=mode, resolution=resolution, warning=True)
    return resolution


def _is_tensorrt_library_loadable() -> bool:
    """实测 TensorRT 核心动态库可加载性，防止 ORT 1.21.1 发生 LoadLibrary 126 静默回退。"""
    lib_name = "nvinfer_10.dll" if os.name == "nt" else "libnvinfer.so.10"
    try:
        if os.name == "nt":
            ctypes.WinDLL(lib_name)
        else:
            ctypes.CDLL(lib_name)
        return True
    except OSError:
        return False


def select_onnx_backend(
    *,
    target: ExecutionTarget,
    model_label: str,
    available_providers: Iterable[str] | None = None,
) -> OnnxBackendResolution:
    """解析 ONNX Runtime 执行后端，对显式请求和 GPU 模式拒绝静默回退。

    Args:
        target: 模型执行计划中的 onnx 执行目标。
        model_label: 模型标签，用于报错与日志。
        available_providers: 可选 provider 列表，缺省时从当前 ``onnxruntime`` 读取。

    Returns:
        最终确定的 ``OnnxBackendResolution``。

    Raises:
        ValueError: ``target.mode`` 或显式 provider 名称非法。
        RuntimeError: 显式 provider 或 ``gpu`` 模式不可用。
    """
    mode = str(target.mode).strip().lower()
    if mode not in {"auto", "cpu", "gpu"}:
        raise ValueError(f"unsupported onnx target mode: {target.mode!r}")

    if available_providers is None:
        from streamvox_runtime import ensure_single_onnxruntime_distribution
        import onnxruntime as ort

        ensure_single_onnxruntime_distribution()
        available = tuple(ort.get_available_providers())
    else:
        available = tuple(available_providers)

    explicit = normalize_onnx_provider(target.backend_preference)
    gpu_index = 0 if target.device_index is None else target.device_index

    if explicit == "cpu":
        return OnnxBackendResolution("cpu", None, "用户显式指定 ONNX CPU 后端")

    if explicit is not None:
        provider_map = {
            "cuda": ("CUDAExecutionProvider", "cuda"),
            "directml": ("DmlExecutionProvider", "dml"),
            "tensorrt": ("TensorrtExecutionProvider", "tensorrt"),
        }
        ep_name, backend_key = provider_map[explicit]
        if ep_name not in available:
            raise RuntimeError(f"模型 {model_label!r} 显式请求的 {ep_name} 不可用，拒绝回退")
        if explicit == "tensorrt" and not _is_tensorrt_library_loadable():
            raise RuntimeError(
                f"模型 {model_label!r} 显式请求的 TensorrtExecutionProvider 缺少 nvinfer_10 运行库，拒绝回退"
            )
        return OnnxBackendResolution(backend_key, gpu_index, f"用户显式指定 ONNX {explicit} 后端")  # type: ignore[arg-type]

    if mode == "cpu":
        return OnnxBackendResolution("cpu", None, "用户请求 ONNX CPU 模式")

    if "CUDAExecutionProvider" in available:
        return OnnxBackendResolution("cuda", gpu_index, "自动选用 CUDAExecutionProvider")
    if "DmlExecutionProvider" in available:
        return OnnxBackendResolution("dml", gpu_index, "自动选用 DmlExecutionProvider")

    if mode == "gpu":
        raise RuntimeError(f"模型 {model_label!r} 请求 ONNX GPU，但当前环境没有可用 GPU provider，拒绝回退")

    return OnnxBackendResolution("cpu", None, "未检测到可用 ONNX GPU provider，自动使用 CPU")


def _available_logical_cpu_count() -> int:
    """优先读取当前进程亲和性允许的逻辑 CPU 数量。"""
    try:
        affinity = os.sched_getaffinity(0)  # type: ignore[attr-defined]
        if affinity:
            return len(affinity)
    except Exception:
        pass
    return os.cpu_count() or 1


def _probe_windows_cpu_topology(logical_cpus: int) -> CpuTopology | None:
    """通过 Win32 GetLogicalProcessorInformationEx 识别物理核、插槽与混合架构性能核。"""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetLogicalProcessorInformationEx.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    kernel32.GetLogicalProcessorInformationEx.restype = ctypes.c_bool

    def _query_records(relationship: int) -> bytes | None:
        buf_size = ctypes.c_uint32(0)
        kernel32.GetLogicalProcessorInformationEx(relationship, None, ctypes.byref(buf_size))
        if buf_size.value == 0:
            return None
        buffer = (ctypes.c_ubyte * buf_size.value)()
        ok = kernel32.GetLogicalProcessorInformationEx(
            relationship, ctypes.byref(buffer), ctypes.byref(buf_size)
        )
        if not ok:
            return None
        return bytes(buffer[: buf_size.value])

    core_blob = _query_records(0)  # RelationProcessorCore
    if not core_blob:
        return None

    # SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX 头部固定为 Relationship(4B) + Size(4B)，
    # ProcessorCore.Flags(1B) 在偏移 8，EfficiencyClass(1B) 在偏移 9。
    efficiency_classes: list[int] = []
    offset = 0
    total_len = len(core_blob)
    while offset + 10 <= total_len:
        rel = int.from_bytes(core_blob[offset : offset + 4], "little")
        size = int.from_bytes(core_blob[offset + 4 : offset + 8], "little")
        if size < 10 or offset + size > total_len:
            break
        if rel == 0:
            efficiency_classes.append(core_blob[offset + 9])
        offset += size

    if not efficiency_classes:
        return None

    sockets = 0
    pkg_blob = _query_records(3)  # RelationProcessorPackage
    if pkg_blob:
        offset = 0
        pkg_len = len(pkg_blob)
        while offset + 8 <= pkg_len:
            rel = int.from_bytes(pkg_blob[offset : offset + 4], "little")
            size = int.from_bytes(pkg_blob[offset + 4 : offset + 8], "little")
            if size < 8 or offset + size > pkg_len:
                break
            if rel == 3:
                sockets += 1
            offset += size
    sockets = max(1, sockets)

    physical_cores = len(efficiency_classes)
    physical_per_socket = max(1, physical_cores // sockets)
    max_eff = max(efficiency_classes)
    performance_cores = sum(1 for item in efficiency_classes if item == max_eff)
    return CpuTopology(
        logical_cpus=logical_cpus,
        physical_cores=physical_cores,
        sockets=sockets,
        physical_cores_per_socket=physical_per_socket,
        performance_cores=max(1, min(performance_cores, physical_per_socket)),
    )


def _darwin_core_count(key: str) -> int | None:
    """查询 macOS 当前芯片拓扑，不启动外部进程。"""
    read = ctypes.CDLL(None).sysctlbyname
    read.argtypes = (ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                     ctypes.c_void_p, ctypes.c_size_t)
    read.restype = ctypes.c_int
    value = ctypes.c_uint32()
    size = ctypes.c_size_t(ctypes.sizeof(value))
    if read(key.encode("ascii"), ctypes.byref(value), ctypes.byref(size), None, 0) != 0:
        return None
    return value.value or None


def _probe_darwin_cpu_topology(logical_cpus: int) -> CpuTopology:
    physical = min(logical_cpus, _darwin_core_count("hw.physicalcpu") or logical_cpus)
    performance = min(physical, _darwin_core_count("hw.perflevel0.physicalcpu") or physical)
    return CpuTopology(logical_cpus, physical, 1, physical, performance)


def _probe_linux_cpu_topology(logical_cpus: int) -> CpuTopology | None:
    """从 Linux sysfs 读取插槽、物理核以及异构大核（按最大频/容量分组）拓扑。"""
    try:
        cpu_ids = sorted(os.sched_getaffinity(0))  # type: ignore[attr-defined]
    except Exception:
        cpu_ids = list(range(logical_cpus))

    core_to_freq: dict[tuple[int, int], int] = {}
    package_to_cores: dict[int, set[int]] = {}
    for cpu_id in cpu_ids:
        topo_dir = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/topology")
        try:
            package_id = int((topo_dir / "physical_package_id").read_text(encoding="utf-8").strip())
            core_id = int((topo_dir / "core_id").read_text(encoding="utf-8").strip())
        except OSError:
            continue
        except ValueError:
            continue
        key = (package_id, core_id)
        package_to_cores.setdefault(package_id, set()).add(core_id)
        freq_path = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cpufreq/cpuinfo_max_freq")
        try:
            freq = int(freq_path.read_text(encoding="utf-8").strip())
        except Exception:
            freq = 0
        if freq > core_to_freq.get(key, -1):
            core_to_freq[key] = freq

    if not core_to_freq:
        return None

    physical_cores = len(core_to_freq)
    sockets = max(1, len(package_to_cores))
    physical_per_socket = max((len(cores) for cores in package_to_cores.values()), default=physical_cores)
    freqs = [freq for freq in core_to_freq.values() if freq > 0]
    if freqs and max(freqs) > min(freqs):
        # 频率达到最高档 95% 以上视为性能核，避免把能效核混入延迟敏感推理线程组。
        threshold = int(max(freqs) * 0.95)
        perf_cores = sum(1 for freq in freqs if freq >= threshold)
        performance_cores = max(1, min(perf_cores, physical_per_socket))
    else:
        performance_cores = physical_per_socket
    return CpuTopology(
        logical_cpus=logical_cpus,
        physical_cores=physical_cores,
        sockets=sockets,
        physical_cores_per_socket=physical_per_socket,
        performance_cores=performance_cores,
    )


def _clear_cpu_topology_cache() -> None:
    """清空 CPU 拓扑进程级缓存，供单元测试隔离使用。"""
    global _cached_topology
    with _topology_lock:
        _cached_topology = None


def detect_cpu_topology() -> CpuTopology:
    """探测宿主机 CPU 物理核与混合架构性能核拓扑，并在进程内缓存结果。

    Returns:
        包含逻辑核数、物理核数、插槽数与性能核数的 ``CpuTopology``。
    """
    global _cached_topology
    with _topology_lock:
        if _cached_topology is not None:
            return _cached_topology

    logical_cpus = _available_logical_cpu_count()
    probed: CpuTopology | None = None
    try:
        if os.name == "nt":
            probed = _probe_windows_cpu_topology(logical_cpus)
        elif sys.platform == "darwin":
            probed = _probe_darwin_cpu_topology(logical_cpus)
        elif sys.platform.startswith("linux"):
            probed = _probe_linux_cpu_topology(logical_cpus)
    except Exception:
        probed = None

    if probed is None:
        estimated = max(1, logical_cpus // 2)
        probed = CpuTopology(
            logical_cpus=logical_cpus,
            physical_cores=estimated,
            sockets=1,
            physical_cores_per_socket=estimated,
            performance_cores=estimated,
        )

    with _topology_lock:
        _cached_topology = probed
        return probed


def _read_env_positive_int(name: str) -> int:
    """读取正整数环境变量，非法值记录告警并忽略。"""
    raw = os.getenv(name, "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        logger.warning("[CPU拓扑] 忽略非法整型环境变量 %s=%r", name, raw)
        return 0
    return max(0, value)


def resolve_cpu_thread_plan(
    *,
    is_gpu: bool,
    configured_threads: int = 0,
    configured_threads_batch: int = 0,
    env_prefix: str = "STREAMVOX",
) -> ThreadPlan:
    """根据硬件拓扑与运行模式确定 llama.cpp 推理线程计划。

    Args:
        is_gpu: 当前模型是否运行在 GPU 后端。
        configured_threads: 配置文件指定的解码线程数，0 表示自动。
        configured_threads_batch: 配置文件指定的批处理线程数，0 表示自动。
        env_prefix: 环境变量前缀，默认读取 ``STREAMVOX_LLAMA_CPU_THREADS``。

    Returns:
        已规整且防越界的 ``ThreadPlan``。
    """
    topology = detect_cpu_topology()
    env_threads = _read_env_positive_int(f"{env_prefix}_LLAMA_CPU_THREADS")
    env_threads_batch = _read_env_positive_int(f"{env_prefix}_LLAMA_CPU_THREADS_BATCH")

    if env_threads > 0:
        n_threads = min(env_threads, topology.logical_cpus)
        source = "env"
    elif configured_threads > 0:
        n_threads = min(configured_threads, topology.logical_cpus)
        source = "config"
    elif is_gpu:
        # GPU 推理时主机仅执行调度与轻量宿主机算子，限制在 <=4 个性能核防止多余线程唤醒抖动。
        n_threads = max(1, min(4, topology.performance_cores))
        source = "gpu-default"
    else:
        # CPU 推理默认对齐性能核数，避免混合架构跨能效核屏障拖慢每个 token 同步。
        n_threads = max(1, min(topology.performance_cores, topology.logical_cpus))
        source = "auto-topology"

    if env_threads_batch > 0:
        n_threads_batch = min(env_threads_batch, topology.logical_cpus)
        source = "env"
    elif configured_threads_batch > 0:
        n_threads_batch = min(configured_threads_batch, topology.logical_cpus)
        source = "config"
    else:
        n_threads_batch = n_threads

    n_threads = max(1, n_threads)
    n_threads_batch = max(n_threads, n_threads_batch)
    return ThreadPlan(
        n_threads=n_threads,
        n_threads_batch=n_threads_batch,
        source=source,
        topology=topology,
    )


__all__ = [
    "BackendStatus",
    "CpuTopology",
    "DeviceMode",
    "DeviceSpec",
    "ExecutionPlan",
    "ExecutionTarget",
    "LLAMA_GPU_BACKEND_FILENAMES",
    "LLAMA_GPU_BACKEND_PRIORITY",
    "LlamaBackendName",
    "LlamaBackendResolution",
    "OnnxBackendResolution",
    "OnnxProviderName",
    "PrecisionPolicy",
    "ThreadPlan",
    "build_execution_plan",
    "default_engine_precision",
    "default_llama_bin_root",
    "detect_cpu_topology",
    "llama_backend_available",
    "normalize_llama_backend",
    "normalize_onnx_provider",
    "normalize_precision_policy",
    "packaged_llama_gpu_backends",
    "parse_device_spec",
    "resolve_cpu_thread_plan",
    "select_llama_backend",
    "select_onnx_backend",
]
