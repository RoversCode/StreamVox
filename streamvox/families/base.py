"""定义 Layer 4 模型家族与运行时的统一瘦协议，解耦模型差异与引擎底座。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Iterator, Literal, Protocol, Sequence

import numpy as np

from ..hardware import ModelFootprintProfile
from ..pipeline.telemetry import StreamTelemetry
from ..stages.base import MountedAdapter
from .text_processing import TextPreprocessConfig

if TYPE_CHECKING:
    from ..assets.voice_bundle import VoiceProfile
    from ..backends.device import BackendStatus, ExecutionPlan


@dataclass(frozen=True, slots=True)
class RuntimeRequest:
    """引擎传递给模型家族 ``load_runtime`` 的统一初始化请求。

    Args:
        model_dir: 本地模型 bundle 根目录。
        execution_plan: 包含各后端设备意图与精度门禁等级的执行计划。
        n_ctx: 用户显式请求的上下文容量；为空时使用模型默认配置。
        verify_model_sha256: 启动前是否核对运行资产 SHA256。
        fast_verify: 是否允许命中同清单与文件元数据票据时跳过全盘重复哈希。
        text_preprocess_config: 可选通用文本预处理配置。
    """

    model_dir: Path
    execution_plan: ExecutionPlan
    n_ctx: int | None = None
    verify_model_sha256: bool = True
    fast_verify: bool = False
    text_preprocess_config: TextPreprocessConfig | None = None


@dataclass(slots=True)
class RuntimeInfo:
    """描述已完成初始化的模型运行时只读摘要。

    Args:
        model: 注册模型名称。
        family: 模型家族实现类名。
        bundle_loaded: 模型资产目录是否已成功校验并加载。
        asset_count: 已校验的运行期资产数量。
        compat_fingerprint: 底座模型架构与维度兼容性指纹，用于校验 LoRA 音色包匹配性。
        metadata: 面向日志与诊断的字符串元数据映射。
    """

    model: str
    family: str
    bundle_loaded: bool
    asset_count: int
    compat_fingerprint: str
    metadata: dict[str, str] = field(default_factory=dict)


class ModelRuntime(Protocol):
    """5 大模型家族运行时共同实现的瘦契约。"""

    model_name: str
    sample_rate: int
    runtime_info: RuntimeInfo
    backend_status: BackendStatus

    def warmup_for_init(self) -> None:
        """在引擎初始化收口前执行最小合法预热，失败时负责清理自身并上抛异常。"""
        ...

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换当前请求所需的跨 Stage 动态适配器组合，底座模型零重载。"""
        ...

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """提前将指定适配器载入各 Stage 的 LRU 句柄池，消除首次热切抖动。"""
        ...

    def evict_adapter(self, voice_id: str) -> None:
        """从运行时适配器池中驱逐指定音色关联的句柄缓存。"""
        ...

    def shutdown(self) -> None:
        """按严格逆序幂等释放流水线、前缀缓存、适配器池、上下文、模型与 CUDA 流。"""
        ...


class BaseModelFamily(Protocol):
    """薄模型家族声明协议：仅负责规格、参数归一化、音色提取与 Stage 编排。"""

    model_name: str
    required_backends: tuple[Literal["llama", "onnx"], ...]
    supported_adapter_stages: tuple[str, ...]

    def get_hardware_profile(self) -> ModelFootprintProfile | None:
        """返回该模型规格的硬件资源建议档位，供引擎初始化体检使用。"""
        ...

    def get_text_preprocess_config(self) -> TextPreprocessConfig | None:
        """返回需要保留的特殊 token 与分段分隔符配置；不做通用预处理时返回 None。"""
        ...

    def load_runtime(self, request: RuntimeRequest) -> ModelRuntime:
        """校验模型资产目录并按执行计划加载具体模型运行时。"""
        ...

    def create_voice(
        self,
        runtime: ModelRuntime,
        *,
        voice_id: str,
        sample_rate: int | list[int],
        audio_path: str | list[str] | None = None,
        audio_data: np.ndarray | list[np.ndarray] | None = None,
        prompt_text: str | list[str] | None = None,
    ) -> VoiceProfile:
        """从单条或多条参考音频提取 L1 音色资产对象。"""
        ...

    def create_default_voice(self, runtime: ModelRuntime) -> VoiceProfile | None:
        """返回无参考纯文本/声音设计/纯 LoRA 合成所用的默认音色；不支持时返回 None。"""
        ...

    def normalize_synthesize_kwargs(self, **model_kwargs: object) -> dict[str, object]:
        """严格校验并归一化引擎透传的通用分段字段与模型私有合成参数。"""
        ...

    def synthesize(
        self,
        runtime: ModelRuntime,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        **normalized_kwargs: object,
    ) -> Iterator[np.ndarray]:
        """挂载适配器、编排推理阶段并逐块产出单声道 ``float32`` PCM 音频。"""
        ...
