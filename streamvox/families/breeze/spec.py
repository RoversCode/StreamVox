"""定义 Breeze TTS 2 家族固定模型规格与精度门禁配置解析。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ...backends.device import PrecisionPolicy
from ...backends.llama.native import GGML_TYPE_F16, GGML_TYPE_F32


@dataclass(frozen=True, slots=True)
class BreezeTTS2GGUFModelSpec:
    """描述 Breeze TTS 2 家族与运行时共用的静态模型规格。"""

    model_name: str = "breeze-tts-2-gguf"
    family_name: str = "BreezeTTS2GGUFFamily"
    sample_rate: int = 24000
    frame_rate: float = 12.5
    samples_per_frame: int = 1920
    num_codebooks: int = 16
    codebook_size: int = 2048
    max_new_tokens: int = 750
    default_chunk_frames: int = 2
    max_chunk_frames: int = 25
    default_speaker_slot: str = "[S0]"
    valid_speaker_slots: tuple[str, ...] = (
        "[S0]",
        "[S1]",
        "[S2]",
        "[S3]",
        "[S4]",
        "[S5]",
        "[S6]",
        "[S7]",
        "[S8]",
        "[S9]",
    )
    required_backends: tuple[Literal["llama", "onnx"], ...] = ("llama", "onnx")
    supported_adapter_stages: tuple[str, ...] = ("backbone", "depth")
    parameter_billion: float = 3.0
    hardware_profile_id: str = "breeze-tts-2-gguf"
    min_vram_gb: float = 0.0
    recommended_vram_gb: float = 12.0
    min_ram_gb: float = 0.0
    recommended_ram_gb: float = 16.0
    notes: str = (
        "RTX 4090 的 Q8_0 与 BF16 混合链路已实测短句；建议预留 16GB 内存与 12GB 显存，"
        "STRICT_FP32 档位与长上下文资源用量需按实际配置另行评估。"
    )


@dataclass(frozen=True, slots=True)
class BreezePrecisionConfig:
    """按精度门禁策略解析出的原生微批次、KV 精度、FlashAttention 与 ONNX 变体配置。"""

    policy: PrecisionPolicy
    backbone_n_ubatch: int
    depth_n_ubatch: int
    kv_type: int
    flash_attn: bool
    use_tf32: bool
    prefix_alignment: int
    allow_cuda_bf16_text: bool


def resolve_breeze_precision_config(
    policy: PrecisionPolicy,
    *,
    llama_backend: str,
    onnx_backend: str,
    weight_precision: str = "",
) -> BreezePrecisionConfig:
    """根据全局精度策略与后端解析 Breeze 各阶段的底层执行配置。

    业务意图：
    - ``STRICT_FP32`` 严格保留 b8683 精度护栏（CUDA ``n_ubatch=2`` 避开 4–16 列内联 TF32 核、
      ``F32`` KV、关闭 FlashAttention 与 TF32），维持历史逐元素 FP32 参考门限；
    - ``LOSSLESS`` 与 ``NATIVE_BF16`` 针对 Q8_0 / BF16 发布包放开最大效果（``n_ubatch=512``、
      ``F16`` KV、开启 FlashAttention），消除 Prefill 按两词串行拆批带来的 35–50ms TTFB 损耗；
      当仅在 ``STRICT_FP32`` 或显式 FP32 权重包配合 ``LOSSLESS`` 时继续保留保守护栏。
    - CUDA 专属 BF16 文本变体严格仅在 ``NATIVE_BF16`` 且 ``onnx_backend == "cuda"`` 时启用。

    Args:
        policy: 引擎执行计划指定的精度门禁等级。
        llama_backend: 已解析的 llama.cpp 执行后端名称。
        onnx_backend: 已解析的 ONNX Runtime 执行后端名称。
        weight_precision: 导出报告中声明的 GGUF 权重精度（如 ``q8_0``、``bfloat16``、``float32``）。

    Returns:
        解析完成的 ``BreezePrecisionConfig`` 实例。
    """
    normalized_weight = weight_precision.strip().lower()
    use_strict_guards = policy == PrecisionPolicy.STRICT_FP32 or (
        policy == PrecisionPolicy.LOSSLESS and normalized_weight == "float32"
    )
    if use_strict_guards:
        is_cuda = llama_backend == "cuda"
        return BreezePrecisionConfig(
            policy=policy,
            backbone_n_ubatch=2 if is_cuda else 512,
            depth_n_ubatch=2 if is_cuda else 32,
            kv_type=GGML_TYPE_F32,
            flash_attn=False,
            use_tf32=False,
            prefix_alignment=2 if is_cuda else 1,
            allow_cuda_bf16_text=False,
        )

    return BreezePrecisionConfig(
        policy=policy,
        backbone_n_ubatch=512,
        depth_n_ubatch=32,
        kv_type=GGML_TYPE_F16,
        flash_attn=True,
        use_tf32=False,
        prefix_alignment=1,
        allow_cuda_bf16_text=(policy == PrecisionPolicy.NATIVE_BF16 and onnx_backend == "cuda"),
    )


BREEZE_TTS_2_GGUF_SPEC = BreezeTTS2GGUFModelSpec()

__all__ = [
    "BREEZE_TTS_2_GGUF_SPEC",
    "BreezePrecisionConfig",
    "BreezeTTS2GGUFModelSpec",
    "resolve_breeze_precision_config",
]
