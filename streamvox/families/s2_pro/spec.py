"""声明 S2-Pro 模型规格、运行配置加载与上下文边界约束。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ...utils.log import logger

# 模型家族默认配置文件目录，与打包清单 streamvox/families/config/*.yaml 保持一致。
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
DEFAULT_CONFIG_FILENAME = "s2_pro_4b_gguf.yaml"

# 多批长文本合成时预留的上下文安全余量（约 60 秒语音对应的帧数）。
S2_PRO_CONTEXT_RESET_MARGIN = 60 * 22


@dataclass(frozen=True, slots=True)
class S2ProModelSpec:
    """S2-Pro GGUF 模型规格描述。

    用于集中声明模型标识、硬件档位与默认配置文件名，
    避免后续新增量化或尺寸变体时重复维护推理实现。
    """

    model_name: str
    family_name: str
    size_label: str
    parameter_billion: float
    hardware_profile_id: str
    quantization: str
    min_vram_gb: float
    recommended_vram_gb: float
    min_ram_gb: float
    recommended_ram_gb: float
    config_filename: str = DEFAULT_CONFIG_FILENAME
    notes: str = ""


@dataclass(frozen=True, slots=True)
class S2ProSampleConfig:
    """S2-Pro 离散采样与 RAS 回退采样参数。"""

    temperature: float
    top_p: float
    top_k: int
    win_size: int = 10
    tau_r: float = 0.1


@dataclass(slots=True)
class S2ProConfig:
    """S2-Pro 运行时、声码器与资产路径配置。"""

    sample_rate: int = 44100
    n_ctx: int = 12288
    min_n_ctx: int = 4096
    max_n_ctx: int = 32768
    slow_n_batch: int = 2048
    slow_n_ubatch: int = 512
    fast_n_ctx: int = 16
    fast_n_batch: int = 2
    fast_n_ubatch: int = 2
    chunk_size: int = 21
    max_length: int = 400
    min_length: int = 40
    slow_n_gpu_layers: int = -1
    fast_n_gpu_layers: int = -1
    llama_cpu_threads: int = 0
    llama_cpu_threads_batch: int = 0
    llama_cpu_numa_strategy: str = "disabled"
    slow_filename: str = "slow_hf_q8_0.gguf"
    fast_filename: str = "fast_hf_q8_0.gguf"
    codec_encode_filename: str = "codec_encode.onnx"
    codec_decode_filename: str = "codec_decode_stream.onnx"
    codec_meta_filename: str = "codec_true_streaming_meta.json"
    tokenizer_dirname: str = "tokenizer"
    codec_frame_length: int = 2048
    codec_hop_length: int = 512
    codec_num_codebooks: int = 10
    codec_stream_code_frames: int = 21
    generation_sample: S2ProSampleConfig = field(
        default_factory=lambda: S2ProSampleConfig(temperature=0.9, top_p=0.8, top_k=30)
    )
    ras_sample: S2ProSampleConfig = field(
        default_factory=lambda: S2ProSampleConfig(
            temperature=1.0,
            top_p=0.9,
            top_k=30,
            win_size=10,
            tau_r=0.1,
        )
    )


S2_PRO_4B_GGUF_SPEC = S2ProModelSpec(
    model_name="s2-pro-4b-gguf",
    family_name="S2Pro4BGGUFFamily",
    size_label="4B",
    parameter_billion=4.5,
    hardware_profile_id="4.5B-q8-fp32",
    quantization="gguf(q8_0)+onnx(fp32)",
    min_vram_gb=7.0,
    recommended_vram_gb=8.0,
    min_ram_gb=6.0,
    recommended_ram_gb=8.0,
    config_filename=DEFAULT_CONFIG_FILENAME,
    notes="S2-Pro slow/fast GGUF q8_0 + 44.1kHz 同进程流式 DAC ONNX 的推荐档位。",
)


def load_s2_pro_config(config_path: Path | None = None) -> S2ProConfig:
    """从 YAML 加载 S2-Pro 运行时配置，缺失文件时返回内置默认值。

    Args:
        config_path: 可选的 YAML 配置文件路径；为空时读取默认配置。

    Returns:
        解析完成的 ``S2ProConfig`` 实例。
    """
    target = CONFIG_DIR / DEFAULT_CONFIG_FILENAME if config_path is None else Path(config_path)
    if not target.is_file():
        return S2ProConfig()

    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    runtime = payload.get("runtime", {}) or {}
    paths = payload.get("paths", {}) or {}
    codec = payload.get("codec", {}) or {}
    sample_config = payload.get("sample_config", {}) or {}
    generation_sample = sample_config.get("generation", sample_config.get("slow", {})) or {}
    ras_sample = sample_config.get("ras", {}) or {}

    default_n_ctx = int(runtime.get("default_n_ctx", runtime.get("n_ctx", 12288)))
    min_n_ctx = int(runtime.get("min_n_ctx", 4096))
    max_n_ctx = int(runtime.get("max_n_ctx", 32768))
    chunk_size = int(runtime.get("chunk_size", 21))

    return S2ProConfig(
        sample_rate=int(runtime.get("sample_rate", 44100)),
        n_ctx=default_n_ctx,
        min_n_ctx=min_n_ctx,
        max_n_ctx=max_n_ctx,
        slow_n_batch=int(runtime.get("slow_n_batch", 2048)),
        slow_n_ubatch=int(runtime.get("slow_n_ubatch", 512)),
        fast_n_ctx=int(runtime.get("fast_n_ctx", 16)),
        fast_n_batch=int(runtime.get("fast_n_batch", 2)),
        fast_n_ubatch=int(runtime.get("fast_n_ubatch", 2)),
        chunk_size=chunk_size,
        max_length=int(runtime.get("max_length", 400)),
        min_length=int(runtime.get("min_length", 40)),
        slow_n_gpu_layers=int(runtime.get("slow_n_gpu_layers", -1)),
        fast_n_gpu_layers=int(runtime.get("fast_n_gpu_layers", -1)),
        llama_cpu_threads=int(runtime.get("llama_cpu_threads", 0)),
        llama_cpu_threads_batch=int(runtime.get("llama_cpu_threads_batch", 0)),
        llama_cpu_numa_strategy=str(runtime.get("llama_cpu_numa_strategy", "disabled")),
        slow_filename=str(paths.get("slow_filename", "slow_hf_q8_0.gguf")),
        fast_filename=str(paths.get("fast_filename", "fast_hf_q8_0.gguf")),
        codec_encode_filename=str(paths.get("codec_encode_filename", "codec_encode.onnx")),
        codec_decode_filename=str(paths.get("codec_decode_filename", "codec_decode_stream.onnx")),
        codec_meta_filename=str(paths.get("codec_meta_filename", "codec_true_streaming_meta.json")),
        tokenizer_dirname=str(paths.get("tokenizer_dirname", "tokenizer")),
        codec_frame_length=int(codec.get("frame_length", 2048)),
        codec_hop_length=int(codec.get("hop_length", 512)),
        codec_num_codebooks=int(codec.get("num_codebooks", 10)),
        codec_stream_code_frames=int(codec.get("stream_code_frames", chunk_size)),
        generation_sample=S2ProSampleConfig(
            temperature=float(generation_sample.get("temperature", 0.9)),
            top_p=float(generation_sample.get("top_p", 0.8)),
            top_k=int(generation_sample.get("top_k", 30)),
        ),
        ras_sample=S2ProSampleConfig(
            temperature=float(ras_sample.get("temperature", 1.0)),
            top_p=float(ras_sample.get("top_p", 0.9)),
            top_k=int(ras_sample.get("top_k", 30)),
            win_size=int(ras_sample.get("win_size", 10)),
            tau_r=float(ras_sample.get("tau_r", 0.1)),
        ),
    )


def clamp_n_ctx(config: S2ProConfig, n_ctx: int) -> int:
    """将请求的上下文容量限制在模型允许的最小与最大边界内。

    Args:
        config: S2-Pro 配置对象。
        n_ctx: 请求的上下文长度。

    Returns:
        裁剪到 ``[config.min_n_ctx, config.max_n_ctx]`` 区间内的整数。
    """
    requested = int(n_ctx)
    clamped = max(config.min_n_ctx, min(config.max_n_ctx, requested))
    if clamped != requested:
        logger.warning(
            "S2-Pro n_ctx=%s 超出支持范围 [%s, %s]，已调整为 %s",
            requested,
            config.min_n_ctx,
            config.max_n_ctx,
            clamped,
        )
    return clamped


__all__ = [
    "CONFIG_DIR",
    "DEFAULT_CONFIG_FILENAME",
    "S2ProConfig",
    "S2ProModelSpec",
    "S2ProSampleConfig",
    "S2_PRO_4B_GGUF_SPEC",
    "S2_PRO_CONTEXT_RESET_MARGIN",
    "clamp_n_ctx",
    "load_s2_pro_config",
]
