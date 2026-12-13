"""定义 MOSS-TTS-Nano 家族模型规格、运行配置加载与文本预处理规则。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from ..text_processing import (
    TextPreprocessConfig,
    TextProcessResult,
    clean_text_by_allowed_pattern,
    remove_escape_chars,
    segment_text,
)

# MOSS 家族声明依赖的运行时后端家族与可挂载 LoRA 的逻辑阶段。
MOSS_REQUIRED_BACKENDS: tuple[Literal["llama", "onnx"], ...] = ("llama", "onnx")
MOSS_SUPPORTED_ADAPTER_STAGES: tuple[str, ...] = ("global_lm", "local_lm")

# MOSS-TTS-Nano 默认配置文件路径。
CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "moss_tts_nano_onnx.yaml"

# MOSS-TTS-Nano 句读边界配置（不做数字/日期等强语义展开，仅声明通用分段边界）。
MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG = TextPreprocessConfig(
    sentence_delimiters=("。", "！", "？", ".", "!", "?", "\n"),
    clause_delimiters=("，", "、", "；", "：", ",", ";", ":"),
)

# MOSS-TTS-Nano 允许字符白名单正则：剔除控制字符、零宽字符与无朗读意义的 ASCII 符号。
MOSS_TTS_NANO_ALLOWED_TEXT_PATTERN = (
    r"(?:"
    r"[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202f\u2060\ufeff!-/:-@\[-`{-~]"
    r"|[A-Za-z0-9\s.,!?;:'\"\\\-…]"
    r")"
)


@dataclass(frozen=True, slots=True)
class MossTTSNanoModelSpec:
    """MOSS-TTS-Nano 不可变模型规格描述。

    Args:
        model_name: 对外注册的统一模型名，同时对应默认模型目录名。
        family_name: 家族实现类名，用于 ``RuntimeInfo`` 与诊断日志追踪。
        parameter_billion: 主干语音语言模型参数量估算值（单位：B）。
        hardware_profile_id: 硬件档位标识。
        min_vram_gb: GPU 推理最低显存建议（GB）。
        recommended_vram_gb: GPU 推理推荐显存建议（GB）。
        min_ram_gb: CPU 推理最低内存建议（GB）。
        recommended_ram_gb: CPU 推理推荐内存建议（GB）。
        notes: 面向日志与用户的资源说明。
    """

    model_name: str
    family_name: str
    parameter_billion: float
    hardware_profile_id: str
    min_vram_gb: float
    recommended_vram_gb: float
    min_ram_gb: float
    recommended_ram_gb: float
    notes: str


MOSS_TTS_NANO_ONNX_SPEC = MossTTSNanoModelSpec(
    model_name="moss-tts-nano-onnx",
    family_name="MossTTSNanoFamily",
    parameter_billion=0.1,
    hardware_profile_id="moss-tts-nano-100m",
    min_vram_gb=0.0,
    recommended_vram_gb=2.0,
    min_ram_gb=3.0,
    recommended_ram_gb=5.0,
    notes="MOSS-TTS-Nano 100M（支持 starcoder2 GGUF 优先加速与存量 ONNX 兼容）+ 48kHz Audio Tokenizer。",
)


@dataclass(slots=True)
class MossTTSNanoSampleConfig:
    """MOSS-TTS-Nano 采样默认参数。

    Args:
        sample_mode: 存量 ONNX 路径的本地帧采样模式（``greedy`` / ``fixed`` / ``full``）。
        do_sample: 是否启用随机采样；为 False 时退化为贪心选择。
        text_temperature: 局部控制位（继续生成或结束）采样温度。
        audio_temperature: 16 路音频码本采样温度。
        audio_top_p: 音频码本 Nucleus 累积概率截断阈值。
        audio_top_k: 音频码本 Top-K 候选截断数量。
        audio_repetition_penalty: 单通道音频码本重复惩罚系数。
    """

    sample_mode: str = "fixed"
    do_sample: bool = True
    text_temperature: float = 1.0
    audio_temperature: float = 0.8
    audio_top_p: float = 0.95
    audio_top_k: int = 25
    audio_repetition_penalty: float = 1.2


@dataclass(slots=True)
class MossTTSNanoConfig:
    """MOSS-TTS-Nano 运行时配置容器。

    Args:
        sample_rate: 目标输出采样率（Hz），初始化后会与 Codec 元数据保持同步。
        max_new_frames: 单段文本最大生成的音频帧数（每帧 80ms）。
        max_length: 单段文本最大 token 预算。
        min_length: 短文本分段合并下限。
        default_n_ctx: GGUF Global 阶段默认上下文容量。
        local_n_ctx: GGUF Local 阶段上下文容量（17 步局部解码默认 32）。
        first_chunk_frames: 首块触发解码帧数，默认 1 以压低首包延迟。
        steady_chunk_frames: 稳态每块解码帧数，平衡 GPU 吞吐与 CPU 播放余量。
        max_inflight_chunks: 异步流式管线最大在途声码器块数。
        tts_dirname: ``ckpt/`` 下 TTS 子目录名。
        codec_dirname: ``ckpt/`` 下声码器子目录名。
        browser_manifest_filename: 浏览器导出清单文件名。
        gguf_global_filename: 离线转换后的 Global GGUF 文件名。
        gguf_local_filename: 离线转换后的 Local GGUF 文件名。
        gguf_embeddings_filename: 外置嵌入与码本头 Safetensors 文件名。
        gguf_meta_filename: GGUF 转换元数据文件名。
        sample: 采样配置子对象。
    """

    sample_rate: int = 48000
    max_new_frames: int = 375
    max_length: int = 80
    min_length: int = 12
    default_n_ctx: int = 2048
    local_n_ctx: int = 32
    first_chunk_frames: int = 1
    steady_chunk_frames: int = 4
    max_inflight_chunks: int = 2
    tts_dirname: str = "MOSS-TTS-Nano-100M-ONNX"
    codec_dirname: str = "MOSS-Audio-Tokenizer-Nano-ONNX"
    browser_manifest_filename: str = "browser_poc_manifest.json"
    gguf_global_filename: str = "global.gguf"
    gguf_local_filename: str = "local.gguf"
    gguf_embeddings_filename: str = "moss_embeddings_and_heads.safetensors"
    gguf_meta_filename: str = "moss_gguf_meta.json"
    sample: MossTTSNanoSampleConfig = field(default_factory=MossTTSNanoSampleConfig)


def load_moss_tts_nano_config(config_path: Path | None = None) -> MossTTSNanoConfig:
    """加载 MOSS-TTS-Nano YAML 配置并与默认值合并。

    Args:
        config_path: 可选自定义配置文件路径；为空时读取包内默认 YAML。

    Returns:
        合并默认值后的 ``MossTTSNanoConfig`` 实例。
    """
    target = CONFIG_PATH if config_path is None else Path(config_path)
    if not target.is_file():
        return MossTTSNanoConfig()

    payload = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    runtime = payload.get("runtime", {})
    paths = payload.get("paths", {})
    sample_cfg = payload.get("sample_config", {})
    return MossTTSNanoConfig(
        sample_rate=int(runtime.get("sample_rate", 48000)),
        max_new_frames=int(runtime.get("max_new_frames", 375)),
        max_length=int(runtime.get("max_length", 80)),
        min_length=int(runtime.get("min_length", 12)),
        default_n_ctx=int(runtime.get("default_n_ctx", 2048)),
        local_n_ctx=int(runtime.get("local_n_ctx", 32)),
        first_chunk_frames=int(runtime.get("first_chunk_frames", 1)),
        steady_chunk_frames=int(runtime.get("steady_chunk_frames", 4)),
        max_inflight_chunks=int(runtime.get("max_inflight_chunks", 2)),
        tts_dirname=str(paths.get("tts_dirname", "MOSS-TTS-Nano-100M-ONNX")),
        codec_dirname=str(paths.get("codec_dirname", "MOSS-Audio-Tokenizer-Nano-ONNX")),
        browser_manifest_filename=str(paths.get("browser_manifest_filename", "browser_poc_manifest.json")),
        gguf_global_filename=str(paths.get("gguf_global_filename", "global.gguf")),
        gguf_local_filename=str(paths.get("gguf_local_filename", "local.gguf")),
        gguf_embeddings_filename=str(
            paths.get("gguf_embeddings_filename", "moss_embeddings_and_heads.safetensors")
        ),
        gguf_meta_filename=str(paths.get("gguf_meta_filename", "moss_gguf_meta.json")),
        sample=MossTTSNanoSampleConfig(
            sample_mode=str(sample_cfg.get("sample_mode", "fixed")),
            do_sample=bool(sample_cfg.get("do_sample", True)),
            text_temperature=float(sample_cfg.get("text_temperature", 1.0)),
            audio_temperature=float(sample_cfg.get("audio_temperature", 0.8)),
            audio_top_p=float(sample_cfg.get("audio_top_p", 0.95)),
            audio_top_k=int(sample_cfg.get("audio_top_k", 25)),
            audio_repetition_penalty=float(sample_cfg.get("audio_repetition_penalty", 1.2)),
        ),
    )


def preprocess_moss_text(
    text: str,
    tokenizer: Any,
    *,
    max_length: int = 80,
    min_length: int = 12,
    config: TextPreprocessConfig | None = None,
    remove_meaningless_chars: bool = False,
) -> TextProcessResult:
    """执行 MOSS-TTS-Nano 轻量文本清理与基于 SentencePiece 预算的分段。

    Args:
        text: 原始待合成文本。
        tokenizer: 用于统计真实 token 数的分词器对象（SentencePiece 或兼容 ``encode`` 对象）。
        max_length: 单段最大 token 预算。
        min_length: 过短片段合并下限。
        config: 可选分段分隔符配置；为空时使用 MOSS 默认配置。
        remove_meaningless_chars: 为 True 时按允许字符白名单剔除无意义符号。

    Returns:
        包含分段列表与清理结果的 ``TextProcessResult``。

    Raises:
        ValueError: ``max_length <= 0`` 或 ``min_length < 0`` 时抛出。
    """
    if max_length <= 0:
        raise ValueError("max_length 必须大于 0。")
    if min_length < 0:
        raise ValueError("min_length 必须大于等于 0。")
    if not text or not text.strip():
        return TextProcessResult(segments=[], language="auto", original_text=text or "", cleaned_text="")

    # 无论是否开启符号过滤，先剔除 ASCII 控制字符，避免不可见字节干扰 SentencePiece 分词。
    sanitized = remove_escape_chars(text)
    active_cfg = config or MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG
    if remove_meaningless_chars:
        cleaned = clean_text_by_allowed_pattern(
            text=sanitized,
            allowed_pattern=MOSS_TTS_NANO_ALLOWED_TEXT_PATTERN,
            special_tokens=active_cfg.special_tokens,
            special_token_wrappers=active_cfg.special_token_wrappers,
        )
    else:
        cleaned = sanitized.strip()

    if not cleaned:
        return TextProcessResult(segments=[], language="auto", original_text=text, cleaned_text="")

    segments = segment_text(
        text=cleaned,
        tokenizer=tokenizer,
        max_length=max_length,
        min_length=min(min_length, max_length),
        sentence_delimiters=active_cfg.sentence_delimiters,
        clause_delimiters=active_cfg.clause_delimiters,
        special_tokens=active_cfg.special_tokens,
        special_token_wrappers=active_cfg.special_token_wrappers,
    )
    return TextProcessResult(segments=segments, language="auto", original_text=text, cleaned_text=cleaned)


__all__ = [
    "CONFIG_PATH",
    "MOSS_REQUIRED_BACKENDS",
    "MOSS_SUPPORTED_ADAPTER_STAGES",
    "MOSS_TTS_NANO_ALLOWED_TEXT_PATTERN",
    "MOSS_TTS_NANO_ONNX_SPEC",
    "MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG",
    "MossTTSNanoConfig",
    "MossTTSNanoModelSpec",
    "MossTTSNanoSampleConfig",
    "load_moss_tts_nano_config",
    "preprocess_moss_text",
]
