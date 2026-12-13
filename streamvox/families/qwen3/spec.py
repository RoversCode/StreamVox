"""定义 Qwen3-TTS 家族规格、协议常量、配置加载与文本预处理规则。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from ...utils.log import logger
from ..text_processing import (
    TextPreprocessConfig,
    TextProcessResult,
    clean_text_by_allowed_pattern,
    segment_text,
)

# 官方说话人槽位映射（供内置音色或纯 LoRA trigger_slot 使用）。
SPEAKER_MAP: dict[str, int] = {
    "vivian": 3065,
    "serena": 3066,
    "uncle_fu": 3010,
    "ryan": 3061,
    "aiden": 2861,
    "ono_anna": 2873,
    "sohee": 2864,
    "eric": 2875,
    "dylan": 2878,
}

# 官方语言控制 token 映射（对应 codec 嵌入表 0 的 2048..2147 区间）。
LANGUAGE_MAP: dict[str, int] = {
    "english": 2050,
    "german": 2053,
    "spanish": 2054,
    "chinese": 2055,
    "japanese": 2058,
    "french": 2061,
    "sichuan_dialect": 2062,
    "korean": 2064,
    "russian": 2069,
    "italian": 2070,
    "portuguese": 2071,
    "beijing_dialect": 2074,
}

# 官方文本与音频协议控制 token 编号。
SPECIAL_TOKENS: dict[str, int] = {
    "PAD": 2148,
    "BOS": 2149,
    "EOS": 2150,
    "TTS_PAD": 151671,
    "TTS_BOS": 151672,
    "TTS_EOS": 151673,
    "THINK": 2154,
    "NOTHINK": 2155,
    "THINK_BOS": 2156,
    "THINK_EOS": 2157,
}

# Qwen3-TTS 声明的文本预处理保留标记（保持模型对话边界不被切分破坏）。
QWEN3_TEXT_PREPROCESS_CONFIG = TextPreprocessConfig(
    special_tokens=(
        "<|im_start|>",
        "<|im_end|>",
    ),
)

# Qwen3 清理模式允许字符白名单：覆盖中英日韩俄与欧洲拉丁语系及常见朗读标点。
QWEN3_ALLOWED_TEXT_PATTERN = (
    r"[\u4e00-\u9fff\u3400-\u4dbf"
    r"\u3040-\u30ff\u31f0-\u31ff\uff65-\uff9f"
    r"\uac00-\ud7af\u1100-\u11ff\u3130-\u318f"
    r"\u0400-\u04ff"
    r"A-Za-zÀ-ÿ\u0152\u0153\u0178\u1e00-\u1eff"
    r"0-9\s"
    r".,!?;:'\"\\-…"
    r"。，！？；：、—“”‘’]"
)


@dataclass(frozen=True, slots=True)
class Qwen3CloneModelSpec:
    """描述 Qwen3-TTS Clone GGUF 单个参数档位的静态规格与硬件建议。

    Args:
        model_name: 注册模型名称。
        family_name: 模型家族实现类名。
        size_label: 人类可读参数量标签（如 ``0.6B``、``1.7B``）。
        core_subdir: ``ckpt/`` 下存放主干与嵌入表的子目录名。
        config_filename: ``streamvox/families/config/`` 下的默认 YAML 文件名。
        parameter_billion: 模型参数规模（十亿）。
        hardware_profile_id: 硬件资源门槛档位标识。
        min_vram_gb: 最低推荐显存（GB）。
        recommended_vram_gb: 推荐显存（GB）。
        min_ram_gb: 最低系统内存（GB）。
        recommended_ram_gb: 推荐系统内存（GB）。
        notes: 面向日志的说明文本。
    """

    model_name: str
    family_name: str
    size_label: str
    core_subdir: str
    config_filename: str
    parameter_billion: float
    hardware_profile_id: str
    min_vram_gb: float
    recommended_vram_gb: float
    min_ram_gb: float
    recommended_ram_gb: float
    notes: str


QWEN3_CLONE_06B_SPEC = Qwen3CloneModelSpec(
    model_name="qwen3-tts-clone-0.6b-gguf",
    family_name="Qwen3TTSClone06BFamily",
    size_label="0.6B",
    core_subdir="clone_0.6B",
    config_filename="qwen3_tts_clone_0.6b_gguf.yaml",
    parameter_billion=0.6,
    hardware_profile_id="0.6B-mixed-q5q8-fp16",
    min_vram_gb=2.0,
    recommended_vram_gb=3.0,
    min_ram_gb=3.0,
    recommended_ram_gb=5.0,
    notes="对应 Qwen3-TTS Clone 0.6B（Q5_K Talker + Q8_0 Predictor + FP16 Decoder）经验资源档位。",
)

QWEN3_CLONE_17B_SPEC = Qwen3CloneModelSpec(
    model_name="qwen3-tts-clone-1.7b-gguf",
    family_name="Qwen3TTSClone17BFamily",
    size_label="1.7B",
    core_subdir="clone_1.7B",
    config_filename="qwen3_tts_clone_1.7b_gguf.yaml",
    parameter_billion=1.7,
    hardware_profile_id="1.7B-mixed-q5q8-fp16",
    min_vram_gb=3.0,
    recommended_vram_gb=4.0,
    min_ram_gb=4.0,
    recommended_ram_gb=6.0,
    notes="对应 Qwen3-TTS Clone 1.7B（Q5_K Talker + Q8_0 Predictor + FP16 Decoder）经验资源档位。",
)

QWEN3_CLONE_SPECS: dict[str, Qwen3CloneModelSpec] = {
    QWEN3_CLONE_06B_SPEC.model_name: QWEN3_CLONE_06B_SPEC,
    QWEN3_CLONE_17B_SPEC.model_name: QWEN3_CLONE_17B_SPEC,
}


@dataclass(frozen=True, slots=True)
class Qwen3SampleConfig:
    """Qwen3 Talker 与 Code Predictor 的默认采样超参配置。"""

    temperature: float = 0.9
    top_p: float = 1.0
    top_k: int = 50
    min_p: float = 0.0
    repeat_penalty: float = 1.05
    penalty_last_n: int = 128
    seed: int | None = 42
    sub_temperature: float = 0.9
    sub_top_p: float = 1.0
    sub_top_k: int = 50
    sub_seed: int | None = 42


@dataclass(frozen=True, slots=True)
class Qwen3PathConfig:
    """Qwen3 本地模型目录内各运行期权重文件名约定。"""

    talker_filename: str = "qwen3_tts_talker.q5_k.gguf"
    predictor_filename: str = "qwen3_tts_predictor.q8_0.gguf"
    decoder_filename: str = "qwen3_tts_decoder.fp16.onnx"
    codec_encoder_filename: str = "qwen3_tts_codec_encoder.fp16.onnx"
    speaker_encoder_filename: str = "qwen3_tts_speaker_encoder.fp16.onnx"
    tokenizer_filename: str = "tokenizer.json"


@dataclass(slots=True)
class Qwen3RuntimeConfig:
    """Qwen3 运行时完整配置对象（由 YAML 加载并按规格夹紧上下文容量）。"""

    sample_rate: int = 24000
    chunk_size: int = 12
    n_ctx: int = 4096
    default_n_ctx: int = 4096
    min_n_ctx: int = 4096
    max_n_ctx: int = 32768
    max_length: int = 300
    min_length: int = 30
    talker_n_gpu_layers: int = -1
    predictor_n_gpu_layers: int = -1
    llama_cpu_threads: int = 0
    llama_cpu_threads_batch: int = 0
    prefix_cache_host_mb: int = 256
    adapter_pool_mb: int = 512
    sample_config: Qwen3SampleConfig = field(default_factory=Qwen3SampleConfig)
    paths: Qwen3PathConfig = field(default_factory=Qwen3PathConfig)


def map_speaker(speaker: str | int | None) -> int | None:
    """将说话人名称或整数编号映射为官方说话人 token ID（2800..3071）。

    Args:
        speaker: 说话人名称字符串、整数 ID 或 None。

    Returns:
        合法的说话人编号；无法识别或越界时返回 None。
    """
    if speaker is None:
        return None
    if isinstance(speaker, bool):
        return None
    if isinstance(speaker, int):
        if 2800 <= speaker <= 3071:
            return speaker
        logger.warning("[qwen3] 非法的 Speaker ID：%s（有效区间 2800..3071），已忽略。", speaker)
        return None
    return SPEAKER_MAP.get(str(speaker).strip().lower())


def map_language(language: str | int | None) -> int | None:
    """将语言名称或整数编号映射为官方语言控制 token ID（2048..2147）。

    Args:
        language: 语言名称字符串、整数 ID 或 None。

    Returns:
        合法的语言编号；为 ``auto``、无法识别或越界时返回 None。
    """
    if language is None:
        return None
    if isinstance(language, bool):
        return None
    if isinstance(language, int):
        if 2048 <= language <= 2147:
            return language
        logger.warning("[qwen3] 非法的 Language ID：%s（有效区间 2048..2147），已忽略。", language)
        return None
    return LANGUAGE_MAP.get(str(language).strip().lower())


def clamp_n_ctx(requested: int | None, *, default_n_ctx: int, min_n_ctx: int, max_n_ctx: int) -> int:
    """按配置边界夹紧用户请求的 ``n_ctx``，确保上下文容量合法且不越界。

    Args:
        requested: 用户显式传入的上下文长度；None 表示使用默认值。
        default_n_ctx: 配置默认上下文长度。
        min_n_ctx: 允许的最小上下文长度。
        max_n_ctx: 允许的最大上下文长度。

    Returns:
        夹紧后的正整数 ``n_ctx``。

    Raises:
        ValueError: ``requested`` 非整数、为布尔值或非正数时抛出。
    """
    if requested is None:
        return max(min_n_ctx, min(default_n_ctx, max_n_ctx))
    if isinstance(requested, bool) or not isinstance(requested, int) or requested <= 0:
        raise ValueError(f"n_ctx 必须为正整数或 None，实际为 {requested!r}。")
    clamped = max(min_n_ctx, min(int(requested), max_n_ctx))
    if clamped != requested:
        logger.warning("[qwen3] 请求的 n_ctx=%s 已夹紧至 [%s, %s] -> %s。", requested, min_n_ctx, max_n_ctx, clamped)
    return clamped


def default_config_path(spec: Qwen3CloneModelSpec) -> Path:
    """返回指定 Qwen3 规格对应的默认 YAML 配置文件路径。"""
    return Path(__file__).resolve().parents[1] / "config" / spec.config_filename


def load_qwen3_config(
    spec: Qwen3CloneModelSpec,
    *,
    config_path: Path | None = None,
    requested_n_ctx: int | None = None,
) -> Qwen3RuntimeConfig:
    """从 YAML 文件加载 Qwen3 运行时配置并解析有效 ``n_ctx``。

    Args:
        spec: 目标模型规格（0.6B 或 1.7B）。
        config_path: 可选自定义 YAML 配置文件路径；为空时读取内置配置。
        requested_n_ctx: 可选调用方显式请求的上下文容量。

    Returns:
        已校验并补齐默认值的 ``Qwen3RuntimeConfig`` 实例。
    """
    resolved = default_config_path(spec) if config_path is None else Path(config_path)
    raw_data: dict[str, Any] = {}
    if resolved.is_file():
        loaded = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_data = loaded

    rt = raw_data.get("runtime") if isinstance(raw_data.get("runtime"), dict) else {}
    sc = raw_data.get("sample_config") if isinstance(raw_data.get("sample_config"), dict) else {}
    pt = raw_data.get("paths") if isinstance(raw_data.get("paths"), dict) else {}

    default_n_ctx = int(rt.get("default_n_ctx", 4096))
    min_n_ctx = int(rt.get("min_n_ctx", 4096))
    max_n_ctx = int(rt.get("max_n_ctx", 32768))
    effective_n_ctx = clamp_n_ctx(
        requested_n_ctx,
        default_n_ctx=default_n_ctx,
        min_n_ctx=min_n_ctx,
        max_n_ctx=max_n_ctx,
    )

    seed_raw = sc.get("seed", 42)
    sub_seed_raw = sc.get("sub_seed", 42)
    sample_cfg = Qwen3SampleConfig(
        temperature=float(sc.get("temperature", 0.9)),
        top_p=float(sc.get("top_p", 1.0)),
        top_k=int(sc.get("top_k", 50)),
        min_p=float(sc.get("min_p", 0.0)),
        repeat_penalty=float(sc.get("repeat_penalty", 1.05)),
        penalty_last_n=int(sc.get("penalty_last_n", 128)),
        seed=None if seed_raw is None else int(seed_raw),
        sub_temperature=float(sc.get("sub_temperature", 0.9)),
        sub_top_p=float(sc.get("sub_top_p", 1.0)),
        sub_top_k=int(sc.get("sub_top_k", 50)),
        sub_seed=None if sub_seed_raw is None else int(sub_seed_raw),
    )
    path_cfg = Qwen3PathConfig(
        talker_filename=str(pt.get("talker_filename", "qwen3_tts_talker.q5_k.gguf")),
        predictor_filename=str(pt.get("predictor_filename", "qwen3_tts_predictor.q8_0.gguf")),
        decoder_filename=str(pt.get("decoder_filename", "qwen3_tts_decoder.fp16.onnx")),
        codec_encoder_filename=str(pt.get("codec_encoder_filename", "qwen3_tts_codec_encoder.fp16.onnx")),
        speaker_encoder_filename=str(pt.get("speaker_encoder_filename", "qwen3_tts_speaker_encoder.fp16.onnx")),
        tokenizer_filename=str(pt.get("tokenizer_filename", "tokenizer.json")),
    )
    return Qwen3RuntimeConfig(
        sample_rate=int(rt.get("sample_rate", 24000)),
        chunk_size=int(rt.get("chunk_size", 12)),
        n_ctx=effective_n_ctx,
        default_n_ctx=default_n_ctx,
        min_n_ctx=min_n_ctx,
        max_n_ctx=max_n_ctx,
        max_length=int(rt.get("max_length", 300)),
        min_length=int(rt.get("min_length", 30)),
        talker_n_gpu_layers=int(rt.get("talker_n_gpu_layers", -1)),
        predictor_n_gpu_layers=int(rt.get("predictor_n_gpu_layers", -1)),
        llama_cpu_threads=int(rt.get("llama_cpu_threads", 0)),
        llama_cpu_threads_batch=int(rt.get("llama_cpu_threads_batch", 0)),
        prefix_cache_host_mb=max(0, int(rt.get("prefix_cache_host_mb", 256))),
        adapter_pool_mb=max(16, int(rt.get("adapter_pool_mb", 512))),
        sample_config=sample_cfg,
        paths=path_cfg,
    )


def preprocess_qwen3_text(
    text: str,
    *,
    language: str = "auto",
    max_length: int = 300,
    min_length: int = 30,
    tokenizer: Any = None,
    config: TextPreprocessConfig | None = None,
    remove_meaningless_chars: bool = False,
) -> TextProcessResult:
    """使用 Layer 4 共享文本预处理引擎执行 Qwen3 文本清理与句/子句分段。

    Args:
        text: 原始待合成文本。
        language: 调用方显式指定的目标语言（不做语言自动猜测）。
        max_length: 单段最大 token/字符数上限。
        min_length: 过短片段合并下限。
        tokenizer: Qwen3 ``Tokenizer`` 实例；非空时按真实 token 数分段。
        config: 可选自定义保留标记与分隔符配置。
        remove_meaningless_chars: 为 True 时按 ``QWEN3_ALLOWED_TEXT_PATTERN`` 清理非朗读字符。

    Returns:
        包含分段结果、清理后正文与目标语言的 ``TextProcessResult``。
    """
    active_config = config or QWEN3_TEXT_PREPROCESS_CONFIG
    resolved_language = language or "auto"
    if not text or not text.strip():
        return TextProcessResult(segments=[], language=resolved_language, original_text=text or "", cleaned_text="")

    if remove_meaningless_chars:
        cleaned = clean_text_by_allowed_pattern(
            text=text,
            allowed_pattern=QWEN3_ALLOWED_TEXT_PATTERN,
            special_tokens=active_config.special_tokens,
            special_token_wrappers=active_config.special_token_wrappers,
        )
    else:
        cleaned = text.strip()

    if not cleaned:
        return TextProcessResult(segments=[], language=resolved_language, original_text=text, cleaned_text="")

    segments = segment_text(
        text=cleaned,
        tokenizer=tokenizer,
        max_length=max_length,
        min_length=min_length,
        sentence_delimiters=active_config.sentence_delimiters,
        clause_delimiters=active_config.clause_delimiters,
        special_tokens=active_config.special_tokens,
        special_token_wrappers=active_config.special_token_wrappers,
    )
    return TextProcessResult(
        segments=segments,
        language=resolved_language,
        original_text=text,
        cleaned_text=cleaned,
    )


__all__ = [
    "LANGUAGE_MAP",
    "QWEN3_ALLOWED_TEXT_PATTERN",
    "QWEN3_CLONE_06B_SPEC",
    "QWEN3_CLONE_17B_SPEC",
    "QWEN3_CLONE_SPECS",
    "QWEN3_TEXT_PREPROCESS_CONFIG",
    "Qwen3CloneModelSpec",
    "Qwen3PathConfig",
    "Qwen3RuntimeConfig",
    "Qwen3SampleConfig",
    "SPEAKER_MAP",
    "SPECIAL_TOKENS",
    "clamp_n_ctx",
    "default_config_path",
    "load_qwen3_config",
    "map_language",
    "map_speaker",
    "preprocess_qwen3_text",
]
