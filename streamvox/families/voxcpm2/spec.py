"""声明 VoxCPM2-GGUF 模型规格、硬件档位与专用文本预处理规则。"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from ..text_processing import (
    TextPreprocessConfig,
    TextProcessResult,
    clean_text_by_allowed_pattern,
    remove_escape_chars,
    segment_text,
)


@dataclass(frozen=True, slots=True)
class VoxCPM2GGUFModelSpec:
    """描述 VoxCPM2-GGUF 模型规格与硬件资源建议档位。

    Args:
        model_name: 对外暴露的注册模型名称，对应默认权重目录名。
        family_name: 所属模型家族类名，用于运行时信息追踪。
        parameter_billion: 模型总参数量估算值（单位：十亿）。
        hardware_profile_id: 硬件资源建议档位标识。
        min_vram_gb: 最低显存建议（GB）。
        recommended_vram_gb: 推荐显存建议（GB）。
        min_ram_gb: 最低系统内存建议（GB）。
        recommended_ram_gb: 推荐系统内存建议（GB）。
        notes: 面向日志与用户展示的资源档位说明。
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


VOXCPM2_GGUF_SPEC = VoxCPM2GGUFModelSpec(
    model_name="voxcpm2-gguf",
    family_name="VoxCPM2Family",
    parameter_billion=4.5,
    # 当前底座包采用双 GGUF Q8_0 搭配混合精度 ONNX（LocEnc/LocDiT 默认 FP32，AudioVAE FP16）。
    hardware_profile_id="voxcpm2-q8-mixed-onnx",
    min_vram_gb=7.0,
    recommended_vram_gb=8.0,
    min_ram_gb=8.0,
    recommended_ram_gb=12.0,
    notes="VoxCPM2 base/residual GGUF Q8_0 + LocEnc/LocDiT FP32(CUDA可选BF16) + AudioVAE FP16 ONNX 档位。",
)

# 必须原样保护的语气/拟声控制 token，防止被字符过滤拆散或从分段边界切开。
VOXCPM2_SPECIAL_TOKENS: tuple[str, ...] = (
    "[laughing]",
    "[sigh]",
    "[Uhm]",
    "[Shh]",
    "[Question-ah]",
    "[Question-ei]",
    "[Question-en]",
    "[Question-oh]",
    "[Surprise-wa]",
    "[Surprise-yo]",
    "[Dissatisfaction-hnn]",
)

VOXCPM2_DEFAULT_SENTENCE_DELIMITERS: tuple[str, ...] = (
    "。",
    "！",
    "？",
    ".",
    "!",
    "?",
    "؟",
    "।",
    "\n",
)

VOXCPM2_DEFAULT_CLAUSE_DELIMITERS: tuple[str, ...] = (
    "，",
    "、",
    "；",
    "：",
    ",",
    ";",
    ":",
    "،",
    "؛",
)

VOXCPM2_TEXT_PREPROCESS_CONFIG = TextPreprocessConfig(
    special_tokens=VOXCPM2_SPECIAL_TOKENS,
    sentence_delimiters=VOXCPM2_DEFAULT_SENTENCE_DELIMITERS,
    clause_delimiters=VOXCPM2_DEFAULT_CLAUSE_DELIMITERS,
)

# 覆盖 VoxCPM2 支持的多语种字符集与常用朗读标点（仅做字符白名单过滤，不做语言检测）。
VOXCPM2_ALLOWED_TEXT_PATTERN = (
    r"[\u4e00-\u9fff\u3400-\u4dbf"
    r"\u3040-\u30ff\u31f0-\u31ff\uff65-\uff9f"
    r"\uac00-\ud7af\u1100-\u11ff\u3130-\u318f"
    r"\u0900-\u097f"
    r"\u0e00-\u0e7f"
    r"\u1780-\u17ff"
    r"\u0e80-\u0eff"
    r"\u1000-\u109f\uaa60-\uaa7f"
    r"\u0400-\u04ff"
    r"\u0370-\u03ff"
    r"\u0590-\u05ff"
    r"\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"A-Za-z"
    r"À-ÿ\u0100-\u024f\u1e00-\u1eff"
    r"0-9\s"
    r".,!?;:'\"\\-…"
    r"。，！？；：、—“”‘’"
    r"؟،؛।]"
)
_VOXCPM2_ALLOWED_TEXT_RE = re.compile(VOXCPM2_ALLOWED_TEXT_PATTERN)


def preprocess_voxcpm2_text(
    text: str,
    tokenizer: Any,
    *,
    language: str | None = None,
    max_length: int = 300,
    min_length: int = 20,
    config: TextPreprocessConfig | None = None,
    remove_meaningless_chars: bool = False,
) -> TextProcessResult:
    """执行 VoxCPM2-GGUF 专用文本清理与多语种句级/子句级分段。

    Args:
        text: 待合成的原始文本。
        tokenizer: 模型分词器，用于按真实 token 长度切分长文本。
        language: 可选语言标识（VoxCPM2 不做自动检测，默认透传 ``"auto"``）。
        max_length: 单段允许的最大长度上限（必须为正整数）。
        min_length: 过短片段的合并下限（不能为负数）。
        config: 可选自定义文本预处理配置，为空时使用 ``VOXCPM2_TEXT_PREPROCESS_CONFIG``。
        remove_meaningless_chars: 为 True 时按允许字符正则剔除无意义符号并保留特殊 token。

    Returns:
        包含分段列表与清理结果的 ``TextProcessResult``。

    Raises:
        ValueError: ``max_length <= 0`` 或 ``min_length < 0`` 时抛出。
    """
    active_config = config or VOXCPM2_TEXT_PREPROCESS_CONFIG
    if max_length <= 0:
        raise ValueError("max_length must be greater than 0")
    if min_length < 0:
        raise ValueError("min_length must be greater than or equal to 0")

    resolved_language = language or "auto"
    if not text or not text.strip():
        return TextProcessResult(
            segments=[],
            language=resolved_language,
            original_text=text or "",
            cleaned_text="",
        )

    original_text = text
    # 始终先剔除控制字符与转义字符，防止无效控制字节破坏分词边界。
    sanitized = remove_escape_chars(text)
    if remove_meaningless_chars:
        cleaned_text = clean_text_by_allowed_pattern(
            text=sanitized,
            allowed_pattern=_VOXCPM2_ALLOWED_TEXT_RE,
            special_tokens=active_config.special_tokens,
            special_token_wrappers=active_config.special_token_wrappers,
        )
    else:
        cleaned_text = sanitized.strip()

    if not cleaned_text:
        return TextProcessResult(
            segments=[],
            language=resolved_language,
            original_text=original_text,
            cleaned_text="",
        )

    segments = segment_text(
        text=cleaned_text,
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
        original_text=original_text,
        cleaned_text=cleaned_text,
    )


__all__ = [
    "VOXCPM2_ALLOWED_TEXT_PATTERN",
    "VOXCPM2_DEFAULT_CLAUSE_DELIMITERS",
    "VOXCPM2_DEFAULT_SENTENCE_DELIMITERS",
    "VOXCPM2_GGUF_SPEC",
    "VOXCPM2_SPECIAL_TOKENS",
    "VOXCPM2_TEXT_PREPROCESS_CONFIG",
    "VoxCPM2GGUFModelSpec",
    "preprocess_voxcpm2_text",
]
