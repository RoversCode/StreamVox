"""导出 StreamVox Layer 4 模型家族协议、注册表与通用文本预处理工具。"""

from __future__ import annotations

from .base import BaseModelFamily, ModelRuntime, RuntimeInfo, RuntimeRequest
from .builtin import register_builtin_families
from .registry import FamilyRegistry, default_registry
from .text_processing import (
    DEFAULT_CLAUSE_DELIMITERS,
    DEFAULT_REMOVABLE_ESCAPE_CHARS,
    DEFAULT_SENTENCE_DELIMITERS,
    ESCAPE_CHAR_ALIASES,
    PRESERVED_NFKC_FULLWIDTH_PUNCTUATION,
    REPEATED_PUNCTUATION_PATTERN,
    TextPreprocessConfig,
    TextProcessResult,
    clean_text,
    clean_text_by_allowed_pattern,
    remove_escape_chars,
    segment_text,
)

# 导入 families 包时立即完成内置 6 模型登记，保证 default_registry 开箱即用。
register_builtin_families(default_registry)

__all__ = [
    "BaseModelFamily",
    "DEFAULT_CLAUSE_DELIMITERS",
    "DEFAULT_REMOVABLE_ESCAPE_CHARS",
    "DEFAULT_SENTENCE_DELIMITERS",
    "ESCAPE_CHAR_ALIASES",
    "FamilyRegistry",
    "ModelRuntime",
    "PRESERVED_NFKC_FULLWIDTH_PUNCTUATION",
    "REPEATED_PUNCTUATION_PATTERN",
    "RuntimeInfo",
    "RuntimeRequest",
    "TextPreprocessConfig",
    "TextProcessResult",
    "clean_text",
    "clean_text_by_allowed_pattern",
    "default_registry",
    "register_builtin_families",
    "remove_escape_chars",
    "segment_text",
]
