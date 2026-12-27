"""Separate the public installation ID from the voice-compatible model family."""

from __future__ import annotations

from typing import Any


def canonical_model_id(name: str) -> str:
    """Accept the two upstream names without changing paths or custom model IDs."""
    return {
        "zonos3": "zonos3-mini-gguf",
        "zonos3-mini": "zonos3-mini-gguf",
        "zonos3-mini-gguf": "zonos3-mini-gguf",
        "ming-3.0-tts": "ming-3.0-tts-0.5b",
        "ming-3.0-tts-0.5b": "ming-3.0-tts-0.5b",
    }.get(name.lower(), name)


def family_id(model_id: str) -> str:
    from .breeze_realtime import FAMILY, VARIANT

    return FAMILY if model_id == VARIANT else model_id


def list_model_variants(model: str) -> dict[str, str]:
    """Return variant name → install ID. Availability of Apple weights depends on hardware."""
    from .breeze_realtime import FAMILY, VARIANT
    from .families import default_registry

    base = family_id(canonical_model_id(model))
    if base not in default_registry:
        raise ValueError(f"unsupported model: {model}")
    result = {"original": base}
    if base == FAMILY:
        result["realtime"] = VARIANT
    return result


def select_id(model: str, variant: str) -> str:
    """Resolve a requested name without ever redirecting the original by default."""
    if variant == "auto":
        return model
    if variant == "original" and model != family_id(model):
        raise ValueError("原版选项与指定的特化模型不一致")
    choices = list_model_variants(model)
    if variant not in choices:
        raise ValueError(f"模型 {model} 不支持版本 {variant}")
    return choices[variant]


def manifest_id(data: dict[str, Any]) -> str:
    """A remote manifest cannot turn an arbitrary model into a known variant."""
    from .breeze_realtime import FAMILY, MODE, VARIANT

    model = data.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("manifest is missing a valid model field")
    apple = data.get("apple")
    if isinstance(apple, dict) and (apple.get("variant") == VARIANT or apple.get("mode") == MODE):
        if model != FAMILY or apple.get("mode") != MODE or apple.get("variant") != VARIANT:
            raise ValueError("实时版模型标识与清单中的原始家族或推理模式不一致")
        return VARIANT
    if model == VARIANT:
        raise ValueError("实时版缺少对应的 Apple 推理元数据")
    return model
