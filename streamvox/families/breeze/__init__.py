"""暴露 Breeze TTS 2 模型家族、规格与混合运行时公开接口。"""

from .family import BreezeTTS2GGUFFamily
from .runtime import BreezeRuntime
from .spec import (
    BREEZE_TTS_2_GGUF_SPEC,
    BreezePrecisionConfig,
    BreezeTTS2GGUFModelSpec,
    resolve_breeze_precision_config,
)

__all__ = [
    "BREEZE_TTS_2_GGUF_SPEC",
    "BreezePrecisionConfig",
    "BreezeRuntime",
    "BreezeTTS2GGUFFamily",
    "BreezeTTS2GGUFModelSpec",
    "resolve_breeze_precision_config",
]
