"""统一 llama.cpp b8683 后端导出入口。"""

from __future__ import annotations

from .lora import AdapterKey, GgufAdapterHandle, GgufAdapterPool
from .native import (
    ContextParams,
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q8_0,
    LLAMA_COMMIT,
    LLAMA_FLASH_ATTN_TYPE_AUTO,
    LLAMA_FLASH_ATTN_TYPE_DISABLED,
    LLAMA_FLASH_ATTN_TYPE_ENABLED,
    LLAMA_NUMA_STRATEGIES,
    LLAMA_TAG,
    LogitBias,
    ModelKvOverride,
    ModelKvOverrideValue,
    ModelParams,
    NativeBatch,
    NativeLibrary,
    SamplerChainParams,
    native_library,
)
from .runtime import LlamaContext, LlamaContextConfig, LlamaModel, LlamaSampler, ReusableBatch

__all__ = [
    "AdapterKey",
    "ContextParams",
    "GGML_TYPE_BF16",
    "GGML_TYPE_F16",
    "GGML_TYPE_F32",
    "GGML_TYPE_Q8_0",
    "GgufAdapterHandle",
    "GgufAdapterPool",
    "LLAMA_COMMIT",
    "LLAMA_FLASH_ATTN_TYPE_AUTO",
    "LLAMA_FLASH_ATTN_TYPE_DISABLED",
    "LLAMA_FLASH_ATTN_TYPE_ENABLED",
    "LLAMA_NUMA_STRATEGIES",
    "LLAMA_TAG",
    "LlamaContext",
    "LlamaContextConfig",
    "LlamaModel",
    "LlamaSampler",
    "LogitBias",
    "ModelKvOverride",
    "ModelKvOverrideValue",
    "ModelParams",
    "NativeBatch",
    "NativeLibrary",
    "ReusableBatch",
    "SamplerChainParams",
    "native_library",
]
