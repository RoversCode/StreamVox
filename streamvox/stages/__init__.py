"""导出 StreamVox Layer 2 可组合推理阶段原语。"""

from __future__ import annotations

from .autoregressive import AutoregressiveStage, PositionLayout, SubsetHeadProjector
from .base import AdapterAwareStage, AdapterFormat, MountedAdapter, compute_adapter_fingerprint
from .depth_predictor import DepthLoopSpec, DepthPredictorStage, SplitHeadProjector
from .flow_dit import FlowDiTStage
from .gpu_ops import GpuLinearOps
from .prefix_cache import PrefixCacheKey, PrefixKVCache, PrefixSlotEntry
from .sampler import SamplingParams, UnifiedSampler, apply_cfg_guidance
from .vocoder import StreamingVocoderStage

__all__ = [
    "AdapterAwareStage",
    "AdapterFormat",
    "AutoregressiveStage",
    "DepthLoopSpec",
    "DepthPredictorStage",
    "FlowDiTStage",
    "GpuLinearOps",
    "MountedAdapter",
    "PositionLayout",
    "PrefixCacheKey",
    "PrefixKVCache",
    "PrefixSlotEntry",
    "SamplingParams",
    "SplitHeadProjector",
    "StreamingVocoderStage",
    "SubsetHeadProjector",
    "UnifiedSampler",
    "apply_cfg_guidance",
    "compute_adapter_fingerprint",
]
