"""S2-Pro (4B) 模型家族公开导出入口。"""

from __future__ import annotations

from .assets import S2ProAssets, SlowSubsetHeadVariant, discover_slow_subset_head
from .family import S2Pro4BGGUFFamily
from .prompt_builder import (
    BuiltPrompt,
    IM_END_TOKEN,
    IM_START_TOKEN,
    MODALITY_VOICE_TOKEN,
    S2_PRO_TEXT_PREPROCESS_CONFIG,
    build_role_prefix_prompt,
    build_system_prefix_prompt,
    build_text_values,
    build_turn_prompt,
    preprocess_text,
)
from .runtime import (
    DECODER_STATE_ARRAY_PREFIX,
    SUPPORTED_ADAPTER_STAGES,
    S2ProRuntime,
    compute_prompt_fingerprint,
)
from .spec import (
    S2ProConfig,
    S2ProModelSpec,
    S2ProSampleConfig,
    S2_PRO_4B_GGUF_SPEC,
    S2_PRO_CONTEXT_RESET_MARGIN,
    clamp_n_ctx,
    load_s2_pro_config,
)
from .tokenizer import InferenceTokenizer
from .vocoder import (
    CodecMetaConfig,
    DECODER_TAIL_CODES_KEY,
    S2ProCodecEncoder,
    S2ProStreamingVocoder,
    build_decoder_session_config,
    build_encoder_session_config,
    load_codec_meta,
)

__all__ = [
    "BuiltPrompt",
    "CodecMetaConfig",
    "DECODER_STATE_ARRAY_PREFIX",
    "DECODER_TAIL_CODES_KEY",
    "IM_END_TOKEN",
    "IM_START_TOKEN",
    "InferenceTokenizer",
    "MODALITY_VOICE_TOKEN",
    "S2Pro4BGGUFFamily",
    "S2ProAssets",
    "S2ProCodecEncoder",
    "S2ProConfig",
    "S2ProModelSpec",
    "S2ProRuntime",
    "S2ProSampleConfig",
    "S2ProStreamingVocoder",
    "S2_PRO_4B_GGUF_SPEC",
    "S2_PRO_CONTEXT_RESET_MARGIN",
    "S2_PRO_TEXT_PREPROCESS_CONFIG",
    "SUPPORTED_ADAPTER_STAGES",
    "SlowSubsetHeadVariant",
    "build_decoder_session_config",
    "build_encoder_session_config",
    "build_role_prefix_prompt",
    "build_system_prefix_prompt",
    "build_text_values",
    "build_turn_prompt",
    "clamp_n_ctx",
    "compute_prompt_fingerprint",
    "discover_slow_subset_head",
    "load_codec_meta",
    "load_s2_pro_config",
    "preprocess_text",
]
