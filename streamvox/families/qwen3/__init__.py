"""Qwen3-TTS 五层新架构家族包导出入口。"""

from __future__ import annotations

from .assets import (
    CODEBOOK_VOCAB_SIZE,
    NUM_CODEBOOKS,
    PredictorSplitHeadAssets,
    Qwen3Assets,
    Qwen3CodecEncoder,
    Qwen3SpeakerEncoder,
    SPLIT_HEAD_COUNT,
    discover_predictor_split_heads,
)
from .family import Qwen3TTSClone06BFamily, Qwen3TTSClone17BFamily, Qwen3TTSCloneFamily
from .predictor import Qwen3CodePredictor, build_predictor_sampling_params
from .prompt_builder import Qwen3PromptBuilder, Qwen3PromptData
from .runtime import Qwen3Runtime
from .spec import (
    LANGUAGE_MAP,
    QWEN3_ALLOWED_TEXT_PATTERN,
    QWEN3_CLONE_06B_SPEC,
    QWEN3_CLONE_17B_SPEC,
    QWEN3_CLONE_SPECS,
    QWEN3_TEXT_PREPROCESS_CONFIG,
    SPEAKER_MAP,
    SPECIAL_TOKENS,
    Qwen3CloneModelSpec,
    Qwen3PathConfig,
    Qwen3RuntimeConfig,
    Qwen3SampleConfig,
    clamp_n_ctx,
    default_config_path,
    load_qwen3_config,
    map_language,
    map_speaker,
    preprocess_qwen3_text,
)
from .talker import (
    TALKER_ALLOWED_EXTRA_TOKENS,
    Qwen3Talker,
    TalkerPenaltyWindow,
    build_talker_sampling_params,
)
from .vocoder import (
    DECODER_STATE_KEY_PREFIX,
    Qwen3Vocoder,
    extract_vocoder_state_from_prompt_arrays,
    pack_vocoder_state_into_prompt_arrays,
)

__all__ = [
    "CODEBOOK_VOCAB_SIZE",
    "DECODER_STATE_KEY_PREFIX",
    "LANGUAGE_MAP",
    "NUM_CODEBOOKS",
    "PredictorSplitHeadAssets",
    "QWEN3_ALLOWED_TEXT_PATTERN",
    "QWEN3_CLONE_06B_SPEC",
    "QWEN3_CLONE_17B_SPEC",
    "QWEN3_CLONE_SPECS",
    "QWEN3_TEXT_PREPROCESS_CONFIG",
    "Qwen3Assets",
    "Qwen3CloneModelSpec",
    "Qwen3CodePredictor",
    "Qwen3CodecEncoder",
    "Qwen3PathConfig",
    "Qwen3PromptBuilder",
    "Qwen3PromptData",
    "Qwen3Runtime",
    "Qwen3RuntimeConfig",
    "Qwen3SampleConfig",
    "Qwen3SpeakerEncoder",
    "Qwen3TTSClone06BFamily",
    "Qwen3TTSClone17BFamily",
    "Qwen3TTSCloneFamily",
    "Qwen3Talker",
    "Qwen3Vocoder",
    "SPEAKER_MAP",
    "SPECIAL_TOKENS",
    "SPLIT_HEAD_COUNT",
    "TALKER_ALLOWED_EXTRA_TOKENS",
    "TalkerPenaltyWindow",
    "build_predictor_sampling_params",
    "build_talker_sampling_params",
    "clamp_n_ctx",
    "default_config_path",
    "discover_predictor_split_heads",
    "extract_vocoder_state_from_prompt_arrays",
    "load_qwen3_config",
    "map_language",
    "map_speaker",
    "pack_vocoder_state_into_prompt_arrays",
    "preprocess_qwen3_text",
]
