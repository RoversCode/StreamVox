"""导出 MOSS-TTS-Nano 五层统一模型家族、运行时、双路径执行器与流式声码器。"""

from __future__ import annotations

from .common import (
    MANIFEST_CANDIDATE_RELATIVE_PATHS,
    MossCpuThreadPartition,
    MossGgufAssets,
    MossOnnxBundle,
    SAMPLE_MODE_FIXED,
    SAMPLE_MODE_FULL,
    SAMPLE_MODE_GREEDY,
    compute_moss_compat_fingerprint,
    discover_moss_gguf_assets,
    load_moss_onnx_bundle,
    merge_audio_channels_to_mono,
    normalize_sample_mode,
    resample_and_match_channels,
    resolve_llama_bin_dir,
    resolve_manifest_path,
    resolve_moss_cpu_thread_partition,
)
from .family import MODE_CODE_TO_NAME, SUPPORTED_MODES, MossTTSNanoFamily
from .gguf_runner import MossGenerationOptions, MossGgufRunner
from .onnx_runner import MossOnnxRunner
from .prompt_builder import MossAudioEncoder, MossPromptBuilder, MossPromptRequest
from .runtime import MossTTSNanoRuntime
from .spec import (
    CONFIG_PATH,
    MOSS_REQUIRED_BACKENDS,
    MOSS_SUPPORTED_ADAPTER_STAGES,
    MOSS_TTS_NANO_ALLOWED_TEXT_PATTERN,
    MOSS_TTS_NANO_ONNX_SPEC,
    MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG,
    MossTTSNanoConfig,
    MossTTSNanoModelSpec,
    MossTTSNanoSampleConfig,
    load_moss_tts_nano_config,
    preprocess_moss_text,
)
from .vocoder import MossStreamingVocoder

__all__ = [
    "CONFIG_PATH",
    "MANIFEST_CANDIDATE_RELATIVE_PATHS",
    "MODE_CODE_TO_NAME",
    "MOSS_REQUIRED_BACKENDS",
    "MOSS_SUPPORTED_ADAPTER_STAGES",
    "MOSS_TTS_NANO_ALLOWED_TEXT_PATTERN",
    "MOSS_TTS_NANO_ONNX_SPEC",
    "MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG",
    "MossAudioEncoder",
    "MossCpuThreadPartition",
    "MossGenerationOptions",
    "MossGgufAssets",
    "MossGgufRunner",
    "MossOnnxBundle",
    "MossOnnxRunner",
    "MossPromptBuilder",
    "MossPromptRequest",
    "MossStreamingVocoder",
    "MossTTSNanoConfig",
    "MossTTSNanoFamily",
    "MossTTSNanoModelSpec",
    "MossTTSNanoRuntime",
    "MossTTSNanoSampleConfig",
    "SAMPLE_MODE_FIXED",
    "SAMPLE_MODE_FULL",
    "SAMPLE_MODE_GREEDY",
    "SUPPORTED_MODES",
    "compute_moss_compat_fingerprint",
    "discover_moss_gguf_assets",
    "load_moss_onnx_bundle",
    "load_moss_tts_nano_config",
    "merge_audio_channels_to_mono",
    "normalize_sample_mode",
    "preprocess_moss_text",
    "resample_and_match_channels",
    "resolve_llama_bin_dir",
    "resolve_manifest_path",
    "resolve_moss_cpu_thread_partition",
]
