"""VoxCPM2-GGUF 统一五层模型家族对外导出入口。"""

from __future__ import annotations

from .assets import (
    EmbeddingResourceMetadata,
    FsqAssetSpec,
    LinearAssetSpec,
    MMapEmbeddingTable,
    StopPredictorAssetSpec,
    VoxCPM2AssetManifest,
    VoxCPM2LinearDims,
    apply_fsq,
    compute_voxcpm2_compat_fingerprint,
    load_voxcpm2_asset_manifest,
    predict_stop_logits,
    register_voxcpm2_linear_ops,
)
from .family import CONTROL_TEXT_MODES, MODE_CODE_TO_NAME, SUPPORTED_MODES, VoxCPM2Family
from .input_builder import (
    HybridInputBuilder,
    HybridPreparedInputs,
    HybridPromptCache,
    compute_ref_prefix_fingerprint,
)
from .runtime import (
    CONFIG_PATH,
    SUPPORTED_ADAPTER_STAGES,
    VoxCPM2GGUFConfig,
    VoxCPM2GGUFRuntime,
    load_voxcpm2_config,
)
from .spec import (
    VOXCPM2_ALLOWED_TEXT_PATTERN,
    VOXCPM2_GGUF_SPEC,
    VOXCPM2_SPECIAL_TOKENS,
    VOXCPM2_TEXT_PREPROCESS_CONFIG,
    VoxCPM2GGUFModelSpec,
    preprocess_voxcpm2_text,
)
from .tokenizer_tools import CharTokenizerWrapper, load_voxcpm2_tokenizer
from .vocoder import (
    AudioVAEStateMetadata,
    AudioVAEStreamingVocoder,
    CudaStaticGraphRunner,
    create_cuda_graph_ort_session,
    load_audio_vae_state_metadata,
)

__all__ = [
    "AudioVAEStateMetadata",
    "AudioVAEStreamingVocoder",
    "CONFIG_PATH",
    "CONTROL_TEXT_MODES",
    "CharTokenizerWrapper",
    "CudaStaticGraphRunner",
    "EmbeddingResourceMetadata",
    "FsqAssetSpec",
    "HybridInputBuilder",
    "HybridPreparedInputs",
    "HybridPromptCache",
    "LinearAssetSpec",
    "MODE_CODE_TO_NAME",
    "MMapEmbeddingTable",
    "SUPPORTED_ADAPTER_STAGES",
    "SUPPORTED_MODES",
    "StopPredictorAssetSpec",
    "VOXCPM2_ALLOWED_TEXT_PATTERN",
    "VOXCPM2_GGUF_SPEC",
    "VOXCPM2_SPECIAL_TOKENS",
    "VOXCPM2_TEXT_PREPROCESS_CONFIG",
    "VoxCPM2AssetManifest",
    "VoxCPM2Family",
    "VoxCPM2GGUFConfig",
    "VoxCPM2GGUFModelSpec",
    "VoxCPM2GGUFRuntime",
    "VoxCPM2LinearDims",
    "apply_fsq",
    "compute_ref_prefix_fingerprint",
    "compute_voxcpm2_compat_fingerprint",
    "create_cuda_graph_ort_session",
    "load_audio_vae_state_metadata",
    "load_voxcpm2_asset_manifest",
    "load_voxcpm2_config",
    "load_voxcpm2_tokenizer",
    "predict_stop_logits",
    "preprocess_voxcpm2_text",
    "register_voxcpm2_linear_ops",
]
