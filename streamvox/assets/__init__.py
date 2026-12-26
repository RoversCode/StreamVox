"""StreamVox Layer 5：模型包、音色包（VoiceBundle v2）、Safetensors 与下载资产层。"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

from .manifests import DEFAULT_MODELSCOPE_REPOS
from .model_bundle import (
    AssetEntry,
    BundleValidationResult,
    FAST_VERIFY_TICKET_FILENAME,
    MANIFEST_FILENAME,
    ModelBundleError,
    OPTIONAL_RUNTIME_ASSET_ROLES,
    build_local_manifest,
    discover_optional_variants,
    is_runtime_manifest_asset,
    load_local_manifest,
    manifest_path_for,
    sha256_file,
    validate_local_bundle,
    write_local_manifest,
)
from .pinned_download import LEGAL_ASSET_NAMES, download_pinned_snapshot
from .prompt_audio import (
    build_voice_reference,
    compute_prompt_audio_sha256,
    load_and_resample_audio,
    normalize_prompt_audio,
)
from .safetensors_io import (
    SafetensorsError,
    load_safetensors,
    read_safetensors_header,
    save_safetensors,
)
from .voice_bundle import (
    AdapterFormat,
    AdapterMount,
    MountedAdapter,
    VOICE_BUNDLE_SCHEMA_VERSION,
    VOICE_MANIFEST_FILENAME,
    VoiceBundleError,
    VoiceKind,
    VoiceProfile,
    VoiceReference,
    compute_adapter_fingerprint,
    load_voice_bundle,
    load_voice_references,
    save_voice_bundle,
    validate_voice_bundle,
    validate_voice_id,
    voice_manifest_path_for,
)
from .voice_store import VoiceStore

if TYPE_CHECKING:
    from .download import (
        DownloadCancelled,
        DownloadProgress,
        DownloadResult,
        ProgressCallback,
        download_model,
        modelscope_safe_name,
    )

# Avoid executing the CLI twice for "python -m streamvox.assets.download".
_DOWNLOAD_EXPORTS = {
    "DownloadCancelled", "DownloadProgress", "DownloadResult", "ProgressCallback",
    "download_model", "modelscope_safe_name",
}


def __getattr__(name: str):
    if name == "download" or name in _DOWNLOAD_EXPORTS:
        module = import_module(".download", __name__)
        return module if name == "download" else getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _DOWNLOAD_EXPORTS | {"download"})


__all__ = [
    "AdapterFormat",
    "AdapterMount",
    "AssetEntry",
    "BundleValidationResult",
    "DEFAULT_MODELSCOPE_REPOS",
    "DownloadCancelled",
    "DownloadProgress",
    "DownloadResult",
    "FAST_VERIFY_TICKET_FILENAME",
    "LEGAL_ASSET_NAMES",
    "MANIFEST_FILENAME",
    "ModelBundleError",
    "MountedAdapter",
    "OPTIONAL_RUNTIME_ASSET_ROLES",
    "ProgressCallback",
    "SafetensorsError",
    "VOICE_BUNDLE_SCHEMA_VERSION",
    "VOICE_MANIFEST_FILENAME",
    "VoiceBundleError",
    "VoiceKind",
    "VoiceProfile",
    "VoiceReference",
    "VoiceStore",
    "build_local_manifest",
    "build_voice_reference",
    "compute_adapter_fingerprint",
    "compute_prompt_audio_sha256",
    "discover_optional_variants",
    "download_model",
    "download_pinned_snapshot",
    "is_runtime_manifest_asset",
    "load_and_resample_audio",
    "load_local_manifest",
    "load_safetensors",
    "load_voice_bundle",
    "load_voice_references",
    "manifest_path_for",
    "modelscope_safe_name",
    "normalize_prompt_audio",
    "read_safetensors_header",
    "save_safetensors",
    "save_voice_bundle",
    "sha256_file",
    "validate_local_bundle",
    "validate_voice_bundle",
    "validate_voice_id",
    "voice_manifest_path_for",
    "write_local_manifest",
]
