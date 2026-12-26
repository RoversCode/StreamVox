"""Opt-in, offline Breeze TTS 2 for Apple Silicon. No changes to the default registry."""

from __future__ import annotations

from pathlib import Path

from ..assets.model_bundle import load_local_manifest
from ..engine import TTSEngine
from ..paths import get_default_model_root, get_streamvox_home

FAMILY = "breeze-tts-2-gguf"
VARIANT = "breeze-tts-2-realtime-apple"
MODE = "realtime-v1"
MANDARIN_INSTRUCTION = "请用标准普通话清楚地朗读。"


def default_path() -> Path:
    """The realtime bundle lives beside the original, never in its directory."""
    return get_default_model_root() / VARIANT


def build(source: str | Path, output: str | Path | None = None) -> Path:
    """Convert the pinned local Apple BF16 bundle into a new, independently loadable directory."""
    from .export import convert

    return convert(Path(source), default_path() if output is None else Path(output))


def open_engine(
    model: str | Path | None = None, *, voice_store_dir: str | Path | None = None, fast_verify: bool = True
) -> TTSEngine:
    """Open an explicit realtime variant, reusing the existing Breeze prompt format."""
    root = (default_path() if model is None else Path(model)).expanduser().resolve(strict=True)
    data = load_local_manifest(root)
    apple = data.get("apple")
    if (
        data.get("model") != FAMILY
        or not isinstance(apple, dict)
        or apple.get("mode") != MODE
        or apple.get("variant") != VARIANT
    ):
        raise ValueError("请指定单独导出的 Breeze realtime 模型目录")
    from .runtime import realtime_registry

    if voice_store_dir is None:
        voice_store_dir = get_streamvox_home() / VARIANT / "voices"
    return TTSEngine(
        registry=realtime_registry(),
        model=str(root),
        precision="apple_mixed",
        voice_store_dir=voice_store_dir,
        fast_verify=fast_verify,
    )
