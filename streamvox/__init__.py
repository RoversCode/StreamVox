"""StreamVox 开源轻量化流式语音合成 SDK 顶层公开入口。"""

from __future__ import annotations

from .runtime_compat import ensure_openmp_runtime_compat

# 包入口必须尽早注入 OpenMP 兼容设置，保证直接 `from streamvox import TTSEngine`
# 时在加载原生库前兜住 Windows 下的重复 OpenMP 运行时冲突。
ensure_openmp_runtime_compat(source="streamvox.__init__")

from .assets.voice_bundle import AdapterMount, MountedAdapter, VoiceProfile, VoiceReference
from .backends.device import PrecisionPolicy
from .engine import TTSEngine
from .pipeline.telemetry import StreamTelemetry
from .variants import list_model_variants
from .version import __version__

__all__ = [
    "AdapterMount",
    "MountedAdapter",
    "PrecisionPolicy",
    "StreamTelemetry",
    "TTSEngine",
    "VoiceProfile",
    "VoiceReference",
    "__version__",
    "list_model_variants",
]
