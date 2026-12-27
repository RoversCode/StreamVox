"""集中维护内置模型名到默认远端下载仓库的映射表。"""

from __future__ import annotations

DEFAULT_MODELSCOPE_REPOS: dict[str, str] = {
    "zonos3-mini-gguf": "Zyphra/ZONOS3-Mini",
    "ming-3.0-tts-0.5b": "inclusionAI/Ming-3.0-tts-0.5B",
    "qwen3-tts-clone-0.6b-gguf": "ChengHee/qwen3-tts-clone-0.6b-gguf",
    "qwen3-tts-clone-1.7b-gguf": "ChengHee/qwen3-tts-clone-1.7b-gguf",
    "s2-pro-4b-gguf": "ChengHee/s2-pro-4b-gguf",
    "voxcpm2-gguf": "ChengHee/voxcpm2-gguf",
    "moss-tts-nano-onnx": "ChengHee/moss-tts-nano-onnx",
    "breeze-tts-2-gguf": "ChengHee/Breeze-TTS-2-GGUF",
}
