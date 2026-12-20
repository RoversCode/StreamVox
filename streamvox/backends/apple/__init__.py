"""Apple Silicon 的默认推理实现。普通 CPU / CUDA 引擎不导入 MLX。"""

from __future__ import annotations


def require_metal():
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise RuntimeError("apple_mixed 需要 MLX，请在原生 arm64 环境中安装 macOS 版 StreamVox") from exc
    if not mx.metal.is_available():
        raise RuntimeError("apple_mixed 需要可用的 Metal 设备")
    return mx


def check_no_adapters(mounts) -> None:
    if mounts:
        raise ValueError("apple_mixed 不支持此模型的 LoRA，请用 precision='lossless' 加载适配器")
