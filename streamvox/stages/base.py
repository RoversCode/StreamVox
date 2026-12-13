"""定义 Layer 2 推理阶段的通用适配器挂载协议与指纹工具。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Literal, Protocol, Sequence

AdapterFormat = Literal["gguf_lora", "onnx_adapter", "onnx_fixed_slot", "soft_embedding"]

try:
    # 合并后复用 Layer 5 的单一权威定义，确保跨层 isinstance 与指纹计算完全一致且零循环导入。
    from ..assets.voice_bundle import MountedAdapter as MountedAdapter
    from ..assets.voice_bundle import compute_adapter_fingerprint as compute_adapter_fingerprint
except ImportError:
    @dataclass(frozen=True, slots=True)
    class MountedAdapter:
        """描述挂载到单个逻辑推理阶段的已解析适配器。

        Args:
            adapter_id: 适配器或音色的业务标识。
            stage_id: 目标逻辑阶段标识（如 ``backbone``、``depth``、``locdit``）。
            format: 适配器底层载体格式。
            path: 本地适配器权重文件路径。
            sha256: 适配器权重文件的内容摘要，用于缓存隔离键计算。
            scale: 注入缩放系数，默认 1.0。
        """

        adapter_id: str
        stage_id: str
        format: AdapterFormat
        path: Path
        sha256: str
        scale: float = 1.0

        def __post_init__(self) -> None:
            """规范化路径并校验适配器基础元数据，提前拦断非法挂载项。"""
            if not isinstance(self.adapter_id, str) or not self.adapter_id.strip():
                raise ValueError("adapter_id 必须为非空字符串。")
            if not isinstance(self.stage_id, str) or not self.stage_id.strip():
                raise ValueError("stage_id 必须为非空字符串。")
            if not isinstance(self.sha256, str) or not self.sha256.strip():
                raise ValueError("sha256 必须为非空字符串。")
            if isinstance(self.scale, bool) or not isinstance(self.scale, (int, float)) or not math.isfinite(self.scale):
                raise ValueError("scale 必须为有限实数。")
            object.__setattr__(self, "path", Path(self.path))
            object.__setattr__(self, "scale", float(self.scale))

    def compute_adapter_fingerprint(mounts: Sequence[MountedAdapter]) -> str:
        """确定性计算当前激活适配器组合的内容指纹。

        Args:
            mounts: 当前阶段或模型激活的适配器序列。

        Returns:
            无激活适配器时固定返回 ``"base"``；否则返回规范化元组对应的 SHA256 十六进制摘要。
        """
        items: list[tuple[str, str, float]] = []
        for mount in mounts:
            quantized_scale = round(float(mount.scale), 4)
            # scale 为 0 时对线性层输出零增量，等价于未激活该适配器。
            if quantized_scale == 0.0:
                continue
            items.append((mount.stage_id, mount.sha256, quantized_scale))
        if not items:
            return "base"
        items.sort()
        digest = hashlib.sha256()
        for stage_id, sha256_hex, scale_q in items:
            digest.update(f"{stage_id}:{sha256_hex}:{scale_q:.4f};".encode("utf-8"))
        return digest.hexdigest()


class AdapterAwareStage(Protocol):
    """支持动态热切换 LoRA 适配器的推理阶段统一协议。"""

    stage_id: str

    @property
    def adapter_fingerprint(self) -> str:
        """返回当前已生效的适配器组合指纹，供 KV 前缀缓存键隔离使用。"""
        ...

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """挂载或热切换本阶段所需的适配器组合，不重载底座权重。"""
        ...

    def unmount_adapters(self) -> None:
        """卸载本阶段全部动态适配器并恢复纯底座执行路径。"""
        ...

    def close(self) -> None:
        """幂等释放本阶段持有的上下文、适配器引用与缓冲资源。"""
        ...
