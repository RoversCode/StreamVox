"""集中注册 StreamVox 内置的 8 个五层架构模型家族。"""

from __future__ import annotations

from .breeze import BreezeTTS2GGUFFamily
from .ming import MingTTSFamily
from .moss_tts_nano import MossTTSNanoFamily
from .qwen3 import Qwen3TTSClone06BFamily, Qwen3TTSClone17BFamily
from .registry import FamilyRegistry, default_registry
from .s2_pro import S2Pro4BGGUFFamily
from .voxcpm2 import VoxCPM2Family
from .zonos3 import Zonos3MiniFamily


def register_builtin_families(registry: FamilyRegistry | None = None) -> FamilyRegistry:
    """将全部 8 个内置模型家族幂等注册到目标注册表。

    Args:
        registry: 目标模型家族注册表；为空时注册到进程共享的 ``default_registry``。

    Returns:
        完成内置家族注册后的 ``FamilyRegistry`` 实例。
    """
    target = default_registry if registry is None else registry
    builtin_families = (
        Qwen3TTSClone06BFamily(),
        Qwen3TTSClone17BFamily(),
        S2Pro4BGGUFFamily(),
        BreezeTTS2GGUFFamily(),
        VoxCPM2Family(),
        MossTTSNanoFamily(),
        Zonos3MiniFamily(),
        MingTTSFamily(),
    )
    for family in builtin_families:
        if family.model_name not in target:
            target.register(family)
    return target


__all__ = ["register_builtin_families"]
