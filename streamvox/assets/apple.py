"""Apple Silicon 的固定模型选择。只使用本 SDK 发行时登记的完整提交与清单。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import platform
import re
import sys

from ..version import SDK_VERSION
from .model_bundle import normalize_safe_relative_path


@dataclass(frozen=True)
class Device:
    name: str
    total_mib: int
    recommended_mib: int
    available_mib: int
    bfloat_simd: bool


def detect() -> Device | None:
    """避免在 Windows、Linux 或 Rosetta 下导入 MLX。余量不含当前 MLX 已用分配。"""
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return None
    try:
        import mlx.core as mx
        from ..hardware import _probe_ram_bytes
        from ..backends.apple.voxcpm_linear import supports_packed_weights

        if not mx.metal.is_available():
            return None
        data = mx.device_info()
        _, free = _probe_ram_bytes()
        # 保持安装选择稳定，已加载的权重只减少当前可用容量。
        working_set = int(data["max_recommended_working_set_size"])
        budget = max(0, working_set - mx.get_active_memory())
        return Device(
            data["device_name"],
            data["memory_size"] >> 20,
            working_set >> 20,
            min(budget, max(0, free)) >> 20,
            supports_packed_weights(),
        )
    except (KeyError, ImportError, OSError, RuntimeError):
        return None


@lru_cache(maxsize=1)
def catalog() -> dict[str, dict]:
    """返回随 SDK 发布的 Apple 权重目录，网络响应不能改写本地的版本策略。"""
    meta = json.loads(Path(__file__).with_name("apple-models.json").read_bytes())
    if meta["schema_version"] != 1:
        raise ValueError("不支持的 Apple 模型目录版本")
    models = {}
    for m in meta["models"]:
        key = m["model_id"]
        if (
            key in models
            or not re.fullmatch(r"[a-z0-9.-]+", key)
            or ".." in key
            or not re.fullmatch(r"[\w.-]+/[\w.-]+", m["repository"])
            or not re.fullmatch(r"[0-9a-f]{40}", m["revision"])
            or not re.fullmatch(r"[0-9a-f]{64}", m["manifest_sha256"])
        ):
            raise ValueError("Apple 模型目录包含无效条目")
        paths = set()
        for file in m["files"]:
            name = normalize_safe_relative_path(file["path"])
            if name in paths or file["size_bytes"] < 0 or not re.fullmatch(r"[0-9a-f]{64}", file["sha256"]):
                raise ValueError("无效的模型文件摘要或路径")
            paths.add(name)
        if not paths or sum(item["size_bytes"] for item in m["files"]) != m["size_bytes"]:
            raise ValueError("不完整的 Apple 模型资产")
        models[key] = m
    return models


def compatible(pin: dict) -> bool:
    """新格式和更高 SDK 版本不能用旧的加载器打开。"""
    if not isinstance(pin, dict) or pin.get("format") != "streamvox.apple.1":
        return False
    minimum = pin.get("min_sdk")
    if not isinstance(minimum, str) or not re.fullmatch(r"[0-9]{1,6}\.[0-9]{1,6}\.[0-9]{1,6}", minimum):
        return False
    return tuple(map(int, SDK_VERSION.split("."))) >= tuple(map(int, minimum.split(".")))


def validate_runtime(metadata: dict) -> None:
    """通过本地目录加载时也要核对格式、版本、架构和所需 Metal 特性。"""
    if not compatible(metadata) or metadata.get("arch") != "darwin-arm64":
        raise ValueError("Apple 模型格式或版本不匹配，请检查 SDK 和模型的兼容版本")
    gpu = detect()
    if gpu is None:
        raise ValueError("Apple Silicon 检查点需要原生 arm64 环境、MLX 和 Metal 设备")
    required = metadata.get("requires", [])
    supported = {"bfloat-simd"} if gpu.bfloat_simd else set()
    if not isinstance(required, list) or not all(isinstance(k, str) and k in supported for k in required):
        raise ValueError("当前 Metal 设备不支持模型需要的计算特性")


def recommended(model: str) -> dict | None:
    """选择通过验收、适配当前 GPU 和统一内存容量的固定版本。"""
    pin = catalog().get(model)
    if pin is None or not compatible(pin):
        return None
    gpu = detect()
    if gpu is None or gpu.total_mib < pin["min_memory_mib"] or gpu.recommended_mib < pin["min_working_mib"]:
        return None
    if set(pin["requires"]) - ({"bfloat-simd"} if gpu.bfloat_simd else set()):
        return None
    return pin


def choose(model: str, variant: str, revision: str | None, digest: str | None) -> dict | None:
    """显式通用提交不重定向，独立 Mac 提交只允许使用 SDK 内固定的清单。"""
    if variant in {"original", "realtime"}:
        from ..variants import select_id

        model = select_id(model, variant)
        variant = "apple" if variant == "realtime" else "auto"
    if variant not in {"auto", "universal", "apple"}:
        raise ValueError("variant 只能选择 auto、original、apple、realtime 或 universal")
    if variant == "universal":
        return None
    if revision is None and variant == "auto":
        return recommended(model)
    pin = catalog().get(model)
    if pin and (revision is None or revision == pin["revision"]):
        if not compatible(pin) or (digest is not None and digest != pin["manifest_sha256"]):
            raise ValueError("Apple 模型版本或摘要不匹配")
        return pin
    if variant == "apple":
        raise ValueError("未找到匹配的 Apple 检查点")
    return None
