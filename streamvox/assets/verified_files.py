"""按文件身份复用已验证的模型摘要，供不同推理组件核对固定图的版本。"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import os
from pathlib import Path


def _identity(stat: os.stat_result) -> tuple[int, ...]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@dataclass
class _Verification:
    digest: str | None = None


@lru_cache(maxsize=1024)
def _entry(path: Path, identity: tuple[int, ...]) -> _Verification:
    return _Verification()


def checked_sha256(path: Path | str, *, use_cached: bool = False, check_cancelled: Callable[[],None] | None = None) -> str:
    """公开清单校验始终重读文件。同进程内加载专用图才可复用完整校验结果。"""
    path = Path(path).resolve(strict=True)
    identity = _identity(path.stat())
    entry = _entry(path, identity)
    if check_cancelled:
        check_cancelled()
    if use_cached and entry.digest is not None:
        return entry.digest
    with path.open("rb", buffering=0) as file:
        descriptor = getattr(file, "fileno", None)
        if descriptor is not None and _identity(os.fstat(descriptor())) != identity:
            raise OSError(f"校验前模型文件已变化 {path.name}")
        if check_cancelled is None and hasattr(file, "readinto"):
            digest = hashlib.file_digest(file, "sha256")
        else:
            digest = hashlib.sha256()
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                if check_cancelled:
                    check_cancelled()
                digest.update(chunk)
        if _identity(path.stat()) != identity or (
            descriptor is not None and _identity(os.fstat(descriptor())) != identity
        ):
            raise OSError(f"校验期间模型文件已变化 {path.name}")
        entry.digest = digest.hexdigest()
        return entry.digest


def cached_sha256(path: Path | str) -> str:
    return checked_sha256(path, use_cached=True)
