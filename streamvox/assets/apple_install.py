"""Apple 模型安装期间的文件复用与互斥，不依赖 MLX。"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
import ctypes
import os
from pathlib import Path
import shutil
import sys
import time

from .verified_files import checked_sha256


@contextmanager
def installation(directory: Path, check_cancelled):
    """同一模型的并发安装共享下载快照。进程退出后由系统释放锁。"""
    if sys.platform != "darwin":
        yield
        return
    import fcntl

    fd = os.open(directory / ".install.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        while True:
            check_cancelled()
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(0.1)
        yield
    finally:
        os.close(fd)


def shared_files(current: Path, assets):
    """只从 SDK 登记的同级目录寻找候选。名称可以不同，大小和摘要必须相同。"""
    from .apple import catalog

    wanted = {(row["size"], row["sha256"]) for row in assets if row["path"].startswith("ckpt/")}
    sources = defaultdict(list)
    for model, entry in catalog().items():
        directory = current.parent / model
        if directory == current or directory.is_symlink() or not directory.is_dir():
            continue
        for row in entry["files"]:
            key = (row["size_bytes"], row["sha256"])
            if key in wanted and row["path"].startswith("ckpt/"):
                sources[key].append((directory, row["path"]))
    return sources


def _private_copy(source: Path, target: Path):
    """APFS 上写时复制，删除或覆盖任一模型都不改变另一份的内容。"""
    if sys.platform == "darwin":
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
        clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
        clonefile.restype = ctypes.c_int
        if clonefile(os.fsencode(source), os.fsencode(target), 1) == 0:  # CLONE_NOFOLLOW
            return
    with source.open("rb") as reader, target.open("xb") as writer:
        shutil.copyfileobj(reader, writer, length=1024 * 1024)


def reuse(current, others, asset, target, check_cancelled):
    """实际校验已有权重。旧文件正在切换或已损坏时继续从固定提交下载。"""
    size, sha256 = asset["size"], asset["sha256"]
    candidates = [(current, asset["path"]), *others.get((size, sha256), ())]
    for directory, name in candidates:
        check_cancelled()
        old = directory / name
        try:
            if (
                directory.is_symlink()
                or old.is_symlink()
                or not old.is_file()
                or not old.resolve().is_relative_to(directory.resolve())
                or old.stat().st_size != size
            ):
                continue
            if checked_sha256(old, check_cancelled=check_cancelled) != sha256:
                continue
            target.unlink(missing_ok=True)
            _private_copy(old, target)
            if not target.is_symlink() and checked_sha256(target, check_cancelled=check_cancelled) == sha256:
                return True
            target.unlink()
        except FileNotFoundError:
            continue
    return False


def preserve_local_files(current: Path, stage: Path, check_cancelled):
    """只迁移目标端的非模型文件。新旧模型各自独立，不克隆源端的用户数据。"""
    from ..variants import manifest_id
    from .model_bundle import load_local_manifest, normalize_safe_relative_path
    from .pinned_download import LEGAL_ASSET_NAMES

    if current.is_symlink():
        raise ValueError("不能替换链接目录")
    if not current.exists():
        return
    if not current.is_dir():
        raise ValueError("本地模型路径不是目录")
    owned = {"manifest.json"}
    manifest = current / "manifest.json"
    if manifest.is_symlink():
        raise ValueError("旧版清单不能是符号链接")
    if manifest.is_file():
        old = load_local_manifest(current)
        if manifest_id(old) != current.name:
            raise ValueError("本地清单与安装目标不匹配，请检查模型目录")
        for asset in old.get("assets", []):
            name = normalize_safe_relative_path(asset["path"])
            if name.startswith("ckpt/"):
                owned.add(name)

    for path in current.rglob("*"):
        check_cancelled()
        if path.is_symlink():
            raise ValueError("已有模型目录包含符号链接，请手动检查")
        rel = path.relative_to(current)
        name = rel.as_posix()
        new = stage / rel
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"无法安全迁移特殊文件 {name}")
        if name in owned or (
            path.name.upper() in LEGAL_ASSET_NAMES and (len(rel.parts) == 1 or rel.parts[0] == "third_party")
        ):
            continue
        if new.is_file() and name.startswith("ckpt/"):
            # 缺少旧清单的残缺安装也可以按固定版本修复。
            continue
        if new.exists():
            raise ValueError(f"已有用户文件与模型文件同名 {name}")
        new.parent.mkdir(parents=True, exist_ok=True)
        # 在同一文件系统交换目录。硬链接保留文件属性以及切换前已打开文件的写入。
        os.link(path, new, follow_symlinks=False)


def swap_directories(stage: Path, current: Path) -> bool:
    """APFS 的目录交换可使并发读取者始终看到一个完整版本。"""
    if sys.platform != "darwin" or not current.is_dir():
        return False
    import errno

    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(os.fsencode(stage), os.fsencode(current), 2) == 0:  # RENAME_SWAP
        return True
    error = ctypes.get_errno()
    if error in (errno.ENOTSUP, errno.ENOSYS, errno.EINVAL):
        return False
    raise OSError(error, os.strerror(error), str(current))
