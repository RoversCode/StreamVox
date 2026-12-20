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
