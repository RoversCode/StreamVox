"""按不可变提交与预期清单哈希下载模型快照，支持安全断点续传与法律文件保留。"""

from __future__ import annotations

import hashlib
import json
import os
import re
from uuid import uuid4
import time
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import requests

from .model_bundle import (
    OPTIONAL_RUNTIME_ASSET_ROLES,
    extract_asset_role,
    is_runtime_manifest_asset,
    sha256_file,
)

# 模型独立许可可能与源码许可并存，固定版本下载必须一并保留并核对提交哈希。
LEGAL_ASSET_NAMES: frozenset[str] = frozenset({
    "LICENSE", "LICENSE.MD", "LICENSE.TXT",
    "MODEL_LICENSE", "MODEL_LICENSE.MD", "MODEL_LICENSE.TXT",
    "NOTICE", "NOTICE.MD", "NOTICE.TXT",
    "COPYING", "COPYING.TXT",
})


def _assert_safe_remote_path(raw_path: str, *, label: str) -> PurePosixPath:
    """拒绝远端路径中的绝对路径、父级穿越与非 POSIX 分隔符。"""
    parsed = PurePosixPath(raw_path)
    if not parsed.parts or raw_path != parsed.as_posix() or parsed.is_absolute() or ".." in parsed.parts or "\\" in raw_path or ":" in raw_path:
        raise ValueError(f"{label}路径越界：{raw_path}")
    return parsed


def download_pinned_snapshot(
    *,
    repository: str,
    revision: str,
    expected_manifest_sha256: str,
    cache_dir: Path,
    report: Callable[[int, int, str, int, int], None],
    check_cancelled: Callable[[], None],
    previous_dir: Path | None = None,
    pinned_files: list[dict] | None = None,
) -> Path:
    """下载指定不可变提交中的模型运行资产及许可文件。

    Args:
        repository: ModelScope 仓库全名。
        revision: 完整的 40 位十六进制 Git 提交哈希。
        expected_manifest_sha256: 预先登记的原始远端 `manifest.json` 的 64 位 SHA256。
        cache_dir: 跨重启保留的持久下载缓存根目录。
        report: 进度回调，参数为 `(completed_bytes, total_bytes, current_file, completed_count, total_count)`。
        check_cancelled: 取消边界检查回调，用户取消时应抛出异常。

    Returns:
        返回已校验完毕的固定版本快照目录路径。

    Raises:
        ValueError: 提交哈希非法、清单哈希不匹配、路径越界或下载内容校验失败。
    """
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("revision 必须是完整的不可变提交哈希")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_manifest_sha256):
        raise ValueError("expected_manifest_sha256 必须是有效 SHA256")

    snapshot = Path(cache_dir) / revision / expected_manifest_sha256
    if snapshot.parent.is_symlink() or snapshot.is_symlink() or not snapshot.resolve().is_relative_to(Path(cache_dir).resolve()):
        raise ValueError("下载缓存目录越界")
    snapshot.mkdir(parents=True, exist_ok=True)
    endpoint = f"https://modelscope.cn/api/v1/models/{repository}/repo"
    check_cancelled()

    with requests.Session() as session:
        response = session.get(
            endpoint,
            params={"Revision": revision, "FilePath": "manifest.json"},
            timeout=(15, 60),
        )
        response.raise_for_status()
        manifest_bytes = response.content
        if hashlib.sha256(manifest_bytes).hexdigest() != expected_manifest_sha256:
            raise ValueError("固定版本的 manifest.json 与产品目录哈希不匹配")

        manifest = json.loads(manifest_bytes)
        files_resp = session.get(
            endpoint + "/files",
            params={"Revision": revision, "Recursive": "True"},
            timeout=(15, 60),
        )
        files_resp.raise_for_status()
        remote_files = {
            item["Path"]: item
            for item in files_resp.json()["Data"]["Files"]
            if item["Type"] == "blob"
        }

        assets: list[dict[str, Any]] = []
        for asset in manifest.get("assets", []):
            raw_asset_path = asset["path"]
            parsed = _assert_safe_remote_path(raw_asset_path, label="模型清单")
            if not is_runtime_manifest_asset(asset):
                continue
            remote = remote_files.get(str(parsed))
            if remote is None:
                # 与 ModelBundle v2 一致：可选加速变体未包含在该提交中时放行跳过。
                if extract_asset_role(asset) in OPTIONAL_RUNTIME_ASSET_ROLES:
                    continue
                raise ValueError(f"固定提交中的文件与清单不一致：{parsed}")
            if remote["Sha256"] != asset["sha256"]:
                raise ValueError(f"固定提交中的文件与清单不一致：{parsed}")
            assets.append({"path": str(parsed), "sha256": asset["sha256"], "size": int(remote["Size"])})

        if not assets:
            raise ValueError("固定版本清单没有运行期资产")

        # 法律文件不参与启动校验，但分发模型时必须保留同一提交中的许可与署名文本。
        for remote_path, remote in sorted(remote_files.items()):
            parsed = PurePosixPath(remote_path)
            if parsed.name.upper() not in LEGAL_ASSET_NAMES:
                continue
            _assert_safe_remote_path(remote_path, label="模型许可文件")
            digest = remote.get("Sha256", "")
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"固定提交中的许可文件缺少有效哈希：{remote_path}")
            assets.append({"path": str(parsed), "sha256": digest, "size": int(remote["Size"])})

        if pinned_files is not None:
            pinned = {item["path"]:(item["size_bytes"], item["sha256"]) for item in pinned_files}
            listed = {item["path"]:(item["size"], item["sha256"]) for item in assets}
            if len(listed) != len(assets) or pinned != listed:
                raise ValueError("远程提交和 SDK 固定资产目录不匹配")
        total = sum(asset["size"] for asset in assets)
        from .apple_install import reuse, shared_files
        others = shared_files(previous_dir, assets) if pinned_files and previous_dir else {}
        def get_file(stream, asset, check, progress):
            check()
            target = snapshot / asset["path"]
            if target.is_symlink() or not target.resolve().is_relative_to(snapshot.resolve()):
                raise ValueError("下载目标解析至缓存目录外部")
            target.parent.mkdir(parents=True, exist_ok=True)
            if (target.is_file() and target.stat().st_size == asset["size"]
                    and sha256_file(target) == asset["sha256"]):
                return
            if previous_dir is not None and reuse(previous_dir, others, asset, target, check):
                return
            _fetch(stream, endpoint, revision, asset, target, check, progress)

        if pinned_files and total > 1024**2 and len(assets) > 1:
            _parallel(assets, get_file, check_cancelled, report)
        else:
            completed = 0
            for index, asset in enumerate(assets):
                get_file(session, asset, check_cancelled, lambda n: report(
                    completed + n, total, asset["path"], index, len(assets),
                ))
                completed += asset["size"]
                report(completed, total, asset["path"], index + 1, len(assets))

        manifest_file = snapshot / "manifest.json"
        if manifest_file.is_symlink():
            raise ValueError("下载缓存不允许链接清单")
        temporary = manifest_file.with_name(f".manifest-{uuid4().hex}")
        try:
            with temporary.open("xb") as handle:
                handle.write(manifest_bytes)
            os.replace(temporary, manifest_file)
        finally:
            temporary.unlink(missing_ok=True)
    return snapshot


def _parallel(assets, get_file, check_cancelled, report):
    """分配给三个独立会话，进度与错误只在调用方线程交付。"""
    from concurrent.futures import ThreadPoolExecutor
    from queue import Empty, SimpleQueue
    from threading import Event

    total = sum(asset["size"] for asset in assets)
    abort = Event()
    pending, changes = SimpleQueue(), SimpleQueue()
    for asset in sorted(assets, key=lambda a: -a["size"]):
        pending.put(asset)

    def check():
        if abort.is_set():
            raise InterruptedError("其它文件已终止下载")
        check_cancelled()

    def worker():
        try:
            with requests.Session() as session:
                while True:
                    check()
                    try:
                        asset = pending.get_nowait()
                    except Empty:
                        return
                    get_file(session, asset, check, lambda n: changes.put((asset, n, False)))
                    changes.put((asset, asset["size"], True))
        except BaseException as exc:
            changes.put(exc)

    received = {}
    done = completed = 0
    with ThreadPoolExecutor(max_workers=3, thread_name_prefix="svx-checkpoint") as pool:
        try:
            for _ in range(3):
                pool.submit(worker)
            while done < len(assets):
                check_cancelled()
                change = changes.get()
                if isinstance(change, BaseException):
                    raise change
                asset, count, final = change
                name = asset["path"]
                before = received.get(name, 0)
                received[name] = max(before, count)
                completed += received[name] - before
                done += int(final)
                report(completed, total, name, done, len(assets))
        finally:
            abort.set()


def _fetch(session, endpoint, revision, asset, target, check_cancelled, progress):
    """按字节偏移续传，网络中断或摘要不符时分别重试，不能向损坏前缀继续追加。"""
    partial = target.with_name(target.name+".part")
    if partial.is_symlink() or (partial.exists() and partial.stat().st_nlink > 1):
        raise ValueError("不安全的临时模型文件")
    for attempt in range(4):
        check_cancelled()
        offset = partial.stat().st_size if partial.exists() else 0
        if offset >= asset["size"]:
            if offset == asset["size"] and partial.exists() and sha256_file(partial) == asset["sha256"]:
                os.replace(partial,target)
                return
            offset = 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with session.get(
                endpoint, params={"Revision": revision, "FilePath": asset["path"]},
                headers=headers, stream=True, timeout=(15,90),
            ) as stream:
                stream.raise_for_status()
                if stream.status_code == 206 and not stream.headers.get("Content-Range","").startswith(f"bytes {offset}-"):
                    raise ValueError("无效的断点续传范围")
                if stream.status_code != 206:
                    offset = 0
                with partial.open("ab" if offset else "wb") as handle:
                    for chunk in stream.iter_content(chunk_size=1024*1024):
                        check_cancelled()
                        offset += len(chunk)
                        if offset > asset["size"]:
                            raise ValueError(f"下载文件超过清单大小：{asset['path']}")
                        handle.write(chunk)
                        progress(offset)
            if offset == asset["size"] and sha256_file(partial) == asset["sha256"]:
                os.replace(partial, target)
                return
            if offset == asset["size"]:
                partial.unlink()
            if attempt == 3:
                raise ValueError(f"下载文件校验失败：{asset['path']}")
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", None)
            if attempt == 3 or (status is not None and status < 500 and status not in {408,429}):
                raise
        for _ in range(5 * 2**attempt):
            check_cancelled()
            time.sleep(.1)
