"""按不可变提交与预期清单哈希下载模型快照，支持安全断点续传与法律文件保留。"""

from __future__ import annotations

import hashlib
import json
import os
import re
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
    if parsed.is_absolute() or ".." in parsed.parts or "\\" in raw_path or ":" in raw_path:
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

        total = sum(asset["size"] for asset in assets)
        completed = 0
        for index, asset in enumerate(assets):
            check_cancelled()
            target = snapshot / asset["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_file() and target.stat().st_size == asset["size"] and sha256_file(target) == asset["sha256"]:
                completed += asset["size"]
                report(completed, total, asset["path"], index + 1, len(assets))
                continue

            partial = target.with_name(target.name + ".part")
            offset = partial.stat().st_size if partial.exists() else 0
            if offset >= asset["size"]:
                offset = 0

            headers = {"Range": f"bytes={offset}-"} if offset else {}
            with session.get(
                endpoint,
                params={"Revision": revision, "FilePath": asset["path"]},
                headers=headers,
                stream=True,
                timeout=(15, 60),
            ) as stream:
                stream.raise_for_status()
                # 服务端不支持断点续传时从头覆盖写入，避免完整文件被误追加到旧分片之后。
                if offset and (
                    stream.status_code != 206
                    or not stream.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
                ):
                    offset = 0
                with partial.open("ab" if offset else "wb") as handle:
                    for chunk in stream.iter_content(chunk_size=1024 * 1024):
                        check_cancelled()
                        handle.write(chunk)
                        offset += len(chunk)
                        if offset > asset["size"]:
                            raise ValueError(f"下载文件超过清单大小：{asset['path']}")
                        report(completed + offset, total, asset["path"], index, len(assets))

            if offset != asset["size"] or sha256_file(partial) != asset["sha256"]:
                raise ValueError(f"下载文件校验失败：{asset['path']}")
            os.replace(partial, target)
            completed += asset["size"]
            report(completed, total, asset["path"], index + 1, len(assets))

        (snapshot / "manifest.json").write_bytes(manifest_bytes)
    return snapshot
