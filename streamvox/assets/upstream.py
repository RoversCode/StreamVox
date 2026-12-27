"""为只发布原始权重的上游仓库提供固定版本 ModelBundle 清单。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

from .manifests import DEFAULT_MODELSCOPE_REPOS
from .model_bundle import sha256_file

REVISIONS = {
    "zonos3-mini-gguf": "f2777cbb7080fccecd0dc9a926e690a4003f814e",
    "ming-3.0-tts-0.5b": "01e220e648302289bfcd7f57eded418f6549ea1e",
}

# 仓库相对路径 → (字节数, SHA256)。只下载推理所需的文件，不执行远端 Python。
FILES = {
    "zonos3-mini-gguf": {
        "gguf/backbone-ptq.gguf": (
            663_150_624,
            "66fceb6d73a8c30bde80249e4112bb308380ab7f3384fa11c8e4048115e4ceec",
        ),
        "gguf/spk-encoder.gguf": (
            45_385_728,
            "9539f340b70be246005403b9c254732e180e85e0b3c57fb1973f0d6bc6c59bdc",
        ),
        "gguf/steer.gguf": (204_960, "6e8e3f86e89a09801ce083b9286f43263ec696acfaff72e25aca537aa9efa90c"),
        "gguf/zac-keep2.gguf": (
            452_325_440,
            "834e5b70b88294afc3c702a478487e0664dcc6b574c16fc6167d72444aabeafd",
        ),
    },
    "ming-3.0-tts-0.5b": {
        "campplus.onnx": (28_303_423, "a6ac6a63997761ae2997373e2ee1c47040854b4b759ea41ec48e4e42df0f4d73"),
        "config.json": (4_754, "2fb0767361b3cd3f41dc9392709fc23fe5b40a39f19d70a38d04acabe991822c"),
        "model.safetensors": (
            2_959_055_504,
            "45c4d78d8ad6b1d942e3da86ba035fece02de569f7b2ca7e9d121dfaf18d674c",
        ),
        "tokenizer.json": (11_431_389, "87d54ca3b44ea2f822ba39a0a45cb1b61644bd6606d9d3536dea75367bffb06d"),
        "LICENSE": (1_067, "2872f1918dfc04fdeb7f5d66d8d1b773594c9375e7c8f7bda39780bb97ad4fba"),
    },
}


def checkpoint(model: str) -> dict:
    """提交号和文件摘要都随 SDK 固定，线上和离线产生逐字节相同的 manifest。"""
    files = [
        {"path": name if name == "LICENSE" else f"ckpt/{name}", "size_bytes": size, "sha256": digest}
        for name, (size, digest) in FILES[model].items()
    ]
    repository = DEFAULT_MODELSCOPE_REPOS[model]
    revision = REVISIONS[model]
    manifest = json.dumps(
        {
            "schema_version": 2,
            "model": model,
            "adapter": model,
            "sources": ["local", "modelscope"],
            "derived_from": {"repository": repository, "revision": revision},
            "compat_fingerprint": f"{model}:speaker-v1",
            "assets": [
                {"path": row["path"], "sha256": row["sha256"], "size": row["size_bytes"]}
                for row in files
                if row["path"].startswith("ckpt/")
            ],
        },
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    return {
        "repository": repository,
        "revision": revision,
        "files": files,
        "size_bytes": sum(row["size_bytes"] for row in files),
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(manifest).hexdigest(),
    }


def download_snapshot(
    pin: dict,
    cache_dir: Path,
    previous: Path,
    check_cancelled: Callable[[], None],
    report: Callable[[int, int, str, int, int], None],
) -> Path:
    """复用固定版本下载器的并发、断点续传和完整性校验，保留原仓库布局。"""
    from .apple_install import reuse
    from .pinned_download import _fetch, _parallel

    snapshot = cache_dir / pin["revision"] / pin["manifest_sha256"]
    if snapshot.parent.is_symlink() or snapshot.is_symlink():
        raise ValueError("下载缓存不能是符号链接")
    snapshot.mkdir(parents=True, exist_ok=True)
    endpoint = f"https://modelscope.cn/api/v1/models/{pin['repository']}/repo"
    assets = [
        {
            "path": item["path"].removeprefix("ckpt/"),
            "installed": item["path"],
            "size": item["size_bytes"],
            "sha256": item["sha256"],
        }
        for item in pin["files"]
    ]

    def get_file(session, asset, check, progress):
        check()
        target = snapshot / asset["path"]
        if target.is_symlink() or not target.resolve().is_relative_to(snapshot.resolve()):
            raise ValueError("下载路径越界")
        target.parent.mkdir(exist_ok=True, parents=True)
        if (
            target.is_file()
            and target.stat().st_size == asset["size"]
            and sha256_file(target) == asset["sha256"]
        ):
            return
        if not reuse(previous, {}, dict(asset, path=asset["installed"]), target, check):
            _fetch(session, endpoint, pin["revision"], asset, target, check, progress)

    _parallel(assets, get_file, check_cancelled, report)
    return snapshot
