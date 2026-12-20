"""在 GitHub runner 内将同一提交的已审核 Windows 构建补入现有草稿。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory


def missing_files(root: Path, sha: str, release: dict, manifest: dict) -> list[Path]:
    """只准上传已在草稿清单登记的两个文件，不覆盖旧资产。"""
    version = manifest["version"]
    if (
        not release["draft"]
        or not re.fullmatch(r"\d+\.\d+\.\d+", version)
        or release["tag_name"] != f"v{version}"
        or release["target_commitish"] != sha
        or manifest["source_commit"] != sha
    ):
        raise ValueError("草稿、发行清单、源提交不一致或版本已经公开")
    expected = {item["path"]: item for item in manifest["artifacts"]}
    existing = {item["name"]: item for item in release["assets"]}
    pending = []
    for name in (f"streamvox-{version}-cp312-none-win_amd64.whl", f"streamvox-{version}.tar.gz"):
        path = root / name
        item = expected.get(name)
        if not item or path.is_symlink() or not path.is_file() or path.stat().st_size != item["size"]:
            raise ValueError(f"缺少文件或文件大小不符 {name}")
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"文件摘要不符 {name}")
        if name in existing:
            asset = existing[name]
            if (
                asset["state"] != "uploaded"
                or asset["size"] != item["size"]
                or asset["digest"] != "sha256:" + digest
            ):
                raise ValueError(f"线上已有同名文件且摘要或状态异常 {name}")
        else:
            pending.append(path)
    return pending


def main() -> None:
    run_id = os.environ["WINDOWS_RUN"]
    tag = os.environ["RELEASE_TAG"]
    if not re.fullmatch(r"[0-9]+", run_id) or not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError("请同时填写 Windows 构建编号与稳定版标签")
    repo = os.environ["GITHUB_REPOSITORY"]

    def api(path):
        return json.loads(subprocess.check_output(["gh", "api", f"repos/{repo}/{path}"]))

    run = api(f"actions/runs/{run_id}")
    if (
        run["conclusion"] != "success"
        or run["event"] != "workflow_dispatch"
        or run["path"] != ".github/workflows/build-streamvox-core.yml"
        or run["head_repository"]["full_name"] != repo
    ):
        raise ValueError("需要本仓库已成功的手动 Windows 构建")
    release_id = subprocess.check_output(
        ["gh", "release", "view", tag, "--json", "databaseId", "--jq", ".databaseId"], text=True
    ).strip()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        subprocess.run(["gh", "release", "download", tag, "--pattern", "release-metadata.json",
                        "--dir", temp], check=True)
        manifest = json.loads((root / "release-metadata.json").read_text(encoding="utf-8"))
        if tag != "v" + manifest["version"]:
            raise ValueError("目标标签与清单不一致")
        folder = root / "windows"
        subprocess.run(["gh", "run", "download", run_id, "--name", "streamvox-windows-sdk",
                        "--dir", str(folder)], check=True)

        def pending():
            return missing_files(folder, run["head_sha"], api(f"releases/{release_id}"), manifest)

        for path in pending():
            subprocess.run(["gh", "release", "upload", tag, str(path)], check=True)
        if pending():
            raise RuntimeError("草稿缺少已核验的文件")


if __name__ == "__main__":
    main()
