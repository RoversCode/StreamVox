"""在 Apple Silicon 上合并同一 Git 提交的 Windows 和 macOS 发行包并验证。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import subprocess
from tempfile import TemporaryDirectory

from streamvox.build_matrix import PACKAGE_VERSION, find_target
from streamvox.package_release import export_source_commit
from streamvox.release_artifacts import verify_release_artifacts, write_release_artifacts
from streamvox.release_audit import audit_sdist, audit_wheel
from tools.build_macos_wheel import build


def assemble(root: Path, windows: Path, outdir: Path) -> None:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("请在 Apple Silicon 原生 Python 上组合发行包")
    if outdir.exists():
        raise FileExistsError(f"请指定全新的发行目录 {outdir}")
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    verify_release_artifacts(windows, PACKAGE_VERSION, sha)
    target = find_target("windows", "3.12")
    outdir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=outdir.parent) as temp:
        source = Path(temp) / "source"
        source.mkdir()
        expected = export_source_commit(root, source, sha)
        metadata = json.loads((windows / "release-metadata.json").read_text(encoding="utf-8"))
        if metadata["source_files"] != expected:
            raise ValueError("Windows 发行包与当前提交的源码摘要不一致")
        stage = Path(temp) / "release"
        stage.mkdir()
        wheel, sdist = stage / target.wheel_filename, stage / target.sdist_filename
        for path in (wheel, sdist):
            shutil.copyfile(windows / path.name, path)
        audit_wheel(wheel, source)
        audit_sdist(sdist, source)
        arm = build(root, Path(temp) / "mac")
        info = json.loads(arm.with_suffix(".json").read_text(encoding="utf-8"))
        if info["commit"] != sha or info["arch"] != "arm64":
            raise ValueError("macOS 构建来源发生变化")
        arm.rename(stage / arm.name)
        write_release_artifacts(stage, PACKAGE_VERSION, sha, expected)
        verify_release_artifacts(stage, PACKAGE_VERSION, sha)
        stage.rename(outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", required=True, type=Path)
    parser.add_argument("--outdir", required=True, type=Path)
    args = parser.parse_args()
    assemble(Path(__file__).resolve().parents[1], args.windows.resolve(), args.outdir.resolve())


if __name__ == "__main__":
    main()
