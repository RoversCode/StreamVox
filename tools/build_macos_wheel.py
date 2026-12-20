"""从本地已提交的 StreamVox 源码构建和审核当前 Mac 架构的独立 wheel。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from streamvox.build_matrix import PACKAGE_VERSION
from streamvox.native_assets import LLAMA_TAG, prepare_macos_assets, sha256_file
from streamvox.package_release import export_source_commit
from streamvox.release_audit import audit_macos_wheel


def build(root: Path, destination: Path, local_version: str = "") -> Path:
    """每次从 HEAD 导出新目录，重新检查原生库和实际安装内容。"""
    if sys.platform != "darwin" or sys.version_info[:2] != (3, 12) or sys.implementation.name != "cpython":
        raise RuntimeError("需要 macOS 和 CPython 3.12")
    if local_version and not re.fullmatch(r"[a-z0-9]+(?:\.[a-z0-9]+)*", local_version):
        raise ValueError("本地版本示例为 macos.1")
    arch = platform.machine().lower()
    suffix = f"+{local_version}" if local_version else ""
    version = PACKAGE_VERSION + suffix
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    cache = Path(os.environ.get("STREAMVOX_NATIVE_CACHE", root / ".artifacts/native" / LLAMA_TAG)).resolve()
    with TemporaryDirectory(prefix="streamvox-mac-") as tmp:
        stage = Path(tmp) / "source"
        stage.mkdir()
        export_source_commit(root, stage, commit)
        prepare_macos_assets(cache, stage / "streamvox/bin", arch)
        if suffix:
            (stage / "setup.cfg").write_text(f"[egg_info]\ntag_build = {suffix}\n", encoding="utf-8")
        out = Path(tmp) / "dist"
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(out)],
            cwd=stage, check=True, env={**os.environ, "STREAMVOX_NATIVE_CACHE": str(cache)},
        )
        wheel, = out.glob("*.whl")
        report = audit_macos_wheel(wheel, stage, arch=arch, version=version)
        report.update(commit=commit, arch=arch, version=version, wheel=wheel.name, sha256=sha256_file(wheel))
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / wheel.name
        with wheel.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
        target.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("dist/macos"))
    parser.add_argument("--local-version", default="", help="例如 macos.1，省略则使用项目版本")
    args = parser.parse_args()
    print(build(Path(__file__).resolve().parents[1], args.outdir.resolve(), args.local_version))


if __name__ == "__main__":
    main()
