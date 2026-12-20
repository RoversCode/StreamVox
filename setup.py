"""按原生库的目标系统和架构标记 StreamVox wheel。"""

from __future__ import annotations

import os
from pathlib import Path
import platform
import runpy
import struct
import sys

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py


ROOT = Path(__file__).resolve().parent


class StreamVoxBuildPy(build_py):
    def run(self) -> None:
        super().run()
        if sys.platform != "darwin":
            return
        # 隔离构建时只有 setuptools，不能导入 SDK 及其推理依赖。
        helpers = runpy.run_path(str(ROOT / "streamvox" / "native_assets.py"))
        cache = Path(os.environ.get("STREAMVOX_NATIVE_CACHE", ROOT / ".artifacts/native" / helpers["LLAMA_TAG"]))
        helpers["prepare_macos_assets"](cache, Path(self.build_lib) / "streamvox/bin", platform.machine())


class StreamVoxBdistWheel(bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        if (sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12)
                or struct.calcsize("P") != 8):
            raise RuntimeError("发行 wheel 必须使用 64 位 CPython 3.12 构建。")
        machine = platform.machine().lower()
        if sys.platform == "darwin" and machine in {"arm64", "x86_64"}:
            return "cp312", "none", f"macosx_15_0_{machine}"
        if sys.platform == "win32" and machine in {"amd64", "x86_64"}:
            return "cp312", "none", "win_amd64"
        raise RuntimeError(f"不支持的发行构建目标：{sys.platform} {machine}")


setup(cmdclass={"build_py": StreamVoxBuildPy, "bdist_wheel": StreamVoxBdistWheel})
