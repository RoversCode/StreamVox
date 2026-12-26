"""Build the opt-in Mac wheel without repacking the SDK, weights, or local voices."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

_PACKAGE = Path("streamvox/breeze_realtime")
_VERSION = "1.0.0"
_STANDARD = "streamvox-3.1.2-cp312-none-macosx_15_0_arm64.whl"
_METADATA = f"streamvox_breeze_realtime-{_VERSION}.dist-info"
_PROJECT = f"""[build-system]
requires = ["setuptools>=77", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "streamvox-breeze-realtime"
version = "{_VERSION}"
readme = "README.md"
description = "Opt-in Breeze TTS 2 realtime MLX inference for StreamVox 3.1.2 on Apple Silicon"
requires-python = "==3.12.*"
dependencies = ["streamvox==3.1.2", "mlx==0.33.0"]
license = "Apache-2.0"
license-files = ["LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md", "third_party/licenses/*.txt"]

[project.scripts]
breeze-realtime = "streamvox.breeze_realtime.__main__:main"

[tool.setuptools]
packages = ["streamvox.breeze_realtime"]
"""


def audit(wheel: Path, root: Path, standard: Path) -> None:
    expected = {p.relative_to(root).as_posix(): p for p in (root / _PACKAGE).glob("*.py")}
    if not expected:
        raise ValueError("Missing realtime package")
    with ZipFile(standard) as base, ZipFile(wheel) as archive:
        files = set(archive.namelist())
        if len(files) != len(archive.namelist()) or files.intersection(base.namelist()):
            raise ValueError("Duplicate wheel entries or overlap with the installed SDK")
        if not expected.keys() <= files or any(
            archive.read(k) != p.read_bytes() for k, p in expected.items()
        ):
            raise ValueError("The realtime wheel does not match the source tree")
        for name in files - expected.keys():
            path = PurePosixPath(name)
            if (
                ".." in path.parts
                or not path.is_relative_to(_METADATA)
                or path.suffix not in ("", ".txt", ".md")
            ):
                raise ValueError(f"Unexpected package file {name}")


def publish(wheel: Path, destination: Path) -> Path:
    """Link a finished file into the destination without overwriting any previous package."""
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / wheel.name
    with TemporaryDirectory(dir=destination) as tmp:
        stage = Path(tmp) / wheel.name
        shutil.copyfile(wheel, stage)
        os.link(stage, target)
    return target


def build(root: Path, destination: Path, standard: Path) -> Path:
    if (sys.platform, platform.machine(), sys.implementation.name, sys.version_info[:2]) != (
        "darwin",
        "arm64",
        "cpython",
        (3, 12),
    ):
        raise RuntimeError("This extension requires Apple Silicon and CPython 3.12")
    if standard.name != _STANDARD or not standard.is_file():
        raise ValueError(f"Use the 3.1.2 Mac SDK wheel {_STANDARD}")
    with TemporaryDirectory(prefix="streamvox-realtime-") as tmp:
        stage = Path(tmp)
        (stage / _PACKAGE).mkdir(parents=True)
        for file in (root / _PACKAGE).glob("*.py"):
            shutil.copyfile(file, stage / _PACKAGE / file.name)
        for name in ("LICENSE", "NOTICE", "THIRD_PARTY_NOTICES.md"):
            shutil.copyfile(root / name, stage / name)
        shutil.copytree(root / "third_party/licenses", stage / "third_party/licenses")
        shutil.copyfile(root / "docs/models/breeze-tts-2-realtime.md", stage / "README.md")
        (stage / "pyproject.toml").write_text(_PROJECT, encoding="utf-8")
        (stage / "setup.cfg").write_text(
            "[bdist_wheel]\nplat_name = macosx_15_0_arm64\npython_tag = cp312\n", encoding="utf-8"
        )
        subprocess.run(
            [sys.executable, "-m", "build", "--wheel", "--no-isolation"],
            cwd=stage,
            env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
            check=True,
        )
        (wheel,) = (stage / "dist").glob("*.whl")
        audit(wheel, root, standard)
        return publish(wheel, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-wheel", type=Path, default=Path("dist/3.1.2") / _STANDARD)
    parser.add_argument("--outdir", type=Path, default=Path("dist/breeze-realtime-macos"))
    args = parser.parse_args()
    wheel = build(Path(__file__).resolve().parents[1], args.outdir.resolve(), args.base_wheel.resolve())
    print(hashlib.sha256(wheel.read_bytes()).hexdigest(), wheel)


if __name__ == "__main__":
    main()
