"""Packaging checks for the optional Mac addon independent of the standard wheel."""

from pathlib import Path
from zipfile import ZipFile

import pytest


def _zip(path, entries):
    with ZipFile(path, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return path


def _example(tmp_path):
    root = tmp_path / "project"
    package = root / "streamvox/breeze_realtime"
    package.mkdir(parents=True)
    init = package / "__init__.py"
    init.write_bytes(b"pass\n")
    base = _zip(tmp_path / "studio.whl", {"streamvox/__init__.py": b"base"})
    code = {init.relative_to(root).as_posix(): init.read_bytes()}
    return root, base, code


def test_verify_extension_only_and_studio_unchanged(tmp_path):
    from tools.build_breeze_realtime_wheel import audit

    root, base, code = _example(tmp_path)
    before = base.read_bytes()
    wheel = _zip(
        tmp_path / "addon.whl", {**code, "streamvox_breeze_realtime-1.0.0.dist-info/METADATA": b"meta"}
    )
    audit(wheel, root, base)
    assert base.read_bytes() == before


@pytest.mark.parametrize(
    "extra",
    [
        {"streamvox/__init__.py": b"overwrite"},
        {"streamvox/breeze_realtime/runtime.py": b"not in source"},
        {"streamvox/breeze_realtime/ckpt.npy": b"weights"},
        {"streamvox_breeze_realtime-1.0.0.dist-info/licenses/copied.safetensors": b"weights"},
        {"other.package/code.py": b"extra"},
    ],
)
def test_rejects_unrelated_content(tmp_path, extra):
    from tools.build_breeze_realtime_wheel import audit

    root, base, code = _example(tmp_path)
    with pytest.raises(ValueError):
        audit(_zip(tmp_path / "addon.whl", {**code, **extra}), root, base)


def test_rejects_code_drift_and_existing_extension(tmp_path):
    from tools.build_breeze_realtime_wheel import audit

    root, base, code = _example(tmp_path)
    for contents in ({}, {next(iter(code)): b"modified bytes"}):
        with pytest.raises(ValueError):
            audit(_zip(tmp_path / "addon.whl", contents), root, base)
    with pytest.raises(ValueError):
        audit(_zip(tmp_path / "addon.whl", code), root, _zip(tmp_path / "overlap.whl", code))


def test_build_does_not_publish_over_an_existing_package(tmp_path):
    from tools.build_breeze_realtime_wheel import publish

    source = tmp_path / "source" / "test.whl"
    source.parent.mkdir()
    source.write_bytes(b"v1")
    out = tmp_path / "dist"
    result = publish(source, out)
    assert result == Path(out / source.name)
    source.write_bytes(b"v2")
    with pytest.raises(FileExistsError):
        publish(source, out)
    assert result.read_bytes() == b"v1"
