"""Run on the actual wheel host and Linux as well as simulated platform combinations."""

import builtins
import platform
from pathlib import Path
import sys

import pytest

from streamvox.assets import apple
from streamvox.assets.manifests import DEFAULT_MODELSCOPE_REPOS
from streamvox.backends.device import PrecisionPolicy, default_engine_precision


@pytest.mark.parametrize(
    ("system", "arch"),
    [("win32", "AMD64"), ("win32", "ARM64"), ("linux", "x86_64"), ("linux", "aarch64"), ("darwin", "x86_64")],
)
def test_existing_platforms_do_not_select_apple_or_require_mlx(monkeypatch, system, arch):
    native = apple.catalog()
    assert native
    original = builtins.__import__

    def no_mlx(name, *args, **kw):
        if name.split(".")[0] == "mlx":
            pytest.fail("Unexpected MLX import on a universal route")
        return original(name, *args, **kw)

    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: arch)
    monkeypatch.setattr(builtins, "__import__", no_mlx)
    assert apple.detect() is None
    for model in native.keys() | DEFAULT_MODELSCOPE_REPOS.keys():
        assert apple.choose(model, "auto", None, None) is None
    for device in ("auto", "gpu", "gpu:0"):
        assert default_engine_precision(device) is PrecisionPolicy.LOSSLESS


def test_universal_revisions_and_repositories_remain_distinct(monkeypatch):
    monkeypatch.setattr(apple, "detect", lambda: apple.Device("example", 32768, 24000, 22000, True))
    for model, repo in DEFAULT_MODELSCOPE_REPOS.items():
        assert not repo.endswith("-Apple")
        pin = apple.choose(model, "auto", None, None)
        if pin:
            assert pin["repository"] != repo
            assert apple.choose(model, "universal", None, None) is None
            assert apple.choose(model, "auto", "1" * 40, "f" * 64) is None
            assert apple.choose(model, "auto", pin["revision"], pin["manifest_sha256"]) == pin
            with pytest.raises(ValueError):
                apple.choose(model, "auto", pin["revision"], "f" * 64)


def test_non_apple_installation_never_needs_platform_modules():
    if sys.platform == "darwin":
        pytest.skip("Run on the Windows and Linux SDK test hosts")
    import subprocess

    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import streamvox
from streamvox.assets import apple
from streamvox.assets.manifests import DEFAULT_MODELSCOPE_REPOS
assert not apple.detect()
assert all(not apple.recommended(model) for model in DEFAULT_MODELSCOPE_REPOS)
for name in sys.modules:
    assert name.split('.')[0] != 'mlx', name
print(streamvox.__version__)
""",
        ],
        cwd=root,
        check=True,
        text=True,
        capture_output=True,
    )
    assert result.stdout.strip().endswith(apple.SDK_VERSION)
