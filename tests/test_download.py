from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest

from streamvox.assets import download


def test_variant_download_help_runs_once_and_explains_realtime() -> None:
    result = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "streamvox.assets.download", "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    assert result.returncode == 0, result.stderr
    help_text = " ".join(result.stdout.split())
    assert "--variant" in help_text and "realtime" in help_text and "Apple Silicon" in help_text


def test_package_still_exports_the_download_api() -> None:
    import streamvox.assets as assets

    for name in (
        "DownloadCancelled", "DownloadProgress", "DownloadResult", "ProgressCallback",
        "download_model", "modelscope_safe_name",
    ):
        assert name in assets.__all__ and name in dir(assets)
        assert getattr(assets, name) is getattr(download, name)


def _write_fake_snapshot(root: Path, *, model: str, payload: bytes) -> Path:
    snapshot = root / "snapshot"
    asset = snapshot / "ckpt" / "weights.bin"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(payload)
    manifest = {
        "model": model,
        "sources": ["local"],
        "assets": [
            {
                "path": "ckpt/weights.bin",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        ],
    }
    (snapshot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return snapshot


def test_download_model_reports_stages_and_atomically_publishes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = "fake-model"
    snapshot = _write_fake_snapshot(tmp_path / "remote", model=model, payload=b"weights")
    monkeypatch.setitem(download.DEFAULT_MODELSCOPE_REPOS, model, "fake/repo")
    monkeypatch.setattr(download, "_resolve_modelscope_snapshot_download", lambda: lambda **_: snapshot)

    events: list[download.DownloadProgress] = []
    result = download.download_model(
        model=model,
        target=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        progress_callback=events.append,
    )

    assert result.target_dir == (tmp_path / "models" / model).resolve()
    assert result.downloaded_files == [result.target_dir / "ckpt" / "weights.bin"]
    assert result.downloaded_files[0].read_bytes() == b"weights"
    assert [event.phase for event in events] == ["download", "copy", "copy", "verify", "publish", "complete"]
    assert events[1].fraction is not None
    assert events[-1].fraction == 1.0
    assert (tmp_path / "cache" / download.modelscope_safe_name(model)).exists()


def test_download_model_cancellation_keeps_existing_bundle_and_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = "fake-model"
    snapshot = _write_fake_snapshot(tmp_path / "remote", model=model, payload=b"new")
    monkeypatch.setitem(download.DEFAULT_MODELSCOPE_REPOS, model, "fake/repo")
    monkeypatch.setattr(download, "_resolve_modelscope_snapshot_download", lambda: lambda **_: snapshot)

    target_dir = tmp_path / "models" / model
    old_asset = target_dir / "ckpt" / "weights.bin"
    old_asset.parent.mkdir(parents=True)
    old_asset.write_bytes(b"old")

    cancel_event = Event()

    def cancel_after_copy(progress: download.DownloadProgress) -> None:
        if progress.phase == "copy":
            cancel_event.set()

    with pytest.raises(download.DownloadCancelled):
        download.download_model(
            model=model,
            target=tmp_path / "models",
            cache_dir=tmp_path / "cache",
            progress_callback=cancel_after_copy,
            cancel_event=cancel_event,
        )

    assert old_asset.read_bytes() == b"old"
    assert (tmp_path / "cache" / download.modelscope_safe_name(model)).exists()
    assert not list((tmp_path / "models").glob(f".{download.modelscope_safe_name(model)}.publish-*"))


def test_verify_sha256_reads_file_in_chunks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload_path = tmp_path / "large.bin"
    payload = b"0123456789" * 300_000
    payload_path.write_bytes(payload)

    class ChunkReader:
        def __init__(self, handle):
            self.handle = handle
            self.read_sizes: list[int] = []

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            self.handle.close()

        def read(self, size: int = -1):
            self.read_sizes.append(size)
            return self.handle.read(size)

    reader: ChunkReader | None = None
    original_open = Path.open

    def open_wrapper(path: Path, *args, **kwargs):
        nonlocal reader
        handle = original_open(path, *args, **kwargs)
        reader = ChunkReader(handle)
        return reader

    monkeypatch.setattr(Path, "open", open_wrapper)
    download._verify_sha256(payload_path, hashlib.sha256(payload).hexdigest())
    assert reader is not None
    assert 1024 * 1024 in reader.read_sizes


def test_windows_stat_and_handle_may_report_different_ctime(tmp_path, monkeypatch):
    """CPython 3.12 can return creation time by path and change time by handle."""
    from types import SimpleNamespace

    from streamvox.assets import verified_files

    file = tmp_path / "weights.bin"
    file.write_bytes(b"data")
    status = file.stat()

    def descriptor(*, inode_offset=0, change=0):
        return SimpleNamespace(
            st_dev=status.st_dev,
            st_ino=status.st_ino + inode_offset,
            st_size=status.st_size,
            st_mtime_ns=status.st_mtime_ns,
            st_birthtime_ns=getattr(status, "st_birthtime_ns", None),
            st_ctime_ns=status.st_ctime_ns + 1000 + change,
        )

    platform = SimpleNamespace(name="nt", fstat=lambda fd: descriptor())
    monkeypatch.setattr(verified_files, "os", platform)
    assert verified_files.checked_sha256(file) == hashlib.sha256(b"data").hexdigest()
    platform.fstat = lambda fd: descriptor(inode_offset=1)
    with pytest.raises(OSError, match="校验前"):
        verified_files.checked_sha256(file)
    observations = iter([descriptor(), descriptor(change=1)])
    platform.fstat = lambda fd: next(observations)
    with pytest.raises(OSError, match="校验期间"):
        verified_files.checked_sha256(file)
    platform.name = "posix"
    platform.fstat = lambda fd: descriptor()
    with pytest.raises(OSError, match="校验前"):
        verified_files.checked_sha256(file)
