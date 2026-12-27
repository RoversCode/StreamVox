"""无需联网就能验证两套原始权重的安装和恢复路径。"""

from __future__ import annotations

import threading
from hashlib import sha256

import pytest

from streamvox import list_model_variants
from streamvox.assets import download
from streamvox.assets.model_bundle import validate_local_bundle

ZONOS = "zonos3-mini-gguf"
MING = "ming-3.0-tts-0.5b"


@pytest.mark.parametrize(
    ("name", "model", "files"),
    [
        (
            "ZONOS3",
            ZONOS,
            {"gguf/backbone-ptq.gguf", "gguf/spk-encoder.gguf", "gguf/zac-keep2.gguf", "gguf/steer.gguf"},
        ),
        ("Ming-3.0-TTS", MING, {"model.safetensors", "config.json", "tokenizer.json", "campplus.onnx"}),
    ],
)
def test_upstream_checkout_is_pinned_and_selectable(name, model, files):
    assert list_model_variants(name) == {"original": model}
    from streamvox.assets.upstream import checkpoint

    pin = checkpoint(model)
    assert len(pin["revision"]) == 40
    assert sha256(pin["manifest"]).hexdigest() == pin["manifest_sha256"]
    assert {row["path"][5:] for row in pin["files"] if row["path"].startswith("ckpt/")} == files
    assert all(row["size_bytes"] > 0 and len(row["sha256"]) == 64 for row in pin["files"])


@pytest.fixture
def tiny_checkpoint(tmp_path, monkeypatch):
    from streamvox.assets import upstream

    source = tmp_path / "original"
    contents = {"gguf/one.gguf": b"weights", "meta.json": b"{}", "LICENSE": b"rights"}
    for name, data in contents.items():
        path = source / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    (source / "not_needed.bin").write_bytes(b"unused")
    monkeypatch.setitem(
        upstream.FILES,
        ZONOS,
        {name: (len(data), sha256(data).hexdigest()) for name, data in contents.items()},
    )
    return source, tmp_path / "models", contents


def test_import_official_layout_and_reject_damaged_repair(tiny_checkpoint):
    source, target, _ = tiny_checkpoint
    result = download.download_model("ZONOS3", local_snapshot=source, target=target)
    assert result.target_dir == target / ZONOS
    assert len(result.downloaded_files) == 2
    bundle = validate_local_bundle(target / ZONOS, ZONOS)
    assert set(bundle.asset_paths) == set(result.downloaded_files)
    assert (target / ZONOS / "LICENSE").read_bytes() == b"rights"
    assert not (target / ZONOS / "not_needed.bin").exists()
    assert not (source / "manifest.json").exists()
    (source / "meta.json").write_bytes(b"xx")
    assert (target / ZONOS / "ckpt/meta.json").read_bytes() == b"{}"
    (target / ZONOS / "ckpt/meta.json").unlink()
    (target / ZONOS / "custom.txt").write_text("survive")
    with pytest.raises(ValueError):
        download.download_model(ZONOS, local_snapshot=source, target=target)
    (source / "meta.json").write_bytes(b"{}")
    download.download_model(ZONOS, local_snapshot=source, target=target)
    assert (target / ZONOS / "custom.txt").read_text() == "survive"
    validate_local_bundle(target / ZONOS, ZONOS)


def test_online_requests_only_the_pinned_source_files(tiny_checkpoint, monkeypatch):
    from streamvox.assets import pinned_download, upstream

    _source, target, contents = tiny_checkpoint
    requests = []

    def fetch(session, endpoint, revision, asset, destination, check, progress):
        assert revision == upstream.checkpoint(ZONOS)["revision"]
        assert "Zyphra/ZONOS3-Mini" in endpoint
        requests.append(asset["path"])
        destination.write_bytes(contents[asset["path"]])
        progress(destination.stat().st_size)

    monkeypatch.setattr(pinned_download, "_fetch", fetch)
    events = []
    result = download.download_model(ZONOS, target=target, progress_callback=events.append)
    validate_local_bundle(result.target_dir, ZONOS)
    assert sorted(requests) == sorted(contents)
    assert events[-1].phase == "complete"
    download.download_model(ZONOS, target=target)
    assert len(requests) == len(contents)


def test_cancel_and_symlink_do_not_publish(tiny_checkpoint):
    source, target, _ = tiny_checkpoint
    stop = threading.Event()
    stop.set()
    with pytest.raises(download.DownloadCancelled):
        download.download_model(ZONOS, target=target, cancel_event=stop)
    original = source / "meta.json"
    original.rename(source.parent / "outside.json")
    try:
        original.symlink_to(source.parent / "outside.json")
    except OSError:
        pytest.skip("no symlink permission")
    with pytest.raises(ValueError):
        download.download_model(ZONOS, local_snapshot=source, target=target)
    assert not (target / ZONOS).exists()


def test_cli_can_install_an_unmodified_local_snapshot(tiny_checkpoint):
    source, target, _ = tiny_checkpoint
    assert download.main(["--model", "ZONOS3", "--target", str(target), "--local-snapshot", str(source)]) == 0
    validate_local_bundle(target / ZONOS, ZONOS)
