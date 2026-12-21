"""Reproducible model selection, pinned update, cancellation and reuse."""

import hashlib
import json
from threading import Event

import pytest

from streamvox.assets import apple, download, pinned_download


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def case(tmp_path, monkeypatch):
    weights, table = b"original", b"native"
    items = {"ckpt/model.gguf": weights, "ckpt/new.safetensors": table, "NOTICE": b"upstream"}
    manifest = {
        "model": "demo",
        "sources": ["local", "modelscope"],
        "schema_version": 2,
        "apple": {"format": "streamvox.apple.1", "min_sdk": "3.1.0"},
        "assets": [
            {"path": name, "sha256": sha(payload), "size": len(payload)}
            for name, payload in items.items()
            if name.startswith("ckpt/")
        ],
    }
    body = json.dumps(manifest).encode()
    pin = {
        "model_id": "demo",
        "repository": "owner/Demo-Apple",
        "revision": "c" * 40,
        "manifest_sha256": sha(body),
        "size_bytes": sum(map(len, items.values())),
        "min_memory_mib": 8192,
        "min_working_mib": 2600,
        "requires": ["bfloat-simd"],
        "format": "streamvox.apple.1",
        "precision": "Q8_0",
        "min_sdk": "3.1.0",
        "files": [{"path": n, "sha256": sha(b), "size_bytes": len(b)} for n, b in items.items()],
    }
    monkeypatch.setattr(apple, "SDK_VERSION", "3.1.0")
    monkeypatch.setitem(download.DEFAULT_MODELSCOPE_REPOS, "demo", "owner/Demo")
    monkeypatch.setattr(apple, "catalog", lambda: {"demo": pin})
    monkeypatch.setattr(apple, "detect", lambda: apple.Device("M5", 16384, 12000, 11000, True))
    calls = []

    class Response:
        def __init__(self, data):
            self.content = data
            self.status_code = 200
            self.headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def json(self):
            return {
                "Data": {
                    "Files": [
                        dict(Type="blob", Path=n, Sha256=sha(data), Size=len(data)) for n, data in items.items()
                    ]
                }
            }

        def iter_content(self, chunk_size):
            yield self.content

        def raise_for_status(self):
            pass

    class Session(Response):
        def __init__(self):
            super().__init__(b"")

        def get(self, url, params, **kw):
            assert "/owner/Demo-Apple/" in url and params["Revision"] == pin["revision"]
            name = params.get("FilePath", "files")
            calls.append(name)
            return Response(items.get(name, body))

    monkeypatch.setattr(pinned_download.requests, "Session", Session)
    old = tmp_path / "demo/ckpt/model.gguf"
    old.parent.mkdir(parents=True)
    old.write_bytes(weights)
    return calls, items, body, pin


def test_require_validated_arch_version_memory_and_simd(tmp_path, monkeypatch):
    _, _, _, pin = case(tmp_path, monkeypatch)
    assert apple.recommended("demo") == pin
    for hardware in (
        None,
        apple.Device("old", 4096, 3000, 1000, True),
        apple.Device("M1", 8192, 4500, 2100, False),
        apple.Device("too-small", 16384, 1900, 1000, True),
    ):
        monkeypatch.setattr(apple, "detect", lambda: hardware)
        assert apple.recommended("demo") is None
    monkeypatch.setattr(apple, "detect", lambda: apple.Device("M5", 16384, 12000, 11000, True))
    pin["min_sdk"] = "9.0.0"
    assert apple.recommended("demo") is None


def test_update_reuses_unchanged_and_discards_second_copy(tmp_path, monkeypatch):
    calls, items, body, pin = case(tmp_path, monkeypatch)
    result = download.download_model("demo", target=tmp_path)
    assert (result.target_dir / "manifest.json").read_bytes() == body
    assert (result.target_dir / "NOTICE").read_bytes() == items["NOTICE"]
    assert "ckpt/model.gguf" not in calls
    assert list(tmp_path.rglob("*.safetensors")) == [tmp_path / "demo/ckpt/new.safetensors"]
    assert len(result.downloaded_files) == 2
    calls.clear()
    download.download_model("demo", target=tmp_path)
    assert not calls


def test_universal_explicit_pin_is_preserved_and_rollback_possible(tmp_path, monkeypatch):
    calls, items, body, pin = case(tmp_path, monkeypatch)
    assert apple.choose("demo", "auto", "b" * 40, "f" * 64) is None
    assert apple.choose("demo", "auto", pin["revision"], pin["manifest_sha256"]) == pin
    assert apple.choose("demo", "universal", None, None) is None
    with pytest.raises(ValueError):
        apple.choose("demo", "apple", pin["revision"], "d" * 64)
    assert not calls


def test_interruption_leaves_original_and_resumable_staging(tmp_path, monkeypatch):
    calls, items, body, pin = case(tmp_path, monkeypatch)
    cancel = Event()

    def stop(event):
        if event.phase == "copy":
            cancel.set()

    with pytest.raises(download.DownloadCancelled):
        download.download_model("demo", target=tmp_path, progress_callback=stop, cancel_event=cancel)
    assert (tmp_path / "demo/ckpt/model.gguf").read_bytes() == b"original"
    assert not (tmp_path / "demo/NOTICE").exists()
    assert list((tmp_path / ".streamvox-download-cache").rglob("new.safetensors"))
    calls.clear()
    download.download_model("demo", target=tmp_path)
    assert "ckpt/new.safetensors" not in calls


def test_checkpoints_reuse_an_unchanged_digest_and_honor_cancel(tmp_path):
    from streamvox.assets.verified_files import checked_sha256, cached_sha256

    path = tmp_path / "tensor"
    path.write_bytes(b"a" * (2 * 1024 * 1024))
    counter = []

    def partial():
        counter.append(1)
        if len(counter) > 1:
            raise InterruptedError

    with pytest.raises(InterruptedError):
        checked_sha256(path, check_cancelled=partial)
    assert cached_sha256(path) == sha(path.read_bytes())
    with pytest.raises(InterruptedError):
        checked_sha256(path, check_cancelled=partial, use_cached=True)
    path.write_bytes(b"b")
    assert checked_sha256(path, use_cached=True) == sha(b"b")


def test_verified_codec_reused_across_variants_without_sharing_mutable_inodes(tmp_path, monkeypatch):
    calls, items, _, pin = case(tmp_path, monkeypatch)
    old = tmp_path / "sibling/ckpt/codec-old.safetensors"
    old.parent.mkdir(parents=True)
    old.write_bytes(items["ckpt/new.safetensors"])
    sibling = dict(pin, model_id="sibling", files=[dict(pin["files"][1], path="ckpt/codec-old.safetensors")])
    monkeypatch.setattr(apple, "catalog", lambda: {"demo": pin, "sibling": sibling})
    result = download.download_model("demo", target=tmp_path)
    assert "ckpt/new.safetensors" not in calls
    new = result.target_dir / "ckpt/new.safetensors"
    assert new.read_bytes() == old.read_bytes() and not new.samefile(old)
    old.write_bytes(b"delete or replace independently")
    assert new.read_bytes() == items["ckpt/new.safetensors"]


def test_wrong_size_or_changed_sibling_never_substituted(tmp_path, monkeypatch):
    calls, items, _, pin = case(tmp_path, monkeypatch)
    sister = tmp_path / "sibling/ckpt/new.safetensors"
    sister.parent.mkdir(parents=True)
    sister.write_bytes(b"broken")
    monkeypatch.setattr(apple, "catalog", lambda: {"demo": pin, "sibling": dict(pin, model_id="sibling")})
    result = download.download_model("demo", target=tmp_path)
    assert "ckpt/new.safetensors" in calls
    assert (result.target_dir / "ckpt/new.safetensors").read_bytes() == items["ckpt/new.safetensors"]


def test_pinned_cache_does_not_publish_obsolete_or_partial_files(tmp_path, monkeypatch):
    _, _, body, pin = case(tmp_path, monkeypatch)
    snap = tmp_path / ".streamvox-download-cache/demo" / pin["revision"] / pin["manifest_sha256"]
    (snap / "ckpt").mkdir(parents=True)
    external = tmp_path / "unrelated"
    external.write_bytes(b"Do not truncate me")
    (snap / "manifest.json").hardlink_to(external)
    (snap / "ckpt/new.safetensors.part").write_bytes(b"old prefix")
    (snap / "ckpt/obsolete.onnx").write_bytes(b"unused")
    result = download.download_model("demo", target=tmp_path)
    assert external.read_bytes() == b"Do not truncate me"
    assert (result.target_dir / "manifest.json").read_bytes() == body
    names = {f.relative_to(result.target_dir).as_posix() for f in result.target_dir.rglob("*") if f.is_file()}
    assert names == {item["path"] for item in pin["files"]} | {"manifest.json"}


def test_pinned_legal_files_rechecked_at_publication(tmp_path, monkeypatch):
    _, _, _, _ = case(tmp_path, monkeypatch)

    def progress(event):
        if event.phase == "publish":
            (next(tmp_path.glob(".demo.publish-*")) / "NOTICE").write_bytes(b"modified")

    with pytest.raises(ValueError):
        download.download_model("demo", target=tmp_path, progress_callback=progress)
    assert not (tmp_path / "demo/NOTICE").exists()


def test_pinned_concurrent_callers_share_one_clean_snapshot(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import sys

    if sys.platform != "darwin":
        pytest.skip("macOS publication lock")
    calls, _, _, pin = case(tmp_path, monkeypatch)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(download.download_model, "demo", target=tmp_path) for _ in range(2)]
        assert [job.result(timeout=10).target_dir for job in jobs] == [tmp_path / "demo"] * 2
    assert calls.count("manifest.json") == 1
    assert download._installed(tmp_path / "demo", pin)


def test_native_parallel_reads_preserve_caller_progress_and_completion(tmp_path, monkeypatch):
    from threading import Barrier, get_ident
    from streamvox.assets.pinned_download import _parallel

    caller = get_ident()
    together = Barrier(3, timeout=5)
    reports = []
    seen = []

    def fake(session, asset, cancelled, progress):
        seen.append((asset["path"], get_ident()))
        progress(4)
        together.wait()
        cancelled()
        progress(2)  # a range retry; no backwards motion
        progress(7)

    def callback(done, size, path, complete, count):
        assert get_ident() == caller and count == 3 and size == 21
        reports.append((done, complete))

    _parallel([{"size": 7, "path": str(i)} for i in range(3)], fake, lambda: None, callback)
    assert len({thread for _, thread in seen}) == 3
    assert reports[-1] == (21, 3)
    assert reports == sorted(reports)


def test_parallel_failure_propagates_and_stops_the_publication(tmp_path, monkeypatch):
    from streamvox.assets.pinned_download import _parallel

    def fake(session, asset, cancelled, progress):
        if asset["path"] == "bad":
            raise ValueError("damaged")
        cancelled()
        progress(5)

    with pytest.raises(ValueError, match="damaged"):
        _parallel(
            [{"size": 5, "path": k} for k in ["good", "bad", "slow"]], fake, lambda: None, lambda *_: None
        )


def test_explicit_model_path_checks_format_device_and_sdk_before_loading(tmp_path, monkeypatch):
    from streamvox.engine import TTSEngine

    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(apple, "SDK_VERSION", "3.1.0")
    monkeypatch.setattr(apple, "detect", lambda: apple.Device("M5", 16384, 12000, 8000, True))
    meta = dict(format="streamvox.apple.1", arch="darwin-arm64", min_sdk="3.1.0")

    def resolve(config):
        manifest.write_text(json.dumps(dict(model="demo", apple=config, assets=[])))
        return TTSEngine._resolve_model_name_from_manifest(tmp_path)

    assert resolve(meta) == "demo"
    for bad in (
        dict(min_sdk="3.2.0"),
        dict(arch="darwin-x86_64"),
        dict(format="streamvox.apple.2"),
        dict(requires=["new-unit"]),
        dict(min_sdk="3"),
    ):
        with pytest.raises(ValueError):
            resolve(dict(meta, **bad))
    monkeypatch.setattr(apple, "detect", lambda: None)
    with pytest.raises(ValueError):
        resolve(meta)


def test_gpu_memory_telemetry_does_not_change_the_machine_compatibility(monkeypatch):
    import sys
    from types import SimpleNamespace

    class GPU:
        @staticmethod
        def is_available():
            return True

    fake = SimpleNamespace(
        metal=GPU,
        device_info=lambda: dict(
            device_name="M5", memory_size=16 << 30, max_recommended_working_set_size=12 << 30
        ),
        get_active_memory=lambda: 7 << 30,
    )
    monkeypatch.setattr(apple.sys, "platform", "darwin")
    monkeypatch.setattr(apple.platform, "machine", lambda: "arm64")
    monkeypatch.setitem(sys.modules, "mlx", SimpleNamespace(core=fake))
    monkeypatch.setitem(sys.modules, "mlx.core", fake)
    monkeypatch.setitem(
        sys.modules,
        "streamvox.backends.apple.voxcpm_linear",
        SimpleNamespace(supports_packed_weights=lambda: True),
    )
    from streamvox import hardware

    monkeypatch.setattr(hardware, "_probe_ram_bytes", lambda: (16 << 30, 6 << 30))
    device = apple.detect()
    assert device.recommended_mib == 12 * 1024
    assert device.available_mib == 5 * 1024


def test_offline_apple_upgrade_keeps_only_destination_extras(tmp_path, monkeypatch):
    import shutil

    calls, items, body, pin = case(tmp_path, monkeypatch)
    source = tmp_path / "offline"
    source.mkdir()
    (source / "manifest.json").write_bytes(body)
    for path, content in items.items():
        (source / path).parent.mkdir(exist_ok=True)
        (source / path).write_bytes(content)
    (source / "not-distributed.wav").write_bytes(b"source voice")
    model = tmp_path / "demo"
    (model / "ckpt/legacy.onnx").write_bytes(b"legacy")
    (model / "manifest.json").write_text(
        json.dumps(
            {
                "model": "demo",
                "assets": [{"path": "ckpt/legacy.onnx", "sha256": sha(b"legacy")}],
            }
        )
    )
    (model / "my-voices").mkdir()
    voice = model / "my-voices/one.wav"
    voice.write_bytes(b"destination voice")
    result = download.download_model("demo", target=tmp_path, local_snapshot=source)
    assert result.target_dir == model and not calls
    assert voice.read_bytes() == b"destination voice" and not (model / "not-distributed.wav").exists()
    assert not (model / "ckpt/legacy.onnx").exists()
    assert (model / "manifest.json").read_bytes() == body
    assert (model / "NOTICE").read_bytes() == b"upstream"
    assert not (source / "NOTICE").samefile(model / "NOTICE")
    shutil.rmtree(source)
    assert download._installed(model, pin)


def test_local_snapshot_exact_pin_only_and_damaged_weights_leave_original(tmp_path, monkeypatch):
    calls, items, body, _ = case(tmp_path, monkeypatch)
    local = tmp_path / "local"
    (local / "ckpt").mkdir(parents=True)
    (local / "manifest.json").write_bytes(body)
    for path, content in items.items():
        (local / path).write_bytes(content)
    with pytest.raises(ValueError):
        download.download_model("demo", variant="universal", target=tmp_path, local_snapshot=local)
    (local / "NOTICE").write_bytes(b"different")
    with pytest.raises(ValueError):
        download.download_model("demo", target=tmp_path, local_snapshot=local)
    assert (tmp_path / "demo/ckpt/model.gguf").read_bytes() == b"original"
    assert not (tmp_path / "demo/manifest.json").exists() and not calls


def test_remote_install_keeps_custom_files_and_rejects_linked_directories(tmp_path, monkeypatch):
    case(tmp_path, monkeypatch)
    old = tmp_path / "demo"
    settings = old / "settings.json"
    settings.write_bytes(b"mine")
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = old / "shared"
    link.symlink_to(target)
    with pytest.raises(ValueError):
        download.download_model("demo", target=tmp_path)
    assert link.is_symlink() and settings.read_bytes() == b"mine"
    link.unlink()
    download.download_model("demo", target=tmp_path)
    assert settings.read_bytes() == b"mine"


def test_file_digests_parallel_but_progress_stays_ordered(tmp_path, monkeypatch):
    from threading import Barrier, get_ident
    from streamvox.assets import verified_files

    files = [tmp_path / str(i) for i in range(3)]
    for i, file in enumerate(files):
        file.write_bytes(b"x" * (i + 1))
    worker_group = Barrier(3, timeout=5)
    events = []
    caller = get_ident()

    def read(path, **kw):
        worker_group.wait()
        assert get_ident() != caller
        return sha(path.read_bytes())

    monkeypatch.setattr(verified_files, "checked_sha256", read)

    def report(file):
        assert get_ident() == caller
        events.append(file)

    results = verified_files.file_digests(files, report=report)
    assert results == [sha(f.read_bytes()) for f in files]
    assert events == files


def test_offline_native_recheck_cancels_during_hash(tmp_path, monkeypatch):
    calls, _, _, pin = case(tmp_path, monkeypatch)
    target = download.download_model("demo", target=tmp_path).target_dir
    calls.clear()
    checks = []

    def stop():
        checks.append(1)
        if len(checks) >= 3:
            raise download.DownloadCancelled()

    with pytest.raises(download.DownloadCancelled):
        download._installed(target, pin, check_cancelled=stop)
    assert not calls and download._installed(target, pin)
