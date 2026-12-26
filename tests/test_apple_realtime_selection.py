"""Opt-in model variants share a voice family, never an installation directory."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from streamvox import TTSEngine
from streamvox.assets import apple, download
from streamvox.families import default_registry

FAMILY = "breeze-tts-2-gguf"
RT = "breeze-tts-2-realtime-apple"


def _snapshot(root, monkeypatch, mode="realtime-v1", family=FAMILY):
    root.mkdir()
    (root / "ckpt").mkdir()
    weights = b"demo"
    (root / "ckpt/data.npy").write_bytes(weights)
    sha = hashlib.sha256(weights).hexdigest()
    manifest = {
        "model": family,
        "schema_version": 2,
        "sources": ["local"],
        "apple": {
            "format": "streamvox.apple.1",
            "arch": "darwin-arm64",
            "min_sdk": "3.1.2",
            "mode": mode,
            "variant": RT,
            "requires": ["bfloat-simd"],
        },
        "assets": [{"path": "ckpt/data.npy", "sha256": sha, "size": len(weights)}],
    }
    body = json.dumps(manifest).encode()
    (root / "manifest.json").write_bytes(body)
    pin = {
        "model_id": RT,
        "repository": "test/demo",
        "revision": "b" * 40,
        "manifest_sha256": hashlib.sha256(body).hexdigest(),
        "format": "streamvox.apple.1",
        "min_sdk": "3.1.2",
        "min_memory_mib": 8192,
        "min_working_mib": 4608,
        "requires": ["bfloat-simd"],
        "size_bytes": len(weights),
        "files": [{"path": "ckpt/data.npy", "sha256": sha, "size_bytes": len(weights)}],
    }
    monkeypatch.setattr(apple, "catalog", lambda: {RT: pin})
    monkeypatch.setattr(
        apple, "detect", lambda: apple.Device("Test", 16384, 12000, 6000, True)
    )
    return pin


def test_sdk_lists_variants_without_replacing_default_registry():
    from streamvox import list_model_variants

    assert list_model_variants(FAMILY) == {"original": FAMILY, "realtime": RT}
    assert list_model_variants(RT) == list_model_variants(FAMILY)
    assert list_model_variants("moss-tts-nano-onnx") == {
        "original": "moss-tts-nano-onnx"
    }
    assert RT not in default_registry
    with pytest.raises(ValueError):
        list_model_variants("unknown")


def test_apple_variant_cli_preserves_existing_studio_and_repairs_only_realtime(
    tmp_path, monkeypatch
):
    src = tmp_path / "fixture"
    pin = _snapshot(src, monkeypatch)
    target = tmp_path / "store"
    base = target / FAMILY
    base.mkdir(parents=True)
    marker = base / "manifest.json"
    marker.write_bytes(b"prior")
    assert apple.choose(FAMILY, "realtime", None, None) == pin
    assert (
        download.build_parser()
        .parse_args(["--model", FAMILY, "--variant", "realtime"])
        .variant
        == "realtime"
    )
    events = []
    res = download.download_model(
        model=FAMILY,
        target=str(target),
        variant="realtime",
        local_snapshot=src,
        progress_callback=events.append,
    )
    assert res.target_dir == target / RT
    assert res.model == RT and all(event.model == RT for event in events)
    assert marker.read_bytes() == b"prior"
    sentinel = res.target_dir / "personal-note.txt"
    sentinel.write_bytes(b"keep")
    (res.target_dir / "ckpt/data.npy").write_bytes(b"bad")
    repaired = download.download_model(
        model=RT,
        target=str(target),
        revision=pin["revision"],
        expected_manifest_sha256=pin["manifest_sha256"],
        local_snapshot=src,
    )
    assert (repaired.target_dir / "ckpt/data.npy").read_bytes() == b"demo"
    assert sentinel.read_bytes() == b"keep" and marker.read_bytes() == b"prior"
    assert (
        download.download_model(model=RT, target=str(target)).target_dir
        == repaired.target_dir
    )


@pytest.mark.parametrize(
    "mode,family", [("bf16", FAMILY), ("realtime-v1", "voxcpm2-gguf")]
)
def test_forged_variant_metadata_is_not_a_model_alias(
    tmp_path, monkeypatch, mode, family
):
    src = tmp_path / "fixture"
    _snapshot(src, monkeypatch, mode=mode, family=family)
    with pytest.raises(ValueError):
        download.load_manifest(src, RT, "modelscope")
    with pytest.raises(ValueError):
        TTSEngine._resolve_model_name_from_manifest(src)


def test_explicit_variant_refuses_any_other_model_or_revision_before_download(
    tmp_path, monkeypatch
):
    src = tmp_path / "snapshot"
    pin = _snapshot(src, monkeypatch)
    with pytest.raises(ValueError):
        apple.choose(FAMILY, "realtime", "a" * 40, pin["manifest_sha256"])
    with pytest.raises(ValueError):
        apple.choose("moss-tts-nano-onnx", "realtime", None, None)
    with pytest.raises(ValueError):
        TTSEngine(model=RT, device="cpu")
    with pytest.raises(ValueError):
        TTSEngine(model="moss-tts-nano-onnx", variant="realtime")
    with pytest.raises(ValueError):
        TTSEngine(model=RT, variant="original")
    with pytest.raises(ValueError):
        TTSEngine(model=str(src), variant="original")
    with pytest.raises(ValueError):
        download.download_model(model=RT, target=tmp_path, variant="universal")
    assert not (tmp_path / RT).exists()


def test_wrong_sibling_cannot_masquerade_as_the_pinned_model(tmp_path, monkeypatch):
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    (tmp_path / "ckpts").mkdir()
    src = tmp_path / "ckpts" / RT
    _snapshot(src, monkeypatch)
    (src / "manifest.json").write_text(json.dumps({"model": FAMILY}))
    with pytest.raises(ValueError, match="belongs to"):
        TTSEngine(model=FAMILY, variant="realtime", precision="apple_mixed")


@pytest.mark.skipif(
    not os.environ.get("STREAMVOX_BREEZE_REALTIME_TEST"),
    reason="Real Mac checkpoint not supplied",
)
def test_default_engine_uses_fast_runtime_by_id_path_and_option(tmp_path, monkeypatch):
    import numpy as np

    original = default_registry.get(FAMILY)
    root = Path(os.environ["STREAMVOX_BREEZE_REALTIME_TEST"])
    monkeypatch.setattr("streamvox.engine.get_default_model_root", lambda: root.parent)
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    first = None
    for args in (
        dict(model=RT),
        dict(model=root),
        dict(model=FAMILY, variant="realtime"),
    ):
        with TTSEngine(**args, fast_verify=True) as engine:
            assert engine.model == FAMILY and engine.model_id == RT
            assert engine.runtime_info.metadata["variant"] == RT
            assert (
                engine.family is not original
                and default_registry.get(FAMILY) is original
            )
            assert engine.voices.base_dir == tmp_path / RT / "voices"
            sample = np.concatenate(
                list(engine.stream("我们明天出发吧。", seed=1, max_new_tokens=8))
            )
            if first is None:
                first = sample
            else:
                np.testing.assert_array_equal(first, sample)


def test_bundle_verification_understands_the_public_id(tmp_path, monkeypatch):
    from streamvox.assets.model_bundle import ModelBundleError, validate_local_bundle

    path = tmp_path / "snapshot"
    _snapshot(path, monkeypatch)
    assert validate_local_bundle(path, RT).model == RT
    assert validate_local_bundle(path, FAMILY).model == FAMILY
    with pytest.raises(ModelBundleError):
        validate_local_bundle(path, "moss-tts-nano-onnx")
    (path / "manifest.json").write_text(
        json.dumps({"model": RT, "sources": ["local"], "assets": []})
    )
    with pytest.raises(ModelBundleError):
        validate_local_bundle(path, RT)


def test_downloader_original_option_uses_same_installation_as_auto(
    monkeypatch, tmp_path
):
    pin = _snapshot(tmp_path / "snapshot", monkeypatch)
    studio = {
        **pin,
        "model_id": FAMILY,
        "revision": "a" * 40,
        "repository": "test/original",
    }
    monkeypatch.setattr(apple, "catalog", lambda: {RT: pin, FAMILY: studio})
    assert apple.choose(FAMILY, "original", None, None) == studio
    assert (
        download.build_parser()
        .parse_args(["--model", FAMILY, "--variant", "original"])
        .variant
        == "original"
    )
    with pytest.raises(ValueError):
        apple.choose(RT, "original", None, None)
    monkeypatch.setattr(apple, "detect", lambda: None)
    with pytest.raises(ValueError, match="Apple"):
        download.download_model(model=RT, target=str(tmp_path / "store"))
    assert not (tmp_path / "store").exists()


def test_model_selection_also_works_from_inside_the_model_store(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / RT
    _snapshot(root, monkeypatch)
    (tmp_path / FAMILY).mkdir()
    (tmp_path / FAMILY / "manifest.json").write_text(json.dumps({"model": FAMILY}))
    engine = object.__new__(TTSEngine)
    engine.registry = default_registry
    from streamvox import PrecisionPolicy

    engine.precision = PrecisionPolicy.APPLE_MIXED
    assert engine._resolve_model_init(model=FAMILY, variant="realtime") == (RT, root)
    assert engine._resolve_model_init(model=FAMILY, variant="original") == (
        FAMILY,
        tmp_path / FAMILY,
    )
    with pytest.raises(ValueError):
        engine._resolve_model_init(model=tmp_path / FAMILY, variant="realtime")
    (root / "manifest.json").write_text(json.dumps({"model": FAMILY}))
    with pytest.raises(ValueError):
        engine._resolve_model_init(model=RT)


def test_published_selection_is_pinned_to_a_distinct_modelscope_repository():
    entry = apple.catalog()[RT]
    original = apple.catalog()[FAMILY]
    assert entry["repository"] == "ChengHee/StreamVox-24k-Realtime-Apple"
    assert entry["revision"] != original["revision"]
    assert (
        entry["manifest_sha256"]
        == "44f03fa38b74432855b59e3e3564560aeb942faa86f9b3de5d1034dfe3a27477"
    )
    assert len(entry["files"]) == 30
    assert not any(
        x["path"].startswith(".") or x["path"].endswith(".wav") for x in entry["files"]
    )


def test_plain_family_name_in_current_directory_cannot_switch_to_specialized_weights(
    tmp_path, monkeypatch
):
    from streamvox import PrecisionPolicy

    monkeypatch.chdir(tmp_path)
    _snapshot(tmp_path / FAMILY, monkeypatch)
    engine = object.__new__(TTSEngine)
    engine.registry = default_registry
    engine.precision = PrecisionPolicy.APPLE_MIXED
    with pytest.raises(ValueError, match="安装 ID"):
        engine._resolve_model_init(model=FAMILY)
    # An explicitly supplied snapshot directory is selected by its own verified manifest.
    assert engine._resolve_model_init(model=tmp_path / FAMILY) == (
        RT,
        tmp_path / FAMILY,
    )


def test_explicit_default_registry_uses_the_realtime_family(tmp_path, monkeypatch):
    from streamvox.breeze_realtime import runtime

    _snapshot(tmp_path / RT, monkeypatch)
    monkeypatch.setattr("streamvox.engine.get_default_model_root", lambda: tmp_path)
    picked = []

    def stop_at_selection():
        picked.append(True)
        raise RuntimeError("registry selected")

    monkeypatch.setattr(runtime, "realtime_registry", stop_at_selection)
    monkeypatch.setattr(
        "streamvox.engine.build_execution_plan",
        lambda *a, **kw: pytest.fail("missed selector"),
    )
    with pytest.raises(RuntimeError, match="registry selected"):
        TTSEngine(
            model=FAMILY,
            variant="realtime",
            registry=default_registry,
            precision="apple_mixed",
            voice_store_dir=tmp_path / "voices",
        )
    assert picked == [True]


def test_example_cli_passes_requested_variant_to_engine(tmp_path, monkeypatch):
    import runpy
    import sys

    import streamvox

    project = Path(__file__).resolve().parents[1]
    script = project / "example" / "synthesize.py"
    picked = []

    def record_engine(**kwargs):
        picked.append((kwargs["model"], kwargs["variant"]))
        raise RuntimeError("arguments checked")

    monkeypatch.setattr(streamvox, "TTSEngine", record_engine)
    for variant in ("original", "realtime"):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                str(script),
                "--model",
                FAMILY,
                "--variant",
                variant,
                "--voice-bundle",
                str(tmp_path),
                "--text",
                "你好。",
            ],
        )
        with pytest.raises(RuntimeError, match="arguments checked"):
            runpy.run_path(str(script), run_name="__main__")
    assert picked == [(FAMILY, "original"), (FAMILY, "realtime")]


def test_integrated_wheel_registers_realtime_cli_and_sdist_includes_example():
    import tomllib

    root = Path(__file__).resolve().parents[1]
    scripts = tomllib.loads((root / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["breeze-realtime"] == "streamvox.breeze_realtime.__main__:main"
    manifest = (root / "MANIFEST.in").read_text()
    assert "include example/breeze_realtime.command" in manifest
    assert "include docs/models/breeze-tts-2-realtime-validation.json" in manifest
