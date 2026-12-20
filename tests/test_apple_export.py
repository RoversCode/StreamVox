"""The exporter must fail closed and leave the universal bundle intact."""

import json
import hashlib
from pathlib import Path


import pytest

from tools.apple_checkpoints.export import Builder, source_for
from streamvox.assets.model_bundle import ModelBundleError, validate_local_bundle


def _sample(tmp_path):
    src = tmp_path / "universal"
    base = src / "ckpt"
    base.mkdir(parents=True)
    (base / "embed.npy").write_bytes(b"input")
    (base / "unused.onnx").write_bytes(b"unused")
    manifest = {
        "model": "example",
        "adapter": "example",
        "assets": [
            {"path": "ckpt/" + p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in base.iterdir()
        ],
    }
    file = src / "manifest.json"
    file.write_text(json.dumps(manifest))
    source = {
        "universal": {
            "repo": "owner/name",
            "revision": "a" * 40,
            "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        }
    }
    return src, source


def test_reproducible_manifest_and_source_pin(tmp_path):
    src, source = _sample(tmp_path)
    hashes = set()
    for name in ("first", "second"):
        out = tmp_path / name
        with Builder(src, out, source) as b:
            b.reuse("embed.npy")
            b.finish({"encoder": "unmodified"})
        actual = validate_local_bundle(out, model="example", verify_model_sha256=True)
        assert [p.name for p in actual.asset_paths] == ["embed.npy"]
        manifest = Path(actual.manifest_path).read_bytes()
        assert json.loads(manifest)["apple"]["sources"] == source
        hashes.add(hashlib.sha256(manifest).hexdigest())
        with pytest.raises(FileExistsError):
            with Builder(src, out, source):
                pass
    assert len(hashes) == 1
    assert (src / "ckpt" / "unused.onnx").is_file()


def test_incomplete_or_changed_source_is_never_promoted(tmp_path):
    src, source = _sample(tmp_path)
    out = tmp_path / "native"
    with pytest.raises(ModelBundleError):
        with Builder(src, out, source) as b:
            b.reuse("../manifest.json")
    assert not out.exists()
    (src / "manifest.json").write_bytes(b"{}")
    with pytest.raises(ValueError):
        with Builder(src, out, source):
            pass
    assert not out.exists()


def test_supported_offline_sources_do_not_reference_moving_branches():
    for model in (
        "s2-pro-4b-gguf",
        "breeze-tts-2-gguf",
        "voxcpm2-gguf",
        "moss-tts-nano-onnx",
        "qwen3-tts-clone-0.6b-gguf",
        "qwen3-tts-clone-1.7b-gguf",
    ):
        pins = source_for(model)
        assert len(pins["universal"]["revision"]) == len(pins["upstream"]["revision"]) == 40
        assert len(pins["universal"]["sha256"]) == 64
        assert all(len(v["sha256"]) == 64 for v in pins["upstream"]["files"].values())


def test_public_recipes_pin_the_source_calibration_and_output(tmp_path):
    from tools.apple_checkpoints.reproduce import recipe, require
    import re

    for name in (
        "voxcpm2-gguf",
        "qwen3-asr-0.6b",
        "moss-tts-nano-onnx",
        "breeze-tts-2-gguf",
        "s2-pro-4b-gguf",
        "qwen3-tts-clone-0.6b-gguf",
        "qwen3-tts-clone-1.7b-gguf",
    ):
        item = recipe(name)
        assert re.fullmatch(r"[a-f0-9]{64}", item["expected_manifest_sha256"])
        if name.startswith("breeze-"):
            assert item["license"] and item["mode"] == "bf16-indexed-depth"
            assert "calibration" not in item and item["mimi"]
        if name.startswith("s2-"):
            assert item["fp32_dac"] and item["mode"] == "q8"
            assert set(item["calibration"]) == {"moments.npz", "plan.json"}
            assert item["license"]
            with pytest.raises(ValueError):
                require(tmp_path, item["calibration"])
    known = tmp_path / "valid"
    known.write_bytes(b"exact")
    require(tmp_path, {"valid": hashlib.sha256(known.read_bytes()).hexdigest()})
    known.write_bytes(b"modified")
    with pytest.raises(ValueError):
        require(tmp_path, {"valid": hashlib.sha256(b"exact").hexdigest()})
    with pytest.raises(ValueError):
        recipe("unregistered")
