"""全面验证 Layer 5 资产层（safetensors_io / ModelBundle v2 / VoiceBundle v2 / VoiceStore / 下载）。"""

from __future__ import annotations

import gc
import hashlib
import json
import os
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import soundfile as sf

from streamvox.assets import download, model_bundle, pinned_download, prompt_audio, safetensors_io, voice_bundle
from streamvox.assets.model_bundle import (
    FAST_VERIFY_TICKET_FILENAME,
    ModelBundleError,
    discover_optional_variants,
    is_runtime_manifest_asset,
    sha256_file,
    validate_local_bundle,
    write_local_manifest,
)
from streamvox.assets.safetensors_io import (
    SafetensorsError,
    load_safetensors,
    read_safetensors_header,
    save_safetensors,
)
from streamvox.assets.voice_bundle import (
    AdapterMount,
    MountedAdapter,
    VoiceBundleError,
    VoiceProfile,
    compute_adapter_fingerprint,
    load_voice_bundle,
    save_voice_bundle,
    validate_voice_bundle,
    validate_voice_id,
)
from streamvox.assets.voice_store import VoiceStore


# =========================================================================
# 1. Safetensors 零依赖编解码测试
# =========================================================================


def test_safetensors_roundtrip_all_dtypes_empty_scalar_and_bf16(tmp_path: Path) -> None:
    """覆盖全部受支持 dtype、空张量、标量张量、BF16 原始位透传及元数据读写。"""
    target = tmp_path / "features.safetensors"
    bf16_raw = np.asarray([[0x3F80, 0x4000]], dtype=np.uint16)
    tensors = {
        "f64": np.asarray([1.25, -2.5], dtype=np.float64),
        "f32": np.asarray([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32),
        "f16": np.asarray([0.5, -1.5], dtype=np.float16),
        "bf16": bf16_raw,
        "i64": np.asarray([10, -20], dtype=np.int64),
        "i32": np.asarray([1, 2, 3], dtype=np.int32),
        "i16": np.asarray([-3, 4], dtype=np.int16),
        "i8": np.asarray([-128, 127], dtype=np.int8),
        "u64": np.asarray([0, 2**40], dtype=np.uint64),
        "u32": np.asarray([7, 8], dtype=np.uint32),
        "u16": np.asarray([9, 10], dtype=np.uint16),
        "u8": np.asarray([0, 255], dtype=np.uint8),
        "flag": np.asarray([True, False, True], dtype=np.bool_),
        "scalar": np.asarray(42, dtype=np.int64),
        "empty_codes": np.zeros((0, 16), dtype=np.int32),
    }
    metadata = {"voice_id": "测试音色", "model": "breeze-tts-2-gguf"}

    save_safetensors(target, tensors, metadata=metadata, bf16_keys={"bf16"})

    header_meta, parsed_meta = read_safetensors_header(target)
    assert parsed_meta == metadata
    assert header_meta["bf16"]["dtype"] == "BF16"
    assert header_meta["empty_codes"]["shape"] == (0, 16)
    assert header_meta["scalar"]["shape"] == ()

    # 先测非 mmap 独立内存加载。
    loaded_copy, meta_copy = load_safetensors(target, mmap=False)
    assert meta_copy == metadata
    for key, expected in tensors.items():
        assert loaded_copy[key].dtype == expected.dtype
        assert loaded_copy[key].shape == expected.shape
        np.testing.assert_array_equal(loaded_copy[key], expected)

    # 再测零拷贝只读 memmap 视图。
    loaded_mm, meta_mm = load_safetensors(target, mmap=True)
    assert meta_mm == metadata
    assert loaded_mm["f32"].flags.writeable is False
    for key, expected in tensors.items():
        np.testing.assert_array_equal(loaded_mm[key], expected)
    del loaded_mm
    gc.collect()


def test_safetensors_empty_dict_and_corruption_guards(tmp_path: Path) -> None:
    """空张量字典可安全往返；截断、重叠偏移与非法键会被严格拒绝。"""
    empty_file = tmp_path / "empty.safetensors"
    save_safetensors(empty_file, {}, metadata={"empty": "true"})
    tensors, meta = load_safetensors(empty_file, mmap=True)
    assert tensors == {}
    assert meta == {"empty": "true"}

    with pytest.raises(SafetensorsError):
        save_safetensors(tmp_path / "bad.safetensors", {"__metadata__": np.zeros((1,), dtype=np.float32)})

    truncated = tmp_path / "truncated.safetensors"
    truncated.write_bytes(b"\x01\x02")
    with pytest.raises(SafetensorsError):
        load_safetensors(truncated, mmap=False)

    # 构造区间重叠的畸形头。
    bad_header = json.dumps({
        "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
        "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]},
    }).encode("utf-8")
    overlap = tmp_path / "overlap.safetensors"
    overlap.write_bytes(len(bad_header).to_bytes(8, "little") + bad_header + b"\x00" * 16)
    with pytest.raises(SafetensorsError, match="重叠"):
        load_safetensors(overlap, mmap=False)


def test_safetensors_non_contiguous_and_big_endian_roundtrip(tmp_path: Path) -> None:
    """非连续切片视图与大端序张量序列化后须严格落盘为标准小端 C 序。"""
    base = np.arange(12, dtype=np.float32).reshape(3, 4)
    transposed_view = base.T  # 非 C 连续视图
    big_endian = np.asarray([1, -2, 300], dtype=">i4")

    target = tmp_path / "layouts.safetensors"
    save_safetensors(target, {"t": transposed_view, "be": big_endian})
    loaded, _ = load_safetensors(target, mmap=False)
    assert loaded["t"].flags.c_contiguous is True
    np.testing.assert_array_equal(loaded["t"], transposed_view)
    np.testing.assert_array_equal(loaded["be"], np.asarray([1, -2, 300], dtype=np.int32))


# =========================================================================
# 2. ModelBundle v2、角色过滤、并发/快速校验、变体探测与 CLI
# =========================================================================


def test_model_bundle_v1_compat_and_known_offline_skip(tmp_path: Path) -> None:
    """兼容旧版 v1 manifest，自动跳过文档与已知离线资产（decoder.onnx / q8-validation.json）。"""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    backbone = ckpt / "backbone.gguf"
    backbone.write_bytes(b"backbone-bytes")
    # 故意为已知离线文件写入错误哈希，确认启动校验直接跳过不浪费 I/O。
    (ckpt / "decoder.onnx").write_bytes(b"unused-offline-decoder")
    (ckpt / "q8-validation.json").write_text("{}", encoding="utf-8")

    manifest = {
        "model": "breeze-tts-2-gguf",
        "sources": ["local"],
        "adapter": "BreezeTTS2GGUFAdapter",
        "assets": [
            {"path": "README.md", "sha256": "0" * 64},
            {"path": "ckpt/backbone.gguf", "sha256": sha256_file(backbone)},
            {"path": "ckpt/decoder.onnx", "sha256": "f" * 64},
            {"path": "ckpt/q8-validation.json", "sha256": "f" * 64},
        ],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_local_bundle(tmp_path, "breeze-tts-2-gguf", verify_model_sha256=True)
    assert result.schema_version == 1
    assert result.asset_paths == [backbone.resolve()]
    assert set(result.skipped_assets) == {"README.md", "ckpt/decoder.onnx", "ckpt/q8-validation.json"}


def test_model_bundle_v2_roles_concurrent_hash_and_fast_verify(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 v2 角色跳过、并发 SHA256、快速票据命中以及篡改即刻失效重算。"""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    f1 = ckpt / "backbone.gguf"
    f2 = ckpt / "depth.gguf"
    f3 = ckpt / "offline_eval.bin"
    f4 = ckpt / "locdit.cuda_bf16.onnx"
    f5 = ckpt / "global_starcoder2.gguf"
    for idx, file_path in enumerate((f1, f2, f3, f4, f5)):
        file_path.write_bytes(f"payload-{idx}".encode("utf-8") * 128)

    write_local_manifest(
        model="demo-tts",
        root_dir=tmp_path,
        asset_paths=[f1, f2, f3, f4],
        compat_fingerprint="arch-v2-fp",
        asset_roles={
            "ckpt/backbone.gguf": "runtime_required",
            "ckpt/depth.gguf": "runtime_required",
            "ckpt/offline_eval.bin": "offline_only",
            "ckpt/locdit.cuda_bf16.onnx": "optional_cuda",
        },
        asset_stages={"ckpt/backbone.gguf": "backbone"},
        asset_variants={"ckpt/locdit.cuda_bf16.onnx": "cuda_bf16"},
    )

    # 首次 fast_verify=True 须跑完并发全量哈希并签发票据。
    first = validate_local_bundle(tmp_path, "demo-tts", verify_model_sha256=True, fast_verify=True, max_workers=4)
    assert first.schema_version == 2
    assert first.compat_fingerprint == "arch-v2-fp"
    assert first.fast_verified is False
    assert "ckpt/offline_eval.bin" in first.skipped_assets
    assert (tmp_path / FAST_VERIFY_TICKET_FILENAME).is_file()
    assert "ckpt/locdit.cuda_bf16.onnx" in first.variants
    assert "ckpt/global_starcoder2.gguf" in first.variants

    # 第二次命中快速票据，断言大权重文件不再被重算 SHA256。
    hashed_files: list[str] = []
    real_sha = model_bundle.sha256_file

    def _tracking_sha(path: str | Path) -> str:
        hashed_files.append(Path(path).name)
        return real_sha(path)

    monkeypatch.setattr(model_bundle, "sha256_file", _tracking_sha)
    second = validate_local_bundle(tmp_path, "demo-tts", verify_model_sha256=True, fast_verify=True)
    assert second.fast_verified is True
    assert hashed_files == ["manifest.json"]

    # 篡改文件字节与 mtime 后，票据必须失效并触发重算报错。
    f1.write_bytes(b"tampered-bytes")
    with pytest.raises(ModelBundleError, match="sha256 mismatch"):
        validate_local_bundle(tmp_path, "demo-tts", verify_model_sha256=True, fast_verify=True)


def test_model_bundle_rejects_path_traversal_and_supports_cli(tmp_path: Path) -> None:
    """阻止路径穿越，并验证 `model_bundle.main()` CLI 正常生成 v2 清单。"""
    evil_manifest = {
        "schema_version": 2,
        "model": "demo",
        "assets": [{"path": "../outside.bin", "sha256": "a" * 64, "role": "runtime_required"}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(evil_manifest), encoding="utf-8")
    with pytest.raises(ModelBundleError, match="越界"):
        validate_local_bundle(tmp_path, "demo", verify_model_sha256=False)

    bundle_root = tmp_path / "cli_bundle"
    ckpt = bundle_root / "ckpt"
    ckpt.mkdir(parents=True)
    runtime_file = ckpt / "model.gguf"
    offline_file = ckpt / "eval.json"
    runtime_file.write_bytes(b"gguf-data")
    offline_file.write_text("{}", encoding="utf-8")

    exit_code = model_bundle.main([
        "--model", "cli-model",
        "--root-dir", str(bundle_root),
        "--asset", str(runtime_file),
        "--offline-asset", str(offline_file),
        "--compat-fingerprint", "fp-123",
    ])
    assert exit_code == 0
    validated = validate_local_bundle(bundle_root, "cli-model", verify_model_sha256=True)
    assert validated.asset_paths == [runtime_file.resolve()]
    assert validated.skipped_assets == ["ckpt/eval.json"]
    assert validated.compat_fingerprint == "fp-123"
    assert discover_optional_variants(bundle_root) == {}
    assert is_runtime_manifest_asset({"path": "ckpt/eval.json", "asset_role": "audit"}) is False


# =========================================================================
# 3. VoiceBundle v2、指纹隔离、冷热物理分离与 CLI
# =========================================================================


def test_voice_bundle_l1_l2_hybrid_compat_and_hot_cold_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 L1/L2/Hybrid 音色包往返、指纹隔离、冷参考按需加载与底座指纹门禁。"""
    raw_lora_a = tmp_path / "src" / "backbone.lora.gguf"
    raw_lora_b = tmp_path / "src" / "depth.lora.gguf"
    raw_lora_a.parent.mkdir(parents=True)
    raw_lora_a.write_bytes(b"gguf-lora-backbone-v1")
    raw_lora_b.write_bytes(b"gguf-lora-depth-v1")

    ref_wave = np.asarray([0.0, 0.25, -0.5, 0.75, -0.125], dtype=np.float32)
    ref_obj = prompt_audio.build_voice_reference(
        audio=ref_wave,
        sample_rate=24000,
        index=0,
        prompt_text="你好世界",
    )

    mount_a = MountedAdapter(
        adapter_id="alice:backbone",
        stage_id="backbone",
        format="gguf_lora",
        path=raw_lora_a,
        sha256=sha256_file(raw_lora_a),
        scale=1.0,
    )
    mount_b = MountedAdapter(
        adapter_id="alice:depth",
        stage_id="depth",
        format="gguf_lora",
        path=raw_lora_b,
        sha256=sha256_file(raw_lora_b),
        scale=0.8,
    )
    # 适配器组合指纹与顺序无关、与 scale/sha256 强相关，且自动忽略缩放为 0.0/-0.0 的无效挂载。
    assert compute_adapter_fingerprint(()) == "base"
    zero_mount = MountedAdapter(
        adapter_id=mount_b.adapter_id,
        stage_id=mount_b.stage_id,
        format=mount_b.format,
        path=mount_b.path,
        sha256=mount_b.sha256,
        scale=0.0,
    )
    neg_zero_mount = MountedAdapter(
        adapter_id=mount_b.adapter_id,
        stage_id=mount_b.stage_id,
        format=mount_b.format,
        path=mount_b.path,
        sha256=mount_b.sha256,
        scale=-0.0,
    )
    assert compute_adapter_fingerprint([zero_mount]) == "base"
    assert compute_adapter_fingerprint([neg_zero_mount]) == "base"
    assert compute_adapter_fingerprint([mount_a, zero_mount]) == compute_adapter_fingerprint([mount_a])
    assert compute_adapter_fingerprint([mount_a, neg_zero_mount]) == compute_adapter_fingerprint([mount_a])

    fp_ab = compute_adapter_fingerprint([mount_a, mount_b])
    fp_ba = compute_adapter_fingerprint([mount_b, mount_a])
    assert fp_ab == fp_ba
    assert fp_ab != compute_adapter_fingerprint([
        mount_a,
        MountedAdapter(
            adapter_id=mount_b.adapter_id,
            stage_id=mount_b.stage_id,
            format=mount_b.format,
            path=mount_b.path,
            sha256=mount_b.sha256,
            scale=0.5,
        ),
    ])

    hybrid = VoiceProfile(
        voice_id="alice_hybrid",
        model="breeze-tts-2-gguf",
        kind="hybrid",
        sample_rate=24000,
        prompt_arrays={"audio_codes": np.asarray([[1, 2], [3, 4]], dtype=np.int64)},
        prompt_meta={"prompt_text": "你好世界"},
        adapters=(mount_a, mount_b),
        trigger_slot="[S1]",
        metadata={"author": "unit-test"},
        references=(ref_obj,),
        base_compat_fingerprint="breeze-qwen3-28l-h2048",
    )
    bundle_dir = save_voice_bundle(tmp_path / "bundles" / "alice_hybrid", hybrid)

    # 底座指纹不匹配必须立即拒绝。
    with pytest.raises(VoiceBundleError, match="兼容性指纹不匹配"):
        load_voice_bundle(
            bundle_dir,
            expected_model="breeze-tts-2-gguf",
            expected_compat_fingerprint="wrong-fingerprint",
        )

    # 热加载绝不触碰冷 WAV 文件（hook soundfile.read 强制断言）。
    real_sf_read = sf.read

    def _forbid_wav_read(*_args, **_kwargs):
        raise AssertionError("热路径 include_references=False 不应读取 references/*.wav")

    monkeypatch.setattr(voice_bundle.sf, "read", _forbid_wav_read)
    hot = load_voice_bundle(
        bundle_dir,
        expected_model="breeze-tts-2-gguf",
        expected_compat_fingerprint="breeze-qwen3-28l-h2048",
        include_references=False,
    )
    assert hot.voice_id == "alice_hybrid"
    assert hot.kind == "hybrid"
    assert hot.trigger_slot == "[S1]"
    assert hot.references == ()
    assert len(hot.adapters) == 2
    np.testing.assert_array_equal(hot.prompt_arrays["audio_codes"], np.asarray([[1, 2], [3, 4]], dtype=np.int64))

    # 按需读取冷参考音频，波形应比特级无损还原。
    monkeypatch.setattr(voice_bundle.sf, "read", real_sf_read)
    full = load_voice_bundle(
        bundle_dir,
        expected_model="breeze-tts-2-gguf",
        expected_compat_fingerprint="breeze-qwen3-28l-h2048",
        include_references=True,
    )
    assert len(full.references) == 1
    assert full.references[0].prompt_text == "你好世界"
    assert full.references[0].audio_sha256 == ref_obj.audio_sha256
    np.testing.assert_array_equal(full.references[0].audio, ref_wave)

    # 篡改适配器文件必须被 SHA256 检出。
    (bundle_dir / "adapters" / "backbone.lora.gguf").write_bytes(b"corrupted")
    with pytest.raises(VoiceBundleError, match="SHA256 校验失败"):
        validate_voice_bundle(bundle_dir, expected_model="breeze-tts-2-gguf", verify_sha256=True)

    # 即使热校验跳过波形读取，也必须拒绝 references 字段里的路径穿越。
    evil_voice = tmp_path / "evil_voice"
    evil_voice.mkdir()
    (evil_voice / "voice_manifest.json").write_text(
        json.dumps({
            "schema_version": 2,
            "voice_id": "evil",
            "kind": "prompt",
            "base_model": "breeze-tts-2-gguf",
            "sample_rate": 24000,
            "adapters": [],
            "prompt": None,
            "references": [{"index": 0, "path": "../escape.wav", "audio_sha256": "0" * 64}],
            "metadata": {},
        }),
        encoding="utf-8",
    )
    with pytest.raises(VoiceBundleError, match="路径"):
        validate_voice_bundle(evil_voice, expected_model="breeze-tts-2-gguf", verify_sha256=False)


def test_voice_bundle_sha256_strict_format_and_verify_false_fallback(tmp_path: Path) -> None:
    """非 None 的非法摘要绝不静默跳过；verify_sha256=False 缺 sha256 时自动补算 64 位摘要。"""
    adapter_file = tmp_path / "src.lora.gguf"
    adapter_file.write_bytes(b"adapter-payload-strict")
    expected_adapter_sha = sha256_file(adapter_file)

    ref_wave = np.asarray([0.1, -0.2, 0.3, -0.4], dtype=np.float32)
    profile = VoiceProfile(
        voice_id="strict_v",
        model="breeze-tts-2-gguf",
        kind="hybrid",
        sample_rate=24000,
        prompt_arrays={"codes": np.asarray([[1, 2]], dtype=np.int64)},
        prompt_meta={"prompt_text": "校验测试"},
        adapters=(
            MountedAdapter(
                adapter_id="strict_v:backbone",
                stage_id="backbone",
                format="gguf_lora",
                path=adapter_file,
                sha256=expected_adapter_sha,
            ),
        ),
        references=(prompt_audio.build_voice_reference(audio=ref_wave, sample_rate=24000),),
        base_compat_fingerprint="fp-strict",
    )
    bundle_dir = save_voice_bundle(tmp_path / "strict_bundle", profile)
    manifest_path = bundle_dir / "voice_manifest.json"
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # 1. meta_sha256 篡改为短字符串 "bad" 或 "" 必须报错，绝不静默跳过。
    for bad_sha in ("bad", ""):
        broken = json.loads(json.dumps(original_manifest))
        broken["prompt"]["meta_sha256"] = bad_sha
        manifest_path.write_text(json.dumps(broken), encoding="utf-8")
        with pytest.raises(VoiceBundleError, match="摘要格式非法"):
            validate_voice_bundle(bundle_dir, expected_model="breeze-tts-2-gguf", verify_sha256=True)

    # 2. references[*].file_sha256 篡改为 "bad" 必须在加载冷参考且 verify_sha256=True 时报错。
    broken_ref = json.loads(json.dumps(original_manifest))
    broken_ref["references"][0]["file_sha256"] = "bad"
    manifest_path.write_text(json.dumps(broken_ref), encoding="utf-8")
    with pytest.raises(VoiceBundleError, match="摘要格式非法"):
        load_voice_bundle(bundle_dir, expected_model="breeze-tts-2-gguf", verify_sha256=True, include_references=True)

    # 3. adapters[*].sha256 缺失且 verify_sha256=False 时自动补算 64 位 hex，绝不 KeyError 或污染指纹。
    no_sha_manifest = json.loads(json.dumps(original_manifest))
    del no_sha_manifest["adapters"][0]["sha256"]
    manifest_path.write_text(json.dumps(no_sha_manifest), encoding="utf-8")
    loaded_no_sha = load_voice_bundle(bundle_dir, expected_model="breeze-tts-2-gguf", verify_sha256=False)
    assert loaded_no_sha.adapters[0].sha256 == expected_adapter_sha

    # 4. adapters[*].sha256 显式存在但非法时，即使 verify_sha256=False 也必须拒绝。
    bad_adapter_sha = json.loads(json.dumps(original_manifest))
    bad_adapter_sha["adapters"][0]["sha256"] = "not-valid-hex"
    manifest_path.write_text(json.dumps(bad_adapter_sha), encoding="utf-8")
    with pytest.raises(VoiceBundleError, match="sha256 格式非法"):
        load_voice_bundle(bundle_dir, expected_model="breeze-tts-2-gguf", verify_sha256=False)


def test_voice_bundle_cli_pack_and_verify(tmp_path: Path) -> None:
    """验证 `voice_bundle.main()` 的 `pack` 与 `verify` 子命令（含 Windows 盘符路径 + @scale）。"""
    adapter_file = tmp_path / "talker.lora.gguf"
    adapter_file.write_bytes(b"qwen3-talker-lora")
    out_dir = tmp_path / "packed_voice"

    rc_pack = voice_bundle.main([
        "pack",
        "--output", str(out_dir),
        "--voice-id", "spk_cli",
        "--base-model", "qwen3-tts-clone-1.7b-gguf",
        "--sample-rate", "24000",
        "--kind", "lora",
        "--compat-fingerprint", "qwen3-1.7b-fp",
        "--adapter", f"talker:gguf_lora:{adapter_file}@0.75",
    ])
    assert rc_pack == 0

    rc_verify = voice_bundle.main([
        "verify",
        str(out_dir),
        "--model", "qwen3-tts-clone-1.7b-gguf",
        "--compat-fingerprint", "qwen3-1.7b-fp",
    ])
    assert rc_verify == 0

    profile = load_voice_bundle(out_dir, expected_model="qwen3-tts-clone-1.7b-gguf")
    assert profile.kind == "lora"
    assert len(profile.adapters) == 1
    assert profile.adapters[0].stage_id == "talker"
    assert profile.adapters[0].scale == pytest.approx(0.75)
    assert AdapterMount(voice_id="spk_cli", scale=0.75).scale == pytest.approx(0.75)


def test_prompt_audio_normalize_and_load_resample(tmp_path: Path) -> None:
    """验证多声道规整、稳定哈希以及从 WAV 文件读取重采样。"""
    stereo_ch_first = np.asarray([[0.0, 0.2, 0.4], [1.0, 1.2, 1.4]], dtype=np.float32)
    np.testing.assert_allclose(prompt_audio.normalize_prompt_audio(stereo_ch_first), [0.5, 0.7, 0.9])
    np.testing.assert_allclose(prompt_audio.normalize_prompt_audio(stereo_ch_first.T), [0.5, 0.7, 0.9])

    wav_path = tmp_path / "ref.wav"
    sf.write(str(wav_path), np.linspace(-0.5, 0.5, 240, dtype=np.float32), 24000, subtype="FLOAT")
    loaded = prompt_audio.load_and_resample_audio(audio_path=wav_path, target_sample_rate=24000)
    assert loaded.dtype == np.float32
    assert loaded.shape == (240,)

    # 内存数组跨采样率重采样：16kHz 1600 点 -> 24kHz 2400 点。
    mem_wave = np.linspace(-0.25, 0.25, 1600, dtype=np.float32)
    resampled = prompt_audio.load_and_resample_audio(
        audio_data=mem_wave,
        sample_rate=16000,
        target_sample_rate=24000,
    )
    assert resampled.dtype == np.float32
    assert resampled.shape == (2400,)


# =========================================================================
# 4. VoiceStore 进程内 LRU 热缓存与冷热分离
# =========================================================================


def test_voice_store_lru_cache_hot_cold_and_external_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 VoiceStore 进程内 LRU 淘汰、零读盘命中、冷参考不污染热缓存及外部注册跨重启持久。"""
    store = VoiceStore("breeze-tts-2-gguf", root_dir=tmp_path / "voices", memory_cache_size=2)

    def _make_prompt_profile(vid: str) -> VoiceProfile:
        wave = np.asarray([0.1, -0.2, 0.3], dtype=np.float32)
        return VoiceProfile(
            voice_id=vid,
            model="breeze-tts-2-gguf",
            kind="prompt",
            sample_rate=24000,
            prompt_arrays={"codes": np.asarray([[1, 2]], dtype=np.int64)},
            prompt_meta={"prompt_text": f"text-{vid}"},
            references=(prompt_audio.build_voice_reference(audio=wave, sample_rate=24000, prompt_text=f"text-{vid}"),),
        )

    store.save_profile(_make_prompt_profile("v1"))
    store.save_profile(_make_prompt_profile("v2"))
    assert store.cached_voice_ids == ("v1", "v2")

    # 命中热缓存时严禁再次触发 load_voice_bundle 读盘。
    from streamvox.assets import voice_store as voice_store_mod

    real_loader = voice_store_mod.load_voice_bundle

    def _forbid_disk_load(*_args, **_kwargs):
        raise AssertionError("命中内存 LRU 时不应重读磁盘")

    monkeypatch.setattr(voice_store_mod, "load_voice_bundle", _forbid_disk_load)
    hit_v1 = store.get("v1", include_references=False)
    assert hit_v1 is not None
    assert hit_v1.references == ()
    # 访问 v1 后，v1 变为最新，v2 成为最久未用。
    assert store.cached_voice_ids == ("v2", "v1")

    # 按需读取冷参考音频不应污染热缓存中的 v1。
    v1_with_refs = store.get("v1", include_references=True)
    assert v1_with_refs is not None
    assert len(v1_with_refs.references) == 1
    assert store.get("v1", include_references=False).references == ()  # type: ignore[union-attr]

    # 插入 v3 触发 LRU 淘汰最久未用的 v2。
    monkeypatch.setattr(voice_store_mod, "load_voice_bundle", real_loader)
    store.save_profile(_make_prompt_profile("v3"))
    assert store.cached_voice_ids == ("v1", "v3")
    assert store.list_ids() == ["v1", "v2", "v3"]

    # 外部 LoRA 音色包以 copy_to_store=False 注册：跨实例可见，且删除仅解绑不删源目录。
    ext_adapter = tmp_path / "ext_lora.gguf"
    ext_adapter.write_bytes(b"external-lora")
    ext_profile = VoiceProfile(
        voice_id="ext_lora",
        model="breeze-tts-2-gguf",
        kind="lora",
        sample_rate=24000,
        adapters=(
            MountedAdapter(
                adapter_id="ext_lora:backbone",
                stage_id="backbone",
                format="gguf_lora",
                path=ext_adapter,
                sha256=sha256_file(ext_adapter),
            ),
        ),
        base_compat_fingerprint="fp-ext",
    )
    ext_dir = save_voice_bundle(tmp_path / "user_external_voice", ext_profile)
    store.register_bundle(ext_dir, expected_compat_fingerprint="fp-ext", copy_to_store=False)

    reloaded_store = VoiceStore("breeze-tts-2-gguf", root_dir=tmp_path / "voices", memory_cache_size=4)
    assert "ext_lora" in reloaded_store.list_ids()
    assert reloaded_store.get("ext_lora") is not None

    deleted = reloaded_store.delete(["ext_lora", "v2"])
    assert deleted == ["ext_lora", "v2"]
    assert ext_dir.is_dir()  # 外部源目录绝不被误删。
    assert not (tmp_path / "voices" / "breeze-tts-2-gguf" / "v2").exists()

    # copy_to_store=True 应独立复制到受管目录，且 exists 拦截路径穿越。
    copied = reloaded_store.register_bundle(
        ext_dir,
        voice_id="ext_copied",
        expected_compat_fingerprint="fp-ext",
        copy_to_store=True,
    )
    assert copied.bundle_dir == (tmp_path / "voices" / "breeze-tts-2-gguf" / "ext_copied").resolve()
    assert reloaded_store.exists("ext_copied") is True
    with pytest.raises(VoiceBundleError):
        reloaded_store.exists("../escape")

    # memory_cache_size=0 禁用内存缓存但仍正常读写磁盘。
    uncached_store = VoiceStore("breeze-tts-2-gguf", root_dir=tmp_path / "voices", memory_cache_size=0)
    assert uncached_store.get("v1") is not None
    assert uncached_store.cached_voice_ids == ()

    # 外部原位注册覆盖同名旧托管音色时，必须清理旧托管目录，防止清缓存/重启后幽灵复活。
    reloaded_store.register_bundle(
        ext_dir,
        voice_id="v1",
        expected_compat_fingerprint="fp-ext",
        copy_to_store=False,
        overwrite=True,
    )
    assert not (tmp_path / "voices" / "breeze-tts-2-gguf" / "v1").exists()
    reloaded_store.clear_memory_cache()
    after_reload = reloaded_store.get("v1", include_references=False)
    assert after_reload is not None
    assert after_reload.kind == "lora"
    assert after_reload.bundle_dir == ext_dir.resolve()

    # 共用 validate_voice_id 契约：非 str 抛 TypeError，空串或越界路径抛 VoiceBundleError。
    with pytest.raises(TypeError):
        validate_voice_id(123)  # type: ignore[arg-type]
    with pytest.raises(VoiceBundleError):
        validate_voice_id("   ")
    with pytest.raises(VoiceBundleError):
        reloaded_store.exists("")


# =========================================================================
# 5. 下载与固定版本下载安全边界回归
# =========================================================================


def test_assets_download_atomic_publish_and_cancel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """验证资产层下载支持阶段回调、原子发布与取消保护现有目录。"""
    snapshot = tmp_path / "remote" / "snapshot"
    asset = snapshot / "ckpt" / "weights.bin"
    asset.parent.mkdir(parents=True)
    asset.write_bytes(b"new-weights")
    manifest = {
        "schema_version": 2,
        "model": "fake-assets-model",
        "sources": ["local"],
        "assets": [
            {
                "path": "ckpt/weights.bin",
                "sha256": hashlib.sha256(b"new-weights").hexdigest(),
                "role": "runtime_required",
                "stage": "backbone",
                "variant": "default",
            },
            {"path": "ckpt/unused.bin", "sha256": "0" * 64, "role": "offline_only"},
            {"path": "ckpt/not_published.cuda_bf16.onnx", "sha256": "1" * 64, "role": "optional_cuda"},
        ],
    }
    (snapshot / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setitem(download.DEFAULT_MODELSCOPE_REPOS, "fake-assets-model", "fake/repo")
    monkeypatch.setattr(download, "_resolve_modelscope_snapshot_download", lambda: lambda **_: snapshot)

    events: list[download.DownloadProgress] = []
    res = download.download_model(
        model="fake-assets-model",
        target=tmp_path / "models",
        cache_dir=tmp_path / "cache",
        progress_callback=events.append,
    )
    assert res.downloaded_files == [res.target_dir / "ckpt" / "weights.bin"]
    assert events[-1].phase == "complete"
    published_manifest = json.loads((res.target_dir / "manifest.json").read_text(encoding="utf-8"))
    assert published_manifest["assets"][0]["stage"] == "backbone"
    assert published_manifest["assets"][0]["role"] == "runtime_required"

    # 取消下载不应破坏已发布版本。
    cancel_event = Event()

    def _cancel_on_copy(evt: download.DownloadProgress) -> None:
        if evt.phase == "copy":
            cancel_event.set()

    with pytest.raises(download.DownloadCancelled):
        download.download_model(
            model="fake-assets-model",
            target=tmp_path / "models",
            cache_dir=tmp_path / "cache",
            progress_callback=_cancel_on_copy,
            cancel_event=cancel_event,
        )
    assert (res.target_dir / "ckpt" / "weights.bin").read_bytes() == b"new-weights"


def test_assets_pinned_snapshot_resume_legal_files_and_path_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证固定提交下载的 206 断点续传、法律文件保存与越界路径拒绝。"""
    payload = b"pinned-weights-data"
    digest = hashlib.sha256(payload).hexdigest()
    license_bytes = b"model-license"
    manifest_bytes = json.dumps({
        "schema_version": 2,
        "model": "fake",
        "assets": [
            {"path": "ckpt/weights.bin", "sha256": digest, "role": "runtime_required"},
            {"path": "ckpt/offline.bin", "sha256": "f" * 64, "role": "offline_only"},
            {"path": "ckpt/missing.cuda_bf16.onnx", "sha256": "e" * 64, "role": "optional_cuda"},
        ],
    }).encode("utf-8")
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    revision = "a" * 40

    partial = tmp_path / revision / manifest_hash / "ckpt" / "weights.bin.part"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(payload[:6])

    class _Resp:
        def __init__(self, content=b"", payload_json=None, status=200, headers=None):
            self.content = content
            self._json = payload_json
            self.status_code = status
            self.headers = headers or {}

        def raise_for_status(self):
            pass

        def json(self):
            return self._json

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def iter_content(self, chunk_size):
            _ = chunk_size
            yield self.content

    class _Session(_Resp):
        def get(self, url, *, params, headers=None, **_):
            if url.endswith("/files"):
                return _Resp(payload_json={
                    "Data": {
                        "Files": [
                            {"Path": "ckpt/weights.bin", "Sha256": digest, "Size": len(payload), "Type": "blob"},
                            {
                                "Path": "MODEL_LICENSE.md",
                                "Sha256": hashlib.sha256(license_bytes).hexdigest(),
                                "Size": len(license_bytes),
                                "Type": "blob",
                            },
                        ]
                    }
                })
            if params["FilePath"] == "manifest.json":
                return _Resp(content=manifest_bytes)
            if params["FilePath"] == "MODEL_LICENSE.md":
                return _Resp(content=license_bytes)
            assert headers == {"Range": "bytes=6-"}
            return _Resp(
                content=payload[6:],
                status=206,
                headers={"Content-Range": f"bytes 6-{len(payload) - 1}/{len(payload)}"},
            )

    monkeypatch.setattr(pinned_download.requests, "Session", _Session)
    snap = pinned_download.download_pinned_snapshot(
        repository="fake/repo",
        revision=revision,
        expected_manifest_sha256=manifest_hash,
        cache_dir=tmp_path,
        report=lambda *_: None,
        check_cancelled=lambda: None,
    )
    assert (snap / "ckpt" / "weights.bin").read_bytes() == payload
    assert (snap / "MODEL_LICENSE.md").read_bytes() == license_bytes

    # 校验拒绝越界许可路径。
    class _EvilSession(_Resp):
        def get(self, url, *, params, **_):
            if not url.endswith("/files"):
                return _Resp(content=manifest_bytes)
            return _Resp(payload_json={
                "Data": {
                    "Files": [
                        {"Path": "ckpt/weights.bin", "Sha256": digest, "Size": len(payload), "Type": "blob"},
                        {"Path": "../LICENSE", "Sha256": digest, "Size": len(payload), "Type": "blob"},
                    ]
                }
            })

    monkeypatch.setattr(pinned_download.requests, "Session", _EvilSession)
    with pytest.raises(ValueError, match="路径越界"):
        pinned_download.download_pinned_snapshot(
            repository="fake/repo",
            revision=revision,
            expected_manifest_sha256=manifest_hash,
            cache_dir=tmp_path / "evil",
            report=lambda *_: None,
            check_cancelled=lambda: None,
        )
