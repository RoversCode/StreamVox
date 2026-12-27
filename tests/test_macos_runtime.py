"""Mac 运行时契约。跨平台模拟只用于设备决策，不替代原生合成。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

from streamvox import hardware, native_assets
from streamvox.backends.device import build_execution_plan


def test_darwin_memory_does_not_call_linux_sysconf(monkeypatch):
    monkeypatch.setattr(hardware, "platform", SimpleNamespace(system=lambda: "Darwin"))
    monkeypatch.setattr(hardware, "os", SimpleNamespace(name="posix", sysconf=pytest.fail))
    memory = SimpleNamespace(total=16 << 30, available=7 << 30)
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(virtual_memory=lambda: memory))
    assert hardware._probe_ram_bytes() == (memory.total, memory.available)


@pytest.mark.parametrize("arch,tag", [("arm64", "macosx_15_0_arm64"), ("x86_64", "macosx_15_0_x86_64")])
def test_mac_tag_is_native_and_not_universal(monkeypatch, arch, tag):
    import setuptools
    import platform

    monkeypatch.setattr(setuptools, "setup", lambda **kw: None)
    module = runpy.run_path(str(Path(__file__).parents[1] / "setup.py"))
    command = module["StreamVoxBdistWheel"](setuptools.Distribution())
    command.finalize_options()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: arch)
    assert command.root_is_pure is False
    assert command.get_tag() == ("cp312", "none", tag)


def test_apple_mixed_precision_is_explicit_and_rejects_conflicting_devices(monkeypatch):
    import platform

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(platform, "machine", lambda: "arm64")
    def create(**kw):
        return build_execution_plan(families=("llama", "onnx"), precision="apple_mixed", **kw)
    p = create(device="auto")
    assert p.get("llama").backend_preference == "metal"
    assert p.get("onnx").backend_preference == "cpu"
    assert p.precision.value == "apple_mixed"
    for opts in ({"device": "cpu"}, {"llama_backend": "cuda"}, {"llama_backend": "cpu"},
                 {"onnx_provider": "cuda"}, {"device": "gpu:1"}):
        with pytest.raises(ValueError, match="apple_mixed"):
            create(**{"device": "auto", **opts})
    monkeypatch.setattr(platform, "machine", lambda: "x86_64")
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        create(device="auto")
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(RuntimeError, match="Apple Silicon"):
        create(device="auto")


def test_mac_archive_is_pinned_and_invalid_cache_is_rejected(tmp_path):
    archive = native_assets.macos_archive("arm64")
    assert archive.filename == "llama-b8683-bin-macos-arm64.tar.gz"
    assert archive.sha256 == "c00f88a97d289338e98d4ccf16ffeccd9aeb95afd7da84d1f79c96a7ccdfbbcb"
    (tmp_path / archive.filename).write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="摘要"):
        native_assets.download_archive(archive, tmp_path)
    with pytest.raises(ValueError, match="macOS"):
        native_assets.macos_archive("other")


def test_macos_native_integrity_rejects_mixed_or_changed_assets(tmp_path):
    names = native_assets.macos_library_names("arm64")
    assert "libggml-metal.dylib" in names
    assert "libggml-metal.dylib" not in native_assets.macos_library_names("x86_64")
    digests = {}
    for name in names:
        (tmp_path / name).write_bytes(name.encode())
        digests[name] = hashlib.sha256(name.encode()).hexdigest()
    info = native_assets.macos_native_manifest("arm64", digests)
    (tmp_path / "native-manifest.json").write_text(json.dumps(info))
    native_assets.validate_macos_directory(tmp_path, "arm64")
    wrong = tmp_path / "ggml-cuda.dll"
    wrong.touch()
    with pytest.raises(ValueError):
        native_assets.validate_macos_directory(tmp_path, "arm64")
    wrong.unlink()
    (tmp_path / "libllama.dylib").write_bytes(b"changed")
    with pytest.raises(ValueError, match="libllama"):
        native_assets.validate_macos_directory(tmp_path, "arm64")


def test_metal_uses_statically_registered_mtl_name():
    from streamvox.backends.llama.native import NativeLibrary

    native = object.__new__(NativeLibrary)
    native.ggml_backend_reg_by_name = lambda key: 123 if key == b"MTL" else None
    assert native._load_backend("metal") == 123


def test_sdk_import_and_resampling_avoid_scipy_and_llvm():
    import subprocess

    script = """
import sys, streamvox, numpy as np
from streamvox.assets.prompt_audio import load_and_resample_audio
from streamvox.families.moss_tts_nano.common import resample_and_match_channels
from streamvox.utils.mel import MelExtractor
MelExtractor()
x = np.ones(8000, dtype=np.float32)
assert load_and_resample_audio(audio_data=x, sample_rate=16000, target_sample_rate=24000).size == 12000
assert resample_and_match_channels(x, 16000, 48000, 2).shape == (1, 2, 24000)
assert not {"scipy.signal", "scipy.fft", "numba", "librosa", "mlx.core"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=Path(__file__).parents[1])


@pytest.mark.parametrize("src,dst", [(44100, 24000), (24000, 44100), (16000, 48000), (48000, 44100)])
def test_resampling_preserves_librosa_hq_and_length(src, dst):
    import librosa
    import numpy as np

    from streamvox.assets.prompt_audio import resample_channel

    for n in (257, 8013):
        x = np.random.default_rng(7).normal(size=n).astype(np.float32)
        expected = librosa.resample(x, orig_sr=src, target_sr=dst)
        np.testing.assert_array_equal(resample_channel(x, orig_sr=src, target_sr=dst), expected)


def test_qwen_mel_uses_original_window_and_fft():
    import numpy as np
    from scipy.fft import rfft
    from scipy.signal.windows import hann
    from streamvox.utils.mel import MelExtractor

    audio = np.random.default_rng(47).normal(size=24000).astype(np.float32)
    extractor = MelExtractor()
    window = hann(1024, sym=False).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(audio, 384, mode="reflect"), 1024)[::256]
    spectrum = rfft(frames * window, n=1024, axis=1)
    magnitude = np.sqrt(np.abs(spectrum) ** 2 + 1e-9).T
    expected = np.log(np.maximum(extractor.mel_basis @ magnitude, 1e-5)).T
    np.testing.assert_array_equal(extractor.extract(audio), expected)


def test_legacy_audio_reader_handles_interleaved_stereo_and_closes(monkeypatch, tmp_path):
    import audioread
    import numpy as np
    import soundfile
    from streamvox.assets.prompt_audio import read_audio_file

    x = np.array([[0, -1], [-32768, 32767], [1400, -1221]], dtype="<i2")
    class Reader:
        channels = 2
        samplerate = 48000
        closed = False

        def __iter__(self):
            buf = x.tobytes()
            yield buf[:3]
            yield buf[3:]

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    def unsupported(*args, **kwargs):
        raise soundfile.SoundFileRuntimeError("unsupported")

    reader = Reader()
    monkeypatch.setattr(soundfile, "read", unsupported)
    monkeypatch.setattr(audioread, "audio_open", lambda path: reader)
    y, rate = read_audio_file(tmp_path / "ref.aac")
    assert rate == 48000 and reader.closed
    np.testing.assert_array_equal(y, x.astype(np.float32) / 32768)


def test_verified_hash_cache_rechecks_replaced_file(tmp_path):
    from streamvox.assets.model_bundle import sha256_file
    from streamvox.assets.verified_files import cached_sha256

    file = tmp_path / "model"
    file.write_bytes(b"first")
    assert cached_sha256(file) == sha256_file(file)
    new_file = tmp_path / "replacement"
    new_file.write_bytes(b"other")
    new_file.replace(file)
    assert cached_sha256(file) == hashlib.sha256(b"other").hexdigest()


def test_apple_reports_real_performance_cores_and_metal(monkeypatch):
    from streamvox import environment
    from streamvox.backends import device

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(device, "os", SimpleNamespace(name="posix"))
    monkeypatch.setattr(environment.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(environment.platform, "machine", lambda: "arm64")
    assert environment.detect_runtime_environment().preferred_backend == "metal"
    assert environment.resolve_backend("gpu") == "metal"
    assert environment.resolve_backend("cpu") == "cpu"
    monkeypatch.setattr(device, "_cached_topology", None)
    monkeypatch.setattr(device, "_available_logical_cpu_count", lambda: 10)
    monkeypatch.setattr(device, "_darwin_core_count",
                        {"hw.physicalcpu": 10, "hw.perflevel0.physicalcpu": 4}.get)
    assert device.detect_cpu_topology() == device.CpuTopology(10, 10, 1, 10, 4)
    monkeypatch.setattr(environment.platform, "machine", lambda: "x86_64")
    assert environment.detect_runtime_environment().preferred_backend == "cpu"


def test_apple_mixed_command_line_has_no_implicit_cpu_override(monkeypatch, tmp_path):
    import streamvox
    from example import synthesize

    ref = tmp_path / "ref.wav"
    ref.touch()
    seen = {}

    def stop_after_parse(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("parsed")

    monkeypatch.setattr(streamvox, "TTSEngine", stop_after_parse)
    monkeypatch.setattr(sys, "argv", [
        "synthesize", "--reference-audio", str(ref), "--reference-text", "你好",
        "--text", "你好", "--precision", "apple_mixed",
    ])
    with pytest.raises(RuntimeError, match="parsed"):
        synthesize.main()
    assert seen["precision"] == "apple_mixed" and seen["device"] == "auto"
    assert seen["llama_backend"] is None and seen["onnx_provider"] is None


def test_macos_wheel_audit_rejects_wrong_platform_and_unlisted_native_assets(tmp_path):
    from streamvox.release_audit import audit_macos_wheel, _verify_macos_payload

    with pytest.raises(ValueError, match="平台"):
        audit_macos_wheel(tmp_path / "streamvox-0-py3-none-any.whl", tmp_path, arch="arm64")
    names = native_assets.macos_library_names("arm64")
    native = {name: hashlib.sha256(name.encode()).hexdigest() for name in names}
    files = {f"streamvox/bin/{k}": v for k, v in native.items()}
    files["streamvox/bin/native-manifest.json"] = "unused"
    _verify_macos_payload(files, {}, native)
    for extra in ("streamvox/bin/plugin.dylib", "streamvox/hidden.dll", "streamvox/ckpt/w.gguf", "x.bin"):
        with pytest.raises(ValueError, match="清单"):
            _verify_macos_payload({**files, extra: "unexpected"}, {}, native)
    files["streamvox/bin/libllama.dylib"] = "broken"
    with pytest.raises(ValueError, match="清单"):
        _verify_macos_payload(files, {}, native)


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS benchmark uses Darwin resource counters")
@pytest.mark.parametrize("variant", ["original", "realtime"])
def test_mac_benchmark_reports_the_actual_installation_id(tmp_path, monkeypatch, variant, capsys):
    from contextlib import nullcontext
    import numpy as np
    import streamvox
    from tools import benchmark_macos

    family = "breeze-tts-2-gguf"
    selected = streamvox.list_model_variants(family)[variant]
    ref, output = tmp_path / "ref.wav", tmp_path / "results.json"
    ref.touch()

    def stream(*args, **kwargs):
        yield np.ones(1920, dtype=np.float32)

    engine = SimpleNamespace(
        model=family, model_id=selected, precision=SimpleNamespace(value="apple_mixed"),
        sample_rate=24000, actual_backends={}, create_voice=lambda *a, **kw: "benchmark",
        stream=stream,
        last_telemetry=SimpleNamespace(prefix_cache_hit=False, prefill_ms=1.0, frames_generated=1),
    )

    def open_engine(**options):
        assert options["model"] == family and options["variant"] == variant
        return nullcontext(engine)

    monkeypatch.setattr(streamvox, "TTSEngine", open_engine)
    monkeypatch.setattr(sys, "argv", [
        "benchmark_macos", "--model", family, "--variant", variant,
        "--reference-audio", str(ref), "--reference-text", "你好", "--json", str(output),
    ])
    benchmark_macos.main()
    info = json.loads(output.read_text(encoding="utf-8"))
    assert info["model"] == family and info["model_id"] == selected
    assert selected in capsys.readouterr().out


def test_mac_benchmark_distinguishes_first_chunk_from_playback_shortage():
    import numpy as np
    from tools.benchmark_macos import measure_stream

    pcm = [np.zeros(0, "f"), np.ones(80, "f"), np.ones(160, "f"), np.ones(160, "f")]
    # 首个非空块在 100 ms 到达，第二块在 220 ms 才到，播放需要多缓冲 40 ms。
    ticks = iter([0.0, .1, .22, .30, .31])
    result, audio = measure_stream(iter(pcm), 1000, clock=lambda: next(ticks))
    assert result["first_ms"] == 100
    assert result["extra_buffer_ms"] == 40
    assert result["duration_s"] == .4
    assert result["rtf"] == .775
    assert len(result["chunks"]) == 3
    assert audio.shape == (400,)


def test_mac_benchmark_rejects_empty_silent_or_invalid_pcm():
    import numpy as np
    from tools.benchmark_macos import measure_stream

    for x in ([], [np.zeros(16)], [np.array([1, np.nan])], [np.ones((2, 2))]):
        with pytest.raises(ValueError):
            measure_stream(iter(x), 24000)


@pytest.mark.parametrize("device", ["auto", "gpu", "gpu:0"])
def test_default_precision_selects_metal_on_apple_silicon(monkeypatch, device):
    from streamvox.backends import device as implementation
    from streamvox.backends.device import default_engine_precision, PrecisionPolicy

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(implementation.platform, "machine", lambda: "arm64")
    policy = default_engine_precision(device, llama_backend=None, onnx_provider=None)
    assert policy is PrecisionPolicy.APPLE_MIXED
    plan = build_execution_plan(device=device, families=("llama", "onnx"), precision=policy)
    assert plan.get("llama").backend_preference == "metal"


def test_darwin_base_install_selects_the_accelerated_dependencies():
    import tomllib
    from packaging.requirements import Requirement

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())["project"]
    arm = {"sys_platform": "darwin", "platform_machine": "arm64"}
    requirements = (Requirement(raw) for raw in project["dependencies"])
    packages = {r.name for r in requirements if r.marker is None or r.marker.evaluate(arm)}
    assert {"mlx", "onnxruntime", "soxr"} <= packages
    assert "librosa" not in packages


def test_command_line_defaults_to_auto_without_overriding_engine_policy(tmp_path, monkeypatch):
    import streamvox
    from example import synthesize

    media = tmp_path / "reference.wav"
    media.touch()
    seen = {}
    def fake(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")
    monkeypatch.setattr(streamvox, "TTSEngine", fake)
    monkeypatch.setattr(sys, "argv", ["synthesize", "--reference-audio", str(media),
                                    "--reference-text", "你好", "--text", "测试。"])
    with pytest.raises(RuntimeError, match="stop"):
        synthesize.main()
    assert seen["device"] == "auto"
    assert seen.get("precision") is None and seen["llama_backend"] is None


def test_native_breeze_does_not_report_an_unused_onnx_backend():
    from streamvox.families.breeze.runtime import BreezeRuntime

    runtime = SimpleNamespace(
        _apple_worker=object(),
        _native={"mimi_encoder": object()},
        _vocoder=None,
        _text_encoder=None,
        _audio_encoder_providers=(),
        _audio_embedding_fallback=None,
        _depth_conditioner_fallback=None,
        onnx_backend="cpu",
        gguf_backend="metal",
    )
    status = BreezeRuntime._build_backend_status(runtime).to_public_dict()
    assert "onnx" not in status and "llama" not in status
    assert "audio_encoder" in status["mlx"]
    # A legacy bundle with a real fallback session should still report it.
    runtime._audio_encoder_providers = ("CPUExecutionProvider",)
    runtime._native = {}
    assert BreezeRuntime._build_backend_status(runtime).to_public_dict()["onnx"] == "cpu"


def test_native_qwen_requires_no_gguf_or_onnx_backend_selection(tmp_path, monkeypatch):
    from streamvox.families.qwen3 import runtime as module

    def unused(*args, **kwargs):
        pytest.fail("GGUF and ONNX stages are absent")

    monkeypatch.setattr(module, "select_llama_backend", unused)
    monkeypatch.setattr(module, "select_onnx_backend", unused)
    monkeypatch.setattr(
        module,
        "apple_components",
        lambda bundle, root, *names, enabled: {n: root / (n + ".mlx.json") for n in names},
    )
    model = SimpleNamespace(
        model_name="qwen3-tts-clone-0.6b-gguf",
        model_dir=tmp_path,
        precision=module.PrecisionPolicy.APPLE_MIXED,
        execution_plan={},
        model_spec=SimpleNamespace(core_subdir="clone_0.6B"),
        config=SimpleNamespace(
            paths=SimpleNamespace(tokenizer_filename="tokenizer.json"),
            llama_cpu_threads=1,
            llama_cpu_threads_batch=1,
        ),
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"apple": {"mode": "bf16-indexed-stream"}}))
    validation = SimpleNamespace(manifest_path=manifest, asset_paths=())
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        module.Qwen3Runtime._init_components(model, validation)
