"""验证 Breeze2 家族声明的输入边界、VoiceStore 持久化、参数归一化与 TTSEngine 协作。"""

from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from streamvox import TTSEngine, VoiceProfile
from streamvox.assets.voice_store import VoiceStore
from streamvox.backends.device import BackendStatus, build_execution_plan
from streamvox.families import FamilyRegistry, RuntimeInfo, default_registry
from streamvox.families.breeze import BreezeTTS2GGUFFamily


@pytest.fixture
def family():
    """创建不加载模型资源的 Breeze2 家族声明实例。"""
    return BreezeTTS2GGUFFamily()


@pytest.mark.parametrize("backend", ["auto", "cpu", "cuda"])
def test_text_backend_configuration_is_explicit(backend):
    """默认优先可用的显卡文本资产，并保留明确的处理器选择。"""
    assert BreezeTTS2GGUFFamily().text_encoder_backend == "auto"
    assert BreezeTTS2GGUFFamily(text_encoder_backend=backend).text_encoder_backend == backend


@pytest.mark.parametrize("backend", ["directml", "gpu", "unknown"])
def test_text_backend_rejects_unsupported_configuration(backend):
    """不支持的文本后端必须在模型加载之前拒绝。"""
    with pytest.raises(ValueError, match="text_encoder_backend"):
        BreezeTTS2GGUFFamily(text_encoder_backend=backend)


def test_import_keeps_heavy_dependencies_lazy():
    """导入家族声明包不应加载 onnxruntime 或 torch。"""
    script = (
        "import sys; import streamvox; before = set(sys.modules); import streamvox.families.breeze; "
        "assert 'onnxruntime' not in set(sys.modules) - before; assert 'torch' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_builtin_registry_uses_gguf_model_contract(family):
    """内置注册表应完成 6 个内置模型登记，并统一使用混合后端名称。"""
    assert family.model_name == "breeze-tts-2-gguf"
    assert isinstance(default_registry.get(family.model_name), BreezeTTS2GGUFFamily)
    assert "breeze-tts-2-onnx" not in default_registry.list_models()
    assert family.required_backends == ("llama", "onnx")
    assert family.supported_adapter_stages == ("backbone", "depth")


@pytest.mark.parametrize(
    "device,mode,index",
    [
        ("auto", "auto", None),
        ("cpu", "cpu", None),
        ("gpu", "gpu", 0),
        ("gpu:3", "gpu", 3),
        (" GPU:2 ", "gpu", 2),
    ],
)
def test_execution_plan_preserves_device_intent(family, device, mode, index):
    """统一设备参数应分别传给 llama 与 onnx 运行目标。"""
    plan = build_execution_plan(device, families=family.required_backends)
    assert plan.raw_device == device
    assert set(plan.targets) == {"llama", "onnx"}
    for backend_family in ("llama", "onnx"):
        target = plan.get(backend_family)
        assert (target.mode, target.device_index) == (mode, index)
        assert target.backend_preference is None


@pytest.mark.parametrize("device", [None, 1, "", "cuda", "gpu:-1", "gpu:1.2", "gpu:", "gpu:²"])
def test_execution_plan_rejects_invalid_device(family, device):
    """错误的设备表达应在加载模型前被拒绝。"""
    with pytest.raises((TypeError, ValueError)):
        build_execution_plan(device, families=family.required_backends)


@pytest.mark.parametrize("backend", ["cpu", "cuda", "vulkan", "metal"])
def test_execution_plan_keeps_llama_backend_separate_from_onnx(family, backend):
    """主干后端不能覆盖 ONNX 组件的默认设备意图。"""
    plan = build_execution_plan("gpu:2", families=family.required_backends, llama_backend=backend)
    assert plan.get("llama").backend_preference == backend
    assert plan.get("onnx").backend_preference is None
    assert (plan.get("onnx").mode, plan.get("onnx").device_index) == ("gpu", 2)


@pytest.mark.parametrize("backend", ["", "auto", "dml", "rocm", 1])
def test_execution_plan_rejects_unsupported_llama_backend(family, backend):
    """非法的主干后端应在加载模型资源之前失败。"""
    with pytest.raises((TypeError, ValueError), match="llama_backend"):
        build_execution_plan("cpu", families=family.required_backends, llama_backend=backend)


def test_hardware_advice_keeps_minimum_capacity_unverified(family):
    """混合后端的资源建议保持公开规格且明确标注按实际配置另行评估。"""
    profile = family.get_hardware_profile()
    assert "短句" in profile.notes
    assert "另行评估" in profile.notes
    assert profile.profile_id == "breeze-tts-2-gguf"
    assert profile.min_vram_gb == profile.min_ram_gb == 0.0
    assert profile.recommended_ram_gb >= profile.min_ram_gb


def test_voice_store_round_trip_preserves_codes_text_and_references(family, tmp_path, monkeypatch):
    """VoiceStore 往返保留编码、转录与独立冷参考波形。"""
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    encoded_audio = []
    prepared = []

    def encode_reference(audio):
        encoded_audio.append(audio)
        return np.arange(48, dtype=np.int64).reshape(3, 16)

    runtime = SimpleNamespace(
        sample_rate=24000,
        runtime_info=RuntimeInfo(
            model=family.model_name,
            family="BreezeTTS2GGUFFamily",
            bundle_loaded=True,
            asset_count=0,
            compat_fingerprint="breeze-fp",
        ),
        encode_reference=encode_reference,
        prepare_reference=prepared.append,
    )
    stereo = np.asarray([[0.0, 0.2, 0.4], [1.0, 1.2, 1.4]], dtype=np.float64)
    profile = family.create_voice(
        runtime,
        voice_id="参考角色",
        sample_rate=24000,
        audio_data=stereo,
        prompt_text=" [笑]完整参考转录。 ",
    )
    store = VoiceStore(family.model_name)
    store.save_profile(profile)
    hot = store.get("参考角色", include_references=False)
    full = store.get("参考角色", include_references=True)

    np.testing.assert_allclose(encoded_audio[0], [0.5, 0.7, 0.9])
    assert encoded_audio[0].dtype == np.float32
    assert encoded_audio[0].flags.c_contiguous
    assert prepared[0] is profile
    assert hot is not None and hot.references == ()
    assert hot.model == "breeze-tts-2-gguf"
    assert hot.prompt_meta["prompt_text"] == " [笑]完整参考转录。 "
    np.testing.assert_array_equal(hot.prompt_arrays["audio_codes"], profile.prompt_arrays["audio_codes"])
    assert full is not None and len(full.references) == 1
    assert full.references[0].prompt_text == " [笑]完整参考转录。 "
    np.testing.assert_allclose(full.references[0].audio, encoded_audio[0])


def test_default_voice_has_no_reference(family):
    """无参考默认音色供纯文本和指令设计共用。"""
    default = family.create_default_voice(
        SimpleNamespace(
            sample_rate=24000,
            runtime_info=RuntimeInfo(
                model=family.model_name,
                family="BreezeTTS2GGUFFamily",
                bundle_loaded=True,
                asset_count=0,
                compat_fingerprint="breeze-fp",
            ),
        )
    )
    assert default.prompt_arrays["audio_codes"].shape == (0, 16)
    assert default.prompt_arrays["audio_codes"].dtype == np.int64
    assert default.prompt_meta.get("prompt_text") is None


@pytest.mark.parametrize(
    "changes",
    [
        {"audio_data": [np.ones(8)]},
        {"audio_path": ["ref.wav"], "audio_data": None},
        {"sample_rate": [24000]},
        {"prompt_text": ["完整转录"]},
        {"audio_path": "ref.wav"},
        {"audio_data": None},
        {"sample_rate": None},
        {"sample_rate": True},
        {"sample_rate": 0},
        {"sample_rate": -24000},
        {"sample_rate": 24000.0},
        {"prompt_text": None},
        {"prompt_text": " \n "},
        {"prompt_text": 1},
        {"voice_id": " "},
        {"audio_data": np.asarray([])},
        {"audio_data": np.asarray([np.nan])},
        {"audio_data": np.asarray([np.inf])},
        {"audio_data": np.zeros((1, 2, 3))},
        {"audio_data": np.asarray([1j])},
        {"audio_data": np.asarray(["语音"])},
    ],
)
def test_create_voice_rejects_bad_reference_before_encoding(family, changes):
    """非法输入不能触发昂贵的音频编码。"""
    parameters = dict(
        voice_id="角色",
        sample_rate=24000,
        audio_data=np.ones(8, dtype=np.float32),
        prompt_text="完整转录",
    )
    parameters.update(changes)
    runtime = SimpleNamespace(
        sample_rate=24000,
        encode_reference=lambda _audio: pytest.fail("非法输入不应触发编码"),
    )
    with pytest.raises((TypeError, ValueError)):
        family.create_voice(runtime, **parameters)


def test_create_voice_resamples_file_to_codec_rate(family, tmp_path):
    """文件头采样率优先于调用参数，并规整成编码器需要的单声道。"""
    import soundfile as sf

    path = tmp_path / "reference.wav"
    sf.write(path, np.full((240, 2), 0.25, dtype=np.float32), 12000, subtype="FLOAT")
    received = []
    runtime = SimpleNamespace(
        sample_rate=24000,
        runtime_info=RuntimeInfo(
            model=family.model_name,
            family="BreezeTTS2GGUFFamily",
            bundle_loaded=True,
            asset_count=0,
            compat_fingerprint="breeze-fp",
        ),
        encode_reference=lambda audio: received.append(audio) or np.zeros((1, 16), dtype=np.int64),
        prepare_reference=lambda _voice: None,
    )
    profile = family.create_voice(runtime, voice_id="文件角色", sample_rate=48000, audio_path=str(path), prompt_text="完整转录")
    assert profile.sample_rate == 24000
    assert received[0].shape == (480,)
    assert received[0].dtype == np.float32
    np.testing.assert_array_equal(profile.references[0].audio, received[0])


def test_defaults_keep_two_sampling_distributions_independent(family):
    """时间层与深度层应保留各自的采样默认值。"""
    values = family.normalize_synthesize_kwargs()
    assert values == {
        "instruction": "",
        "cfg_scale": 1.0,
        "temperature": 0.9,
        "top_k": 50,
        "top_p": 1.0,
        "depth_temperature": 0.9,
        "depth_top_k": 50,
        "depth_top_p": 1.0,
        "repetition_penalty": 1.1,
        "max_new_tokens": 750,
        "seed": None,
        "do_sample": True,
        "chunk_frames": 2,
        "first_chunk_frames": None,
        "speaker_slot": None,
        "stream": True,
    }


@pytest.mark.parametrize(
    "name,value",
    [
        ("instruction", None),
        ("instruction", 7),
        ("cfg_scale", -1),
        ("cfg_scale", float("inf")),
        ("temperature", 0),
        ("temperature", float("nan")),
        ("temperature", True),
        ("top_k", -1),
        ("top_k", 1.5),
        ("top_k", True),
        ("top_p", 0),
        ("top_p", 1.1),
        ("depth_temperature", 0),
        ("depth_temperature", float("inf")),
        ("depth_top_k", -1),
        ("depth_top_k", 1.5),
        ("depth_top_p", 0),
        ("depth_top_p", 1.01),
        ("repetition_penalty", 0),
        ("repetition_penalty", float("nan")),
        ("max_new_tokens", 0),
        ("max_new_tokens", 751),
        ("max_new_tokens", True),
        ("seed", -1),
        ("seed", 1.2),
        ("seed", True),
        ("do_sample", 1),
        ("chunk_frames", 0),
        ("chunk_frames", 26),
        ("chunk_frames", 2.0),
        ("mode", "voice_clone"),
        ("unknown", 1),
    ],
)
def test_sampling_parameters_reject_invalid_values(family, name, value):
    """采样数值越界和未知参数都应清晰失败。"""
    with pytest.raises((TypeError, ValueError)):
        family.normalize_synthesize_kwargs(**{name: value})


def test_synthesize_preserves_parameters_text_and_audio(family):
    """家族入口不应改写两级分布、指令、事件符号或音频内容。"""
    voice = VoiceProfile(
        voice_id="参考角色",
        model=family.model_name,
        kind="prompt",
        sample_rate=24000,
        prompt_arrays={"audio_codes": np.arange(32, dtype=np.int64).reshape(2, 16)},
        prompt_meta={"prompt_text": "[笑]完整参考转录。"},
    )
    expected = {
        "instruction": " [笑]柔和、自然。 ",
        "cfg_scale": 0.0,
        "temperature": 0.7,
        "top_k": 13,
        "top_p": 0.8,
        "depth_temperature": 1.2,
        "depth_top_k": 7,
        "depth_top_p": 0.6,
        "repetition_penalty": 1.05,
        "max_new_tokens": 123,
        "seed": 0,
        "do_sample": False,
        "chunk_frames": 25,
        "first_chunk_frames": None,
        "speaker_slot": None,
        "stream": False,
    }
    received = {}
    audio = np.asarray([0.0, -0.0, 1.25, -1.25], dtype=np.float32)

    def synthesize(**kwargs):
        received.update(kwargs)
        yield audio

    runtime = SimpleNamespace(synthesize=synthesize)
    chunks = list(family.synthesize(runtime, text="[sigh!]你好<|laugh|>。", voice=voice, **expected))
    assert received == {
        "text": "[sigh!]你好<|laugh|>。",
        "voice": voice,
        "adapters": (),
        "telemetry": None,
        **expected,
    }
    assert chunks[0] is audio
    assert chunks[0].tobytes() == audio.tobytes()


def test_text_preprocess_preserves_event_markers(family):
    """额外清理与分段不能改变上游文本和事件标记。"""
    assert family.get_text_preprocess_config() is None


@pytest.mark.parametrize(
    "device,llama_backend,onnx_provider,llama_mode,onnx_mode,index",
    [
        ("cpu", "cpu", "cpu", "cpu", "cpu", None),
        ("cpu", "cpu", "cuda", "cpu", "gpu", 0),
        ("gpu:2", "vulkan", "cpu", "gpu", "cpu", 2),
    ],
)
@pytest.mark.parametrize("text_encoder_backend", ["cpu", "cuda"])
def test_local_bundle_engine_uses_fake_runtime_and_voice_store(
    tmp_path, monkeypatch, device, llama_backend, onnx_provider, llama_mode, onnx_mode, index, text_encoder_backend,
):
    """通过真实 TTSEngine 入口验证目录、执行计划、参数与 VoiceStore 协议一致。"""
    family = BreezeTTS2GGUFFamily(text_encoder_backend=text_encoder_backend)
    model_dir = tmp_path / "bundle"
    model_dir.mkdir()
    (model_dir / "manifest.json").write_text(json.dumps({"model": family.model_name, "assets": []}), encoding="utf-8")
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path / "home"))
    state = SimpleNamespace(load=None, requests=[], closed=False)

    class FakeRuntime:
        model_name = family.model_name
        sample_rate = 24000

        def __init__(self, **kwargs):
            state.load = kwargs
            llama_target = kwargs["execution_plan"].get("llama")
            onnx_target = kwargs["execution_plan"].get("onnx")
            self.backend_status = BackendStatus(
                llama_backend=llama_target.backend_preference,
                onnx_backend=onnx_target.backend_preference,
            )
            self.runtime_info = RuntimeInfo(
                model=family.model_name,
                family="BreezeTTS2GGUFFamily",
                bundle_loaded=True,
                asset_count=0,
                compat_fingerprint="breeze-fp",
            )

        def warmup_for_init(self):
            return None

        def encode_reference(self, audio):
            assert audio.dtype == np.float32 and audio.ndim == 1
            return np.zeros((2, 16), dtype=np.int64)

        def prepare_reference(self, voice):
            state.prepared = voice

        def synthesize(self, **kwargs):
            state.requests.append(kwargs)
            yield np.asarray([0.2, -0.2], dtype=np.float32)

        def shutdown(self):
            state.closed = True

    monkeypatch.setattr("streamvox.families.breeze.family.BreezeRuntime", FakeRuntime)
    monkeypatch.setattr(family, "get_hardware_profile", lambda: None)
    engine = TTSEngine(
        str(model_dir),
        device=device,
        llama_backend=llama_backend,
        onnx_provider=onnx_provider,
        n_ctx=2048,
        verify_model_sha256=False,
        registry=FamilyRegistry({family.model_name: family}),
    )
    try:
        assert state.load["model_dir"] == model_dir.resolve()
        assert state.load["n_ctx"] == 2048
        assert state.load["text_encoder_backend"] == text_encoder_backend
        assert state.load["verify_model_sha256"] is False
        plan = state.load["execution_plan"]
        assert plan.get("llama").backend_preference == llama_backend
        assert plan.get("llama").mode == llama_mode
        assert plan.get("onnx").backend_preference == onnx_provider
        assert plan.get("onnx").mode == onnx_mode
        if llama_mode == "gpu":
            assert plan.get("llama").device_index == index
        if onnx_mode == "gpu":
            assert plan.get("onnx").device_index == index
        assert engine.actual_backends["llama"] == llama_backend
        assert engine.actual_backends["onnx"] == onnx_provider

        engine.create_voice("角色", audio_data=np.ones(16, dtype=np.float32), sample_rate=24000, prompt_text="完整转录。")
        stored = engine.get_voice("角色")
        assert stored is not None
        assert stored.model == "breeze-tts-2-gguf"
        assert stored.prompt_meta["prompt_text"] == "完整转录。"
        assert len(stored.references) == 1
        assert len(list(engine.stream("[笑]缓存角色。", voice="角色", temperature=0.6, depth_temperature=1.2))) == 1
        assert len(list(engine.stream("无参考设计。", instruction="平静女声。"))) == 1
        assert len(list(engine.stream("纯文本。"))) == 1
        first, design, plain = state.requests
        assert first["voice"].prompt_meta["prompt_text"] == "完整转录。"
        assert first["temperature"] == 0.6 and first["depth_temperature"] == 1.2
        assert design["voice"].prompt_arrays["audio_codes"].shape == (0, 16)
        assert design["instruction"] == "平静女声。"
        assert plain["instruction"] == ""
        assert not {"max_length", "min_length", "remove_meaningless_chars", "track_performance"} & plain.keys()
    finally:
        engine.shutdown()
    assert state.closed
