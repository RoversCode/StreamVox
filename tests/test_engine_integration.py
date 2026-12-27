"""验证五层统一架构下 TTSEngine 门面、内置 8 模型注册表、多音色/LoRA 热切换与静态后端防回退。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import streamvox
from streamvox import (
    AdapterMount,
    MountedAdapter,
    PrecisionPolicy,
    StreamTelemetry,
    TTSEngine,
    VoiceProfile,
    VoiceReference,
)
from streamvox.assets.model_bundle import sha256_file
from streamvox.assets.voice_bundle import save_voice_bundle
from streamvox.backends.device import BackendStatus
from streamvox.families import FamilyRegistry, RuntimeInfo, default_registry


EXPECTED_BUILTIN_MODELS = [
    "breeze-tts-2-gguf",
    "ming-3.0-tts-0.5b",
    "moss-tts-nano-onnx",
    "qwen3-tts-clone-0.6b-gguf",
    "qwen3-tts-clone-1.7b-gguf",
    "s2-pro-4b-gguf",
    "voxcpm2-gguf",
    "zonos3-mini-gguf",
]


def test_top_level_exports_and_builtin_registry_complete() -> None:
    """顶层包与内置注册表必须完整暴露 8 个五层模型家族及公开类型。"""
    for symbol in (
        "TTSEngine",
        "list_model_variants",
        "VoiceProfile",
        "VoiceReference",
        "AdapterMount",
        "MountedAdapter",
        "PrecisionPolicy",
        "StreamTelemetry",
        "__version__",
    ):
        assert symbol in streamvox.__all__
        assert hasattr(streamvox, symbol)
    assert default_registry.list_models() == EXPECTED_BUILTIN_MODELS


def _make_mock_engine_fixture(tmp_path: Path, *, actual_llama: str = "cpu", actual_onnx: str = "cpu"):
    model_dir = tmp_path / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "manifest.json").write_text(json.dumps({"model": "demo-model", "assets": []}), encoding="utf-8")

    state = SimpleNamespace(
        preloaded=[],
        evicted=[],
        synth_calls=[],
        shutdown_count=0,
        warmup_count=0,
    )

    runtime = SimpleNamespace(
        model_name="demo-model",
        sample_rate=24000,
        backend_status=BackendStatus(
            llama_backend=actual_llama,
            llama_device_id=0 if actual_llama != "cpu" else None,
            onnx_backend=actual_onnx,
            onnx_device_id=0 if actual_onnx != "cpu" else None,
            onnx_sessions={"vocoder": ("CPUExecutionProvider",)},
        ),
        runtime_info=RuntimeInfo(
            model="demo-model",
            family="DemoFamily",
            bundle_loaded=True,
            asset_count=0,
            compat_fingerprint="demo-compat-fp",
        ),
        warmup_for_init=lambda: setattr(state, "warmup_count", state.warmup_count + 1),
        preload_adapters=lambda mounts: state.preloaded.append(tuple(mounts)),
        evict_adapter=lambda vid: state.evicted.append(vid),
        shutdown=lambda: setattr(state, "shutdown_count", state.shutdown_count + 1),
    )

    def create_voice(_rt, *, voice_id, sample_rate, audio_path=None, audio_data=None, prompt_text=None):
        wav = np.asarray([0.1, -0.1, 0.2], dtype=np.float32) if audio_data is None else np.asarray(audio_data, dtype=np.float32).reshape(-1)
        return VoiceProfile(
            voice_id=voice_id,
            model="demo-model",
            kind="prompt",
            sample_rate=24000,
            prompt_arrays={"codes": np.asarray([[1, 2]], dtype=np.int64)},
            prompt_meta={"prompt_text": prompt_text},
            references=(VoiceReference(audio=wav, audio_sha256="0" * 64, index=0, prompt_text=prompt_text),),
            base_compat_fingerprint="demo-compat-fp",
        )

    def synthesize(_rt, *, text, voice, adapters=(), telemetry=None, **kwargs):
        state.synth_calls.append({"text": text, "voice": voice, "adapters": tuple(adapters), "kwargs": kwargs})
        if telemetry is not None:
            telemetry.chunks_emitted = 1
            telemetry.audio_seconds = 0.25
            telemetry.total_ms = 50.0
            telemetry.active_adapters = tuple(m.adapter_id for m in (*voice.adapters, *adapters))
        yield np.asarray([0.25, -0.25], dtype=np.float32)

    family = SimpleNamespace(
        model_name="demo-model",
        required_backends=("llama", "onnx"),
        supported_adapter_stages=("backbone", "depth"),
        get_hardware_profile=lambda: None,
        get_text_preprocess_config=lambda: None,
        load_runtime=lambda _req: runtime,
        create_voice=create_voice,
        create_default_voice=lambda _rt: None,
        normalize_synthesize_kwargs=lambda **kwargs: kwargs,
        synthesize=synthesize,
    )
    return model_dir, FamilyRegistry({"demo-model": family}), state


def test_engine_voice_lifecycle_multi_lora_stacking_and_context_manager(tmp_path: Path) -> None:
    """完整验证 create/register/preload/evict/list/get/delete、多 LoRA 叠加、遥测与上下文管理器。"""
    model_dir, registry, state = _make_mock_engine_fixture(tmp_path)
    voice_root = tmp_path / "voices"

    # 准备两个本地 L2 LoRA 音色包：speaker + style。
    spk_lora = tmp_path / "spk_backbone.lora.gguf"
    spk_lora.write_bytes(b"speaker-lora-bytes")
    spk_bundle = save_voice_bundle(
        tmp_path / "bundles" / "alice_lora",
        VoiceProfile(
            voice_id="alice_lora",
            model="demo-model",
            kind="lora",
            sample_rate=24000,
            adapters=(
                MountedAdapter(
                    adapter_id="alice_lora:backbone",
                    stage_id="backbone",
                    format="gguf_lora",
                    path=spk_lora,
                    sha256=sha256_file(spk_lora),
                    scale=0.8,
                ),
            ),
            base_compat_fingerprint="demo-compat-fp",
        ),
    )

    style_lora = tmp_path / "style_depth.lora.gguf"
    style_lora.write_bytes(b"style-lora-bytes")
    style_bundle = save_voice_bundle(
        tmp_path / "bundles" / "happy_style",
        VoiceProfile(
            voice_id="happy_style",
            model="demo-model",
            kind="lora",
            sample_rate=24000,
            adapters=(
                MountedAdapter(
                    adapter_id="happy_style:depth",
                    stage_id="depth",
                    format="gguf_lora",
                    path=style_lora,
                    sha256=sha256_file(style_lora),
                    scale=1.0,
                ),
            ),
            base_compat_fingerprint="demo-compat-fp",
        ),
    )

    with TTSEngine(
        str(model_dir),
        device="cpu",
        llama_backend="cpu",
        onnx_provider="cpu",
        precision=PrecisionPolicy.LOSSLESS,
        voice_store_dir=voice_root,
        registry=registry,
    ) as engine:
        assert state.warmup_count == 1
        assert engine.sample_rate == 24000
        assert engine.actual_backends == {
            "llama": "cpu",
            "onnx": "cpu",
            "onnx_sessions": {"vocoder": ["CPUExecutionProvider"]},
        }

        # L1 克隆音色持久化与查询。
        l1 = engine.create_voice(
            "bob",
            audio_data=np.asarray([0.1, 0.2, -0.1], dtype=np.float32),
            sample_rate=24000,
            prompt_text="你好",
        )
        assert l1.bundle_dir is not None
        assert engine.get_voice("bob", include_references=True) is not None
        assert len(engine.get_voice("bob", include_references=True).references) == 1

        # L2 LoRA 音色注册并预加载。
        reg = engine.register_voice(spk_bundle, preload_adapters=True)
        assert reg.voice_id == "alice_lora"
        assert len(state.preloaded) == 1
        assert engine.list_voices() == ["alice_lora", "bob"]

        # L2 音色 + 额外外部路径 style LoRA 叠加，验证缩放倍率与阶段透传。
        chunks = list(
            engine.stream(
                "多 LoRA 热切换测试",
                voice="alice_lora",
                adapters=[AdapterMount(voice_id=style_bundle, scale=0.5, stages=("depth",))],
                track_performance=True,
            )
        )
        assert len(chunks) == 1 and chunks[0].dtype == np.float32
        assert isinstance(engine.last_telemetry, StreamTelemetry)
        assert engine.last_telemetry.chunks_emitted == 1
        assert engine.last_telemetry.active_adapters == ("alice_lora:backbone", "happy_style:depth")
        last_call = state.synth_calls[-1]
        assert last_call["voice"].voice_id == "alice_lora"
        assert len(last_call["adapters"]) == 1
        assert last_call["adapters"][0].stage_id == "depth"
        assert last_call["adapters"][0].scale == pytest.approx(0.5)

        # 纯 adapters 免 voice 免参考音频合成。
        chunks_lora_only = list(engine.stream("纯 LoRA 合成", adapters=[AdapterMount(voice_id="alice_lora", scale=0.75)]))
        assert len(chunks_lora_only) == 1
        assert state.synth_calls[-1]["voice"].kind == "lora"
        assert state.synth_calls[-1]["adapters"][0].scale == pytest.approx(0.6)

        # 驱逐与删除。
        engine.evict_voice_adapters("alice_lora")
        assert state.evicted[-1] == "alice_lora"
        deleted = engine.delete_voices(["bob", "alice_lora"])
        assert deleted == ["bob", "alice_lora"]
        assert engine.list_voices() == []

    # 退出 with 块自动幂等关闭。
    assert state.shutdown_count == 1


def test_engine_rejects_explicit_backend_fallback_at_init_and_shuts_down(tmp_path: Path) -> None:
    """初始化后静态 BackendStatus 发现显式后端回退到 CPU 时，必须关闭运行时并抛含回退的异常。"""
    model_dir, registry, state = _make_mock_engine_fixture(tmp_path, actual_llama="cpu", actual_onnx="cpu")

    with pytest.raises(RuntimeError, match="回退"):
        TTSEngine(
            str(model_dir),
            device="gpu",
            llama_backend="cuda",
            onnx_provider="cpu",
            voice_store_dir=tmp_path / "voices",
            registry=registry,
        )
    assert state.shutdown_count == 1


def _make_locked_runtime_fixture(tmp_path: Path):
    """构造具备真实非重入请求锁语义的模拟运行时，验证流内回退与误调 shutdown 后的重试释放。"""
    model_dir = tmp_path / "locked_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "manifest.json").write_text(json.dumps({"model": "locked-model", "assets": []}), encoding="utf-8")

    state = SimpleNamespace(
        in_stream=False,
        generator_closed=0,
        shutdown_ok=0,
        events=[],
        trigger_fallback_in_stream=False,
    )

    def shutdown():
        if state.in_stream:
            state.events.append("shutdown_rejected")
            raise RuntimeError("仍有活动流式请求，拒绝关闭运行时")
        state.events.append("shutdown_ok")
        state.shutdown_ok += 1

    def evict_adapter(vid: str):
        if state.in_stream:
            state.events.append(f"evict_rejected:{vid}")
            raise RuntimeError("仍有活动流式请求，拒绝驱逐适配器")
        state.events.append(f"evict_ok:{vid}")

    runtime = SimpleNamespace(
        model_name="locked-model",
        sample_rate=24000,
        backend_status=BackendStatus(llama_backend="cuda", onnx_backend="cuda"),
        runtime_info=RuntimeInfo(
            model="locked-model",
            family="LockedFamily",
            bundle_loaded=True,
            asset_count=0,
            compat_fingerprint="locked-fp",
        ),
        warmup_for_init=lambda: None,
        preload_adapters=lambda _mounts: None,
        evict_adapter=evict_adapter,
        shutdown=shutdown,
    )

    def synthesize(_rt, *, text, voice, adapters=(), telemetry=None, **kwargs):
        del text, voice, adapters, telemetry, kwargs
        state.in_stream = True
        state.events.append("stream_enter")
        try:
            if state.trigger_fallback_in_stream:
                runtime.backend_status = BackendStatus(llama_backend="cpu", onnx_backend="cuda")
            yield np.asarray([0.1, -0.1], dtype=np.float32)
            yield np.asarray([0.2, -0.2], dtype=np.float32)
        finally:
            state.in_stream = False
            state.generator_closed += 1
            state.events.append("stream_closed")

    family = SimpleNamespace(
        model_name="locked-model",
        required_backends=("llama", "onnx"),
        supported_adapter_stages=("backbone",),
        get_hardware_profile=lambda: None,
        get_text_preprocess_config=lambda: None,
        load_runtime=lambda _req: runtime,
        create_voice=lambda _rt, **kw: VoiceProfile(
            voice_id=kw["voice_id"],
            model="locked-model",
            kind="prompt",
            sample_rate=24000,
            prompt_arrays={"codes": np.asarray([1], dtype=np.int64)},
            base_compat_fingerprint="locked-fp",
        ),
        create_default_voice=lambda _rt: VoiceProfile(
            voice_id="default",
            model="locked-model",
            kind="prompt",
            sample_rate=24000,
            base_compat_fingerprint="locked-fp",
        ),
        normalize_synthesize_kwargs=lambda **kwargs: kwargs,
        synthesize=synthesize,
    )
    return model_dir, FamilyRegistry({"locked-model": family}), runtime, state


def test_stream_backend_fallback_closes_generator_before_shutdown_and_sets_closed(tmp_path: Path) -> None:
    """流内检测到后端回退时，必须先关闭底层生成器释放非重入锁，再 shutdown 并抛出含回退的异常。"""
    model_dir, registry, _runtime, state = _make_locked_runtime_fixture(tmp_path)
    engine = TTSEngine(
        str(model_dir),
        device="gpu",
        llama_backend="cuda",
        onnx_provider="cuda",
        voice_store_dir=tmp_path / "voices",
        registry=registry,
    )
    state.trigger_fallback_in_stream = True

    with pytest.raises(RuntimeError, match="回退"):
        next(engine.stream("触发流内回退"))

    assert state.generator_closed == 1
    assert state.shutdown_ok == 1
    assert state.events == ["stream_enter", "stream_closed", "shutdown_ok"]
    assert engine._closed is True
    with pytest.raises(RuntimeError, match="已关闭"):
        next(engine.stream("关闭后拒绝再调用"))


def test_shutdown_retry_succeeds_after_active_stream_closes(tmp_path: Path) -> None:
    """活动流期间误调 shutdown() 被底层锁拒绝后，关闭流再次调用 shutdown() 必须真正释放运行时。"""
    model_dir, registry, _runtime, state = _make_locked_runtime_fixture(tmp_path)
    engine = TTSEngine(
        str(model_dir),
        device="gpu",
        llama_backend="cuda",
        onnx_provider="cuda",
        voice_store_dir=tmp_path / "voices",
        registry=registry,
    )
    stream = engine.stream("保持活动流")
    first_chunk = next(stream)
    assert first_chunk.dtype == np.float32

    with pytest.raises(RuntimeError, match="活动流式请求"):
        engine.shutdown()
    assert state.shutdown_ok == 0
    assert engine._closed is False

    # 关闭流释放锁后重试 shutdown() 必须成功调用底层释放并幂等收尾。
    stream.close()
    engine.shutdown()
    engine.shutdown()
    assert state.generator_closed == 1
    assert state.shutdown_ok == 1
    assert engine._closed is True


@pytest.mark.parametrize("copy_to_store", [False, True])
def test_register_voice_rejects_unsupported_stage_without_polluting_store(tmp_path: Path, copy_to_store: bool) -> None:
    """注册包含不支持 stage_id 的音色包时，必须在写入 VoiceStore 之前拒绝，不留磁盘或索引残余。"""
    model_dir, registry, _runtime, _state = _make_locked_runtime_fixture(tmp_path)
    bad_lora = tmp_path / "bad.lora.gguf"
    bad_lora.write_bytes(b"bad-stage-lora")
    bad_bundle = save_voice_bundle(
        tmp_path / "bundles" / "bad_voice",
        VoiceProfile(
            voice_id="bad_voice",
            model="locked-model",
            kind="lora",
            sample_rate=24000,
            adapters=(
                MountedAdapter(
                    adapter_id="bad_voice:wrong_stage",
                    stage_id="wrong_stage",
                    format="gguf_lora",
                    path=bad_lora,
                    sha256=sha256_file(bad_lora),
                    scale=1.0,
                ),
            ),
            base_compat_fingerprint="locked-fp",
        ),
    )

    voice_root = tmp_path / "voices"
    with TTSEngine(
        str(model_dir),
        device="gpu",
        llama_backend="cuda",
        onnx_provider="cuda",
        voice_store_dir=voice_root,
        registry=registry,
    ) as engine:
        with pytest.raises(ValueError, match="不支持适配器阶段"):
            engine.register_voice(bad_bundle, copy_to_store=copy_to_store)
        assert engine.list_voices() == []
        assert not (voice_root / "locked-model" / "bad_voice").exists()


def test_delete_voices_evicts_before_deleting_disk_when_stream_active(tmp_path: Path) -> None:
    """活动流持锁拒驱逐时，delete_voices 不应提前删空磁盘音色包。"""
    model_dir, registry, _runtime, state = _make_locked_runtime_fixture(tmp_path)
    with TTSEngine(
        str(model_dir),
        device="gpu",
        llama_backend="cuda",
        onnx_provider="cuda",
        voice_store_dir=tmp_path / "voices",
        registry=registry,
    ) as engine:
        engine.create_voice("bob", audio_data=np.asarray([0.1, -0.1], dtype=np.float32), sample_rate=24000)
        assert engine.list_voices() == ["bob"]

        stream = engine.stream("活动流保护磁盘")
        next(stream)
        with pytest.raises(RuntimeError, match="拒绝驱逐适配器"):
            engine.delete_voices("bob")
        # 磁盘音色必须完好保留，待关闭流后才能正常删除。
        assert engine.list_voices() == ["bob"]

        stream.close()
        assert engine.delete_voices("bob") == ["bob"]
        assert engine.list_voices() == []
        assert "evict_ok:bob" in state.events


def test_engine_stream_qwen3_default_none_kwargs_and_explicit_none_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """经由 TTSEngine.stream() 透传默认 max_length/min_length=None 及显式 language/stream=None 时，Qwen3 必须保默认值并产出音频。"""
    import threading
    from streamvox.backends.device import build_execution_plan
    from streamvox.backends.llama.runtime import LlamaContextConfig
    from streamvox.backends.ort.session import OrtSessionConfig
    from streamvox.families.qwen3 import (
        CODEBOOK_VOCAB_SIZE,
        LANGUAGE_MAP,
        QWEN3_CLONE_06B_SPEC,
        SPECIAL_TOKENS,
        Qwen3Assets,
        Qwen3CodePredictor,
        Qwen3PromptBuilder,
        Qwen3Runtime,
        Qwen3TTSClone06BFamily,
        Qwen3Talker,
        Qwen3Vocoder,
        load_qwen3_config,
        preprocess_qwen3_text,
    )
    from streamvox.pipeline.scheduler import UnifiedStreamingPipeline
    from streamvox.stages.gpu_ops import GpuLinearOps
    from tests.test_family_qwen3 import (
        _FakeAdapterPool,
        _FakeLlamaModel,
        _FakeVocoderRunner,
        _StubTokenizer,
        _create_fake_qwen3_core_dir,
    )

    model_dir = tmp_path / "qwen3_model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "manifest.json").write_text(
        json.dumps({"model": QWEN3_CLONE_06B_SPEC.model_name, "assets": []}),
        encoding="utf-8",
    )

    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)
    fake_runner = _FakeVocoderRunner(backend="cpu", float_dtype=np.dtype(np.float32))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)

    family = Qwen3TTSClone06BFamily()
    talker_model = _FakeLlamaModel(n_embd=16, vocab_size=3072)
    pred_model = _FakeLlamaModel(n_embd=16, vocab_size=15 * CODEBOOK_VOCAB_SIZE)
    vocoder = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cpu"), chunk_size=2)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)

    runtime = Qwen3Runtime.__new__(Qwen3Runtime)
    runtime.model_dir = model_dir
    runtime.model_spec = QWEN3_CLONE_06B_SPEC
    runtime.model_name = QWEN3_CLONE_06B_SPEC.model_name
    runtime.execution_plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime.precision = PrecisionPolicy.LOSSLESS
    runtime.text_preprocess_config = family.get_text_preprocess_config()
    runtime.config = load_qwen3_config(QWEN3_CLONE_06B_SPEC)
    runtime.config.chunk_size = 2
    runtime.sample_rate = 24000
    runtime._closed = False
    runtime._init_warmed = True
    runtime._request_lock = threading.Lock()
    runtime._active_token_lock = threading.Lock()
    runtime._active_cancel_token = None
    runtime._active_request_cancel = None
    runtime._active_mounts = ()
    runtime._loaded_talker_keys = set()
    runtime._loaded_predictor_keys = set()
    runtime.gpu_ops = GpuLinearOps(backend="cpu")
    runtime.tokenizer = _StubTokenizer()  # type: ignore[assignment]
    runtime.assets = assets
    runtime.prompt_builder = Qwen3PromptBuilder(runtime.tokenizer, assets)
    runtime.codec_encoder = None
    runtime.speaker_encoder = None
    runtime.talker_model = talker_model  # type: ignore[assignment]
    runtime.predictor_model = pred_model  # type: ignore[assignment]
    runtime.talker_adapter_pool = _FakeAdapterPool()  # type: ignore[assignment]
    runtime.predictor_adapter_pool = _FakeAdapterPool()  # type: ignore[assignment]
    runtime.talker = Qwen3Talker(
        model_id=runtime.model_name,
        model=talker_model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=128, n_batch=64, n_ubatch=64, embeddings=True),
    )
    runtime.predictor = Qwen3CodePredictor(
        model=pred_model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=64, n_batch=2, n_ubatch=2, embeddings=False),
    )
    runtime._cuda_stream = None
    runtime.vocoder = vocoder
    runtime.pipeline = pipeline
    runtime.backend_status = BackendStatus(llama_backend="cpu", onnx_backend="cpu", onnx_sessions={})
    runtime.runtime_info = RuntimeInfo(
        model=runtime.model_name,
        family="Qwen3TTSClone06BFamily",
        bundle_loaded=True,
        asset_count=1,
        compat_fingerprint="fp-qwen3-engine-stream",
    )

    monkeypatch.setattr(family, "load_runtime", lambda _req: runtime)

    preprocess_calls: list[dict[str, object]] = []
    prompt_calls: list[dict[str, object]] = []
    orig_preprocess = preprocess_qwen3_text
    orig_build_prompt = runtime.prompt_builder.build_prompt

    def _spy_preprocess(text: str, **kwargs: object):
        preprocess_calls.append(dict(kwargs))
        return orig_preprocess(text, **kwargs)

    def _spy_build_prompt(*args: object, **kwargs: object):
        prompt_calls.append(dict(kwargs))
        return orig_build_prompt(*args, **kwargs)

    monkeypatch.setattr("streamvox.families.qwen3.runtime.preprocess_qwen3_text", _spy_preprocess)
    runtime.prompt_builder.build_prompt = _spy_build_prompt  # type: ignore[method-assign]

    frame_logits = np.full((3072,), -100.0, dtype=np.float32)
    frame_logits[5] = 100.0
    eos_logits = np.full((3072,), -100.0, dtype=np.float32)
    eos_logits[SPECIAL_TOKENS["EOS"]] = 100.0

    voice = VoiceProfile(
        voice_id="ref1",
        model=runtime.model_name,
        kind="prompt",
        sample_rate=24000,
        prompt_arrays={"speaker_embedding": np.full((16,), 0.25, dtype=np.float32)},
        base_compat_fingerprint="fp-qwen3-engine-stream",
    )

    registry = FamilyRegistry({QWEN3_CLONE_06B_SPEC.model_name: family})
    with TTSEngine(
        str(model_dir),
        device="cpu",
        llama_backend="cpu",
        onnx_provider="cpu",
        voice_store_dir=tmp_path / "voices",
        registry=registry,
    ) as engine:
        # 场景 1：复现公开默认入口（TTSEngine.stream 固定透传 max_length=None, min_length=None）。
        talker_model.contexts[0].next_logits_queue.extend([frame_logits] * 6 + [eos_logits])
        chunks_default = list(engine.stream("你好世界，默认流式参数测试。", voice=voice, icl=False, language="chinese"))
        assert len(chunks_default) >= 1
        assert all(chunk.dtype == np.float32 and chunk.size > 0 for chunk in chunks_default)
        assert preprocess_calls[-1]["max_length"] == runtime.config.max_length
        assert preprocess_calls[-1]["min_length"] == runtime.config.min_length
        assert preprocess_calls[-1]["language"] == "chinese"
        assert prompt_calls[-1]["stream"] is True
        assert prompt_calls[-1]["lang_id"] == LANGUAGE_MAP["chinese"]

        # 场景 2：显式传入 language=None / stream=None 及采样 None，不得把 stream 静默关成 False 或语言变成 "None"。
        talker_model.contexts[0].next_logits_queue.extend([frame_logits] * 6 + [eos_logits])
        chunks_none = list(
            engine.stream(
                "显式空参数回落测试。",
                voice=voice,
                language=None,
                stream=None,
                max_length=None,
                min_length=None,
                temperature=None,
                top_k=None,
                seed=None,
                sub_seed=None,
            )
        )
        assert len(chunks_none) >= 1
        assert all(chunk.dtype == np.float32 and chunk.size > 0 for chunk in chunks_none)
        assert preprocess_calls[-1]["language"] == "auto"
        assert preprocess_calls[-1]["max_length"] == runtime.config.max_length
        assert preprocess_calls[-1]["min_length"] == runtime.config.min_length
        assert prompt_calls[-1]["stream"] is True


