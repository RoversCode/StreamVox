"""验证五层统一架构下 TTSEngine 门面、内置 6 模型注册表、多音色/LoRA 热切换与静态后端防回退。"""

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
    "moss-tts-nano-onnx",
    "qwen3-tts-clone-0.6b-gguf",
    "qwen3-tts-clone-1.7b-gguf",
    "s2-pro-4b-gguf",
    "voxcpm2-gguf",
]


def test_top_level_exports_and_builtin_registry_complete() -> None:
    """顶层包与内置注册表必须完整暴露 6 个五层模型家族及公开类型。"""
    for symbol in (
        "TTSEngine",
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
    assert state.shutdown_count >= 1
