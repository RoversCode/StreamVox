"""验证五层统一架构下 BreezeRuntime 的配置精度分流、清单校验、互斥锁与严格逆序释放。"""

from __future__ import annotations

import json
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from streamvox.assets.model_bundle import ModelBundleError, write_local_manifest
from streamvox.assets.voice_bundle import MountedAdapter, VoiceProfile
from streamvox.backends.device import BackendStatus, PrecisionPolicy, build_execution_plan
from streamvox.families.breeze import (
    BREEZE_TTS_2_GGUF_SPEC,
    BreezeRuntime,
    BreezeTTS2GGUFFamily,
    resolve_breeze_precision_config,
)
from streamvox.families.base import RuntimeRequest
from streamvox.pipeline.telemetry import StreamTelemetry


def test_precision_policy_switches_strict_fp32_vs_native_bf16() -> None:
    """STRICT_FP32 保持全精度保守参数，NATIVE_BF16 解锁 F16 KV、FlashAttention 与大 ubatch。"""
    strict = resolve_breeze_precision_config(
        PrecisionPolicy.STRICT_FP32, llama_backend="cuda", onnx_backend="cuda",
    )
    lossless = resolve_breeze_precision_config(
        PrecisionPolicy.LOSSLESS, llama_backend="cuda", onnx_backend="cuda",
    )
    bf16 = resolve_breeze_precision_config(
        PrecisionPolicy.NATIVE_BF16, llama_backend="cuda", onnx_backend="cuda",
    )

    assert strict.flash_attn is False
    assert strict.use_tf32 is False
    assert strict.backbone_n_ubatch == 2
    assert lossless.use_tf32 is False
    assert bf16.flash_attn is True
    assert bf16.backbone_n_ubatch >= 64


def test_runtime_rejects_corrupt_or_incomplete_bundle_before_loading_models(tmp_path: Path) -> None:
    """清单缺失必需资产或文件摘要损坏时，在加载原生模型前立即抛出异常。"""
    model_dir = tmp_path / "incomplete"
    ckpt = model_dir / "ckpt"
    ckpt.mkdir(parents=True)
    config_file = ckpt / "config.json"
    config_file.write_text(json.dumps({"hidden_size": 4}), encoding="utf-8")
    write_local_manifest(
        model=BREEZE_TTS_2_GGUF_SPEC.model_name,
        root_dir=model_dir,
        asset_paths=[config_file],
        adapter="BreezeTTS2GGUFFamily",
    )

    plan = build_execution_plan("cpu", families=("llama", "onnx"), llama_backend="cpu", onnx_provider="cpu")
    family = BreezeTTS2GGUFFamily(text_encoder_backend="cpu", audio_encoder_backend="cpu")
    with pytest.raises((ModelBundleError, FileNotFoundError, ValueError)):
        family.load_runtime(
            RuntimeRequest(
                model_dir=model_dir,
                execution_plan=plan,
                verify_model_sha256=True,
            )
        )

    # 篡改清单中已登记的文件会触发 SHA256 校验失败。
    config_file.write_text(json.dumps({"hidden_size": 999}), encoding="utf-8")
    with pytest.raises(ModelBundleError, match="sha256 mismatch"):
        family.load_runtime(
            RuntimeRequest(
                model_dir=model_dir,
                execution_plan=plan,
                verify_model_sha256=True,
            )
        )


def test_runtime_exclusive_lock_rejects_concurrent_requests_and_shutdown_is_idempotent() -> None:
    """活动流持有独占锁期间拒绝并发请求，且 shutdown() 按逆序幂等释放全部组件。"""
    order: list[str] = []
    runtime = BreezeRuntime.__new__(BreezeRuntime)
    runtime._lock = __import__("threading").Lock()
    runtime._closed = False
    runtime.model_name = BREEZE_TTS_2_GGUF_SPEC.model_name
    runtime.sample_rate = 24000
    runtime.backend_status = BackendStatus(llama_backend="cpu", onnx_backend="cpu")

    # 注入可记录关闭顺序的模拟子资源。
    runtime._reference_cache = SimpleNamespace(clear=lambda: order.append("ref_cache"))
    runtime._voice_adapter_keys = {}
    runtime._active_voice_owners = set()
    runtime._active_soft_voice_owners = set()
    runtime._active_backbone_soft_prefix = None
    runtime._active_text_soft_overrides = {}
    runtime._active_soft_fingerprint = "base"
    runtime._pipeline = SimpleNamespace(close=lambda: order.append("pipeline"))
    runtime._vocoder = SimpleNamespace(close=lambda: order.append("vocoder"))
    runtime._backbone_stage = SimpleNamespace(close=lambda: order.append("backbone_stage"))
    runtime._depth_stage = SimpleNamespace(close=lambda: order.append("depth_stage"))
    runtime._backbone_adapter_pool = SimpleNamespace(clear=lambda: order.append("backbone_pool"))
    runtime._depth_adapter_pool = SimpleNamespace(clear=lambda: order.append("depth_pool"))
    runtime._backbone_model = SimpleNamespace(close=lambda: order.append("backbone_model"))
    runtime._depth_model = SimpleNamespace(close=lambda: order.append("depth_model"))
    runtime._text_encoder = SimpleNamespace(close=lambda: order.append("text_encoder"))
    runtime._audio_encoder_runner = SimpleNamespace(close=lambda: order.append("audio_encoder"))
    runtime._audio_embedding_fallback = SimpleNamespace(close=lambda: order.append("audio_embedding"))
    runtime._depth_conditioner_fallback = SimpleNamespace(close=lambda: order.append("depth_conditioner"))
    runtime._linear_ops = SimpleNamespace(close=lambda: order.append("gpu_ops"))
    runtime._audio_embed_table = None
    runtime._depth_token_embd = None
    runtime._tokenizer = None

    entered = Event()
    release = Event()
    concurrent_errors: list[Exception] = []

    def hold_lock() -> None:
        with runtime._exclusive_guard("synthesize"):
            entered.set()
            assert release.wait(5)

    holder = Thread(target=hold_lock)
    holder.start()
    try:
        assert entered.wait(5)
        try:
            with runtime._exclusive_guard("synthesize"):
                pass
        except RuntimeError as exc:
            concurrent_errors.append(exc)
    finally:
        release.set()
        holder.join(timeout=5)

    assert len(concurrent_errors) == 1
    assert "并发" in str(concurrent_errors[0]) or "占用" in str(concurrent_errors[0]) or "忙碌" in str(concurrent_errors[0])

    # 幂等关闭：第一次完整按逆序释放，第二次无副作用。
    runtime.shutdown()
    first_order = list(order)
    runtime.shutdown()
    assert order == first_order
    assert first_order.index("pipeline") < first_order.index("backbone_model")
    assert first_order.index("backbone_stage") < first_order.index("backbone_model")
    assert first_order.index("backbone_pool") < first_order.index("backbone_model")
    assert first_order.index("depth_stage") < first_order.index("depth_model")
    assert first_order.index("depth_pool") < first_order.index("depth_model")

    with pytest.raises(RuntimeError, match="已经关闭"):
        runtime._ensure_open()


def test_family_synthesize_passes_adapters_and_telemetry_to_runtime(tmp_path: Path) -> None:
    """BreezeTTS2GGUFFamily.synthesize 正确校验音色并将额外 adapters 与 telemetry 透传至运行时。"""
    family = BreezeTTS2GGUFFamily()
    lora_file = tmp_path / "backbone.lora.gguf"
    lora_file.write_bytes(b"gguf-lora")
    mount = MountedAdapter(
        adapter_id="alice:backbone",
        stage_id="backbone",
        format="gguf_lora",
        path=lora_file,
        sha256="a" * 64,
        scale=0.8,
    )
    voice = VoiceProfile(
        voice_id="alice",
        model=family.model_name,
        kind="lora",
        sample_rate=24000,
        adapters=(mount,),
        trigger_slot="[S1]",
    )
    telemetry = StreamTelemetry()
    captured: dict[str, object] = {}

    def fake_synthesize(**kwargs):
        captured.update(kwargs)
        yield np.asarray([0.1, -0.1], dtype=np.float32)

    runtime = SimpleNamespace(synthesize=fake_synthesize)
    chunks = list(family.synthesize(runtime, text="你好世界", voice=voice, adapters=(mount,), telemetry=telemetry))
    assert len(chunks) == 1
    assert captured["voice"] is voice
    assert captured["adapters"] == (mount,)
    assert captured["telemetry"] is telemetry

    wrong_voice = VoiceProfile(voice_id="other", model="qwen3-tts-clone-0.6b-gguf", kind="prompt", sample_rate=24000)
    with pytest.raises(ValueError, match="voice model"):
        list(family.synthesize(runtime, text="你好", voice=wrong_voice))
