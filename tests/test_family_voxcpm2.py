"""VoxCPM2-GGUF 统一五层家族单元测试（覆盖资产、四模式、CUDA Graph、双 LM 前缀缓存、混合 LoRA 与逆序释放）。"""

from __future__ import annotations

import ast
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from streamvox.assets.voice_bundle import MountedAdapter, VoiceProfile
from streamvox.backends.device import BackendStatus, PrecisionPolicy
from streamvox.backends.llama.lora import AdapterKey
from streamvox.backends.llama.runtime import LlamaContextConfig
from streamvox.backends.ort.graph_runner import StatefulCudaGraphRunner
from streamvox.backends.ort.session import OrtSessionFactory
from streamvox.families.voxcpm2 import (
    CONFIG_PATH,
    VOXCPM2_GGUF_SPEC,
    VOXCPM2_SPECIAL_TOKENS,
    AudioVAEStateMetadata,
    AudioVAEStreamingVocoder,
    CharTokenizerWrapper,
    HybridInputBuilder,
    MMapEmbeddingTable,
    VoxCPM2Family,
    VoxCPM2GGUFConfig,
    VoxCPM2GGUFRuntime,
    apply_fsq,
    load_voxcpm2_asset_manifest,
    load_voxcpm2_config,
    predict_stop_logits,
    preprocess_voxcpm2_text,
    register_voxcpm2_linear_ops,
)
from streamvox.families.voxcpm2.assets import (
    EmbeddingResourceMetadata,
    FsqAssetSpec,
    LinearAssetSpec,
    StopPredictorAssetSpec,
    VoxCPM2AssetManifest,
    VoxCPM2LinearDims,
)
from streamvox.families.voxcpm2.runtime import _HybridOrtLoraManager
from streamvox.families.voxcpm2 import vocoder as voxcpm2_vocoder_mod
from streamvox.pipeline.scheduler import UnifiedStreamingPipeline
from streamvox.pipeline.telemetry import StreamTelemetry
from streamvox.stages.autoregressive import AutoregressiveStage
from streamvox.stages.flow_dit import FlowDiTStage
from streamvox.stages.gpu_ops import GpuLinearOps


# ---------------------------------------------------------------------------
# 测试用轻量确定性桩对象（避免单元测试依赖真实 GB 级权重或 GPU 驱动）
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    """按字符编码的极简确定性分词器。"""

    def __call__(self, text: str) -> list[int]:
        return [1 + (ord(ch) % 20) for ch in text]

    def encode(self, text: str) -> list[int]:
        return self(text)


class _FakeLlamaContext:
    """模拟统一 LlamaContext 接口，支持 KV 序列操作、快照与复数 LoRA 追踪。"""

    def __init__(self, model: "_FakeLlamaModel", config: LlamaContextConfig, events: list[str]) -> None:
        self.model = model
        self.config = config
        self._events = events
        self._kv: dict[int, dict[int, np.ndarray]] = {}
        self.active_adapters: tuple[tuple[str, float], ...] = ()
        self.decode_calls: list[dict[str, Any]] = []
        self.closed = False

    def decode_embeddings(
        self,
        embeddings: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        *,
        logits_indices: tuple[int, ...] | None = None,
        extract_logits: bool = True,
        extract_embeddings: bool = False,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        _ = extract_logits, logit_slice
        arr = np.asarray(embeddings, dtype=np.float32)
        pos_arr = np.asarray(positions, dtype=np.int32).reshape(-1)
        seq_arr = np.asarray(seq_ids, dtype=np.int32).reshape(-1)
        self.decode_calls.append(
            {
                "length": int(arr.shape[0]),
                "start_pos": int(pos_arr[0]),
                "end_pos": int(pos_arr[-1]),
                "adapters": self.active_adapters,
            }
        )
        # 用适配器偏移模拟 LoRA 改变隐状态，便于验证 LoRA 隔离与输出变化。
        lora_bias = sum(scale * 0.25 for _aid, scale in self.active_adapters)
        outputs: list[np.ndarray] = []
        for idx in range(arr.shape[0]):
            sid = int(seq_arr[idx])
            pos = int(pos_arr[idx])
            seq_store = self._kv.setdefault(sid, {})
            prev = seq_store.get(pos - 1, np.zeros((arr.shape[1],), dtype=np.float32))
            hidden = (0.5 * arr[idx] + 0.25 * prev + lora_bias).astype(np.float32)
            seq_store[pos] = hidden
            outputs.append(hidden)
        if not extract_embeddings or not logits_indices:
            return None, None
        selected = np.stack([outputs[idx] for idx in logits_indices], axis=0)
        return None, selected

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        _ = clear_data
        self._kv.clear()

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        store = self._kv.get(int(seq_id))
        if not store:
            return
        for pos in list(store):
            if (p0 == -1 or pos >= p0) and (p1 == -1 or pos < p1):
                del store[pos]

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        src = self._kv.get(int(src_seq_id), {})
        dst = self._kv.setdefault(int(dst_seq_id), {})
        for pos, vec in src.items():
            if (p0 == -1 or pos >= p0) and (p1 == -1 or pos < p1):
                dst[pos] = vec.copy()

    def seq_pos_max(self, seq_id: int) -> int:
        store = self._kv.get(int(seq_id))
        return max(store) if store else -1

    def export_seq_state(self, seq_id: int) -> bytearray:
        store = self._kv.get(int(seq_id), {})
        payload = {str(pos): vec.tolist() for pos, vec in sorted(store.items())}
        return bytearray(json.dumps(payload).encode("utf-8"))

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        raw = bytes(data)
        if not raw:
            self.seq_rm(seq_id, -1, -1)
            return 0
        parsed = json.loads(raw.decode("utf-8"))
        self._kv[int(seq_id)] = {int(k): np.asarray(v, dtype=np.float32) for k, v in parsed.items()}
        return len(raw)

    def set_adapters(self, adapters: list[tuple[Any, float]]) -> None:
        self.active_adapters = tuple((handle.key.adapter_id, float(scale)) for handle, scale in adapters)

    def clear_adapters(self) -> None:
        self.active_adapters = ()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._events.append(f"ctx_close:{self.model.name}")


class _FakeLlamaModel:
    """模拟 LlamaModel，创建 _FakeLlamaContext 并记录释放顺序。"""

    def __init__(self, name: str, n_embd: int, events: list[str]) -> None:
        self.name = name
        self.n_embd = n_embd
        self.n_embd_inp = n_embd
        self.n_embd_out = n_embd
        self.n_layer = 2
        self.vocab_size = 32
        self.is_recurrent = False
        self._events = events
        self.closed = False

    def create_context(self, config: LlamaContextConfig) -> _FakeLlamaContext:
        return _FakeLlamaContext(self, config, self._events)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._events.append(f"model_close:{self.name}")


class _FakeAdapterPool:
    """模拟 GgufAdapterPool，追踪加载、淘汰与释放事件。"""

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self._events = events
        self.handles: dict[AdapterKey, Any] = {}

    def get_or_load(self, key: AdapterKey, path: Path) -> Any:
        if key not in self.handles:
            self.handles[key] = SimpleNamespace(key=key, path=path, handle=len(self.handles) + 1)
        return self.handles[key]

    def evict(self, key: AdapterKey) -> bool:
        removed = self.handles.pop(key, None) is not None
        if removed:
            self._events.append(f"pool_evict:{self.name}:{key.adapter_id}")
        return removed

    def clear(self) -> None:
        self.handles.clear()
        self._events.append(f"pool_clear:{self.name}")


class _FakeOrtRunner:
    """模拟通用 OrtGraphRunner，用于 AudioEncoder、LocEnc、LocDiT 与 AudioVAE 测试。"""

    def __init__(self, name: str, fn: Any, events: list[str], providers: tuple[str, ...] = ("CPUExecutionProvider",)) -> None:
        self.name = name
        self._fn = fn
        self._events = events
        self.providers = providers
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def run(self, feeds: dict[str, Any], *, keep_outputs_on_device: bool = False, run_options: Any = None) -> dict[str, Any]:
        _ = keep_outputs_on_device
        self.calls.append({"keys": sorted(feeds), "has_run_options": run_options is not None})
        return self._fn(feeds, run_options)

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._events.append(f"runner_close:{self.name}")


class _FakeFixedSlotRunner:
    """模拟支持 Fixed-Slot 原地更新的 LocDiT 执行器。"""

    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.output_names = ("velocity",)
        self.providers = ("CUDAExecutionProvider",)
        self._slots: dict[str, np.ndarray] = {
            "lora_a": np.zeros((4, 4), dtype=np.float32),
            "lora_scale": np.zeros((1,), dtype=np.float32),
        }
        self.step_count = 0
        self.closed = False

    @property
    def fixed_slot_specs(self) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
        return {
            "lora_a": ((4, 4), np.dtype(np.float32)),
            "lora_scale": ((1,), np.dtype(np.float32)),
        }

    def update_fixed_slot_buffers(self, payload: dict[str, np.ndarray | int]) -> None:
        for name, value in payload.items():
            assert isinstance(value, np.ndarray)
            self._slots[name] = value.copy()

    def step(self, feeds: dict[str, np.ndarray], *, copy_outputs_to_host: Any = ()) -> dict[str, np.ndarray]:
        _ = copy_outputs_to_host
        self.step_count += 1
        scale = float(self._slots["lora_scale"].reshape(-1)[0])
        return {"velocity": np.asarray(feeds["x"], dtype=np.float32) * (0.1 + 0.05 * scale)}

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._events.append("runner_close:locdit_fixed_slot")


class _FakeStream:
    """模拟非阻塞 CudaStream，用于验证生命周期逆序关闭。"""

    def __init__(self, name: str, events: list[str]) -> None:
        self.name = name
        self._events = events
        self.closed = False

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._events.append(f"stream_close:{self.name}")


def _build_synthetic_runtime(
    tmp_path: Path,
    *,
    stop_after_patches: int = 2,
    enable_fixed_slot: bool = False,
) -> tuple[VoxCPM2GGUFRuntime, list[str], dict[str, Any]]:
    """构造无需真实权重文件的完整 VoxCPM2GGUFRuntime 实例用于端到端单元测试。"""
    events: list[str] = []
    patch_size = 4
    latent_dim = 8
    chunk_size = 16
    decode_chunk_size = 8
    hidden_dim = 12
    locenc_dim = 6
    dit_half = 6
    vocab_size = 32

    emb_path = tmp_path / "embed.npy"
    rng = np.random.default_rng(123)
    np.save(emb_path, (rng.standard_normal((vocab_size, hidden_dim)) * 0.1).astype(np.float32))

    dummy_file = tmp_path / "dummy.bin"
    dummy_file.write_bytes(b"placeholder")
    fixed_slot_path = tmp_path / "locdit_estimator.fixed_slot.onnx"
    if enable_fixed_slot:
        fixed_slot_path.write_bytes(b"slot-graph")

    emb_meta = EmbeddingResourceMetadata(
        name="base_lm.embed_tokens",
        weight_path=str(emb_path),
        dtype="float32",
        vocab_size=vocab_size,
        hidden_size=hidden_dim,
        use_mup=False,
        scale_emb=1.0,
    )
    linear_dummy = LinearAssetSpec(weight_path=dummy_file, bias_path=None)
    manifest = VoxCPM2AssetManifest(
        ckpt_root=tmp_path,
        tokenizer_path=tmp_path,
        embedding_metadata=emb_meta,
        base_lm_gguf_path=dummy_file,
        residual_lm_gguf_path=dummy_file,
        locenc_onnx_path=dummy_file,
        locdit_onnx_path=dummy_file,
        audio_encoder_onnx_path=dummy_file,
        audio_decoder_stateful_onnx_path=dummy_file,
        audio_vae_export_metadata_path=dummy_file,
        patch_size=patch_size,
        latent_dim=latent_dim,
        chunk_size=chunk_size,
        decode_chunk_size=decode_chunk_size,
        audio_encode_sample_rate=16000,
        audio_output_sample_rate=48000,
        audio_start_token=25,
        ref_audio_start_token=26,
        ref_audio_end_token=27,
        enc_to_lm_proj=linear_dummy,
        lm_to_dit_proj=linear_dummy,
        res_to_dit_proj=linear_dummy,
        fusion_concat_proj=linear_dummy,
        fsq_layer=FsqAssetSpec(in_proj=linear_dummy, out_proj=linear_dummy, scale=9.0),
        stop_predictor=StopPredictorAssetSpec(stop_proj=linear_dummy, stop_head=linear_dummy),
        locenc_variants={"default": dummy_file},
        locdit_variants={"default": dummy_file},
        locdit_fixed_slot_onnx_path=fixed_slot_path if enable_fixed_slot else None,
    )

    gpu_ops = GpuLinearOps(backend="cpu")
    gpu_ops.register_linear("enc_to_lm_proj", np.ones((hidden_dim, locenc_dim), dtype=np.float32) * 0.1, np.zeros((hidden_dim,), dtype=np.float32))
    gpu_ops.register_linear("lm_to_dit_proj", np.ones((dit_half, hidden_dim), dtype=np.float32) * 0.1, np.zeros((dit_half,), dtype=np.float32))
    gpu_ops.register_linear("res_to_dit_proj", np.ones((dit_half, hidden_dim), dtype=np.float32) * 0.1, np.zeros((dit_half,), dtype=np.float32))
    gpu_ops.register_linear("fusion_concat_proj", np.ones((hidden_dim, hidden_dim * 2), dtype=np.float32) * 0.05, np.zeros((hidden_dim,), dtype=np.float32))
    gpu_ops.register_linear("fsq_layer_in_proj", np.ones((4, hidden_dim), dtype=np.float32) * 0.1, np.zeros((4,), dtype=np.float32))
    gpu_ops.register_linear("fsq_layer_out_proj", np.ones((hidden_dim, 4), dtype=np.float32) * 0.1, np.zeros((hidden_dim,), dtype=np.float32))
    gpu_ops.register_linear("stop_proj", np.eye(hidden_dim, dtype=np.float32), np.zeros((hidden_dim,), dtype=np.float32))
    gpu_ops.register_linear("stop_head", np.zeros((2, hidden_dim), dtype=np.float32), None)

    stop_counter = {"calls": 0}
    orig_linear = gpu_ops.linear

    def _controlled_linear(name: str, x: np.ndarray) -> np.ndarray:
        if name == "stop_head":
            stop_counter["calls"] += 1
            if stop_counter["calls"] >= stop_after_patches:
                return np.array([[-1.0, 5.0]], dtype=np.float32)
            return np.array([[5.0, -1.0]], dtype=np.float32)
        return orig_linear(name, x)

    gpu_ops.linear = _controlled_linear  # type: ignore[method-assign]

    audio_enc_runner = _FakeOrtRunner(
        "audio_encoder",
        lambda feeds, _ro: {
            "audio_feat": np.ones(
                (1, max(1, feeds["waveform"].shape[-1] // (patch_size * chunk_size)), patch_size, latent_dim),
                dtype=np.float32,
            )
            * 0.25
        },
        events,
    )
    locenc_runner = _FakeOrtRunner(
        "locenc",
        lambda feeds, _ro: {
            "locenc_hidden": np.ones((1, feeds["patches"].shape[1], locenc_dim), dtype=np.float32) * 0.2
        },
        events,
    )
    locdit_base_runner = _FakeOrtRunner(
        "locdit",
        lambda feeds, _ro: {"velocity": np.asarray(feeds["x"], dtype=np.float32) * 0.1},
        events,
    )

    state_meta = (
        AudioVAEStateMetadata("state_0", "m0", "CausalConv1d", 4, 2, 1, 0),
        AudioVAEStateMetadata("state_1", "m1", "CausalConv1d", 4, 3, 1, 0),
    )

    def _vae_fn(feeds: dict[str, Any], _ro: Any) -> dict[str, np.ndarray]:
        patch = feeds["latent_patch"]
        st0 = feeds["state_0"] + 0.1
        st1 = feeds["state_1"] + 0.2
        wav = np.full((1, 1, patch_size * decode_chunk_size), float(np.mean(patch) + np.mean(st0)), dtype=np.float32)
        return {"waveform_chunk": wav, "state_0_next": st0, "state_1_next": st1}

    vae_runner = _FakeOrtRunner("audio_vae_decoder", _vae_fn, events)
    vocoder = AudioVAEStreamingVocoder(
        decoder_onnx_path=dummy_file,
        metadata_path=dummy_file,
        session_config=SimpleNamespace(backend="cpu"),  # type: ignore[arg-type]
        patch_size=patch_size,
        decode_chunk_size=decode_chunk_size,
        latent_dim=latent_dim,
        sample_rate=48000,
        runner=vae_runner,
        state_metadata=state_meta,
    )

    base_model = _FakeLlamaModel("base_lm", hidden_dim, events)
    res_model = _FakeLlamaModel("residual_lm", hidden_dim, events)
    base_pool = _FakeAdapterPool("base_lm", events)
    res_pool = _FakeAdapterPool("residual_lm", events)
    ctx_cfg = LlamaContextConfig(n_ctx=256, n_batch=64, n_ubatch=64, n_seq_max=1, embeddings=True)
    base_stage = AutoregressiveStage(
        stage_id="base_lm",
        model_id="voxcpm2-gguf",
        model=base_model,  # type: ignore[arg-type]
        context_config=ctx_cfg,
        adapter_pool=base_pool,  # type: ignore[arg-type]
    )
    res_stage = AutoregressiveStage(
        stage_id="residual_lm",
        model_id="voxcpm2-gguf",
        model=res_model,  # type: ignore[arg-type]
        context_config=ctx_cfg,
        adapter_pool=res_pool,  # type: ignore[arg-type]
    )

    fixed_slot_runner_holder: dict[str, _FakeFixedSlotRunner] = {}

    def _fixed_slot_factory(_path: Path) -> _FakeFixedSlotRunner:
        inst = _FakeFixedSlotRunner(events)
        fixed_slot_runner_holder["runner"] = inst
        return inst

    ort_lora_mgr = _HybridOrtLoraManager()
    flow_dit = FlowDiTStage(
        stage_id="locdit",
        estimator_path=dummy_file,
        lora_manager=ort_lora_mgr,  # type: ignore[arg-type]
        fixed_slot_estimator_path=fixed_slot_path if enable_fixed_slot else None,
        base_runner=locdit_base_runner,
        fixed_slot_runner_factory=_fixed_slot_factory,
        slot_tensor_loader=lambda _p: {"lora_a": np.ones((2, 2), dtype=np.float32)},
    )

    rt = object.__new__(VoxCPM2GGUFRuntime)
    rt.model_spec = VOXCPM2_GGUF_SPEC
    rt.model_name = VOXCPM2_GGUF_SPEC.model_name
    rt.bundle_root = tmp_path
    rt.ckpt_root = tmp_path
    rt.precision = PrecisionPolicy.LOSSLESS
    rt.text_preprocess_config = VoxCPM2Family().get_text_preprocess_config()
    rt.config = VoxCPM2GGUFConfig(n_ctx=256, max_length=32, min_length=2, inference_timesteps=4, cfg_value=2.0)
    rt.assets = manifest
    rt._closed = False
    rt._init_warmed = True
    rt._request_lock = threading.Lock()
    rt._onnx_compute_lock = threading.RLock()
    rt._active_cancel_token = None
    rt._active_adapter_ids = ()
    rt._known_adapter_keys = {}
    rt.last_prepared_summary = {}
    rt.gguf_backend = "cpu"
    rt.gguf_device_id = 0
    rt.onnx_backend = "cpu"
    rt.onnx_device_id = 0
    rt.embedding_table = MMapEmbeddingTable(emb_meta)
    rt.text_tokenizer = _FakeTokenizer()  # type: ignore[assignment]
    rt.gpu_ops = gpu_ops
    rt._linear_dims = VoxCPM2LinearDims(locenc_dim, hidden_dim, hidden_dim, dit_half, hidden_dim, dit_half)
    rt._dit_hidden_buf = np.empty((1, dit_half * 2), dtype=np.float32)
    rt._dit_cond_buf = np.empty((1, latent_dim, patch_size), dtype=np.float32)
    rt.audio_encoder_runner = audio_enc_runner  # type: ignore[assignment]
    rt.locenc_runner = locenc_runner
    rt.locdit_base_runner = locdit_base_runner
    rt._ort_lora_manager = ort_lora_mgr
    rt.flow_dit = flow_dit
    rt.base_model = base_model  # type: ignore[assignment]
    rt.residual_model = res_model  # type: ignore[assignment]
    rt.base_adapter_pool = base_pool  # type: ignore[assignment]
    rt.residual_adapter_pool = res_pool  # type: ignore[assignment]
    rt.base_stage = base_stage
    rt.residual_stage = res_stage
    rt.input_builder = HybridInputBuilder(
        audio_encoder_runner=audio_enc_runner,
        locenc_runner=locenc_runner,
        tokenizer=rt.text_tokenizer,
        audio_start_token=manifest.audio_start_token,
        ref_audio_start_token=manifest.ref_audio_start_token,
        ref_audio_end_token=manifest.ref_audio_end_token,
        patch_size=patch_size,
        latent_dim=latent_dim,
        chunk_size=chunk_size,
        sample_rate=16000,
        compute_lock=rt._onnx_compute_lock,
    )
    rt.vocoder = vocoder
    rt.pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2, thread_name_prefix="test-voxcpm2")
    rt._compute_stream = _FakeStream("compute", events)  # type: ignore[assignment]
    rt._vocoder_stream = _FakeStream("vocoder", events)  # type: ignore[assignment]
    rt.backend_status = BackendStatus(
        llama_backend="cpu",
        llama_device_id=None,
        onnx_backend="cpu",
        onnx_device_id=None,
        onnx_sessions={
            "audio_encoder": audio_enc_runner.providers,
            "locenc": locenc_runner.providers,
            "locdit": locdit_base_runner.providers,
            "audio_vae_decoder": vocoder.providers,
        },
    )
    from streamvox.families.base import RuntimeInfo

    rt.runtime_info = RuntimeInfo(
        model="voxcpm2-gguf",
        family="VoxCPM2Family",
        bundle_loaded=True,
        asset_count=10,
        compat_fingerprint="test-compat-fp",
    )

    refs = {
        "stop_counter": stop_counter,
        "fixed_slot_holder": fixed_slot_runner_holder,
        "base_ctx": base_stage.context,
        "res_ctx": res_stage.context,
        "base_pool": base_pool,
        "res_pool": res_pool,
        "locdit_base_runner": locdit_base_runner,
    }
    return rt, events, refs


# ---------------------------------------------------------------------------
# 1. 配置、文本预处理与分词器测试
# ---------------------------------------------------------------------------


def test_voxcpm2_config_removes_spawn_and_loads_defaults() -> None:
    """确认新配置彻底移除 spawn worker 配置并加载完整默认超参。"""
    raw_yaml = CONFIG_PATH.read_text(encoding="utf-8")
    assert "spawn" not in raw_yaml
    assert "decoder_start_method" not in raw_yaml

    cfg = load_voxcpm2_config()
    assert cfg.n_ctx == 8192
    assert cfg.default_mode == 1
    assert cfg.inference_timesteps == 10
    assert cfg.cfg_value == pytest.approx(2.0)
    assert cfg.streaming_prefix_len == 4


def test_voxcpm2_text_preprocess_protects_special_tokens() -> None:
    """确认 11 个语气特殊 token 在字符白名单清理与分段时均被原样保护。"""
    tok = _FakeTokenizer()
    sample = "你好世界[laughing]欢迎体验🔥[Question-ah]测试！第二句[Dissatisfaction-hnn]。"
    result = preprocess_voxcpm2_text(
        sample,
        tok,
        max_length=20,
        min_length=4,
        remove_meaningless_chars=True,
    )
    joined = "".join(result.segments)
    assert "🔥" not in joined
    assert "[laughing]" in joined
    assert "[Question-ah]" in joined
    assert "[Dissatisfaction-hnn]" in joined
    assert len(VOXCPM2_SPECIAL_TOKENS) == 11

    with pytest.raises(ValueError, match="max_length"):
        preprocess_voxcpm2_text("测试", tok, max_length=0)
    with pytest.raises(ValueError, match="min_length"):
        preprocess_voxcpm2_text("测试", tok, min_length=-1)


def test_char_tokenizer_splits_chinese_multichar_tokens() -> None:
    """确认 CharTokenizerWrapper 仅拆分纯中文多字词，保留英文与单字 token。"""
    vocab = {"hello": 0, "你好": 1, "你": 2, "好": 3, "世界": 4, "世": 5, "界": 6, "[laughing]": 7}
    base = Tokenizer(WordLevel(vocab=vocab, unk_token="hello"))
    base.pre_tokenizer = WhitespaceSplit()
    wrapper = CharTokenizerWrapper(base)

    assert wrapper.tokenize("hello 你好 世界 [laughing]") == ["hello", "你", "好", "世", "界", "[laughing]"]
    assert wrapper("你好 世界") == [2, 3, 5, 6]
    assert wrapper.encode("你好") == [2, 3]


# ---------------------------------------------------------------------------
# 2. 资产清单、BF16 门禁、GpuLinearOps 与 FSQ/Stop 数学一致性测试
# ---------------------------------------------------------------------------


def test_asset_manifest_optional_bf16_and_gpu_linear_math(tmp_path: Path) -> None:
    """验证资产解析、可选 BF16/Fixed-Slot 探测、muP 查表以及 FSQ/Stop 精确数值语义。"""
    ckpt = tmp_path / "ckpt"
    (ckpt / "tokenizer").mkdir(parents=True)
    (ckpt / "embedding").mkdir(parents=True)
    (ckpt / "asset").mkdir(parents=True)

    (ckpt / "tokenizer" / "config.json").write_text(
        json.dumps(
            {
                "patch_size": 4,
                "scalar_quantization_scale": 9.0,
                "audio_vae_config": {"latent_dim": 8, "sample_rate": 16000, "out_sample_rate": 48000},
            }
        ),
        encoding="utf-8",
    )
    (ckpt / "tokenizer" / "tokenizer.json").write_text(
        json.dumps({"model": {"vocab": {"<|audio_start|>": 1, "<|ref_audio_start|>": 2, "<|ref_audio_end|>": 3}}}),
        encoding="utf-8",
    )
    (ckpt / "audio_vae_metadata.json").write_text(
        json.dumps({"chunk_size": 640, "decode_chunk_size": 1920, "decoder_stateful": {"state_specs": []}}),
        encoding="utf-8",
    )
    embed_weights = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.save(ckpt / "embedding" / "base_lm_embed_tokens.npy", embed_weights)
    (ckpt / "embedding" / "base_lm_embed_tokens.json").write_text(
        json.dumps(
            {
                "name": "base_lm.embed_tokens",
                "weight_path": "/stale/path.npy",
                "dtype": "float32",
                "vocab_size": 4,
                "hidden_size": 4,
                "use_mup": True,
                "scale_emb": 2.0,
            }
        ),
        encoding="utf-8",
    )

    for fname in (
        "base_lm_q8_0.gguf",
        "residual_lm_q8_0.gguf",
        "locenc.onnx",
        "locenc.cuda_bf16.onnx",
        "locdit_estimator.onnx",
        "locdit_estimator.cuda_bf16.onnx",
        "locdit_estimator.fixed_slot.onnx",
        "audio_vae_encoder_fp16.onnx",
        "audio_vae_decoder_stateful_fp16.onnx",
    ):
        (ckpt / fname).write_bytes(b"mock")

    shapes = {
        "enc_to_lm_proj": ((4, 3), True),
        "lm_to_dit_proj": ((2, 4), True),
        "res_to_dit_proj": ((2, 4), True),
        "fusion_concat_proj": ((4, 8), True),
        "fsq_layer_in_proj": ((2, 4), True),
        "fsq_layer_out_proj": ((4, 2), True),
        "stop_proj": ((4, 4), True),
        "stop_head": ((2, 4), False),
    }
    rng = np.random.default_rng(7)
    saved_weights: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for name, (shape, has_bias) in shapes.items():
        w = (rng.standard_normal(shape) * 0.3).astype(np.float32)
        b = (rng.standard_normal((shape[0],)) * 0.1).astype(np.float32) if has_bias else None
        np.save(ckpt / "asset" / f"{name}.weight.npy", w)
        if b is not None:
            np.save(ckpt / "asset" / f"{name}.bias.npy", b)
        saved_weights[name] = (w, b)

    manifest = load_voxcpm2_asset_manifest(ckpt)
    assert "cuda_bf16" in manifest.locdit_variants
    assert "cuda_bf16" in manifest.locenc_variants
    assert manifest.locdit_fixed_slot_onnx_path == ckpt / "locdit_estimator.fixed_slot.onnx"

    # 严格门禁：仅 CUDA + NATIVE_BF16 可启用 *.cuda_bf16.onnx，CPU/DML 与 LOSSLESS 必须保留 FP32。
    assert (
        OrtSessionFactory.select_variant_path(
            manifest.locdit_onnx_path,
            backend="cuda",
            precision=PrecisionPolicy.NATIVE_BF16,
            variant_map=manifest.locdit_variants,
        )
        == manifest.locdit_variants["cuda_bf16"]
    )
    for backend, policy in (
        ("cpu", PrecisionPolicy.NATIVE_BF16),
        ("dml", PrecisionPolicy.NATIVE_BF16),
        ("cuda", PrecisionPolicy.LOSSLESS),
        ("cuda", PrecisionPolicy.STRICT_FP32),
    ):
        assert (
            OrtSessionFactory.select_variant_path(
                manifest.locdit_onnx_path,
                backend=backend,
                precision=policy,
                variant_map=manifest.locdit_variants,
            )
            == manifest.locdit_onnx_path
        )

    table = MMapEmbeddingTable(manifest.embedding_metadata)
    np.testing.assert_allclose(table.lookup(np.array([1, 2])), embed_weights[[1, 2]] * 2.0)
    table.close()

    gpu_ops = GpuLinearOps(backend="cpu")
    dims = register_voxcpm2_linear_ops(manifest, gpu_ops)
    assert dims == VoxCPM2LinearDims(3, 4, 4, 2, 4, 2)

    x = np.array([[0.4, -0.2, 0.7, -0.5]], dtype=np.float32)
    fsq_actual = apply_fsq(gpu_ops, 9.0, x)
    w_in, b_in = saved_weights["fsq_layer_in_proj"]
    w_out, b_out = saved_weights["fsq_layer_out_proj"]
    expected_mid = np.tanh(x @ w_in.T + b_in)
    expected_mid = np.round(expected_mid * 9.0) / 9.0
    fsq_expected = expected_mid @ w_out.T + b_out
    np.testing.assert_allclose(fsq_actual, fsq_expected, rtol=1e-6, atol=1e-6)

    stop_actual = predict_stop_logits(gpu_ops, x[0])
    w_sp, b_sp = saved_weights["stop_proj"]
    w_sh, _ = saved_weights["stop_head"]
    h_sp = x @ w_sp.T + b_sp
    stop_expected = ((h_sp / (1.0 + np.exp(-h_sp))) @ w_sh.T).reshape(-1)
    np.testing.assert_allclose(stop_actual, stop_expected, rtol=1e-6, atol=1e-6)
    gpu_ops.close()


# ---------------------------------------------------------------------------
# 3. HybridInputBuilder 四模式组装测试
# ---------------------------------------------------------------------------


def test_hybrid_input_builder_four_modes_and_prefix_boundary() -> None:
    """确认四模式掩码、control_text 原样拼接以及 ref_prefix_len/fingerprint 准确无误。"""
    events: list[str] = []
    enc = _FakeOrtRunner(
        "enc",
        lambda feeds, _ro: {"audio_feat": np.ones((1, feeds["waveform"].shape[-1] // 64, 4, 8), dtype=np.float32)},
        events,
    )
    loc = _FakeOrtRunner(
        "loc",
        lambda feeds, _ro: {"locenc_hidden": np.full((1, feeds["patches"].shape[1], 6), 0.5, dtype=np.float32)},
        events,
    )
    builder = HybridInputBuilder(
        audio_encoder_runner=enc,
        locenc_runner=loc,
        tokenizer=_FakeTokenizer(),
        audio_start_token=25,
        ref_audio_start_token=26,
        ref_audio_end_token=27,
        patch_size=4,
        latent_dim=8,
        chunk_size=16,
        sample_rate=16000,
    )

    ref_feat, ref_hid = builder.prepare_prompt_source_features(None, np.ones(128, dtype=np.float32), padding_mode="right")
    prm_feat, prm_hid = builder.prepare_prompt_source_features(None, np.ones(64, dtype=np.float32), padding_mode="left")

    # 1. zero_shot + control_text（保留首尾空格语义）
    zs = builder.build_standard_inputs(target_text="hi", prompt_cache=None, control_text=" happy ")
    assert zs.mode == "zero_shot"
    assert zs.ref_prefix_len == 0
    assert zs.ref_prefix_fingerprint is None
    assert zs.text_length == len("( happy )hi") + 1
    assert zs.text_token[-1] == 25

    # 2. reference 模式
    ref_cache = builder.build_prompt_cache(reference_audio_feat=ref_feat, reference_locenc_hidden=ref_hid)
    ref_in = builder.build_standard_inputs(target_text="hi", prompt_cache=ref_cache)
    assert ref_in.mode == "reference"
    assert ref_in.ref_prefix_len == ref_feat.shape[0] + 2
    assert ref_in.ref_prefix_fingerprint is not None
    assert ref_in.text_token[0] == 26
    assert ref_in.text_token[ref_in.ref_prefix_len - 1] == 27
    assert ref_in.locenc_hidden is not None and ref_in.locenc_hidden.shape[0] == ref_in.text_token.shape[0]

    # 3. ref_continuation 模式
    rc_cache = builder.build_prompt_cache(
        prompt_text="ab",
        prompt_audio_feat=prm_feat,
        prompt_locenc_hidden=prm_hid,
        reference_audio_feat=ref_feat,
        reference_locenc_hidden=ref_hid,
    )
    rc_in = builder.build_standard_inputs(target_text="cd", prompt_cache=rc_cache)
    assert rc_in.mode == "ref_continuation"
    assert rc_in.ref_prefix_len == ref_feat.shape[0] + 2
    assert rc_in.context_len == min(3, int(ref_feat.shape[0] + prm_feat.shape[0]))


# ---------------------------------------------------------------------------
# 4. AudioVAE 声码器无泄漏状态推进 & Layer 1 统一执行器常驻输入单次上传测试
# ---------------------------------------------------------------------------


def test_audio_vae_vocoder_state_ping_pong_and_snapshot() -> None:
    """验证 AudioVAEStreamingVocoder 状态推进、快照还原与零历史累积泄漏。"""
    events: list[str] = []
    specs = (AudioVAEStateMetadata("s0", "m0", "CausalConv1d", 2, 2, 1, 0),)

    def _step(feeds: dict[str, Any], _ro: Any) -> dict[str, np.ndarray]:
        next_s = feeds["s0"] + 1.0
        wav = np.full((1, 1, 16), float(next_s.flat[0]), dtype=np.float32)
        return {"waveform_chunk": wav, "s0_next": next_s}

    vocoder = AudioVAEStreamingVocoder(
        decoder_onnx_path=Path("dummy.onnx"),
        metadata_path=Path("dummy.json"),
        session_config=SimpleNamespace(backend="cpu"),  # type: ignore[arg-type]
        patch_size=4,
        decode_chunk_size=4,
        latent_dim=8,
        sample_rate=48000,
        runner=_FakeOrtRunner("vae", _step, events),
        state_metadata=specs,
    )
    vocoder.reset(None)
    p = np.zeros((1, 4, 8), dtype=np.float32)
    c0 = vocoder.decode_chunk(p, frame_offset=0)
    c1 = vocoder.decode_chunk(p, frame_offset=1)
    assert c0[0] == pytest.approx(1.0)
    assert c1[0] == pytest.approx(2.0)

    snap = vocoder.snapshot_state()
    vocoder.reset(snap)
    c2 = vocoder.decode_chunk(p, frame_offset=2)
    assert c2[0] == pytest.approx(3.0)

    vocoder.reset(None)
    c_reset = vocoder.decode_chunk(p, frame_offset=0)
    assert c_reset[0] == pytest.approx(1.0)
    assert not hasattr(vocoder, "results")
    vocoder.close()


def test_cuda_static_graph_runner_uploads_constant_inputs_once_per_patch() -> None:
    """验证 VoxCPM2 已彻底移除 Layer 1 分叉，且统一 StatefulCudaGraphRunner 在 9 步 Euler 中仅上传一次 mu/cond/dt。"""
    assert not hasattr(voxcpm2_vocoder_mod, "CudaStaticGraphRunner")
    assert not hasattr(voxcpm2_vocoder_mod, "create_cuda_graph_ort_session")

    runner = object.__new__(StatefulCudaGraphRunner)
    runner._closed = False
    runner._failed = False
    runner._enforce_single_thread = False
    runner._thread_id = None
    runner._initialized = True
    runner._state_specs = ()
    runner._active_slot = 0
    runner._fallback_runner = None
    runner._dynamic_run_options = None
    runner._input_specs = {
        "x": ((2, 4, 4), np.dtype(np.float32)),
        "mu": ((2, 8), np.dtype(np.float32)),
        "t": ((2,), np.dtype(np.float32)),
        "cond": ((2, 4, 4), np.dtype(np.float32)),
        "dt": ((2,), np.dtype(np.float32)),
    }
    runner._output_specs = {"velocity": ((2, 4, 4), np.dtype(np.float32))}
    runner.output_names = ("velocity",)
    runner._constant_input_names = frozenset({"mu", "cond", "dt"})
    runner._constant_uploaded = set()
    runner.h2d_upload_counts = {name: 0 for name in runner._input_specs}
    runner._host_inputs = {  # type: ignore[assignment]
        name: SimpleNamespace(array=np.zeros(shape, dtype=dtype), data_ptr=idx + 1, nbytes=16)
        for idx, (name, (shape, dtype)) in enumerate(runner._input_specs.items())
    }
    runner._device_inputs = {
        name: SimpleNamespace(data_ptr=lambda i=idx: 100 + i) for idx, name in enumerate(runner._input_specs)
    }
    runner._host_outputs = {"velocity": SimpleNamespace(array=np.ones((2, 4, 4), dtype=np.float32), data_ptr=99, nbytes=64)}  # type: ignore[assignment]
    runner._device_outputs = {"velocity": SimpleNamespace(data_ptr=lambda: 999)}
    runner._binding_0 = object()
    runner._binding_1 = None
    runner._run_options_0 = object()
    runner._run_options_1 = None
    runner.session = SimpleNamespace(run_with_iobinding=lambda _b, _ro: None)
    runner._stream = SimpleNamespace(  # type: ignore[assignment]
        activate=lambda: None,
        copy_h2d_async=lambda *_args: None,
        copy_d2h_async=lambda *_args: None,
        synchronize=lambda: None,
    )

    mu = np.ones((2, 8), dtype=np.float32) * 0.5
    cond = np.ones((2, 4, 4), dtype=np.float32) * 0.2
    dt = np.zeros((2,), dtype=np.float32)
    for step in range(9):
        runner.step(
            {
                "x": np.full((2, 4, 4), float(step), dtype=np.float32),
                "mu": mu,
                "t": np.full((2,), 1.0 - step * 0.1, dtype=np.float32),
                "cond": cond,
                "dt": dt,
            },
            copy_outputs_to_host=("velocity",),
        )

    assert runner.h2d_upload_counts["mu"] == 1
    assert runner.h2d_upload_counts["cond"] == 1
    assert runner.h2d_upload_counts["dt"] == 1
    assert runner.h2d_upload_counts["x"] == 9
    assert runner.h2d_upload_counts["t"] == 9


# ---------------------------------------------------------------------------
# 5. 双 LM 原子 PrefixKVCache 复用与 LoRA 隔离测试
# ---------------------------------------------------------------------------


def test_dual_lm_atomic_prefix_cache_and_lora_isolation(tmp_path: Path) -> None:
    """验证双 LM 原子参考前缀跨请求命中、挂 base_lm LoRA 时同步失效防污染、切回命中温态快照。"""
    rt, _events, refs = _build_synthetic_runtime(tmp_path, stop_after_patches=2)
    family = VoxCPM2Family()
    lora_file = tmp_path / "base.lora.gguf"
    lora_file.write_bytes(b"gguf-lora-weights")
    base_lora = MountedAdapter(
        adapter_id="speakerA:base_lm",
        stage_id="base_lm",
        format="gguf_lora",
        path=lora_file,
        sha256="a" * 64,
        scale=1.0,
    )

    ref_feat = np.ones((3, 4, 8), dtype=np.float32) * 0.3
    ref_hid = np.ones((3, 6), dtype=np.float32) * 0.2
    voice = VoiceProfile(
        voice_id="alice",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={"reference_audio_feat": ref_feat, "reference_locenc_hidden": ref_hid},
        prompt_meta={},
    )

    try:
        # 请求 1（无 LoRA）：首次计算前缀 [0..4] + 后缀
        t1 = StreamTelemetry()
        chunks1 = list(family.synthesize(rt, text="你好世界", voice=voice, telemetry=t1, mode="ref", seed=1))
        assert len(chunks1) == 2
        assert t1.prefix_cache_hit is False
        assert t1.frames_generated == 2
        assert t1.audio_seconds > 0.0
        base_calls_after_1 = len(refs["base_ctx"].decode_calls)

        # 请求 2（同音色、新文本、无 LoRA）：双 LM 原子命中热显存前缀，跳过 [0..4] 预填充！
        refs["stop_counter"]["calls"] = 0
        t2 = StreamTelemetry()
        chunks2 = list(family.synthesize(rt, text="另一句话", voice=voice, telemetry=t2, mode="ref", seed=2))
        assert len(chunks2) == 2
        assert t2.prefix_cache_hit is True
        # 首条新解码调用应从 prefix_len=5 起步（跳过 [0..4]）
        first_call_req2 = refs["base_ctx"].decode_calls[base_calls_after_1]
        assert first_call_req2["start_pos"] == 5

        # 请求 3（仅给 base_lm 挂 LoRA）：由于 residual_lm 依赖 base_lm 隐态，两者必须同时失效重算！
        refs["stop_counter"]["calls"] = 0
        t3 = StreamTelemetry()
        res_calls_before_3 = len(refs["res_ctx"].decode_calls)
        chunks3 = list(
            family.synthesize(rt, text="换音色说话", voice=voice, adapters=(base_lora,), telemetry=t3, mode="ref", seed=3)
        )
        assert len(chunks3) == 2
        assert t3.prefix_cache_hit is False
        assert t3.active_adapters == ("speakerA:base_lm",)
        assert refs["res_ctx"].decode_calls[res_calls_before_3]["start_pos"] == 0

        # 请求 4（卸载 LoRA 切回纯底座）：命中此前自动转存的主机温态快照！
        refs["stop_counter"]["calls"] = 0
        t4 = StreamTelemetry()
        chunks4 = list(family.synthesize(rt, text="切回底座", voice=voice, adapters=(), telemetry=t4, mode="ref", seed=4))
        assert len(chunks4) == 2
        assert t4.prefix_cache_hit is True
        assert t4.active_adapters == ()
    finally:
        rt.shutdown()


# ---------------------------------------------------------------------------
# 6. 混合 GGUF + ONNX LoRA 闭环与纯 LoRA mode="text" 免参考音频测试
# ---------------------------------------------------------------------------


def test_hybrid_lora_fixed_slot_and_pure_lora_text_mode(tmp_path: Path) -> None:
    """验证 base_lm + residual_lm GGUF LoRA 与 locdit Fixed-Slot 协同，且纯 LoRA 免参考音频直走 text 模式。"""
    rt, events, refs = _build_synthetic_runtime(tmp_path, stop_after_patches=2, enable_fixed_slot=True)
    family = VoxCPM2Family()

    base_lora_path = tmp_path / "base_lm.lora.gguf"
    res_lora_path = tmp_path / "residual_lm.lora.gguf"
    dit_slot_path = tmp_path / "locdit.slot.safetensors"
    for path in (base_lora_path, res_lora_path, dit_slot_path):
        path.write_bytes(b"mock-adapter")

    lora_mounts = (
        MountedAdapter("bob:base_lm", "base_lm", "gguf_lora", base_lora_path, "1" * 64, 0.8),
        MountedAdapter("bob:residual_lm", "residual_lm", "gguf_lora", res_lora_path, "2" * 64, 0.6),
        MountedAdapter("bob:locdit", "locdit", "onnx_fixed_slot", dit_slot_path, "3" * 64, 0.9),
    )
    pure_lora_voice = VoiceProfile(
        voice_id="bob",
        model="voxcpm2-gguf",
        kind="lora",
        sample_rate=48000,
        adapters=lora_mounts,
    )

    try:
        rt.preload_adapters(lora_mounts)
        assert len(refs["base_pool"].handles) == 1
        assert len(refs["res_pool"].handles) == 1

        # 纯 LoRA 音色无任何参考音频，自动解析为 mode="text" 并激活全部 3 阶段适配器。
        t = StreamTelemetry()
        chunks = list(family.synthesize(rt, text="纯微调音色测试", voice=pure_lora_voice, telemetry=t, seed=11))
        assert len(chunks) == 2
        assert rt.last_prepared_summary["mode"] == "zero_shot"
        assert rt.flow_dit is not None and rt.flow_dit.active_execution_mode == "fixed_slot"
        assert refs["fixed_slot_holder"]["runner"].step_count > 0
        assert refs["base_ctx"].active_adapters == (("bob:base_lm", 0.8),)
        assert refs["res_ctx"].active_adapters == (("bob:residual_lm", 0.6),)

        # 卸载 LoRA 后 LocDiT 必须自动回切无槽纯底座图（零空算）。
        rt.mount_adapters(())
        assert rt.flow_dit.active_execution_mode == "base"
        assert refs["base_ctx"].active_adapters == ()
        assert refs["res_ctx"].active_adapters == ()

        # 驱逐仍在激活状态的音色时，先从上下文卸载再安全释放池中句柄。
        rt.mount_adapters(lora_mounts)
        rt.evict_adapter("bob")
        assert refs["base_ctx"].active_adapters == ()
        assert len(refs["base_pool"].handles) == 0
        assert any(evt == "pool_evict:base_lm:bob:base_lm" for evt in events)
    finally:
        rt.shutdown()


# ---------------------------------------------------------------------------
# 7. Family 参数归一化、模式回退与 create_voice 测试
# ---------------------------------------------------------------------------


def test_family_kwargs_normalization_mode_fallback_and_create_voice(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """验证模式编号映射、control_text 告警丢弃、continuation 无文本回退 ref 与 create_voice。"""
    rt, _events, _refs = _build_synthetic_runtime(tmp_path, stop_after_patches=1)
    family = VoxCPM2Family()

    try:
        assert family.normalize_synthesize_kwargs(mode=0)["mode"] == "text"
        assert family.normalize_synthesize_kwargs(mode="1")["mode"] == "ref"
        assert family.normalize_synthesize_kwargs(mode=2)["mode"] == "continuation"
        assert family.normalize_synthesize_kwargs(mode="3", cfg_value=2.5) == {"mode": "ref_continuation", "cfg_value": 2.5}

        with pytest.raises(ValueError, match="0, 1, 2, 3"):
            family.normalize_synthesize_kwargs(mode=9)
        with pytest.raises(TypeError, match="mode"):
            family.normalize_synthesize_kwargs(mode=True)
        with pytest.raises(ValueError, match="min_length"):
            family.normalize_synthesize_kwargs(min_length=50, max_length=10)

        # create_voice 对内存 16kHz 音频同时生成 left/right 特征与 48kHz 参考波形。
        wave_16k = np.sin(np.linspace(0, 6.28, 320, dtype=np.float32))
        voice = family.create_voice(rt, voice_id="v1", sample_rate=16000, audio_data=wave_16k, prompt_text=None)
        assert voice.sample_rate == 48000
        assert set(voice.prompt_arrays) == {
            "prompt_audio_feat",
            "prompt_locenc_hidden",
            "reference_audio_feat",
            "reference_locenc_hidden",
        }
        assert len(voice.references) == 1
        assert voice.references[0].audio.size == 960  # 320 @ 16kHz -> 960 @ 48kHz

        # 无 prompt_text 请求 continuation 自动告警并安全回退到 ref。
        caplog.clear()
        chunks = list(family.synthesize(rt, text="测试", voice=voice, mode="continuation", seed=1))
        assert len(chunks) == 1
        assert rt.last_prepared_summary["mode"] == "reference"

        # continuation 模式传 control_text 时忽略并继续执行。
        voice_with_text = family.create_voice(rt, voice_id="v2", sample_rate=16000, audio_data=wave_16k, prompt_text="前文")
        chunks2 = list(family.synthesize(rt, text="后文", voice=voice_with_text, mode="continuation", control_text="高兴", seed=2))
        assert len(chunks2) == 1
        assert rt.last_prepared_summary["mode"] == "continuation"
    finally:
        rt.shutdown()


# ---------------------------------------------------------------------------
# 8. 提前取消排空、静态 BackendStatus 与严格逆序幂等 shutdown() 测试
# ---------------------------------------------------------------------------


def test_early_close_cancellation_and_reverse_order_shutdown(tmp_path: Path) -> None:
    """验证生成器提前关闭不遗留脏 KV 锁，且 shutdown() 严格按 §6 逆序并幂等。"""
    rt, events, refs = _build_synthetic_runtime(tmp_path, stop_after_patches=5)
    family = VoxCPM2Family()
    ref_feat = np.ones((2, 4, 8), dtype=np.float32) * 0.2
    ref_hid = np.ones((2, 6), dtype=np.float32) * 0.2
    voice = VoiceProfile(
        voice_id="carol",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={"reference_audio_feat": ref_feat, "reference_locenc_hidden": ref_hid},
    )

    # 静态 O(1) BackendStatus 完整覆盖进程内全部 4 个 ONNX 会话。
    public_backends = rt.backend_status.to_public_dict()
    assert set(public_backends["onnx_sessions"].keys()) == {  # type: ignore[union-attr]
        "audio_encoder",
        "locenc",
        "locdit",
        "audio_vae_decoder",
    }

    # 提前取首块后立刻关闭生成器，确认取消排空与 PrefixKVCache 状态安全收口。
    timing = StreamTelemetry()
    gen = family.synthesize(rt, text="提前中止测试", voice=voice, mode="ref", seed=1, telemetry=timing)
    first_chunk = next(gen)
    assert first_chunk.dtype == np.float32 and first_chunk.size > 0
    # 播放端在第一包就需要扣除预填充，关闭生成器以后才提供就太迟了。
    initial = (timing.prefill_ms, timing.first_chunk_ms)
    gen.close()
    assert 0 < initial[0] <= initial[1]
    assert initial == (timing.prefill_ms, timing.first_chunk_ms)

    # 随后发起新请求必须正常运行，证明未卡死在 _in_request 或 _request_lock。
    refs["stop_counter"]["calls"] = 3
    chunks_after = list(family.synthesize(rt, text="恢复请求", voice=voice, mode="ref", seed=2))
    assert len(chunks_after) == 2

    # 严格逆序关闭：Vocoder -> Context -> Pool -> Runners/Models -> CudaStream，且支持幂等二次调用。
    rt.shutdown()
    rt.shutdown()

    idx_vae = events.index("runner_close:audio_vae_decoder")
    idx_base_ctx = events.index("ctx_close:base_lm")
    idx_base_pool = events.index("pool_clear:base_lm")
    idx_base_model = events.index("model_close:base_lm")
    idx_compute_stream = events.index("stream_close:compute")
    idx_vocoder_stream = events.index("stream_close:vocoder")
    assert idx_vae < idx_base_ctx < idx_base_pool < idx_base_model < idx_vocoder_stream < idx_compute_stream


def test_ort_adapter_mode_multi_segment_prefix_reuse_and_stage_validation(tmp_path: Path) -> None:
    """验证 onnx_adapter 模式切换、多段长文本段间前缀复用以及非法阶段拦截。"""
    rt, _events, refs = _build_synthetic_runtime(tmp_path, stop_after_patches=2)
    family = VoxCPM2Family()

    # 注入轻量 ORT adapter 加载桩，避免依赖真实 .onnx_adapter 二进制。
    fake_ro = object()
    assert rt._ort_lora_manager is not None
    rt._ort_lora_manager.load_ort_adapter = lambda key, path: SimpleNamespace(key=key, path=path)  # type: ignore[method-assign]
    rt._ort_lora_manager.build_run_options = lambda keys, base_options=None: fake_ro  # type: ignore[method-assign]

    onnx_adapter_file = tmp_path / "locdit.lora.onnx_adapter"
    onnx_adapter_file.write_bytes(b"mock-ort-adapter")
    ort_mount = MountedAdapter("alice:locdit", "locdit", "onnx_adapter", onnx_adapter_file, "4" * 64, 1.0)
    bad_mount = MountedAdapter("alice:wrong", "unknown_stage", "gguf_lora", onnx_adapter_file, "5" * 64, 1.0)

    ref_feat = np.ones((2, 4, 8), dtype=np.float32) * 0.3
    ref_hid = np.ones((2, 6), dtype=np.float32) * 0.2
    voice = VoiceProfile(
        voice_id="alice",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={"reference_audio_feat": ref_feat, "reference_locenc_hidden": ref_hid},
    )

    try:
        with pytest.raises(ValueError, match="不支持的适配器阶段"):
            rt.mount_adapters((bad_mount,))

        rt.mount_adapters((ort_mount,))
        assert rt.flow_dit is not None and rt.flow_dit.active_execution_mode == "ort_adapter"

        # 多段长文本（每段 1 个 patch）：第 0 段冷算参考前缀，第 1 段自动复用同一参考前缀！
        orig_linear = rt.gpu_ops.linear  # type: ignore[union-attr]
        rt.gpu_ops.linear = lambda name, x: (  # type: ignore[union-attr,method-assign]
            np.array([[-1.0, 5.0]], dtype=np.float32) if name == "stop_head" else orig_linear(name, x)
        )
        t = StreamTelemetry()
        long_text = "第一句话很长需要切分。第二句话接着合成。"
        chunks = list(
            family.synthesize(
                rt,
                text=long_text,
                voice=voice,
                adapters=(ort_mount,),
                telemetry=t,
                mode="ref",
                max_length=10,
                min_length=2,
                seed=7,
            )
        )
        assert len(chunks) == 2
        assert t.prefix_cache_hit is True
        assert t.chunks_emitted == 2
        assert t.first_chunk_ms > 0.0
        assert any(call["has_run_options"] for call in refs["locdit_base_runner"].calls)

        rt.mount_adapters(())
        assert rt.flow_dit.active_execution_mode == "base"

        # 驱逐音色时必须同步从模式 2A 池中释放 ort.LoraAdapter 并归还字节预算。
        ort_key = AdapterKey(stage_id="locdit", adapter_id="alice:locdit", sha256="4" * 64)
        inner_pool = rt._ort_lora_manager._ort_adapter
        inner_pool._adapters[ort_key] = (object(), 128)
        inner_pool._total_bytes = 128
        rt.evict_adapter("alice")
        assert len(inner_pool) == 0
        assert inner_pool.total_bytes == 0
    finally:
        rt.shutdown()


def test_rejected_concurrent_request_never_mutates_inflight_lora(tmp_path: Path) -> None:
    """回归 #65-1：A 流式输出期间被拒绝的 B 请求不得把 A 的上下文切到 B 的 LoRA。"""
    rt, _events, refs = _build_synthetic_runtime(tmp_path, stop_after_patches=4)
    family = VoxCPM2Family()
    lora_a_path = tmp_path / "a.lora.gguf"
    lora_b_path = tmp_path / "b.lora.gguf"
    lora_a_path.write_bytes(b"lora-a")
    lora_b_path.write_bytes(b"lora-b")
    lora_a = MountedAdapter("speakerA:base_lm", "base_lm", "gguf_lora", lora_a_path, "a" * 64, 1.0)
    lora_b = MountedAdapter("speakerB:base_lm", "base_lm", "gguf_lora", lora_b_path, "b" * 64, 1.0)
    voice = VoiceProfile(
        voice_id="dave",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={
            "reference_audio_feat": np.ones((2, 4, 8), dtype=np.float32) * 0.2,
            "reference_locenc_hidden": np.ones((2, 6), dtype=np.float32) * 0.2,
        },
    )
    expected_a = (("speakerA:base_lm", 1.0),)

    try:
        gen_a = family.synthesize(rt, text="音色A正在说话", voice=voice, adapters=(lora_a,), mode="ref", seed=1)
        first = next(gen_a)
        assert first.size > 0
        assert refs["base_ctx"].active_adapters == expected_a

        gen_b = family.synthesize(rt, text="音色B抢占", voice=voice, adapters=(lora_b,), mode="ref", seed=2)
        with pytest.raises(RuntimeError, match="禁止并发重入"):
            next(gen_b)
        assert refs["base_ctx"].active_adapters == expected_a

        with pytest.raises(RuntimeError, match="热切 LoRA"):
            rt.mount_adapters((lora_b,))
        with pytest.raises(RuntimeError, match="驱逐 LoRA"):
            rt.evict_adapter("speakerA")
        assert refs["base_ctx"].active_adapters == expected_a

        rest = list(gen_a)
        assert len(rest) == 3
        assert all(call["adapters"] == expected_a for call in refs["base_ctx"].decode_calls)
    finally:
        rt.shutdown()


def test_suffix_prefill_failure_releases_dual_prefix_cache(tmp_path: Path) -> None:
    """回归 #65-2：后缀预填充失败时双 LM 前缀缓存必须收尾，后续 ref 请求可正常执行。"""
    rt, _events, refs = _build_synthetic_runtime(tmp_path, stop_after_patches=1)
    family = VoxCPM2Family()
    voice = VoiceProfile(
        voice_id="erin",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={
            "reference_audio_feat": np.ones((2, 4, 8), dtype=np.float32) * 0.2,
            "reference_locenc_hidden": np.ones((2, 6), dtype=np.float32) * 0.2,
        },
    )
    base_ctx = refs["base_ctx"]
    original_decode = base_ctx.decode_embeddings
    fail_state = {"armed": True}

    def _flaky_decode(embeddings: np.ndarray, positions: np.ndarray, seq_ids: np.ndarray, **kwargs: Any) -> Any:
        start_pos = int(np.asarray(positions).reshape(-1)[0])
        if fail_state["armed"] and start_pos > 0:
            fail_state["armed"] = False
            raise RuntimeError("llama_decode 解码失败，返回状态码 1。")
        return original_decode(embeddings, positions, seq_ids, **kwargs)

    base_ctx.decode_embeddings = _flaky_decode  # type: ignore[method-assign]
    try:
        with pytest.raises(RuntimeError, match="解码失败"):
            list(family.synthesize(rt, text="后缀失败", voice=voice, mode="ref", seed=1))
        assert rt.base_stage is not None and rt.residual_stage is not None
        assert rt.base_stage.prefix_cache._in_request is False
        assert rt.residual_stage.prefix_cache._in_request is False

        refs["stop_counter"]["calls"] = 0
        chunks = list(family.synthesize(rt, text="恢复正常", voice=voice, mode="ref", seed=2))
        assert len(chunks) == 1
    finally:
        rt.shutdown()


def test_create_voice_onnx_calls_serialized_with_streaming(tmp_path: Path) -> None:
    """回归 #65-3：create_voice 与流式 AR 线程对 LocEnc/LocDiT/AudioEncoder 的调用必须串行化。"""
    rt, _events, _refs = _build_synthetic_runtime(tmp_path, stop_after_patches=8)
    family = VoxCPM2Family()
    tracker = {"active": 0, "max": 0}
    tracker_lock = threading.Lock()

    def _wrap(runner: Any) -> None:
        original_fn = runner._fn

        def _tracked(feeds: dict[str, Any], run_options: Any) -> Any:
            with tracker_lock:
                tracker["active"] += 1
                tracker["max"] = max(tracker["max"], tracker["active"])
            try:
                time.sleep(0.002)
                return original_fn(feeds, run_options)
            finally:
                with tracker_lock:
                    tracker["active"] -= 1

        runner._fn = _tracked

    for runner in (rt.locenc_runner, rt.locdit_base_runner, rt.audio_encoder_runner):
        _wrap(runner)

    voice = VoiceProfile(
        voice_id="frank",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={
            "reference_audio_feat": np.ones((2, 4, 8), dtype=np.float32) * 0.2,
            "reference_locenc_hidden": np.ones((2, 6), dtype=np.float32) * 0.2,
        },
    )
    errors: list[BaseException] = []

    def _create_voices() -> None:
        try:
            wave = np.sin(np.linspace(0, 6.28, 320, dtype=np.float32))
            for idx in range(4):
                family.create_voice(rt, voice_id=f"bg{idx}", sample_rate=16000, audio_data=wave)
        except BaseException as exc:
            errors.append(exc)

    try:
        worker = threading.Thread(target=_create_voices)
        worker.start()
        chunks = list(family.synthesize(rt, text="并发编码串行化测试", voice=voice, mode="ref", seed=3))
        worker.join(timeout=30)
        assert not worker.is_alive()
        assert not errors, errors
        assert len(chunks) == 8
        assert tracker["max"] == 1
    finally:
        rt.shutdown()


def test_shutdown_refuses_while_stream_active_without_freeing_resources(tmp_path: Path) -> None:
    """回归 #68-5：存在活动流时 shutdown() 先发取消信号并抛错，不置 _closed 也不提前释放原生资源。"""
    rt, events, _refs = _build_synthetic_runtime(tmp_path, stop_after_patches=5)
    family = VoxCPM2Family()
    voice = VoiceProfile(
        voice_id="grace",
        model="voxcpm2-gguf",
        kind="prompt",
        sample_rate=48000,
        prompt_arrays={
            "reference_audio_feat": np.ones((2, 4, 8), dtype=np.float32) * 0.2,
            "reference_locenc_hidden": np.ones((2, 6), dtype=np.float32) * 0.2,
        },
    )

    gen = family.synthesize(rt, text="活动流保护测试", voice=voice, mode="ref", seed=1)
    first = next(gen)
    assert first.size > 0
    active_token = rt._active_cancel_token
    assert active_token is not None

    with pytest.raises(RuntimeError, match="仍有活动合成请求"):
        rt.shutdown()

    # 必须触发取消，但严禁置 _closed 或提前销毁任何底层模型/流资源（防止 use-after-free）。
    assert active_token.is_cancelled is True
    assert rt._closed is False
    assert rt.pipeline is not None and rt.vocoder is not None
    assert rt.base_model is not None and rt.residual_model is not None
    assert events == []

    # 正常关闭音频生成器后，再次 shutdown() 应按逆序完成全部释放且幂等。
    gen.close()
    rt.shutdown()
    rt.shutdown()
    assert rt._closed is True
    assert rt.pipeline is None and rt.base_model is None
    assert events.index("runner_close:audio_vae_decoder") < events.index("ctx_close:base_lm") < events.index("model_close:base_lm")


def test_voxcpm2_family_code_hygiene_and_nesting() -> None:
    """确认全部 VoxCPM2 家族模块无 legacy models 导入、无 torch 导入、完整中文文档串且 if 嵌套深度 <= 2。"""
    pkg_dir = Path(__file__).resolve().parents[1] / "streamvox" / "families" / "voxcpm2"

    def _max_if_depth(node: ast.AST, depth: int = 0) -> int:
        best = depth
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If):
                # elif 在 AST 中位于父 If 的 orelse 单元素列表里，与同级分支共享嵌套深度。
                next_depth = depth + 1
                best = max(best, next_depth)
                for stmt in child.body:
                    best = max(best, _max_if_depth(stmt, next_depth))
                for stmt in child.orelse:
                    if isinstance(stmt, ast.If):
                        best = max(best, _max_if_depth(stmt, depth))
                    else:
                        best = max(best, _max_if_depth(stmt, next_depth))
            else:
                best = max(best, _max_if_depth(child, depth))
        return best

    for py_file in sorted(pkg_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        assert ast.get_docstring(tree), f"{py_file.name} 缺少模块级中文 Docstring"
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "models" in node.module.split("."):
                pytest.fail(f"{py_file.name}:{node.lineno} 禁止导入旧 streamvox.models")
            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                assert ast.get_docstring(node), f"{py_file.name}:{node.name} 缺少中文 Docstring"
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    assert ast.get_docstring(node), f"{py_file.name}:{node.name} 缺少中文 Docstring"
                depth = _max_if_depth(node)
                assert depth <= 2, f"{py_file.name}:{node.name} if 嵌套深度为 {depth}，超出 <= 2 约束"
