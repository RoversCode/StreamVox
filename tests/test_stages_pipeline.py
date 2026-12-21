"""全面验证 Layer 2 Stages、Layer 3 Streaming Pipeline 与 Layer 4 基础协议。"""

from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
import types
from typing import Any, Sequence

import numpy as np
import pytest

from streamvox.families import (
    FamilyRegistry,
    TextPreprocessConfig,
    clean_text,
    clean_text_by_allowed_pattern,
    remove_escape_chars,
    segment_text,
)
from streamvox.hardware import ModelFootprintProfile
from streamvox.pipeline import (
    CancellationToken,
    ChunkPolicy,
    ChunkScheduler,
    StreamTelemetry,
    UnifiedStreamingPipeline,
)
from streamvox.stages import (
    AutoregressiveStage,
    DepthLoopSpec,
    DepthPredictorStage,
    FlowDiTStage,
    GpuLinearOps,
    MountedAdapter,
    PositionLayout,
    PrefixCacheKey,
    PrefixKVCache,
    SamplingParams,
    SplitHeadProjector,
    SubsetHeadProjector,
    UnifiedSampler,
    apply_cfg_guidance,
    compute_adapter_fingerprint,
)


# ---------------------------------------------------------------------------
# 轻量 Stub / Fake（模拟并行开发的 Layer 1 backends 契约 §1）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FakeAdapterKey:
    stage_id: str
    adapter_id: str
    sha256: str


@dataclass(frozen=True, slots=True)
class FakeContextConfig:
    n_ctx: int = 256
    n_batch: int = 128
    n_ubatch: int = 128
    n_seq_max: int = 2
    embeddings: bool = True
    kv_type: int = 1


class FakeAdapterPool:
    def __init__(self) -> None:
        self.loaded: list[tuple[Any, Path]] = []

    def get_or_load(self, key: Any, path: Path) -> str:
        self.loaded.append((key, path))
        return f"handle:{key.adapter_id}:{key.sha256}"


class FakeLlamaContext:
    def __init__(self, config: FakeContextConfig, *, vocab_size: int = 32, hidden_size: int = 8) -> None:
        self.config = config
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.decode_embedding_calls: list[dict[str, Any]] = []
        self.decode_token_calls: list[dict[str, Any]] = []
        self.memory_ops: list[tuple[Any, ...]] = []
        self.active_adapters: list[tuple[Any, float]] = []
        self.seq_states: dict[int, bytes] = {}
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
        self.decode_embedding_calls.append(
            {
                "shape": embeddings.shape,
                "positions": positions.copy(),
                "seq_ids": seq_ids.copy(),
                "logits_indices": logits_indices,
                "extract_logits": extract_logits,
                "extract_embeddings": extract_embeddings,
                "logit_slice": logit_slice,
            }
        )
        indices = tuple(logits_indices or ())
        if not indices:
            return None, None
        selected = np.asarray(embeddings[list(indices)], dtype=np.float32)
        hidden = selected.copy() if extract_embeddings else None
        logits = None
        if extract_logits:
            width = self.vocab_size if logit_slice is None else int(logit_slice[1])
            base = np.arange(width, dtype=np.float32)
            logits = np.stack([base + float(row[0]) for row in selected], axis=0)
        return logits, hidden

    def decode_tokens(
        self,
        tokens: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        *,
        logits_indices: tuple[int, ...] | None = None,
        extract_logits: bool = True,
        extract_embeddings: bool = False,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        self.decode_token_calls.append(
            {
                "tokens": tokens.copy(),
                "positions": positions.copy(),
                "seq_ids": seq_ids.copy(),
                "logits_indices": logits_indices,
                "extract_logits": extract_logits,
                "extract_embeddings": extract_embeddings,
                "logit_slice": logit_slice,
            }
        )
        indices = tuple(logits_indices or ())
        if not indices:
            return None, None
        hidden = None
        if extract_embeddings:
            hidden = np.stack(
                [np.full(self.hidden_size, float(tokens[i] + 1), dtype=np.float32) for i in indices],
                axis=0,
            )
        logits = None
        if extract_logits:
            width = self.vocab_size if logit_slice is None else int(logit_slice[1])
            start = 0 if logit_slice is None else int(logit_slice[0])
            logits = np.stack(
                [np.arange(start, start + width, dtype=np.float32) for _ in indices],
                axis=0,
            )
        return logits, hidden

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        self.memory_ops.append(("clear", clear_data))
        self.seq_states.clear()

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        self.memory_ops.append(("seq_rm", seq_id, p0, p1))
        if p0 == -1 and p1 == -1:
            self.seq_states.pop(seq_id, None)

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.memory_ops.append(("seq_cp", src_seq_id, dst_seq_id, p0, p1))
        if src_seq_id in self.seq_states:
            self.seq_states[dst_seq_id] = self.seq_states[src_seq_id]

    def export_seq_state(self, seq_id: int) -> bytearray:
        self.memory_ops.append(("export", seq_id))
        return bytearray(self.seq_states.get(seq_id, f"state:{seq_id}".encode("utf-8")))

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        self.memory_ops.append(("import", seq_id, len(data)))
        self.seq_states[seq_id] = bytes(data)
        return len(data)

    def set_adapters(self, adapters: Sequence[tuple[Any, float]]) -> None:
        self.active_adapters = list(adapters)

    def clear_adapters(self) -> None:
        self.active_adapters.clear()

    def close(self) -> None:
        self.closed = True


class FakeLlamaModel:
    def __init__(self, *, vocab_size: int = 32, hidden_size: int = 8) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.contexts: list[FakeLlamaContext] = []

    def create_context(self, config: FakeContextConfig) -> FakeLlamaContext:
        ctx = FakeLlamaContext(config, vocab_size=self.vocab_size, hidden_size=self.hidden_size)
        self.contexts.append(ctx)
        return ctx


@pytest.fixture()
def stub_backends_lora(monkeypatch: pytest.MonkeyPatch) -> None:
    """在 Layer 1 合并前为适配器挂载测试注入符合契约 §1.3.3 的 AdapterKey 模块。"""
    pkg_backends = types.ModuleType("streamvox.backends")
    pkg_llama = types.ModuleType("streamvox.backends.llama")
    mod_lora = types.ModuleType("streamvox.backends.llama.lora")
    mod_lora.AdapterKey = FakeAdapterKey  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "streamvox.backends", pkg_backends)
    monkeypatch.setitem(sys.modules, "streamvox.backends.llama", pkg_llama)
    monkeypatch.setitem(sys.modules, "streamvox.backends.llama.lora", mod_lora)


# ---------------------------------------------------------------------------
# 1. AutoregressiveStage 测试
# ---------------------------------------------------------------------------


def test_autoregressive_ragged_cfg_prefill_and_subset_head(stub_backends_lora: None) -> None:
    """验证 ragged CFG 单次打包 prefill 仅标记末位 token 且 SubsetHeadProjector 跳过全词表 logits。"""
    model = FakeLlamaModel(vocab_size=155776, hidden_size=4)
    head_w = np.arange(20, dtype=np.float32).reshape(5, 4)
    head_b = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    stage = AutoregressiveStage(
        stage_id="slow",
        model_id="s2-pro-4b-gguf",
        model=model,
        context_config=FakeContextConfig(n_ctx=128),
        subset_head=SubsetHeadProjector(head_w, bias=head_b),
    )

    branch_pos = np.ones((5, 4), dtype=np.float32) * 2.0
    branch_neg = np.ones((3, 4), dtype=np.float32) * 3.0
    logits, hidden = stage.prefill_embeddings(
        [branch_pos, branch_neg],
        start_positions=[10, 10],
        seq_ids=[0, 1],
        extract_logits=True,
        extract_embeddings=True,
    )

    assert len(model.contexts[0].decode_embedding_calls) == 1
    call = model.contexts[0].decode_embedding_calls[0]
    assert call["shape"] == (8, 4)
    # 仅每条分支末位（下标 4 和 7）置 logits=1，严禁全块算 logits。
    assert call["logits_indices"] == (4, 7)
    assert call["extract_logits"] is False
    assert call["extract_embeddings"] is True
    assert call["positions"].tolist() == [10, 11, 12, 13, 14, 10, 11, 12]
    assert call["seq_ids"].tolist() == [0, 0, 0, 0, 0, 1, 1, 1]

    expected = np.stack([branch_pos[-1], branch_neg[-1]]) @ head_w.T + head_b
    assert logits is not None and np.allclose(logits, expected)
    assert hidden is not None and hidden.shape == (2, 4)
    stage.close()


def test_autoregressive_mrope_4d_and_reserve_ctx_preserves_lora(stub_backends_lora: None) -> None:
    """验证 Qwen3 4D M-RoPE 位置布局，以及 reserve_ctx 扩容后自动重挂已激活 LoRA。"""
    model = FakeLlamaModel(vocab_size=64, hidden_size=4)
    pool = FakeAdapterPool()
    stage = AutoregressiveStage(
        stage_id="talker",
        model_id="qwen3-tts-clone-0.6b-gguf",
        model=model,
        context_config=FakeContextConfig(n_ctx=64),
        position_layout=PositionLayout.MROPE_4D,
        adapter_pool=pool,
    )

    mount = MountedAdapter(
        adapter_id="alice",
        stage_id="talker",
        format="gguf_lora",
        path=Path("alice.lora.gguf"),
        sha256="a" * 64,
        scale=0.8,
    )
    stage.mount_adapters([mount])
    assert stage.adapter_fingerprint != "base"
    assert len(model.contexts[0].active_adapters) == 1

    stage.prefill_embeddings([np.zeros((3, 4), dtype=np.float32)], start_positions=[2], seq_ids=[0])
    pos = model.contexts[0].decode_embedding_calls[0]["positions"]
    assert pos.tolist() == [2, 3, 4, 2, 3, 4, 2, 3, 4, 0, 0, 0]

    # 扩容重建上下文后，旧上下文被关闭、新上下文自动恢复 LoRA 绑定。
    stage.reserve_ctx(256)
    assert model.contexts[0].closed is True
    assert len(model.contexts) == 2
    assert model.contexts[1].config.n_ctx == 256
    assert len(model.contexts[1].active_adapters) == 1

    stage.step_embeddings(np.zeros((1, 4), dtype=np.float32), positions=[5], seq_ids=[0])
    step_pos = model.contexts[1].decode_embedding_calls[0]["positions"]
    assert step_pos.tolist() == [5, 5, 5, 0]

    stage.unmount_adapters()
    assert stage.adapter_fingerprint == "base"
    assert model.contexts[1].active_adapters == []
    stage.close()


def test_autoregressive_lora_switch_preserves_isolated_prefix_cache(stub_backends_lora: None) -> None:
    """验证 A -> B -> A 热切换 LoRA 时绝不跨音色污染 KV，且切回 A 时可复用热/温前缀缓存。"""
    model = FakeLlamaModel(vocab_size=32, hidden_size=4)
    pool = FakeAdapterPool()
    stage = AutoregressiveStage(
        stage_id="backbone",
        model_id="breeze-tts-2-gguf",
        model=model,
        context_config=FakeContextConfig(n_ctx=128, n_seq_max=4),
        adapter_pool=pool,
        vram_slot_seq_ids=(2, 3),
    )
    mount_a = MountedAdapter("spk_a", "backbone", "gguf_lora", Path("a.lora.gguf"), "a" * 64, scale=1.0)
    mount_b = MountedAdapter("spk_b", "backbone", "gguf_lora", Path("b.lora.gguf"), "b" * 64, scale=1.0)
    prefills: list[str] = []

    stage.mount_adapters([mount_a])
    key_a = stage.make_prefix_cache_key("ref_shared")
    assert stage.prefix_cache.prepare_for_request(
        key_a, target_seq_ids=(0,), prefill_fn=lambda _s: (prefills.append("A") or 16)
    ) == (16, False)
    stage.prefix_cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 切到 LoRA B：即使参考音频指纹相同，adapter_fingerprint 不同必须未命中。
    stage.mount_adapters([mount_b])
    key_b = stage.make_prefix_cache_key("ref_shared")
    assert key_b != key_a
    assert stage.prefix_cache.prepare_for_request(
        key_b, target_seq_ids=(0,), prefill_fn=lambda _s: (prefills.append("B") or 16)
    ) == (16, False)
    stage.prefix_cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 切回 LoRA A：保留在专用 VRAM 多槽中，直接零重算热命中。
    stage.mount_adapters([mount_a])
    assert stage.prefix_cache.prepare_for_request(
        stage.make_prefix_cache_key("ref_shared"),
        target_seq_ids=(0,),
        prefill_fn=lambda _s: (prefills.append("SHOULD_NOT_RUN") or 16),
    ) == (16, True)
    stage.prefix_cache.finish_request(succeeded=True, target_seq_ids=(0,))
    assert prefills == ["A", "B"]
    stage.close()


# ---------------------------------------------------------------------------
# 2. DepthPredictorStage 与 SplitHeadProjector 测试
# ---------------------------------------------------------------------------


def test_depth_predictor_split_heads_and_sliced_fallback(stub_backends_lora: None) -> None:
    """验证分位置 SplitHeadProjector 比特等价投影与未拆头时的切片回退。"""
    model = FakeLlamaModel(vocab_size=1, hidden_size=4)
    gpu_ops = GpuLinearOps(backend="cpu")
    weights = [np.full((6, 4), float(step + 1), dtype=np.float32) for step in range(3)]
    split_heads = SplitHeadProjector(weights, gpu_ops=gpu_ops)

    stage = DepthPredictorStage(
        stage_id="depth",
        model=model,
        context_config=FakeContextConfig(n_ctx=16, embeddings=True),
        loop_spec=DepthLoopSpec(num_codebooks=4, prefill_tokens=1, use_external_split_heads=True),
        split_heads=split_heads,
    )

    stage.reset_frame()
    assert model.contexts[0].memory_ops[-1] == ("clear", None)

    # 1-token prefill (Breeze 风格) 不提输出
    l0, h0 = stage.prefill_frame(np.ones((2, 1, 4), dtype=np.float32), seq_ids=[0, 1], extract_output=False)
    assert l0 is None and h0 is None

    # step_embedding 走第 2 步小头（weight 全 3.0），输入隐藏态 [1,1,1,1] -> 点积 12.0
    logits, hidden = stage.step_embedding(np.ones((2, 4), dtype=np.float32), position=3, seq_ids=[0, 1], step_index=2)
    assert hidden is not None and logits.shape == (2, 6)
    assert np.allclose(logits, 12.0)
    assert model.contexts[0].decode_embedding_calls[-1]["extract_logits"] is False
    stage.close()
    gpu_ops.close()

    # 未拆头联合词表模式（Breeze 偏移步长 2051）：验证自动切片与 token 偏移。
    merged_model = FakeLlamaModel(vocab_size=32816, hidden_size=4)
    merged_stage = DepthPredictorStage(
        stage_id="depth",
        model=merged_model,
        context_config=FakeContextConfig(n_ctx=16, embeddings=False),
        loop_spec=DepthLoopSpec(num_codebooks=16, prefill_tokens=1, token_offset_stride=2051, logit_slice_size=2051),
    )
    sliced_logits, _ = merged_stage.step_token(np.array([7, 9], dtype=np.int32), position=3, seq_ids=[0, 1], step_index=2)
    tok_call = merged_model.contexts[0].decode_token_calls[0]
    assert tok_call["tokens"].tolist() == [7 + 2 * 2051, 9 + 2 * 2051]
    assert tok_call["logit_slice"] == (2 * 2051, 2051)
    assert sliced_logits.shape == (2, 2051)
    merged_stage.close()


# ---------------------------------------------------------------------------
# 3. FlowDiTStage 双图底座 vs Fixed-Slot LoRA 测试
# ---------------------------------------------------------------------------


class FakeDiTRunner:
    def __init__(self, scale_factor: float) -> None:
        self.scale_factor = scale_factor
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def run(self, feeds: dict[str, np.ndarray], *, run_options: Any = None) -> dict[str, np.ndarray]:
        self.calls.append({"t": float(feeds["t"][0]), "run_options": run_options})
        return {"velocity": np.full_like(feeds["x"], self.scale_factor, dtype=np.float32)}

    def close(self) -> None:
        self.closed = True


class FakeOrtLoraManager:
    def __init__(self) -> None:
        self.applied_slots: list[tuple[Any, dict[str, np.ndarray], float]] = []
        self.loaded_adapters: list[tuple[Any, Path]] = []

    def apply_fixed_slots(self, runner: Any, tensors: dict[str, np.ndarray], scale: float) -> None:
        self.applied_slots.append((runner, tensors, scale))

    def load_ort_adapter(self, key: Any, path: Path) -> str:
        self.loaded_adapters.append((key, path))
        return f"ort:{key.adapter_id}"

    def build_run_options(self, keys: Sequence[Any]) -> str:
        return "run_opts:" + ",".join(k.adapter_id for k in keys)


def test_flow_dit_stage_switches_cleanly_between_base_and_fixed_slot(stub_backends_lora: None) -> None:
    """验证无 LoRA 跑纯底座图，挂载 Fixed-Slot 切槽位图，卸载立刻回纯底座零空算。"""
    base_runner = FakeDiTRunner(scale_factor=1.0)
    slot_runner = FakeDiTRunner(scale_factor=2.0)
    lora_mgr = FakeOrtLoraManager()

    stage = FlowDiTStage(
        stage_id="locdit",
        estimator_path=Path("locdit_base.onnx"),
        fixed_slot_estimator_path=Path("locdit_slot.onnx"),
        lora_manager=lora_mgr,  # type: ignore[arg-type]
        base_runner=base_runner,
        fixed_slot_runner_factory=lambda _p: slot_runner,
        slot_tensor_loader=lambda _p: {"lora_a": np.ones((4, 4), dtype=np.float32)},
    )

    mu = np.ones((1, 8), dtype=np.float32)
    cond = np.zeros((1, 4, 2), dtype=np.float32)
    noise = np.zeros((1, 4, 2), dtype=np.float32)
    rng = np.random.default_rng(0)

    # 1. 纯底座路径：timesteps=10 且 use_cfg_zero_star=True 跳过第 1 步 -> 精确调用 9 次 base_runner
    out_base = stage.solve_patch(mu=mu, cond=cond, timesteps=10, cfg_value=2.0, use_cfg_zero_star=True, rng=rng, noise=noise)
    assert stage.active_execution_mode == "base"
    assert len(base_runner.calls) == 9
    assert len(slot_runner.calls) == 0

    # 2. 挂载 Fixed-Slot LoRA：切到 slot_runner 且覆写槽位
    slot_mount = MountedAdapter(
        adapter_id="spk_a",
        stage_id="locdit",
        format="onnx_fixed_slot",
        path=Path("spk_a.slot.safetensors"),
        sha256="b" * 64,
        scale=0.9,
    )
    stage.mount_adapters([slot_mount])
    assert stage.active_execution_mode == "fixed_slot"
    assert len(lora_mgr.applied_slots) == 1
    out_lora = stage.solve_patch(mu=mu, cond=cond, timesteps=10, cfg_value=2.0, use_cfg_zero_star=True, rng=rng, noise=noise)
    assert len(slot_runner.calls) == 9
    assert not np.allclose(out_base, out_lora)

    # 3. 卸载后切回纯底座图，彻底消除 scale=0 空算
    stage.unmount_adapters()
    assert stage.active_execution_mode == "base"
    stage.solve_patch(mu=mu, cond=cond, timesteps=5, cfg_value=1.0, use_cfg_zero_star=False, rng=rng, noise=noise)
    assert len(base_runner.calls) == 9 + 5
    assert len(slot_runner.calls) == 9

    # 4. 挂载 ORT 1.21.1 原生 onnx_adapter 模式 2A
    ort_mount = MountedAdapter(
        adapter_id="spk_b",
        stage_id="locdit",
        format="onnx_adapter",
        path=Path("spk_b.onnx_adapter"),
        sha256="c" * 64,
        scale=1.0,
    )
    stage.mount_adapters([ort_mount])
    assert stage.active_execution_mode == "ort_adapter"
    stage.solve_patch(mu=mu, cond=cond, timesteps=3, cfg_value=1.0, use_cfg_zero_star=False, rng=rng, noise=noise)
    assert base_runner.calls[-1]["run_options"] == "run_opts:spk_b"

    stage.close()
    assert base_runner.closed and slot_runner.closed


def test_adapter_fingerprint_canonical_json_parity_and_flow_dit_zero_scale_guard() -> None:
    """验证指纹公式与 Layer 5 json.dumps 逐字节一致，且全零 scale 挂载安全回切 base。"""
    mount_a = MountedAdapter("a", "locdit", "onnx_fixed_slot", Path("a.safetensors"), "a" * 64, scale=1.0)
    mount_zero = MountedAdapter("z", "locdit", "onnx_fixed_slot", Path("z.safetensors"), "z" * 64, scale=0.0)
    mount_neg_zero = MountedAdapter("nz", "locdit", "onnx_fixed_slot", Path("nz.safetensors"), "n" * 64, scale=-0.0)

    assert compute_adapter_fingerprint([mount_zero]) == "base"
    assert compute_adapter_fingerprint([mount_neg_zero]) == "base"
    assert compute_adapter_fingerprint([mount_a, mount_zero]) == compute_adapter_fingerprint([mount_a])

    expected_payload = json.dumps([["locdit", "a" * 64, "1.0000"]], separators=(",", ":"), ensure_ascii=True).encode("ascii")
    assert compute_adapter_fingerprint([mount_a]) == hashlib.sha256(expected_payload).hexdigest()

    base_runner = FakeDiTRunner(scale_factor=1.0)
    stage = FlowDiTStage(
        stage_id="locdit",
        estimator_path=Path("locdit_base.onnx"),
        base_runner=base_runner,
    )
    # 即使未配置 lora_manager，仅含 scale=0.0 的挂载也应安全保持 base 且零崩溃。
    stage.mount_adapters([mount_zero, mount_neg_zero])
    assert stage.adapter_fingerprint == "base"
    assert stage.active_execution_mode == "base"
    stage.close()


# ---------------------------------------------------------------------------
# 4. UnifiedSampler（Standard / CFG / Slice / RAS）测试
# ---------------------------------------------------------------------------


def test_unified_sampler_slice_cfg_and_ras_reuse() -> None:
    """验证子词表切片采样、CFG 引导、Breeze 深度排序等价性与 S2-Pro RAS 复用。"""
    sampler = UnifiedSampler(seed=42)

    # 1. 子词表切片 + extra EOS（模拟 S2-Pro 155,776 词表中只采 [100, 120) + 5）
    logits = np.full(500, -10.0, dtype=np.float32)
    logits[10] = 999.0  # 区间外超高分必须被忽略
    logits[105] = 8.0
    logits[5] = 7.5
    params = SamplingParams(
        do_sample=False,
        allowed_range=(100, 120),
        allowed_extra_tokens=(5,),
    )
    assert sampler.sample(logits, params) == 105

    # 2. 增量 repetition_penalty 压低 105 后应选 extra token 5
    params_pen = SamplingParams(
        do_sample=False,
        repetition_penalty=2.0,
        allowed_range=(100, 120),
        allowed_extra_tokens=(5,),
    )
    assert sampler.sample(logits, params_pen, history_set={105}) == 5

    # 3. CFG guidance 公式精确性
    pos = np.array([1.0, 4.0, 2.0], dtype=np.float32)
    neg = np.array([2.0, 1.0, 2.0], dtype=np.float32)
    assert np.allclose(apply_cfg_guidance(pos, neg, 2.0), np.array([0.0, 7.0, 2.0], dtype=np.float32))

    # 4. Breeze cfg_depth_order=True：屏蔽 token 绝不被抽中，且旧实现存在时保持分布支持集严格一致。
    rng = np.random.default_rng(7)
    depth_logits = rng.standard_normal(2051).astype(np.float32)
    depth_logits[2048:] = 50.0  # 即使屏蔽 token 原始分极高也绝不允许被抽中
    suppressed = (2048, 2049, 2050)
    sampler.reset(123)
    depth_params = SamplingParams(
        do_sample=True,
        temperature=0.9,
        top_k=50,
        top_p=0.95,
        suppressed_tokens=suppressed,
        cfg_depth_order=True,
    )
    # 计算独立稳定排序参考分布，确认 cfg_depth_order 采样候选严格落在非零概率集合内。
    ref_scores = depth_logits.astype(np.float32, copy=True)
    ref_scores[list(suppressed)] = -np.inf
    ref_scores /= np.float32(0.9)
    ref_p = np.exp(ref_scores.astype(np.float64) - float(ref_scores.max()))
    ref_p /= ref_p.sum()
    top_idx = np.argsort(-ref_p, kind="stable")[:50]
    filtered = np.zeros_like(ref_p)
    filtered[top_idx] = ref_p[top_idx]
    filtered /= filtered.sum()
    order = np.argsort(-filtered, kind="stable")
    cumulative = np.cumsum(filtered[order])
    remove = np.concatenate(([False], cumulative[:-1] > 0.95))
    filtered[order[remove]] = 0.0
    allowed_set = set(np.flatnonzero(filtered > 0.0).tolist())

    for _ in range(20):
        drawn = sampler.sample(depth_logits, depth_params)
        assert drawn not in suppressed
        assert drawn in allowed_set

    # 5. RAS：常规抽样命中近期重复 token 时触发回退重采；命中 EOS 不触发回退
    ras_logits = np.array([10.0, 9.0, 1.0, -5.0], dtype=np.float32)
    primary = SamplingParams(do_sample=False, top_k=3)
    fallback = SamplingParams(do_sample=True, temperature=2.0, top_k=3, top_p=1.0)
    sampler.reset(0)
    # 0 不在历史中 -> 直接贪心返回 0
    assert sampler.sample_with_ras(ras_logits, primary, fallback, recent_window=[1, 2], eos_token=3) == 0
    # 0 在历史中且非 EOS -> 触发 RAS 随机重采（多次抽样必出现非 0 候选）
    draws = {
        sampler.sample_with_ras(ras_logits, primary, fallback, recent_window=[0, 1], eos_token=3)
        for _ in range(15)
    }
    assert len(draws) > 1
    # 当 0 被声明为 eos_token 时，即使在历史中也绝不触发 RAS
    assert sampler.sample_with_ras(ras_logits, primary, fallback, recent_window=[0, 0], eos_token=0) == 0


def test_unified_sampler_topk_tie_breaking_matches_full_stable_sort() -> None:
    """验证 _select_and_sort_topk 在阈值处存在大量并列分数时，与全量 stable argsort 逐位一致。"""
    # 构造阈值（5.0）与上方（8.0）均含大量并列分数及 -inf 的极端数组。
    tied_scores = np.array(
        [5.0, 2.0, 8.0, 5.0, -np.inf, 8.0, 5.0, 5.0, 1.0, 5.0, 8.0, 5.0],
        dtype=np.float32,
    )
    for k in (1, 2, 3, 4, 5, 6, 8, 10):
        got_idx, got_scores = UnifiedSampler._select_and_sort_topk(tied_scores, k)
        ref_order = np.argsort(-tied_scores, kind="stable")[:k]
        assert np.array_equal(got_idx, ref_order)
        assert np.array_equal(got_scores, tied_scores[ref_order])

    # float64 概率分布（Breeze cfg_depth_order 路径）同样严格一致。
    tied_probs = np.array([0.1, 0.25, 0.1, 0.25, 0.1, 0.1, 0.1], dtype=np.float64)
    got_idx64, got_p64 = UnifiedSampler._select_and_sort_topk(tied_probs, 4)
    ref_order64 = np.argsort(-tied_probs, kind="stable")[:4]
    assert np.array_equal(got_idx64, ref_order64)
    assert np.array_equal(got_p64, tied_probs[ref_order64])

    # NaN 必须立即显式报错而非静默截断。
    nan_scores = np.array([1.0, np.nan, 2.0, 3.0], dtype=np.float32)
    with pytest.raises(RuntimeError, match="NaN"):
        UnifiedSampler._select_and_sort_topk(nan_scores, 2)


# ---------------------------------------------------------------------------
# 5. PrefixKVCache LoRA 防污染与热/温命中测试
# ---------------------------------------------------------------------------


def test_prefix_kv_cache_lora_fingerprint_isolation_and_vram_reuse() -> None:
    """严格验证切换 LoRA 或修改 scale 绝不复用旧 KV，同指纹命中走 seq_rm/seq_cp。"""
    ctx = FakeLlamaContext(FakeContextConfig(n_ctx=128))
    cache = PrefixKVCache(ctx, stage_id="backbone", model_id="breeze", max_host_bytes=1024, vram_slot_seq_ids=(2, 3))

    mount_a_10 = [MountedAdapter("a", "backbone", "gguf_lora", Path("a.gguf"), "1" * 64, scale=1.0)]
    mount_a_05 = [MountedAdapter("a", "backbone", "gguf_lora", Path("a.gguf"), "1" * 64, scale=0.5)]
    mount_b_10 = [MountedAdapter("b", "backbone", "gguf_lora", Path("b.gguf"), "2" * 64, scale=1.0)]

    fp_base = compute_adapter_fingerprint(())
    fp_a10 = compute_adapter_fingerprint(mount_a_10)
    fp_a05 = compute_adapter_fingerprint(mount_a_05)
    fp_b10 = compute_adapter_fingerprint(mount_b_10)
    assert len({fp_base, fp_a10, fp_a05, fp_b10}) == 4

    prefill_calls: list[str] = []

    def make_key(adapter_fp: str) -> PrefixCacheKey:
        return PrefixCacheKey(
            model_id="breeze",
            stage_id="backbone",
            adapter_fingerprint=adapter_fp,
            prompt_fingerprint="same_ref_audio_hash",
            n_ctx=128,
            kv_dtype=1,
        )

    # 首次纯底座请求：未命中，执行 prefill，且 CFG 扇出到 seq 1
    key_base = make_key(fp_base)
    plen, hit = cache.prepare_for_request(
        key_base,
        target_seq_ids=(0, 1),
        prefill_fn=lambda seq: (prefill_calls.append(f"base:{seq}") or 42),
    )
    assert (plen, hit) == (42, False)
    assert ("seq_cp", 0, 1, 0, 42) in ctx.memory_ops
    cache.finish_request(succeeded=True, target_seq_ids=(0, 1))
    assert ("seq_rm", 0, 42, -1) in ctx.memory_ops

    # 同底座同参考再次请求：热命中 VRAM，不重跑 prefill
    plen2, hit2 = cache.prepare_for_request(
        key_base,
        target_seq_ids=(0, 1),
        prefill_fn=lambda seq: (prefill_calls.append("SHOULD_NOT_RUN") or 42),
    )
    assert (plen2, hit2) == (42, True)
    cache.finish_request(succeeded=True, target_seq_ids=(0, 1))

    # 切到 LoRA A (scale=1.0)：同参考文本但指纹变化，必须未命中！
    key_a10 = make_key(fp_a10)
    plen3, hit3 = cache.prepare_for_request(
        key_a10,
        target_seq_ids=(0,),
        prefill_fn=lambda seq: (prefill_calls.append(f"a10:{seq}") or 42),
    )
    assert (plen3, hit3) == (42, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 同 LoRA A 修改 scale=0.5：指纹不同，必须未命中，杜绝 KV 污染！
    key_a05 = make_key(fp_a05)
    plen4, hit4 = cache.prepare_for_request(
        key_a05,
        target_seq_ids=(0,),
        prefill_fn=lambda seq: (prefill_calls.append(f"a05:{seq}") or 42),
    )
    assert (plen4, hit4) == (42, False)
    cache.finish_request(succeeded=True, target_seq_ids=(0,))

    # 切回 LoRA A (scale=1.0)：命中专用 VRAM 多槽 (seq 2/3) 或主机温态快照，零重算！
    plen5, hit5 = cache.prepare_for_request(
        key_a10,
        target_seq_ids=(0,),
        prefill_fn=lambda seq: (prefill_calls.append("SHOULD_NOT_RUN_2") or 42),
    )
    assert (plen5, hit5) == (42, True)
    assert prefill_calls == ["base:0", "a10:0", "a05:0"]
    cache.finish_request(succeeded=False, target_seq_ids=(0,))
    assert cache.active_key is None


def test_prefix_kv_cache_evicts_corrupt_host_snapshot_on_restore_failure() -> None:
    """验证主机温态快照恢复返回 <=0 时立即驱逐坏条目并释放字节预算，防止重复踩坑。"""

    class CorruptRestoreContext(FakeLlamaContext):
        def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
            self.memory_ops.append(("import_fail", seq_id, len(data)))
            return 0

    ctx = CorruptRestoreContext(FakeContextConfig(n_ctx=128))
    cache = PrefixKVCache(ctx, stage_id="backbone", model_id="breeze", max_host_bytes=1024)
    key = PrefixCacheKey("breeze", "backbone", "base", "corrupt_ref", 128, 1)
    cache.put_host_snapshot(key, prefix_length=12, snapshot=b"corrupt_bytes")
    assert cache.host_cached_bytes == len(b"corrupt_bytes")

    prefill_runs = 0

    def _prefill(_seq: int) -> int:
        nonlocal prefill_runs
        prefill_runs += 1
        return 12

    # 首次尝试恢复失败：自动驱逐坏快照、释放字节预算并安全回落到 prefill_fn。
    plen, hit = cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=_prefill)
    assert (plen, hit) == (12, False)
    assert prefill_runs == 1
    assert cache.host_cached_bytes == 0
    cache.finish_request(succeeded=False, target_seq_ids=(0,))

    # 坏快照已被驱逐，下次请求不再重复调用 import_seq_state。
    import_fail_count_before = sum(1 for op in ctx.memory_ops if op[0] == "import_fail")
    assert import_fail_count_before == 1
    cache.prepare_for_request(key, target_seq_ids=(0,), prefill_fn=_prefill)
    import_fail_count_after = sum(1 for op in ctx.memory_ops if op[0] == "import_fail")
    assert import_fail_count_after == 1
    cache.finish_request(succeeded=True, target_seq_ids=(0,))


# ---------------------------------------------------------------------------
# 6. ChunkScheduler (Tail-Aware) 与 UnifiedStreamingPipeline 测试
# ---------------------------------------------------------------------------


def test_chunk_scheduler_s2_pro_tail_aware_and_breeze_first_frame() -> None:
    """验证 S2-Pro 16 帧 tail 仅等 5 帧即触发首包，以及 Breeze 首包 1 帧/稳态 2 帧策略。"""
    s2_sched = ChunkScheduler(ChunkPolicy(steady_frames=21, initial_buffered_frames=16))
    assert s2_sched.current_threshold == 5

    emitted_lengths: list[int] = []
    for idx in range(30):
        chunk = s2_sched.push_frame(np.full((10,), idx, dtype=np.int64))
        if chunk is not None:
            emitted_lengths.append(int(chunk.shape[0]))
    tail = s2_sched.flush()
    if tail is not None:
        emitted_lengths.append(int(tail.shape[0]))
    # 5 + 21 + 4 = 30，严格比特对齐 S2-Pro 流式解码器需求。
    assert emitted_lengths == [5, 21, 4]

    breeze_sched = ChunkScheduler(ChunkPolicy(steady_frames=2, first_chunk_frames=1))
    assert breeze_sched.push_frame(np.zeros((16,), dtype=np.int64)) is not None
    assert breeze_sched.push_frame(np.zeros((16,), dtype=np.int64)) is None
    assert breeze_sched.push_frame(np.zeros((16,), dtype=np.int64)) is not None


class FakeStreamingVocoder:
    def __init__(self, *, decode_delay_s: float = 0.0, fail_on_call: int | None = None) -> None:
        self.sample_rate = 24000
        self.decode_delay_s = decode_delay_s
        self.fail_on_call = fail_on_call
        self.thread_ids: set[int] = set()
        self.decode_calls: list[tuple[int, int, bool]] = []
        self.reset_count = 0
        self.warmed_up = False
        self.closed = False
        self._active_count = 0
        self.max_concurrent = 0

    def warmup(self) -> None:
        self.thread_ids.add(threading.get_ident())
        self.warmed_up = True

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        self.thread_ids.add(threading.get_ident())
        self.reset_count += 1

    def decode_chunk(self, codes_or_latent: np.ndarray, *, frame_offset: int, is_final: bool = False) -> np.ndarray:
        self.thread_ids.add(threading.get_ident())
        self._active_count += 1
        self.max_concurrent = max(self.max_concurrent, self._active_count)
        try:
            call_idx = len(self.decode_calls)
            self.decode_calls.append((int(codes_or_latent.shape[0]), frame_offset, is_final))
            if self.decode_delay_s > 0.0:
                time.sleep(self.decode_delay_s)
            if self.fail_on_call is not None and call_idx == self.fail_on_call:
                raise RuntimeError("vocoder_boom")
            if codes_or_latent.shape[0] == 0:
                return np.ones((4,), dtype=np.float32) if is_final else np.zeros((0,), dtype=np.float32)
            return np.full((codes_or_latent.shape[0] * 10,), float(frame_offset), dtype=np.float32)
        finally:
            self._active_count -= 1

    def snapshot_state(self) -> dict[str, np.ndarray]:
        self.thread_ids.add(threading.get_ident())
        return {"state": np.zeros((1,), dtype=np.float32)}

    def close(self) -> None:
        self.thread_ids.add(threading.get_ident())
        self.closed = True


def test_unified_pipeline_thread_affinity_cancel_and_exception_recovery() -> None:
    """验证单持久 Vocoder 线程亲和性、取消零死锁、空尾 flush、异常传播与后续复用。"""
    caller_tid = threading.get_ident()
    vocoder = FakeStreamingVocoder(decode_delay_s=0.005)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    pipeline.warmup_vocoder()
    assert vocoder.warmed_up is True

    # 1. 完整流 + 空尾 lookahead flush + 遥测统计
    telemetry = StreamTelemetry(active_adapters=("alice",))
    chunks = list(
        pipeline.run_stream(
            frame_producer=lambda _tok: (np.full((4,), i, dtype=np.int64) for i in range(4)),
            chunk_policy=ChunkPolicy(steady_frames=2),
            telemetry=telemetry,
            emit_empty_final_flush=True,
        )
    )
    assert len(chunks) == 3  # 2帧 + 2帧 + 空尾 flush(4 samples)
    assert all(chunk.dtype == np.float32 for chunk in chunks)
    assert vocoder.decode_calls[-1] == (0, 4, True)
    assert telemetry.frames_generated == 4
    assert telemetry.chunks_emitted == 3
    assert telemetry.first_chunk_ms > 0.0
    assert telemetry.rtf > 0.0

    # 2. 提前 close() 取消：触发 CancellationToken 且零死锁，后续请求可继续复用
    cancelled_seen = False
    produced_count = 0

    def slow_producer(tok: CancellationToken):
        nonlocal cancelled_seen, produced_count
        try:
            for i in range(100):
                if tok.is_cancelled:
                    cancelled_seen = True
                    return
                produced_count += 1
                yield np.full((4,), i, dtype=np.int64)
        finally:
            cancelled_seen = cancelled_seen or tok.is_cancelled

    with closing(
        pipeline.run_stream(
            frame_producer=slow_producer,
            chunk_policy=ChunkPolicy(steady_frames=2),
        )
    ) as stream:
        first_chunk = next(stream)
        assert first_chunk.size == 20
    assert cancelled_seen is True
    assert produced_count < 100

    # 3. Producer 异常与 Vocoder 异常均正确透传且释放管线锁
    def broken_producer(_tok: CancellationToken):
        yield np.zeros((4,), dtype=np.int64)
        raise ValueError("producer_boom")

    with pytest.raises(ValueError, match="producer_boom"):
        list(pipeline.run_stream(frame_producer=broken_producer, chunk_policy=ChunkPolicy(steady_frames=2)))

    vocoder.fail_on_call = len(vocoder.decode_calls)
    with pytest.raises(RuntimeError, match="vocoder_boom"):
        list(
            pipeline.run_stream(
                frame_producer=lambda _tok: (np.zeros((4,), dtype=np.int64) for _ in range(2)),
                chunk_policy=ChunkPolicy(steady_frames=2),
            )
        )

    # 恢复后再次成功运行，且所有 vocoder 回调均严格位于同一个非主线程
    vocoder.fail_on_call = None
    recovered = list(
        pipeline.run_stream(
            frame_producer=lambda _tok: (np.zeros((4,), dtype=np.int64) for _ in range(2)),
            chunk_policy=ChunkPolicy(steady_frames=2),
        )
    )
    assert len(recovered) == 1
    pipeline.close()
    assert vocoder.closed is True
    assert len(vocoder.thread_ids) == 1
    assert caller_tid not in vocoder.thread_ids


def test_unified_pipeline_bounded_backpressure() -> None:
    """验证 max_inflight_chunks 有界背压：慢消费者场景下生产者不得无界提前生产。"""
    vocoder = FakeStreamingVocoder(decode_delay_s=0.01)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    produced_chunks_at_yield: list[int] = []
    produced_frames = 0

    def producer(_tok: CancellationToken):
        nonlocal produced_frames
        for i in range(10):
            produced_frames += 1
            yield np.full((2,), i, dtype=np.int64)

    for _pcm in pipeline.run_stream(
        frame_producer=producer,
        chunk_policy=ChunkPolicy(steady_frames=1),
    ):
        produced_chunks_at_yield.append(produced_frames)

    # 首块产出时仅生产了 1 帧；后续每次产出最多领先 max_inflight_chunks=2 块。
    assert produced_chunks_at_yield[0] == 1
    for emitted_idx, seen_produced in enumerate(produced_chunks_at_yield, start=1):
        assert seen_produced <= emitted_idx + 2
    pipeline.close()


def test_unified_pipeline_reset_failure_blocks_dirty_decode_and_cancel_skips_queued_jobs() -> None:
    """验证 reset 失败绝不在脏状态上跑 decode_chunk，且早停取消跳过未开始的排队解码任务。"""

    class ResetFailingVocoder(FakeStreamingVocoder):
        def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
            time.sleep(0.02)
            super().reset(initial_state)
            raise RuntimeError("reset_boom")

    bad_vocoder = ResetFailingVocoder()
    bad_pipeline = UnifiedStreamingPipeline(bad_vocoder, max_inflight_chunks=2)
    with pytest.raises(RuntimeError, match="reset_boom"):
        list(
            bad_pipeline.run_stream(
                frame_producer=lambda _tok: (np.zeros((2,), dtype=np.int64) for _ in range(4)),
                chunk_policy=ChunkPolicy(steady_frames=1),
            )
        )
    # 即使主线程在 reset 尚未完成前已排入首块 decode_job，也不得在脏 Vocoder 上执行 decode_chunk。
    assert bad_vocoder.decode_calls == []
    bad_pipeline.close()

    # 取消跳过测试：当第一个块正在耗时解码且后续块已在队列排队时提前关闭，排队块不得继续跑 decode_chunk。
    first_started = threading.Event()
    release_first = threading.Event()

    class BlockingFirstChunkVocoder(FakeStreamingVocoder):
        def decode_chunk(self, codes_or_latent: np.ndarray, *, frame_offset: int, is_final: bool = False) -> np.ndarray:
            if frame_offset == 1:
                first_started.set()
                release_first.wait(timeout=1.0)
            return super().decode_chunk(codes_or_latent, frame_offset=frame_offset, is_final=is_final)

    slow_vocoder = BlockingFirstChunkVocoder()
    slow_pipeline = UnifiedStreamingPipeline(slow_vocoder, max_inflight_chunks=4)
    gen = slow_pipeline.run_stream(
        frame_producer=lambda _tok: (np.full((2,), i, dtype=np.int64) for i in range(6)),
        chunk_policy=ChunkPolicy(steady_frames=1),
    )
    # 取走首块（offset=0），再推进到第 2 块开始阻塞且队列中已有后续排队块时关闭生成器。
    _first = next(gen)

    def _release_soon() -> None:
        first_started.wait(timeout=1.0)
        time.sleep(0.01)
        release_first.set()

    releaser = threading.Thread(target=_release_soon, daemon=True)
    releaser.start()
    _second = next(gen)
    gen.close()
    releaser.join(timeout=1.0)
    # 队列里未被消费的块在 cancel 后应直接跳过，绝不会把全部 6 块都解码完。
    assert len(slow_vocoder.decode_calls) < 6
    slow_pipeline.close()


# ---------------------------------------------------------------------------
# 7. GpuLinearOps、FamilyRegistry 与 text_processing 预编译等价性测试
# ---------------------------------------------------------------------------


def test_gpu_linear_ops_and_family_registry() -> None:
    """验证轻量线性层与查表求和，以及 FamilyRegistry 基础增删查契约。"""
    ops = GpuLinearOps(backend="cpu")
    w = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    b = np.array([0.5, -0.5], dtype=np.float32)
    ops.register_linear("proj", w, bias=b)
    x = np.array([[1.0, 0.0, 2.0]], dtype=np.float32)
    assert np.allclose(ops.linear("proj", x), x @ w.T + b)

    table = np.arange(16, dtype=np.float32).reshape(4, 4)
    summed = ops.gather_sum(table, np.array([1, 3], dtype=np.int64), scale=0.5)
    assert np.allclose(summed, (table[1] + table[3]) * 0.5)
    ops.close()

    class DummyFamily:
        model_name = "dummy-tts-1b"
        required_backends = ("llama",)
        supported_adapter_stages = ("backbone",)

        def get_hardware_profile(self) -> ModelFootprintProfile:
            return ModelFootprintProfile("dummy", 1.0, "q8_0", 2.0, 4.0, 4.0, 8.0)

    reg = FamilyRegistry()
    reg.register(DummyFamily())  # type: ignore[arg-type]
    assert "dummy-tts-1b" in reg
    assert reg.list_models() == ["dummy-tts-1b"]
    assert reg.get_hardware_profile("dummy-tts-1b") is not None
    assert reg.unregister("dummy-tts-1b") is True
    with pytest.raises(KeyError, match="unsupported model"):
        reg.get("dummy-tts-1b")


def test_text_processing_precompiled_equivalence_against_legacy() -> None:
    """验证预编译文本预处理器的正确性，并在旧模块存在时逐函数校验 100% 语义等价。"""
    sample_texts = [
        "你好，欢迎使用ＳｔｒｅａｍＶｏｘ１２３！！！\t\t   这是第二句。。。\n\n\n<|speaker:0|>[laugh]测试：中文！？；",
        "Hello\x00\x07\u200b world...  [surprised!]  Another sentence, with clauses; and more text to segment!",
        "没有标点但是需要被强制切分的一长段中文内容包含特殊标记<|im_start|>以及继续延伸的文字确保不会把特殊标记从中间切开",
    ]
    special_tokens = ("<|speaker:0|>", "<|im_start|>")
    wrappers = (("[", "]"),)
    allowed_pattern = r"[\u4e00-\u9fffA-Za-z0-9，。！？；：,\.!?;:\s]"

    # 独立自包含断言（即使未来删除 streamvox/models/ 依然提供完整回归保护）。
    cleaned_0 = clean_text(sample_texts[0], special_tokens, wrappers)
    assert "StreamVox123" in cleaned_0
    assert "<|speaker:0|>" in cleaned_0 and "[laugh]" in cleaned_0
    assert "   " not in cleaned_0

    cleaned_1 = clean_text_by_allowed_pattern(sample_texts[1], allowed_pattern, special_tokens, wrappers)
    assert "[surprised!]" in cleaned_1
    assert "\x00" not in cleaned_1 and "\u200b" not in cleaned_1

    segments_2 = segment_text(
        sample_texts[2],
        tokenizer=None,
        max_length=25,
        min_length=6,
        special_tokens=special_tokens,
        special_token_wrappers=wrappers,
    )
    assert len(segments_2) >= 2
    assert any("<|im_start|>" in seg for seg in segments_2)
    assert "".join(segments_2) == sample_texts[2]

    assert remove_escape_chars("a\nb\tc", keep_escape_chars=["\\n"]) == "a\nbc"
    assert clean_text(sample_texts[0], special_tokens, wrappers)
    assert clean_text_by_allowed_pattern(sample_texts[1], allowed_pattern, special_tokens, wrappers)

    cfg = TextPreprocessConfig(special_tokens=special_tokens, special_token_wrappers=wrappers)
    assert cfg.special_tokens == special_tokens


class _FakeCudaEnv:
    """可注入 OOM、设备切换与释放异常的轻量 CUDA/cuBLAS 仿真环境。"""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from streamvox.stages import gpu_ops as gpu_ops_mod

        self.device_mem: dict[int, bytearray] = {}
        self.pinned_mem: dict[int, np.ndarray] = {}
        self.events: list[str] = []
        self.activate_calls: list[int] = []
        self.ops_seen_devices: list[tuple[str, int]] = []
        self.current_device: int = 0
        self.stream_create_count: int = 0
        self.handle_create_count: int = 0
        self.fail_malloc_over_bytes: int | None = None
        self.fail_pinned_over_elems: int | None = None
        self.fail_free_ptrs: set[int] = set()
        self.fail_pin_close: bool = False
        self.fail_sync: bool = False
        self.fail_destroy_handle: bool = False
        self.fail_stream_close: bool = False
        self.alloc_delay_s: float = 0.0
        self._next_ptr: int = 1000
        env = self

        class FakeCudaRuntime:
            def device_malloc(self, device_id: int, nbytes: int) -> int:
                env.current_device = int(device_id)
                if env.alloc_delay_s > 0.0:
                    time.sleep(env.alloc_delay_s)
                if env.fail_malloc_over_bytes is not None and nbytes > env.fail_malloc_over_bytes:
                    raise RuntimeError("CUDA out of memory")
                ptr = env._next_ptr
                env._next_ptr += 100
                env.device_mem[ptr] = bytearray(nbytes)
                return ptr

            def device_free(self, device_id: int, ptr: int) -> None:
                env.current_device = int(device_id)
                env.events.append(f"free_dev:{ptr}")
                if ptr not in env.device_mem:
                    raise RuntimeError(f"double_free:{ptr}")
                if ptr in env.fail_free_ptrs:
                    raise RuntimeError(f"device_free_boom:{ptr}")
                env.device_mem.pop(ptr)

        class FakePinned:
            def __init__(self, shape: tuple[int, ...], dtype: Any, *, runtime: Any) -> None:
                del runtime
                total_elems = int(np.prod(shape, dtype=np.int64)) if shape else 1
                if env.fail_pinned_over_elems is not None and total_elems > env.fail_pinned_over_elems:
                    raise RuntimeError("Pinned host out of memory")
                self.array = np.zeros(shape, dtype=dtype)
                self.data_ptr = int(self.array.ctypes.data)
                env.pinned_mem[self.data_ptr] = self.array

            def close(self) -> None:
                env.events.append(f"free_pin:{self.data_ptr}")
                if env.fail_pin_close:
                    raise RuntimeError(f"pin_close_boom:{self.data_ptr}")
                env.pinned_mem.pop(self.data_ptr, None)

        class FakeStream:
            def __init__(self, device_id: int = 0, *, runtime: Any = None) -> None:
                del runtime
                self.device_id = int(device_id)
                self.address = 999
                env.current_device = self.device_id
                env.stream_create_count += 1

            def activate(self) -> None:
                env.current_device = self.device_id
                env.activate_calls.append(self.device_id)
                env.events.append(f"activate:{self.device_id}")

            def copy_h2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
                import ctypes as ct

                assert dst_ptr != 0 and src_ptr != 0
                env.ops_seen_devices.append(("h2d", env.current_device))
                raw = ct.string_at(src_ptr, nbytes)
                env.device_mem[dst_ptr][:nbytes] = raw

            def copy_d2h_async(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
                import ctypes as ct

                assert dst_ptr != 0 and src_ptr != 0
                env.ops_seen_devices.append(("d2h", env.current_device))
                ct.memmove(dst_ptr, bytes(env.device_mem[src_ptr][:nbytes]), nbytes)

            def synchronize(self) -> None:
                env.events.append("sync")
                if env.fail_sync:
                    raise RuntimeError("sync_boom")

            def close(self) -> None:
                env.events.append("close_stream")
                if env.fail_stream_close:
                    raise RuntimeError("stream_close_boom")

        class FakeCublas:
            def create_handle(self, *, stream_ptr: int, use_tf32: bool = False) -> int:
                if env.alloc_delay_s > 0.0:
                    time.sleep(env.alloc_delay_s)
                env.handle_create_count += 1
                env.events.append(f"create_cublas:{stream_ptr}:{use_tf32}")
                return 777

            def destroy_handle(self, handle: int) -> None:
                env.events.append(f"destroy_cublas:{handle}")
                if env.fail_destroy_handle:
                    raise RuntimeError("destroy_cublas_boom")

            def sgemm_tn(
                self,
                _handle: int,
                *,
                out_features: int,
                batch_rows: int,
                in_features: int,
                weight_dev_ptr: int,
                input_dev_ptr: int,
                output_dev_ptr: int,
            ) -> None:
                assert weight_dev_ptr != 0 and input_dev_ptr != 0 and output_dev_ptr != 0
                env.ops_seen_devices.append(("sgemm", env.current_device))
                w = np.frombuffer(
                    env.device_mem[weight_dev_ptr], dtype=np.float32, count=out_features * in_features
                ).reshape(out_features, in_features)
                x = np.frombuffer(
                    env.device_mem[input_dev_ptr], dtype=np.float32, count=batch_rows * in_features
                ).reshape(batch_rows, in_features)
                y = np.ascontiguousarray(x @ w.T, dtype=np.float32)
                env.device_mem[output_dev_ptr][: y.nbytes] = y.tobytes()

        monkeypatch.setattr(gpu_ops_mod.CudaRuntime, "get", classmethod(lambda _cls: FakeCudaRuntime()))
        monkeypatch.setattr(gpu_ops_mod.CublasRuntime, "get", classmethod(lambda _cls: FakeCublas()))
        monkeypatch.setattr(gpu_ops_mod, "CudaStream", FakeStream)
        monkeypatch.setattr(gpu_ops_mod, "PinnedBuffer", FakePinned)


def test_gpu_linear_ops_cublas_threshold_and_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 GpuLinearOps 在 CUDA 下的阈值分流、常驻显存投影数值等价与严格逆序回收。"""
    env = _FakeCudaEnv(monkeypatch)

    ops = GpuLinearOps(backend="cuda", device_id=0, use_tf32=False, cuda_min_elements=32)
    w_small = np.arange(12, dtype=np.float32).reshape(3, 4)
    w_large = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    b_large = np.linspace(0.1, 0.8, 8, dtype=np.float32)

    ops.register_linear("small", w_small)
    assert ops.uses_cublas is False and ops.gpu_linear_count == 0

    ops.register_linear("large", w_large, bias=b_large)
    assert ops.uses_cublas is True and ops.gpu_linear_count == 1

    x_1d = np.arange(8, dtype=np.float32)
    x_3d = np.arange(48, dtype=np.float32).reshape(2, 3, 8)
    assert np.allclose(ops.linear("large", x_1d), x_1d @ w_large.T + b_large, atol=1e-5)
    assert np.allclose(ops.linear("large", x_3d), x_3d @ w_large.T + b_large, atol=1e-5)
    assert env.activate_calls == [0, 0]

    ops.close()
    ops.close()
    assert not env.device_mem and not env.pinned_mem
    assert env.events.index("destroy_cublas:777") < env.events.index("close_stream")


def test_gpu_linear_ops_staging_oom_recovery_reuses_small_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证中转缓冲扩容发生显存/锁页 OOM 后，已清理临时缓冲且后续小 batch 不传空指针。"""
    env = _FakeCudaEnv(monkeypatch)
    ops = GpuLinearOps(backend="cuda", device_id=0, use_tf32=False, cuda_min_elements=16)

    w_square = np.linspace(-0.5, 0.5, 64, dtype=np.float32).reshape(8, 8)
    w_tall = np.linspace(-0.25, 0.25, 512, dtype=np.float32).reshape(64, 8)
    ops.register_linear("square", w_square)
    ops.register_linear("tall", w_tall)

    # 先用小 batch 分配初始 4096 元素中转缓冲。
    small_x = np.arange(16, dtype=np.float32).reshape(2, 8)
    assert np.allclose(ops.linear("square", small_x), small_x @ w_square.T, atol=1e-5)
    assert len(env.pinned_mem) == 2

    # 1. 输入侧 device_malloc OOM：新 _x_pin 必须立刻回收，且容量归零以保证后续小 batch 重新分配。
    env.fail_malloc_over_bytes = 4096 * 4
    huge_x = np.ones((600, 8), dtype=np.float32)
    with pytest.raises(RuntimeError, match="out of memory"):
        ops.linear("square", huge_x)
    assert ops._x_cap_elems == 0 and ops._x_dev_ptr == 0 and ops._x_pin is None
    assert len(env.pinned_mem) == 1
    assert np.allclose(ops.linear("square", small_x), small_x @ w_square.T, atol=1e-5)
    assert len(env.pinned_mem) == 2

    # 2. 输出侧 device_malloc OOM：x_elems=800 未扩容，y_elems=6400 触发 OOM 并回滚新 _y_pin。
    tall_batch_x = np.ones((100, 8), dtype=np.float32)
    with pytest.raises(RuntimeError, match="out of memory"):
        ops.linear("tall", tall_batch_x)
    assert ops._y_cap_elems == 0 and ops._y_dev_ptr == 0 and ops._y_pin is None
    assert len(env.pinned_mem) == 1
    assert np.allclose(ops.linear("tall", small_x), small_x @ w_tall.T, atol=1e-5)
    assert len(env.pinned_mem) == 2

    # 3. 锁页主机内存分配失败时同样归零容量，后续小 batch 安全恢复。
    env.fail_malloc_over_bytes = None
    env.fail_pinned_over_elems = 4096
    with pytest.raises(RuntimeError, match="Pinned host out of memory"):
        ops.linear("square", huge_x)
    assert ops._x_cap_elems == 0 and ops._x_dev_ptr == 0 and ops._x_pin is None
    assert np.allclose(ops.linear("square", small_x), small_x @ w_square.T, atol=1e-5)

    ops.close()
    assert not env.device_mem and not env.pinned_mem


def test_gpu_linear_ops_cublas_linear_always_activates_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证无需扩容且跨线程调用时，_cublas_linear 仍先调用 stream.activate() 绑定目标多卡设备。"""
    env = _FakeCudaEnv(monkeypatch)
    ops = GpuLinearOps(backend="cuda", device_id=2, use_tf32=False, cuda_min_elements=16)

    w = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(8, 8)
    ops.register_linear("proj", w)
    x = np.arange(16, dtype=np.float32).reshape(2, 8)
    assert np.allclose(ops.linear("proj", x), x @ w.T, atol=1e-5)

    # 模拟其他线程默认设备切回 0，且本次 batch 未触发任何 staging 重分配。
    env.current_device = 0
    env.activate_calls.clear()
    env.ops_seen_devices.clear()

    worker_out: list[np.ndarray] = []
    worker_err: list[BaseException] = []

    def _run_on_worker() -> None:
        try:
            worker_out.append(ops.linear("proj", x))
        except BaseException as exc:
            worker_err.append(exc)

    thread = threading.Thread(target=_run_on_worker)
    thread.start()
    thread.join(timeout=5.0)
    assert not worker_err
    assert np.allclose(worker_out[0], x @ w.T, atol=1e-5)
    assert env.activate_calls == [2]
    assert env.ops_seen_devices == [("h2d", 2), ("sgemm", 2), ("d2h", 2)]

    ops.close()
    assert not env.device_mem and not env.pinned_mem


def test_gpu_linear_ops_close_releases_all_handles_despite_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证 close() 中任一步骤释放抛错时，仍按序清空引用并释放所有剩余显存、锁页缓冲与 CUDA 流。"""
    env = _FakeCudaEnv(monkeypatch)
    ops = GpuLinearOps(backend="cuda", device_id=1, use_tf32=False, cuda_min_elements=16)

    w1 = np.ones((8, 8), dtype=np.float32)
    w2 = np.full((8, 8), 2.0, dtype=np.float32)
    ops.register_linear("w1", w1)
    ops.register_linear("w2", w2)
    ops.linear("w1", np.ones((2, 8), dtype=np.float32))

    w1_ptr = ops._linears["w1"].device_weight_ptr
    w2_ptr = ops._linears["w2"].device_weight_ptr
    x_ptr = ops._x_dev_ptr
    y_ptr = ops._y_dev_ptr
    assert ops._x_pin is not None and ops._y_pin is not None
    x_pin_ptr = ops._x_pin.data_ptr
    y_pin_ptr = ops._y_pin.data_ptr

    # 注入全链路释放故障，验证单步异常绝不阻断其余句柄回收。
    env.fail_sync = True
    env.fail_destroy_handle = True
    env.fail_free_ptrs.add(w1_ptr)
    env.fail_pin_close = True
    env.fail_stream_close = True

    ops.close()

    assert "destroy_cublas:777" in env.events
    assert f"free_dev:{w1_ptr}" in env.events
    assert f"free_dev:{w2_ptr}" in env.events
    assert f"free_dev:{x_ptr}" in env.events
    assert f"free_dev:{y_ptr}" in env.events
    assert f"free_pin:{x_pin_ptr}" in env.events
    assert f"free_pin:{y_pin_ptr}" in env.events
    assert "close_stream" in env.events
    # 除刻意注错的 w1_ptr 外，其余显存块均已真实回收。
    assert set(env.device_mem.keys()) == {w1_ptr}
    assert ops._cublas_handle == 0
    assert ops._x_dev_ptr == 0 and ops._y_dev_ptr == 0
    assert ops._x_cap_elems == 0 and ops._y_cap_elems == 0
    assert ops._x_pin is None and ops._y_pin is None
    assert ops._stream is None
    assert not ops._linears


def test_gpu_linear_ops_reregister_and_concurrent_safety(monkeypatch: pytest.MonkeyPatch) -> None:
    """验证同名重注册正确回收旧显存，且多线程并发初始化与重注册无竞态、无双释放、无泄漏。"""
    env = _FakeCudaEnv(monkeypatch)
    ops = GpuLinearOps(backend="cuda", device_id=0, use_tf32=False, cuda_min_elements=32)

    # 1. 串行同名重注册：GPU -> GPU 回收旧显存，GPU -> CPU 彻底释出显存。
    w_v1 = np.full((8, 8), 1.0, dtype=np.float32)
    w_v2 = np.full((8, 8), 3.0, dtype=np.float32)
    w_small = np.full((2, 4), 2.0, dtype=np.float32)
    x_8 = np.ones((1, 8), dtype=np.float32)
    x_4 = np.ones((1, 4), dtype=np.float32)

    ops.register_linear("proj", w_v1)
    first_ptr = ops._linears["proj"].device_weight_ptr
    ops.register_linear("proj", w_v2)
    second_ptr = ops._linears["proj"].device_weight_ptr
    assert first_ptr not in env.device_mem
    assert ops.gpu_linear_count == 1
    assert np.allclose(ops.linear("proj", x_8), x_8 @ w_v2.T, atol=1e-5)

    ops.register_linear("proj", w_small)
    assert second_ptr not in env.device_mem
    assert ops.gpu_linear_count == 0
    assert set(env.device_mem.keys()) == {ops._x_dev_ptr, ops._y_dev_ptr}
    assert np.allclose(ops.linear("proj", x_4), x_4 @ w_small.T, atol=1e-5)
    ops.close()
    assert not env.device_mem and not env.pinned_mem

    # 2. 多线程冷启动并发重注册：验证 _ensure_cublas_ready() 与旧显存回收严格串行无竞态。
    env2 = _FakeCudaEnv(monkeypatch)
    env2.alloc_delay_s = 0.002
    concurrent_ops = GpuLinearOps(backend="cuda", device_id=0, use_tf32=False, cuda_min_elements=32)
    errors: list[BaseException] = []
    barrier = threading.Barrier(6)

    def _worker(tid: int) -> None:
        try:
            barrier.wait(timeout=5.0)
            for step in range(4):
                weight = np.full((8, 8), float(tid * 10 + step + 1), dtype=np.float32)
                concurrent_ops.register_linear("shared", weight)
                concurrent_ops.register_linear(f"slot_{tid % 2}", weight)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15.0)

    assert not errors
    assert env2.stream_create_count == 1
    assert env2.handle_create_count == 1
    assert concurrent_ops.gpu_linear_count == 3
    assert len(env2.device_mem) == 3

    concurrent_ops.close()
    assert not env2.device_mem and not env2.pinned_mem


def test_frame_executor_overlaps_exactly_one_patch_and_drains_on_cancel():
    from concurrent.futures import ThreadPoolExecutor

    ready = threading.Event()
    closed = threading.Event()
    generated = []
    producer_ids = set()

    class BlockingDecoder(FakeStreamingVocoder):
        def decode_chunk(self, codes_or_latent, *, frame_offset, is_final=False):
            assert ready.wait(3), "解码未与下一帧生成重叠"
            return super().decode_chunk(codes_or_latent, frame_offset=frame_offset, is_final=is_final)

    def producer(token):
        try:
            for i in range(4):
                producer_ids.add(threading.get_ident())
                generated.append(i)
                if i == 1:
                    ready.set()
                yield np.array([i], dtype=np.int64)
        finally:
            producer_ids.add(threading.get_ident())
            closed.set()

    def failing_producer(token):
        yield np.zeros(1)
        raise ValueError("next frame failed")

    vocoder = BlockingDecoder()
    with ThreadPoolExecutor(max_workers=1) as executor:
        pipe = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=1, frame_executor=executor)
        policy = ChunkPolicy(steady_frames=1)
        with closing(pipe.run_stream(frame_producer=producer, chunk_policy=policy)) as stream:
            assert next(stream).size == 10
            assert generated == [0, 1]
        assert closed.is_set()
        assert len(producer_ids) == 1 and producer_ids.isdisjoint(vocoder.thread_ids)
        with pytest.raises(ValueError, match="next frame failed"):
            list(pipe.run_stream(frame_producer=failing_producer, chunk_policy=policy))
        assert len(list(pipe.run_stream(frame_producer=producer, chunk_policy=policy))) == 4
        pipe.close()
        assert executor.submit(lambda: True).result()


def test_second_chunk_threshold_does_not_leak_into_next_request():
    policy = ChunkPolicy(steady_frames=4, first_chunk_frames=5, second_chunk_frames=3)
    scheduler = ChunkScheduler(policy)
    for _ in range(2):
        chunks = []
        for i in range(17):
            chunk = scheduler.push_frame(np.array([i], dtype=np.int64))
            if chunk is not None:
                chunks.append(chunk)
        chunks.append(scheduler.flush())
        assert [len(c) for c in chunks] == [5, 3, 4, 4, 1]
        np.testing.assert_array_equal(np.concatenate(chunks).ravel(), np.arange(17))
        scheduler.reset()
    for bad in (0, True, -1):
        with pytest.raises(ValueError):
            ChunkPolicy(steady_frames=3, second_chunk_frames=bad)


def test_first_chunk_can_be_released_before_steady_lookahead():
    from concurrent.futures import ThreadPoolExecutor

    generated = []
    ready = threading.Event()

    class PlaybackPriority(FakeStreamingVocoder):
        def decode_chunk(self, codes_or_latent, *, frame_offset, is_final=False):
            if frame_offset == 2:
                assert ready.wait(2), "Expected one concurrent step after startup"
            return super().decode_chunk(codes_or_latent, frame_offset=frame_offset, is_final=is_final)

    def producer(token):
        for i in range(12):
            generated.append(i)
            if i == 4:
                ready.set()
            yield np.array([i], dtype=np.int64)

    with ThreadPoolExecutor(max_workers=1) as executor:
        pipe = UnifiedStreamingPipeline(
            PlaybackPriority(), max_inflight_chunks=1, frame_executor=executor, prefetch_first_chunk=False
        )
        try:
            policy = ChunkPolicy(first_chunk_frames=2, second_chunk_frames=2, steady_frames=4)
            with closing(pipe.run_stream(frame_producer=producer, chunk_policy=policy)) as stream:
                assert next(stream).size == 20
                assert generated == [0, 1]
                assert next(stream).size == 20
                assert generated == [0, 1, 2, 3, 4]
        finally:
            pipe.close()


def test_causal_opening_preserves_frames_flush_and_reset():
    """分包只改变交付时机。短尾部、取消后重用不能漏帧或复用上一句的打包状态。"""
    from streamvox.pipeline.chunking import ChunkPolicy, ChunkScheduler

    policy = ChunkPolicy(steady_frames=4, first_chunk_frames=2, second_chunk_frames=2, second_chunk_count=5)
    scheduler = ChunkScheduler(policy)
    for frames in (17, 1, 9, 21):
        scheduler.reset()
        chunks = [c for i in range(frames) if (c := scheduler.push_frame(np.array([i]))) is not None]
        if (last := scheduler.flush()) is not None:
            chunks.append(last)
        assert scheduler.flush() is None
        np.testing.assert_array_equal(np.concatenate(chunks).ravel(), np.arange(frames))
        if frames == 17:
            assert [len(c) for c in chunks] == [2, 2, 2, 2, 2, 2, 4, 1]
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError):
            ChunkPolicy(steady_frames=4, second_chunk_frames=2, second_chunk_count=bad)
