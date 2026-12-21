"""MOSS-TTS-Nano 五层统一家族单元测试：覆盖双路径执行器、异步声码器、LoRA 与资源生命周期。"""

from __future__ import annotations

import ast
from contextlib import closing
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from streamvox.assets.safetensors_io import save_safetensors
from streamvox.assets.voice_bundle import VoiceProfile, load_voice_bundle, save_voice_bundle
from streamvox.backends.device import (
    BackendStatus,
    CpuTopology,
    ExecutionPlan,
    ExecutionTarget,
    LlamaBackendResolution,
    PrecisionPolicy,
    build_execution_plan,
)
from streamvox.families.base import RuntimeInfo, RuntimeRequest
from streamvox.families.moss_tts_nano import (
    MOSS_REQUIRED_BACKENDS,
    MOSS_SUPPORTED_ADAPTER_STAGES,
    MOSS_TTS_NANO_ONNX_SPEC,
    MossAudioEncoder,
    MossGenerationOptions,
    MossGgufAssets,
    MossGgufRunner,
    MossOnnxBundle,
    MossOnnxRunner,
    MossPromptBuilder,
    MossStreamingVocoder,
    MossTTSNanoConfig,
    MossTTSNanoFamily,
    MossTTSNanoRuntime,
    compute_moss_compat_fingerprint,
    discover_moss_gguf_assets,
    load_moss_tts_nano_config,
    merge_audio_channels_to_mono,
    preprocess_moss_text,
    resample_and_match_channels,
    resolve_moss_cpu_thread_partition,
)
from streamvox.pipeline.chunking import ChunkPolicy
from streamvox.pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline
from streamvox.pipeline.telemetry import StreamTelemetry
from streamvox.stages.base import MountedAdapter


# ---------------------------------------------------------------------------
# 轻量测试替身（隔离 GGUF / ONNX / SentencePiece，零大模型磁盘依赖）
# ---------------------------------------------------------------------------


class FakeTokenizer:
    """按字符编码的确定性轻量分词器替身（落在测试小词表 10..29 范围内）。"""

    def encode(self, text: str, out_type: type = int) -> list[int]:
        _ = out_type
        return [10 + (ord(ch) % 20) for ch in str(text)]


class FakeOrtRunner:
    """记录调用次数、输入缓冲身份与 run_options 的伪 OrtGraphRunner。"""

    def __init__(self, handler, *, providers: tuple[str, ...] = ("CPUExecutionProvider",)) -> None:
        self._handler = handler
        self.providers = providers
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def run(
        self,
        feeds: dict[str, object],
        *,
        keep_outputs_on_device: bool = False,
        run_options: object | None = None,
    ) -> dict[str, object]:
        self.calls.append(
            {
                "feeds": dict(feeds),
                "keep_outputs_on_device": keep_outputs_on_device,
                "run_options": run_options,
            }
        )
        return self._handler(feeds, run_options)

    def close(self) -> None:
        self.closed = True


class FakeFixedSlotRunner:
    """验证 OrtLoraMode.FIXED_SLOT 原地覆写与关闭顺序的伪 CUDA Graph 执行器。"""

    def __init__(self) -> None:
        self.fixed_slot_specs = {
            "lora_a": ((4, 8), np.dtype(np.float32)),
            "lora_b": ((8, 4), np.dtype(np.float32)),
            "lora_scale": ((1,), np.dtype(np.float32)),
        }
        self.updates: list[dict[str, np.ndarray | int]] = []
        self.closed = False

    def update_fixed_slot_buffers(self, payload: dict[str, np.ndarray | int]) -> None:
        self.updates.append({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in payload.items()})

    def close(self) -> None:
        self.closed = True


class FakeLlamaApi:
    """提供 GgufAdapterHandle 所需的最小原生 LoRA 符号表。"""

    def __init__(self) -> None:
        self._next_handle = 100
        self.loaded_paths: list[str] = []
        self.freed_handles: list[int] = []

    def llama_adapter_lora_init(self, model_handle: int, path_bytes: bytes) -> int:
        _ = model_handle
        self._next_handle += 1
        self.loaded_paths.append(path_bytes.decode("utf-8"))
        return self._next_handle

    def llama_adapter_lora_free(self, handle: int) -> None:
        self.freed_handles.append(handle)

    def llama_adapter_meta_count(self, handle: int) -> int:
        _ = handle
        return 0


class FakeLlamaContext:
    """模拟 LlamaContext（嵌入解码、PrefixKVCache 序列操作与 LoRA 挂载）。"""

    def __init__(self, model: "FakeLlamaModel", config: Any) -> None:
        self.model = model
        self.config = config
        self.decode_calls: list[dict[str, Any]] = []
        self.seq_ops: list[tuple[Any, ...]] = []
        self.active_adapters: list[tuple[Any, float]] = []
        self.cleared_adapters_count = 0
        self.closed = False
        self._step_counter = 0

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
        self.decode_calls.append(
            {
                "shape": embeddings.shape,
                "positions": positions.copy(),
                "seq_ids": seq_ids.copy(),
                "logits_indices": logits_indices,
                "extract_embeddings": extract_embeddings,
                "adapters": tuple((h.handle, s) for h, s in self.active_adapters),
            }
        )
        if not extract_embeddings or not logits_indices:
            return None, None
        indices = tuple(logits_indices)
        rows = []
        for idx in indices:
            vec = np.asarray(embeddings[idx], dtype=np.float32).copy()
            # 注入确定性控制特征：由外部模型 hook 决定何时结束或输出不同隐态。
            rows.append(self.model.transform_hidden(vec, self._step_counter, len(self.active_adapters)))
            self._step_counter += 1
        return None, np.stack(rows, axis=0)

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        self.seq_ops.append(("clear_memory", clear_data))

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        self.seq_ops.append(("seq_rm", seq_id, p0, p1))

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.seq_ops.append(("seq_cp", src_seq_id, dst_seq_id, p0, p1))

    def export_seq_state(self, seq_id: int) -> bytearray:
        self.seq_ops.append(("export_seq_state", seq_id))
        return bytearray(b"fake-kv-state-snapshot")

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        self.seq_ops.append(("import_seq_state", seq_id, len(data)))
        return len(data)

    def set_adapters(self, adapters) -> None:
        self.active_adapters = list(adapters)

    def clear_adapters(self) -> None:
        self.active_adapters = []
        self.cleared_adapters_count += 1

    def close(self) -> None:
        self.closed = True


class FakeLlamaModel:
    """模拟绑定 ``FakeLlamaApi`` 的 GGUF ``LlamaModel``。"""

    def __init__(self, *, hidden_size: int = 8, stop_after_frames: int = 2) -> None:
        self.handle = 1
        self.n_embd = hidden_size
        self.n_embd_inp = hidden_size
        self.n_embd_out = hidden_size
        self.vocab_size = 1
        self.is_recurrent = False
        self.api = FakeLlamaApi()
        self.stop_after_frames = stop_after_frames
        self.contexts: list[FakeLlamaContext] = []
        self.closed = False
        self.frame_probe_count = 0

    def transform_hidden(self, vec: np.ndarray, step_idx: int, adapter_count: int) -> np.ndarray:
        _ = step_idx
        out = vec.copy()
        out[0] = 5.0 if self.frame_probe_count < self.stop_after_frames else -5.0
        out[1] = -5.0 if self.frame_probe_count < self.stop_after_frames else 5.0
        out[2] = float(adapter_count)
        return out

    def create_context(self, config: Any) -> FakeLlamaContext:
        ctx = FakeLlamaContext(self, config)
        self.contexts.append(ctx)
        return ctx

    def close(self) -> None:
        self.closed = True
        self.handle = 0


def _make_fake_bundle(tmp_path: Path, *, n_vq: int = 4, vocab_size: int = 32, hidden: int = 8) -> MossOnnxBundle:
    """在临时目录构造最小合法 MOSS 清单与元数据集合。"""
    tts_dir = tmp_path / "ckpt" / "MOSS-TTS-Nano-100M-ONNX"
    codec_dir = tmp_path / "ckpt" / "MOSS-Audio-Tokenizer-Nano-ONNX"
    tts_dir.mkdir(parents=True, exist_ok=True)
    codec_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_path = tts_dir / "tokenizer.model"
    tokenizer_path.write_bytes(b"fake-spm")

    manifest = {
        "format_version": 1,
        "model_files": {
            "tts_meta": "tts_browser_onnx_meta.json",
            "codec_meta": "../MOSS-Audio-Tokenizer-Nano-ONNX/codec_browser_onnx_meta.json",
            "tokenizer_model": "tokenizer.model",
        },
        "tts_config": {
            "n_vq": n_vq,
            "audio_pad_token_id": 16,
            "pad_token_id": 3,
            "im_start_token_id": 4,
            "im_end_token_id": 5,
            "audio_start_token_id": 6,
            "audio_end_token_id": 7,
            "audio_user_slot_token_id": 8,
            "audio_assistant_slot_token_id": 9,
            "audio_codebook_sizes": [16] * n_vq,
            "vocab_size": vocab_size,
        },
        "prompt_templates": {
            "user_prompt_prefix_token_ids": [1, 2],
            "user_prompt_after_reference_token_ids": [10, 11],
            "assistant_prompt_prefix_token_ids": [12, 13],
        },
        "generation_defaults": {
            "max_new_frames": 10,
            "do_sample": True,
            "text_temperature": 1.0,
            "audio_temperature": 0.8,
            "audio_top_p": 0.95,
            "audio_top_k": 8,
            "audio_repetition_penalty": 1.2,
            "sample_mode": "fixed",
        },
    }
    tts_meta = {
        "files": {
            "prefill": "moss_tts_prefill.onnx",
            "decode_step": "moss_tts_decode_step.onnx",
            "local_fixed_sampled_frame": "moss_tts_local_fixed_sampled_frame.onnx",
        },
        "model_config": {
            "n_vq": n_vq,
            "row_width": n_vq + 1,
            "hidden_size": hidden,
            "global_layers": 2,
            "global_heads": 2,
            "local_layers": 1,
            "local_heads": 2,
            "vocab_size": vocab_size,
            "audio_codebook_sizes": [16] * n_vq,
            "audio_pad_token_id": 16,
        },
        "onnx": {
            "prefill_output_names": ["global_hidden", "present_key_0", "present_value_0"],
            "decode_input_names": ["input_ids", "past_valid_lengths", "past_key_0", "past_value_0"],
            "decode_output_names": ["global_hidden", "present_key_0", "present_value_0"],
            "fixed_sampled_frame_constants": {
                "text_temperature": 1.0,
                "text_top_p": 1.0,
                "text_top_k": 50,
                "audio_temperature": 0.8,
                "audio_top_p": 0.95,
                "audio_top_k": 8,
                "audio_repetition_penalty": 1.2,
            },
        },
    }
    codec_meta = {
        "files": {
            "encode": "moss_audio_tokenizer_encode.onnx",
            "decode_step": "moss_audio_tokenizer_decode_step.onnx",
        },
        "codec_config": {
            "sample_rate": 48000,
            "channels": 2,
            "downsample_rate": 16,
            "num_quantizers": n_vq,
        },
        "streaming_decode": {
            "batch_size": 1,
            "transformer_offsets": [
                {
                    "index": 0,
                    "input_name": "transformer_offset_0",
                    "output_name": "transformer_offset_out_0",
                    "shape": [1],
                    "dtype": "int32",
                }
            ],
            "attention_caches": [
                {
                    "index": 0,
                    "offset_input_name": "attn_offset_0",
                    "offset_output_name": "attn_offset_out_0",
                    "cached_keys_input_name": "attn_cached_keys_0",
                    "cached_keys_output_name": "attn_cached_keys_out_0",
                    "cached_values_input_name": "attn_cached_values_0",
                    "cached_values_output_name": "attn_cached_values_out_0",
                    "cached_positions_input_name": "attn_cached_positions_0",
                    "cached_positions_output_name": "attn_cached_positions_out_0",
                    "offset_shape": [1],
                    "cache_shape": [1, 2, 8, 4],
                    "positions_shape": [1, 8],
                    "cache_dtype": "float32",
                    "positions_dtype": "int32",
                }
            ],
        },
    }

    manifest_path = tts_dir / "browser_poc_manifest.json"
    tts_meta_path = tts_dir / "tts_browser_onnx_meta.json"
    codec_meta_path = codec_dir / "codec_browser_onnx_meta.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    tts_meta_path.write_text(json.dumps(tts_meta), encoding="utf-8")
    codec_meta_path.write_text(json.dumps(codec_meta), encoding="utf-8")

    return MossOnnxBundle(
        asset_root=(tmp_path / "ckpt").resolve(),
        manifest_path=manifest_path.resolve(),
        manifest_dir=tts_dir.resolve(),
        manifest=manifest,
        tts_meta_path=tts_meta_path.resolve(),
        codec_meta_path=codec_meta_path.resolve(),
        tts_meta=tts_meta,
        codec_meta=codec_meta,
        tokenizer_path=tokenizer_path.resolve(),
    )


def _make_fake_gguf_assets(tmp_path: Path, *, n_vq: int = 4, vocab_size: int = 32, hidden: int = 8) -> MossGgufAssets:
    """在临时目录构造合法 GGUF 占位与真实 Safetensors 嵌入/输出头。"""
    gguf_dir = tmp_path / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    global_path = gguf_dir / "global.gguf"
    local_path = gguf_dir / "local.gguf"
    emb_path = gguf_dir / "moss_embeddings_and_heads.safetensors"
    meta_path = gguf_dir / "moss_gguf_meta.json"

    global_path.write_bytes(b"GGUF-GLOBAL")
    local_path.write_bytes(b"GGUF-LOCAL")

    rng = np.random.default_rng(7)
    tensors: dict[str, np.ndarray] = {
        "text_embedding": rng.normal(0.0, 0.2, size=(vocab_size, hidden)).astype(np.float32),
        "text_lm_head": np.zeros((vocab_size, hidden), dtype=np.float32),
    }
    # 设置控制行：索引 9 (continue) 读取 hidden[0]，索引 7 (end) 读取 hidden[1]。
    tensors["text_lm_head"][9, 0] = 2.0
    tensors["text_lm_head"][7, 1] = 2.0

    for q in range(n_vq):
        tensors[f"audio_embeddings.{q}"] = rng.normal(0.0, 0.2, size=(16, hidden)).astype(np.float32)
        head = np.zeros((16, hidden), dtype=np.float32)
        head[(q + 3) % 16, 0] = 1.0
        tensors[f"audio_lm_heads.{q}"] = head

    save_safetensors(emb_path, tensors, metadata={"format": "streamvox-moss-gguf-v1"})
    meta = {
        "schema_version": 1,
        "architecture": "starcoder2",
        "precision": "f16",
        "hidden_size": hidden,
        "n_vq": n_vq,
        "audio_pad_token_id": 16,
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return MossGgufAssets(
        gguf_dir=gguf_dir.resolve(),
        global_gguf=global_path.resolve(),
        local_gguf=local_path.resolve(),
        embeddings_path=emb_path.resolve(),
        meta_path=meta_path.resolve(),
        meta=meta,
    )


# ---------------------------------------------------------------------------
# 1. Spec / Common / Thread Partitioning / Discovery 测试
# ---------------------------------------------------------------------------


def test_config_and_text_preprocessing() -> None:
    """验证 YAML 配置加载、控制字符清理、允许字符过滤与句级分段。"""
    cfg = load_moss_tts_nano_config()
    assert cfg.sample_rate == 48000
    assert cfg.max_new_frames == 375
    assert cfg.first_chunk_frames == 1
    assert cfg.steady_chunk_frames >= 1
    assert cfg.sample.audio_top_k == 25

    tok = FakeTokenizer()
    res = preprocess_moss_text(
        "你好\x00世界！###测试文本。",
        tok,
        max_length=20,
        min_length=2,
        remove_meaningless_chars=True,
    )
    assert res.segments
    assert "\x00" not in res.cleaned_text
    assert "#" not in res.cleaned_text


def test_cpu_thread_partition_avoids_contention() -> None:
    """验证 CPU 模式下基于 P 核数对 LLM 与 Codec 做无争抢分区。"""
    topo_8p = CpuTopology(
        logical_cpus=24, physical_cores=16, sockets=1, physical_cores_per_socket=16, performance_cores=8
    )
    part_cpu = resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False, topology=topo_8p)
    assert part_cpu.llm_threads + part_cpu.codec_threads == 8
    assert part_cpu.llm_threads == 6
    assert part_cpu.codec_threads == 2

    part_gpu = resolve_moss_cpu_thread_partition(is_llm_gpu=True, is_codec_gpu=True, topology=topo_8p)
    assert part_gpu.llm_threads == 4
    assert part_gpu.codec_threads == 1

    topo_1p = CpuTopology(logical_cpus=1, physical_cores=1, sockets=1, physical_cores_per_socket=1, performance_cores=1)
    part_1 = resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False, topology=topo_1p)
    assert part_1.llm_threads == 1 and part_1.codec_threads == 1


def test_discover_gguf_assets_auto_and_explicit(tmp_path: Path) -> None:
    """验证 GGUF 四件套自动发现、存量包回退 None 以及显式缺件报错。"""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    assert discover_moss_gguf_assets(ckpt) is None

    with pytest.raises(FileNotFoundError):
        discover_moss_gguf_assets(ckpt, explicit_dir=tmp_path / "missing_gguf")

    assets = _make_fake_gguf_assets(ckpt)
    found = discover_moss_gguf_assets(ckpt)
    assert found is not None
    assert found.global_gguf == assets.global_gguf
    assert found.local_gguf == assets.local_gguf


def test_audio_channel_helpers() -> None:
    """验证单/双声道音频规整与重采样入口的形状语义。"""
    stereo = np.stack([np.ones(100, dtype=np.float32), np.full(100, 3.0, dtype=np.float32)], axis=0)
    mono = merge_audio_channels_to_mono(stereo)
    assert mono.shape == (100,)
    assert np.allclose(mono, 2.0)

    matched = resample_and_match_channels(np.ones(64, dtype=np.float32), 48000, 48000, 2)
    assert matched.shape == (1, 2, 64)
    assert matched.dtype == np.float32


# ---------------------------------------------------------------------------
# 2. Prompt Builder 测试
# ---------------------------------------------------------------------------


def test_prompt_builder_voice_clone_and_continuation_exact_layout(tmp_path: Path) -> None:
    """验证 voice_clone 与 continuation 的前缀拆分与完整行矩阵完全一致且带稳定指纹。"""
    bundle = _make_fake_bundle(tmp_path)
    encoder = MossAudioEncoder(bundle=bundle, codec_encode_runner=None, sp_model=FakeTokenizer())
    builder = MossPromptBuilder(bundle=bundle, encoder=encoder)

    ref_codes = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    req1 = builder.build_request(text="你好", mode="voice_clone", prompt_audio_codes=ref_codes)
    req2 = builder.build_request(text="世界和平", mode="voice_clone", prompt_audio_codes=ref_codes)

    # 同一音色不同目标文本必须共享完全相同的前缀矩阵与缓存指纹。
    assert req1.prefix_fingerprint == req2.prefix_fingerprint
    assert np.array_equal(req1.prefix_rows, req2.prefix_rows)
    assert np.array_equal(np.concatenate([req1.prefix_rows, req1.suffix_rows], axis=0), req1.full_rows)
    # 校验参考音频行写入了 audio_user_slot_token_id=8 及 4 列码本。
    assert req1.prefix_rows[3, 0] == 8
    assert req1.prefix_rows[3, 1:].tolist() == [1, 2, 3, 4]
    # 校验文本行音频列全填 audio_pad_token_id=16。
    assert req1.suffix_rows[-1, 0] == 6  # audio_start_token_id
    assert req1.suffix_rows[-1, 1:].tolist() == [16, 16, 16, 16]

    # continuation 校验：纯文本合法，单边 prompt_text/audio 拒绝。
    cont = builder.build_request(text="你好", mode="continuation")
    assert cont.prefix_rows.shape[0] > 0
    assert np.array_equal(np.concatenate([cont.prefix_rows, cont.suffix_rows], axis=0), cont.full_rows)
    with pytest.raises(ValueError, match="continuation"):
        builder.build_request(text="你好", mode="continuation", prompt_text="只有参考文本")
    with pytest.raises(ValueError, match="voice_clone"):
        builder.build_request(text="你好", mode="voice_clone")


# ---------------------------------------------------------------------------
# 3. GGUF Runner 测试（PrefixKVCache + LoRA 隔离 + 2 行控制头早停 + 16 码本）
# ---------------------------------------------------------------------------


def test_gguf_runner_prefix_cache_lora_isolation_and_shutdown(tmp_path: Path) -> None:
    """验证 starcoder2 GGUF 主路径的 PrefixKVCache 命中、LoRA 防污染、早停与严格逆序释放。"""
    bundle = _make_fake_bundle(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    assets = _make_fake_gguf_assets(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    encoder = MossAudioEncoder(bundle=bundle, codec_encode_runner=None, sp_model=FakeTokenizer())
    builder = MossPromptBuilder(bundle=bundle, encoder=encoder)

    global_model = FakeLlamaModel(hidden_size=8, stop_after_frames=2)
    local_model = FakeLlamaModel(hidden_size=8, stop_after_frames=2)

    # 覆盖 local_model：按每帧调用计数精确控制第 2 帧后返回 EOS 隐态。
    local_calls_at_pos0 = {"count": 0}

    def _local_transform(vec: np.ndarray, step_idx: int, adapter_count: int) -> np.ndarray:
        _ = step_idx
        out = vec.copy()
        if local_model.contexts[-1].decode_calls[-1]["positions"][0] == 0:
            local_calls_at_pos0["count"] += 1
            should_go = local_calls_at_pos0["count"] <= 2
            out[0] = 5.0 if should_go else -5.0
            out[1] = -5.0 if should_go else 5.0
        else:
            out[0] = 3.0 + float(adapter_count)
        return out

    local_model.transform_hidden = _local_transform  # type: ignore[method-assign]

    runner = MossGgufRunner(
        model_name="moss-tts-nano-onnx",
        bundle=bundle,
        gguf_assets=assets,
        config=MossTTSNanoConfig(),
        llama_target=ExecutionTarget(family="llama", mode="cpu"),
        precision=PrecisionPolicy.LOSSLESS,
        thread_partition=resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False),
        global_model=global_model,
        local_model=local_model,
        llama_resolution=LlamaBackendResolution("cpu", None, (), "test"),
    )

    ref_codes = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    req1 = builder.build_request(text="第一句", mode="voice_clone", prompt_audio_codes=ref_codes)
    req2 = builder.build_request(text="第二句", mode="voice_clone", prompt_audio_codes=ref_codes)
    opts = MossGenerationOptions(
        max_new_frames=6,
        do_sample=False,
        text_temperature=1.0,
        audio_temperature=0.8,
        audio_top_p=0.95,
        audio_top_k=8,
        audio_repetition_penalty=1.2,
        seed=42,
    )

    # 请求 1：前缀未命中 -> 写入 PrefixKVCache；生成 2 帧后由 2 行控制头提前终止。
    tel1 = StreamTelemetry()
    frames1 = list(runner.generate_frames(req1, options=opts, telemetry=tel1))
    assert len(frames1) == 2
    assert frames1[0].shape == (4,)
    assert tel1.prefix_cache_hit is False
    assert tel1.prefill_ms >= 0.0

    # 请求 2：同音色同底座 -> VRAM PrefixKVCache 热命中（仅 seq_rm 截断后缀，零前缀重算！）。
    local_calls_at_pos0["count"] = 0
    tel2 = StreamTelemetry()
    frames2 = list(runner.generate_frames(req2, options=opts, telemetry=tel2))
    assert len(frames2) == 2
    assert tel2.prefix_cache_hit is True
    assert any(op[0] == "seq_rm" for op in global_model.contexts[0].seq_ops)

    # 挂载 global_lm + local_lm GGUF LoRA：必须切换 adapter_fingerprint，强制隔离前缀防污染！
    lora_g = tmp_path / "global.lora.gguf"
    lora_l = tmp_path / "local.lora.gguf"
    lora_g.write_bytes(b"FAKE-LORA-GLOBAL")
    lora_l.write_bytes(b"FAKE-LORA-LOCAL")
    sha_g = hashlib.sha256(b"FAKE-LORA-GLOBAL").hexdigest()
    sha_l = hashlib.sha256(b"FAKE-LORA-LOCAL").hexdigest()
    mounts = (
        MountedAdapter(adapter_id="alice:global_lm", stage_id="global_lm", format="gguf_lora", path=lora_g, sha256=sha_g, scale=0.8),
        MountedAdapter(adapter_id="alice:local_lm", stage_id="local_lm", format="gguf_lora", path=lora_l, sha256=sha_l, scale=0.5),
    )
    runner.preload_adapters(mounts)
    runner.mount_adapters(mounts)
    assert runner.active_adapter_ids == ("alice:global_lm", "alice:local_lm")

    local_calls_at_pos0["count"] = 0
    tel3 = StreamTelemetry()
    _ = list(runner.generate_frames(req2, options=opts, telemetry=tel3))
    # LoRA 变更导致 PrefixCacheKey.adapter_fingerprint 改变 -> 绝不能误用 base 缓存！
    assert tel3.prefix_cache_hit is False
    assert len(global_model.contexts[0].active_adapters) == 1
    assert len(local_model.contexts[0].active_adapters) == 1

    # 回归：GGUF 路径收到不兼容的 ONNX LoRA 格式必须显式报 ValueError（严禁静默回退底模）。
    onnx_only = (
        MountedAdapter(
            adapter_id="wrong:global_lm",
            stage_id="global_lm",
            format="onnx_adapter",
            path=tmp_path / "wrong.onnx_adapter",
            sha256="c" * 64,
            scale=0.8,
        ),
    )
    with pytest.raises(ValueError, match="不兼容的 LoRA 格式"):
        runner.mount_adapters(onnx_only)

    # 双格式并存时应正常挑选匹配的 gguf_lora。
    runner.mount_adapters((mounts[0], onnx_only[0]))
    assert runner.active_adapter_ids == ("alice:global_lm",)

    # 驱逐音色适配器后句柄被释放且上下文清空绑定。
    runner.evict_adapter("alice")
    assert runner.active_adapter_ids == ()
    assert len(global_model.api.freed_handles) == 1
    assert len(local_model.api.freed_handles) == 1

    # 严格逆序关闭且幂等。
    runner.close()
    runner.close()
    assert global_model.contexts[0].closed is True
    assert local_model.contexts[0].closed is True
    assert global_model.closed is True
    assert local_model.closed is True


# ---------------------------------------------------------------------------
# 4. Optimized ONNX Runner 测试（O(1) 掩码、零反射、ORT/Fixed-Slot LoRA）
# ---------------------------------------------------------------------------


def test_onnx_runner_o1_mask_kv_cache_and_fixed_slot_lora(tmp_path: Path) -> None:
    """验证存量 ONNX 路径的单缓冲 O(1) 掩码原地更新、无反射 KV 透传与 Fixed-Slot LoRA 热切。"""
    bundle = _make_fake_bundle(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    encoder = MossAudioEncoder(bundle=bundle, codec_encode_runner=None, sp_model=FakeTokenizer())
    builder = MossPromptBuilder(bundle=bundle, encoder=encoder)

    seen_mask_ids: list[int] = []
    seen_mask_snapshots: list[np.ndarray] = []
    step_frames = [
        np.array([[2, 4, 6, 8]], dtype=np.int32),
        np.array([[3, 5, 7, 9]], dtype=np.int32),
    ]
    local_step_idx = {"i": 0}

    def _prefill_handler(feeds, _opts):
        seq_len = feeds["input_ids"].shape[1]
        return {
            "global_hidden": np.ones((1, seq_len, 8), dtype=np.float32),
            "present_key_0": np.full((1, seq_len, 2, 4), 1.0, dtype=np.float32),
            "present_value_0": np.full((1, seq_len, 2, 4), 2.0, dtype=np.float32),
        }

    def _decode_handler(feeds, _opts):
        assert "past_key_0" in feeds and "past_value_0" in feeds
        return {
            "global_hidden": np.ones((1, 1, 8), dtype=np.float32),
            "present_key_0": np.full((1, int(feeds["past_valid_lengths"][0]) + 1, 2, 4), 1.0, dtype=np.float32),
            "present_value_0": np.full((1, int(feeds["past_valid_lengths"][0]) + 1, 2, 4), 2.0, dtype=np.float32),
        }

    def _local_handler(feeds, _opts):
        mask = feeds["repetition_seen_mask"]
        seen_mask_ids.append(id(mask))
        seen_mask_snapshots.append(mask.copy())
        idx = local_step_idx["i"]
        local_step_idx["i"] += 1
        if idx >= len(step_frames):
            return {"should_continue": np.array([[0]], dtype=np.int32), "frame_token_ids": np.zeros((1, 4), dtype=np.int32)}
        return {"should_continue": np.array([[1]], dtype=np.int32), "frame_token_ids": step_frames[idx]}

    fake_runners = {
        "prefill": FakeOrtRunner(_prefill_handler),
        "decode": FakeOrtRunner(_decode_handler),
        "local_fixed": FakeOrtRunner(_local_handler),
    }
    slot_runner = FakeFixedSlotRunner()

    onnx_runner = MossOnnxRunner(
        bundle=bundle,
        config=MossTTSNanoConfig(),
        backend="cpu",
        device_id=0,
        thread_partition=resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False),
        runners=fake_runners,  # type: ignore[arg-type]
        fixed_slot_runners={"global_lm": slot_runner},  # type: ignore[arg-type]
    )

    # 测试 Fixed-Slot LoRA 挂载与清零复位。
    slot_file = tmp_path / "global.slot.safetensors"
    save_safetensors(
        slot_file,
        {
            "lora_a": np.ones((2, 8), dtype=np.float32),
            "lora_b": np.full((8, 2), 2.0, dtype=np.float32),
        },
    )
    slot_mount = MountedAdapter(
        adapter_id="bob:global_lm",
        stage_id="global_lm",
        format="onnx_fixed_slot",
        path=slot_file,
        sha256=hashlib.sha256(slot_file.read_bytes()).hexdigest(),
        scale=0.75,
    )
    onnx_runner.preload_adapters((slot_mount,))
    onnx_runner.mount_adapters((slot_mount,))
    assert len(slot_runner.updates) == 1
    assert np.allclose(slot_runner.updates[0]["lora_scale"], [0.75])
    # 验证 r=2 已零填充对齐到 r_max=4 槽位。
    assert slot_runner.updates[0]["lora_a"].shape == (4, 8)
    assert np.all(slot_runner.updates[0]["lora_a"][2:] == 0.0)

    req = builder.build_request(text="测试", mode="continuation")
    opts = MossGenerationOptions(
        max_new_frames=5,
        do_sample=True,
        text_temperature=1.0,
        audio_temperature=0.8,
        audio_top_p=0.95,
        audio_top_k=8,
        audio_repetition_penalty=1.2,
        seed=99,
    )
    frames = list(onnx_runner.generate_frames(req, options=opts))
    assert len(frames) == 2
    # 验证单缓冲原地复用：3 次 local 调用传入的都是同一块底层数组！
    assert len(set(seen_mask_ids)) == 1
    assert int(seen_mask_snapshots[0].sum()) == 0
    assert seen_mask_snapshots[1][0, 0, 2] == 1 and seen_mask_snapshots[1][0, 3, 8] == 1
    assert seen_mask_snapshots[2][0, 0, 3] == 1 and seen_mask_snapshots[2][0, 3, 9] == 1

    # 回归：存量 ONNX 缺少 local_greedy 图时，do_sample=False 必须显式报 RuntimeError，严禁静默走随机采样。
    greedy_opts = MossGenerationOptions(
        max_new_frames=5,
        do_sample=False,
        text_temperature=1.0,
        audio_temperature=0.8,
        audio_top_p=0.95,
        audio_top_k=8,
        audio_repetition_penalty=1.2,
        seed=99,
    )
    assert onnx_runner.can_use_local_fixed_sampled_frame(greedy_opts) is False
    with pytest.raises(RuntimeError, match="local_greedy_frame"):
        list(onnx_runner.generate_frames(req, options=greedy_opts))

    # 回归：ONNX 路径收到纯 gguf_lora 必须显式报 ValueError；同阶段双格式并存时应正常挑选匹配格式。
    gguf_only = MountedAdapter(
        adapter_id="wrong:global_lm",
        stage_id="global_lm",
        format="gguf_lora",
        path=tmp_path / "wrong.lora.gguf",
        sha256="d" * 64,
        scale=1.0,
    )
    with pytest.raises(ValueError, match="不兼容的 LoRA 格式"):
        onnx_runner.mount_adapters((gguf_only,))
    onnx_runner.mount_adapters((gguf_only, slot_mount))
    assert onnx_runner.active_adapter_ids == ("bob:global_lm",)

    # 回归：驱逐仅预热/非活跃音色时必须释放其槽位缓存与 ORT 句柄，同时保留仍被其他音色复用的共享 sha256 槽位。
    shared_mount = MountedAdapter(
        adapter_id="carol:global_lm",
        stage_id="global_lm",
        format="onnx_fixed_slot",
        path=slot_file,
        sha256=slot_mount.sha256,
        scale=0.5,
    )
    extra_slot_file = tmp_path / "dave.slot.safetensors"
    save_safetensors(
        extra_slot_file,
        {
            "lora_a": np.ones((2, 8), dtype=np.float32),
            "lora_b": np.ones((8, 2), dtype=np.float32),
        },
    )
    dave_mount = MountedAdapter(
        adapter_id="dave:global_lm",
        stage_id="global_lm",
        format="onnx_fixed_slot",
        path=extra_slot_file,
        sha256=hashlib.sha256(extra_slot_file.read_bytes()).hexdigest(),
        scale=0.6,
    )

    class _FakeOrtLoraMgr:
        def __init__(self) -> None:
            self.loaded: dict[object, Path] = {}

        def load_ort_adapter(self, key: object, path: Path) -> object:
            self.loaded[key] = path
            return object()

        def clear(self) -> None:
            self.loaded.clear()

    fake_ort_mgr = _FakeOrtLoraMgr()
    onnx_runner._lora_manager = fake_ort_mgr  # type: ignore[assignment]
    ort_file = tmp_path / "dave.onnx_adapter"
    ort_file.write_bytes(b"FAKE-ORT-ADAPTER")
    dave_ort_mount = MountedAdapter(
        adapter_id="dave:local_lm",
        stage_id="local_lm",
        format="onnx_adapter",
        path=ort_file,
        sha256=hashlib.sha256(b"FAKE-ORT-ADAPTER").hexdigest(),
        scale=1.0,
    )

    onnx_runner.preload_adapters((shared_mount, dave_mount, dave_ort_mount))
    assert ("global_lm", dave_mount.sha256) in onnx_runner._fixed_slot_cache
    assert len(fake_ort_mgr.loaded) == 1
    # dave 从未挂载激活，驱逐后必须从 _fixed_slot_cache 与 _lora_manager 彻底移除。
    onnx_runner.evict_adapter("dave")
    assert ("global_lm", dave_mount.sha256) not in onnx_runner._fixed_slot_cache
    assert len(fake_ort_mgr.loaded) == 0

    # 驱逐 bob 时，因 carol 仍引用相同 (global_lm, sha256) 槽位，缓存必须保留；再驱逐 carol 后才释放。
    onnx_runner.evict_adapter("bob")
    assert np.allclose(slot_runner.updates[-1]["lora_scale"], [0.0])
    assert ("global_lm", slot_mount.sha256) in onnx_runner._fixed_slot_cache
    onnx_runner.evict_adapter("carol")
    assert ("global_lm", slot_mount.sha256) not in onnx_runner._fixed_slot_cache

    onnx_runner.close()
    assert slot_runner.closed is True
    assert all(r.closed for r in fake_runners.values())


# ---------------------------------------------------------------------------
# 5. Streaming Vocoder + UnifiedStreamingPipeline 异步双流与取消排空测试
# ---------------------------------------------------------------------------


def test_vocoder_state_init_and_unified_pipeline_cancellation(tmp_path: Path) -> None:
    """验证声码器 -1 位置缓存初始化、状态传递、快照以及提前关闭生成器时的安全取消。"""
    bundle = _make_fake_bundle(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    observed_positions: list[np.ndarray] = []

    def _codec_handler(feeds, _opts):
        observed_positions.append(np.asarray(feeds["attn_cached_positions_0"]).copy())
        n_frames = int(feeds["audio_code_lengths"][0])
        audio = np.full((1, 2, n_frames * 16), 0.25, dtype=np.float32)
        return {
            "audio": audio,
            "audio_lengths": np.array([n_frames * 16], dtype=np.int32),
            "transformer_offset_out_0": feeds["transformer_offset_0"] + n_frames,
            "attn_offset_out_0": feeds["attn_offset_0"] + n_frames,
            "attn_cached_keys_out_0": feeds["attn_cached_keys_0"] + 1.0,
            "attn_cached_values_out_0": feeds["attn_cached_values_0"] + 1.0,
            "attn_cached_positions_out_0": np.full((1, 8), n_frames, dtype=np.int32),
        }

    fake_codec = FakeOrtRunner(_codec_handler)
    vocoder = MossStreamingVocoder(
        bundle=bundle,
        backend="cpu",
        warmup_chunk_sizes=(1, 2),
        graph_runner=fake_codec,  # type: ignore[arg-type]
    )
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    pipeline.warmup_vocoder()
    # 首次预热解码时，attn_cached_positions_0 必须精确初始化为全 -1！
    assert np.all(observed_positions[0] == -1)

    produced = {"count": 0}

    def _producer(token: CancellationToken):
        for idx in range(20):
            if token.is_cancelled:
                return
            produced["count"] += 1
            yield np.full((4,), idx % 8, dtype=np.int32)

    tel = StreamTelemetry()
    chunks: list[np.ndarray] = []
    with closing(
        pipeline.run_stream(
            frame_producer=_producer,
            chunk_policy=ChunkPolicy(steady_frames=2, first_chunk_frames=1),
            telemetry=tel,
        )
    ) as stream:
        chunks.append(next(stream))
        chunks.append(next(stream))

    assert len(chunks) == 2
    assert chunks[0].shape == (16,)  # 首包 1 帧 × 16 samples
    assert chunks[1].shape == (32,)  # 稳态 2 帧 × 16 samples
    assert produced["count"] < 20  # 提前关闭必须取消生产者！
    assert tel.chunks_emitted == 2

    snap = pipeline.snapshot_vocoder_state()
    assert "attn_cached_positions_0" in snap
    assert int(snap["transformer_offset_0"][0]) >= 1

    pipeline.close()
    assert fake_codec.closed is True


# ---------------------------------------------------------------------------
# 6. Family 协议、VoiceBundle v2 往返、纯 LoRA 音色与参数校验测试
# ---------------------------------------------------------------------------


def test_family_protocol_kwargs_voice_bundle_and_pure_lora_voice(tmp_path: Path) -> None:
    """验证 MossTTSNanoFamily 契约字段、参数归一化、VoiceBundle v2 往返与纯 LoRA 音色自动 continuation。"""
    family = MossTTSNanoFamily()
    assert family.model_name == MOSS_TTS_NANO_ONNX_SPEC.model_name
    assert family.required_backends == MOSS_REQUIRED_BACKENDS
    assert family.supported_adapter_stages == MOSS_SUPPORTED_ADAPTER_STAGES
    assert family.get_hardware_profile().parameter_billion == 0.1
    assert family.get_text_preprocess_config().sentence_delimiters is not None

    norm = family.normalize_synthesize_kwargs(mode=0, seed=42, remove_meaningless_chars=True, steady_chunk_frames=4)
    assert norm == {"mode": "voice_clone", "seed": 42, "remove_meaningless_chars": True, "steady_chunk_frames": 4}
    assert family.normalize_synthesize_kwargs(mode="1")["mode"] == "continuation"

    with pytest.raises(TypeError):
        family.normalize_synthesize_kwargs(mode=True)
    with pytest.raises(TypeError):
        family.normalize_synthesize_kwargs(seed=False)
    with pytest.raises(ValueError):
        family.normalize_synthesize_kwargs(mode="invalid")
    with pytest.raises(ValueError):
        family.normalize_synthesize_kwargs(max_length=0)

    # 构造带伪组件的 MossTTSNanoRuntime（绕过真实模型加载）测试 create_voice / create_default_voice / synthesize。
    bundle = _make_fake_bundle(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    fake_enc_ort = FakeOrtRunner(
        lambda feeds, _opts: {
            "audio_codes": np.array([[[1, 2, 3, 4], [5, 6, 7, 8]]], dtype=np.int32),
            "audio_code_lengths": np.array([2], dtype=np.int32),
        }
    )
    encoder = MossAudioEncoder(bundle=bundle, codec_encode_runner=fake_enc_ort, sp_model=FakeTokenizer())  # type: ignore[arg-type]
    prompt_builder = MossPromptBuilder(bundle=bundle, encoder=encoder)

    runtime = MossTTSNanoRuntime.__new__(MossTTSNanoRuntime)
    runtime.model_name = family.model_name
    runtime.sample_rate = 48000
    runtime.config = MossTTSNanoConfig()
    runtime.prompt_builder = prompt_builder
    runtime.runtime_info = RuntimeInfo(
        model=family.model_name,
        family="MossTTSNanoFamily",
        bundle_loaded=True,
        asset_count=1,
        compat_fingerprint=compute_moss_compat_fingerprint(bundle, None),
    )
    runtime.backend_status = BackendStatus(onnx_backend="cpu", onnx_sessions={"codec_encode": ("CPUExecutionProvider",)})

    # 校验 create_voice + VoiceBundle v2 原子落盘与零拷贝加载往返。
    voice = family.create_voice(
        runtime,
        voice_id="demo_speaker",
        sample_rate=48000,
        audio_data=np.zeros(4800, dtype=np.float32),
        prompt_text="参考文本",
    )
    assert voice.kind == "prompt"
    assert voice.prompt_arrays["prompt_audio_codes"].shape == (2, 4)
    bundle_dir = save_voice_bundle(tmp_path / "voices" / "demo_speaker", voice)
    reloaded = load_voice_bundle(
        bundle_dir,
        expected_model=family.model_name,
        expected_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        include_references=True,
    )
    assert np.array_equal(reloaded.prompt_arrays["prompt_audio_codes"], voice.prompt_arrays["prompt_audio_codes"])
    assert len(reloaded.references) == 1

    default_voice = family.create_default_voice(runtime)
    assert default_voice.prompt_meta["default_mode"] == "continuation"
    assert default_voice.prompt_arrays["prompt_audio_codes"].shape == (0, 4)

    # 验证纯 LoRA 音色（kind='lora'，无参考音频码本）自动走 continuation 并透传适配器。
    captured: dict[str, Any] = {}

    def _fake_stream(**kwargs):
        captured.update(kwargs)
        yield np.zeros(32, dtype=np.float32)

    runtime.synthesize_stream = _fake_stream  # type: ignore[method-assign]
    lora_file = tmp_path / "speaker.lora.gguf"
    lora_file.write_bytes(b"LORA")
    lora_voice = VoiceProfile(
        voice_id="lora_only",
        model=family.model_name,
        kind="lora",
        sample_rate=48000,
        adapters=(
            MountedAdapter(
                adapter_id="lora_only:global_lm",
                stage_id="global_lm",
                format="gguf_lora",
                path=lora_file,
                sha256=hashlib.sha256(b"LORA").hexdigest(),
                scale=1.0,
            ),
        ),
    )
    out = list(family.synthesize(runtime, text="你好世界", voice=lora_voice))
    assert len(out) == 1
    assert captured["mode"] == "continuation"
    assert len(captured["adapters"]) == 1

    # 非法 stage_id 必须提前拒绝。
    bad_adapter = MountedAdapter(
        adapter_id="x:bad",
        stage_id="locdit",
        format="gguf_lora",
        path=lora_file,
        sha256=hashlib.sha256(b"LORA").hexdigest(),
    )
    with pytest.raises(ValueError, match="不支持适配器阶段"):
        list(family.synthesize(runtime, text="你好", voice=default_voice, adapters=(bad_adapter,)))


# ---------------------------------------------------------------------------
# 7. AST 工程纪律自检（零 torch、公开文档齐全、if 嵌套深度 <= 2）
# ---------------------------------------------------------------------------


def _max_if_nesting(node: ast.AST, depth: int = 0) -> int:
    """递归计算单个函数体内最深的 if 语句嵌套层数（将 elif 视为同层链）。"""
    best = depth
    for child in ast.iter_child_nodes(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if isinstance(child, ast.If):
            cur = depth + 1
            best = max(best, cur)
            for stmt in child.body:
                best = max(best, _max_if_nesting(stmt, cur))
            # elif 链属于同一层级分支，不累加嵌套深度。
            if len(child.orelse) == 1 and isinstance(child.orelse[0], ast.If):
                best = max(best, _max_if_nesting(child.orelse[0], depth))
            else:
                for stmt in child.orelse:
                    best = max(best, _max_if_nesting(stmt, cur))
        else:
            best = max(best, _max_if_nesting(child, depth))
    return best


def test_moss_family_ast_hygiene() -> None:
    """校验 MOSS 家族全部源码满足零 torch、公开符号中文文档齐全与 if 嵌套 <= 2 纪律。"""
    moss_dir = Path(__file__).resolve().parents[1] / "streamvox" / "families" / "moss_tts_nano"
    missing_docs: list[str] = []
    deep_ifs: list[str] = []

    for py_file in sorted(moss_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not node.name.startswith("_") and not ast.get_docstring(node):
                    missing_docs.append(f"{py_file.name}:{node.name}")
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                depth = _max_if_nesting(node)
                if depth > 2:
                    deep_ifs.append(f"{py_file.name}:{node.name}(depth={depth})")

    assert not missing_docs, f"公开符号缺少 Docstring：{missing_docs}"
    assert not deep_ifs, f"存在超过 2 层的 if 嵌套：{deep_ifs}"


def test_runtime_multi_segment_telemetry_and_shutdown_idempotency(tmp_path: Path) -> None:
    """验证 MossTTSNanoRuntime 多段流式合成的 Telemetry 汇总、PrefixCache 复用与幂等逆序关闭。"""
    bundle = _make_fake_bundle(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    assets = _make_fake_gguf_assets(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    encoder = MossAudioEncoder(bundle=bundle, codec_encode_runner=None, sp_model=FakeTokenizer())
    builder = MossPromptBuilder(bundle=bundle, encoder=encoder)

    global_model = FakeLlamaModel(hidden_size=8, stop_after_frames=2)
    local_model = FakeLlamaModel(hidden_size=8, stop_after_frames=2)
    per_seg_pos0 = {"count": 0}

    def _local_transform(vec: np.ndarray, step_idx: int, adapter_count: int) -> np.ndarray:
        _ = step_idx, adapter_count
        out = vec.copy()
        if local_model.contexts[-1].decode_calls[-1]["positions"][0] == 0:
            per_seg_pos0["count"] += 1
            # 每 3 次 pos0（2 帧继续 + 1 帧停止）结束一个分段。
            should_go = (per_seg_pos0["count"] % 3) != 0
            out[0] = 5.0 if should_go else -5.0
            out[1] = -5.0 if should_go else 5.0
        else:
            out[0] = 3.0
        return out

    local_model.transform_hidden = _local_transform  # type: ignore[method-assign]
    gguf_runner = MossGgufRunner(
        model_name="moss-tts-nano-onnx",
        bundle=bundle,
        gguf_assets=assets,
        config=MossTTSNanoConfig(),
        llama_target=ExecutionTarget(family="llama", mode="cpu"),
        precision=PrecisionPolicy.LOSSLESS,
        thread_partition=resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False),
        global_model=global_model,
        local_model=local_model,
        llama_resolution=LlamaBackendResolution("cpu", None, (), "test"),
    )

    def _codec_handler(feeds, _opts):
        n_frames = int(feeds["audio_code_lengths"][0])
        return {
            "audio": np.full((1, 2, n_frames * 16), 0.1, dtype=np.float32),
            "audio_lengths": np.array([n_frames * 16], dtype=np.int32),
            "transformer_offset_out_0": feeds["transformer_offset_0"] + n_frames,
            "attn_offset_out_0": feeds["attn_offset_0"] + n_frames,
            "attn_cached_keys_out_0": feeds["attn_cached_keys_0"],
            "attn_cached_values_out_0": feeds["attn_cached_values_0"],
            "attn_cached_positions_out_0": np.full((1, 8), n_frames, dtype=np.int32),
        }

    fake_codec = FakeOrtRunner(_codec_handler)
    vocoder = MossStreamingVocoder(
        bundle=bundle,
        backend="cpu",
        warmup_chunk_sizes=(1, 2),
        graph_runner=fake_codec,  # type: ignore[arg-type]
    )
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)

    runtime = MossTTSNanoRuntime.__new__(MossTTSNanoRuntime)
    runtime.model_name = "moss-tts-nano-onnx"
    runtime.sample_rate = 48000
    runtime.config = MossTTSNanoConfig(first_chunk_frames=1, steady_chunk_frames=2)
    runtime.text_preprocess_config = MossTTSNanoFamily().get_text_preprocess_config()
    runtime.prompt_builder = builder
    runtime.runner = gguf_runner
    runtime.vocoder = vocoder
    runtime.pipeline = pipeline
    runtime.execution_mode = "gguf"
    runtime._request_lock = __import__("threading").Lock()
    runtime._active_token = None
    runtime._warmed_up = False
    runtime._closed = False
    runtime.backend_status = BackendStatus(
        llama_backend="cpu",
        onnx_backend="cpu",
        onnx_sessions={"codec_decode_step": ("CPUExecutionProvider",)},
    )
    runtime.runtime_info = RuntimeInfo(
        model="moss-tts-nano-onnx",
        family="MossTTSNanoFamily",
        bundle_loaded=True,
        asset_count=1,
        compat_fingerprint=compute_moss_compat_fingerprint(bundle, assets),
    )

    runtime.warmup_for_init()
    assert runtime._warmed_up is True
    assert runtime.backend_status.to_public_dict()["llama"] == "cpu"

    per_seg_pos0["count"] = 0
    tel = StreamTelemetry()
    opts = MossGenerationOptions(
        max_new_frames=6,
        do_sample=False,
        text_temperature=1.0,
        audio_temperature=0.8,
        audio_top_p=0.95,
        audio_top_k=8,
        audio_repetition_penalty=1.2,
        seed=42,
    )
    ref_codes = np.array([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=np.int32)
    stream = runtime.synthesize_stream(
        text="第一段很长的测试句子。第二段同样很长的测试句子。",
        mode="voice_clone",
        prompt_audio_codes=ref_codes,
        options=opts,
        max_length=12,
        min_length=2,
        telemetry=tel,
    )
    first = next(stream)
    assert tel.first_chunk_ms >= tel.prefill_ms > 0
    first_prefill = tel.prefill_ms
    chunks = [first, *stream]
    assert tel.prefill_ms >= first_prefill
    assert len(chunks) >= 2
    assert tel.frames_generated == 4  # 2 段 × 2 帧
    assert tel.prefix_cache_hit is True  # 第 2 段命中第 1 段的 voice_clone 前缀缓存！
    assert tel.first_chunk_ms > 0.0
    assert tel.total_ms >= tel.first_chunk_ms
    assert tel.audio_seconds > 0.0

    # 回归：活动流式请求期间，外部 LoRA 热切与驱逐必须被拒绝，且当前请求的适配器集合保持不变。
    per_seg_pos0["count"] = 0
    active_stream = runtime.synthesize_stream(
        text="第一段很长的测试句子。",
        mode="voice_clone",
        prompt_audio_codes=ref_codes,
        options=opts,
        max_length=12,
        min_length=2,
    )
    next(active_stream)
    mounts_before = gguf_runner.active_adapter_ids
    intruder = MountedAdapter(
        adapter_id="speakerB:global_lm",
        stage_id="global_lm",
        path=tmp_path / "speakerB.gguf",
        sha256="b" * 64,
        format="gguf_lora",
        scale=1.0,
    )
    with pytest.raises(RuntimeError, match="禁止中途切换 LoRA"):
        runtime.mount_adapters([intruder])
    with pytest.raises(RuntimeError, match="禁止中途预热 LoRA"):
        runtime.preload_adapters([intruder])
    with pytest.raises(RuntimeError, match="禁止中途驱逐 LoRA"):
        runtime.evict_adapter("speakerB")
    assert gguf_runner.active_adapter_ids == mounts_before

    # 回归：活动流式请求期间调用 shutdown() 必须发送取消信号并拒绝释放，绝不提前关闭原生句柄。
    active_token = runtime._active_token
    assert active_token is not None and active_token.is_cancelled is False
    with pytest.raises(RuntimeError, match="仍有活动合成请求"):
        runtime.shutdown()
    assert active_token.is_cancelled is True
    assert runtime._closed is False
    assert fake_codec.closed is False
    assert global_model.closed is False
    assert local_model.closed is False

    active_stream.close()
    # 请求结束释放锁后，空挂载热切应恢复可用。
    runtime.mount_adapters([])

    runtime.shutdown()
    runtime.shutdown()
    assert fake_codec.closed is True
    assert global_model.closed is True
    assert local_model.closed is True
    with pytest.raises(RuntimeError, match="已关闭"):
        list(
            runtime.synthesize_stream(
                text="关闭后调用",
                mode="continuation",
                prompt_audio_codes=None,
                options=opts,
                max_length=20,
                min_length=2,
            )
        )


def test_vocoder_metadata_dtype_nbytes_and_encoder_thread_safety(tmp_path: Path) -> None:
    """验证声码器真实 dtype/nbytes 解析、0xFF 仅限有符号整型校验，以及编码器锁保护。"""
    import inspect
    import threading
    import time

    from streamvox.families.moss_tts_nano.vocoder import _parse_codec_state_entries, _resolve_memset_fill_byte

    # 1. 确认已移除未调度的 static_graph_path 僵尸参数。
    assert "static_graph_path" not in inspect.signature(MossStreamingVocoder.__init__).parameters

    # 2. 元数据声明 int64 位置缓存与 float16 KV 缓存时，nbytes 必须严格按真实 itemsize 计算。
    meta_int64 = {
        "streaming_decode": {
            "transformer_offsets": [
                {
                    "input_name": "transformer_offset_0",
                    "output_name": "transformer_offset_out_0",
                    "shape": [1],
                    "dtype": "int64",
                }
            ],
            "attention_caches": [
                {
                    "offset_input_name": "attn_offset_0",
                    "offset_output_name": "attn_offset_out_0",
                    "cached_keys_input_name": "attn_cached_keys_0",
                    "cached_keys_output_name": "attn_cached_keys_out_0",
                    "cached_values_input_name": "attn_cached_values_0",
                    "cached_values_output_name": "attn_cached_values_out_0",
                    "cached_positions_input_name": "attn_cached_positions_0",
                    "cached_positions_output_name": "attn_cached_positions_out_0",
                    "offset_shape": [1],
                    "offset_dtype": "int64",
                    "cache_shape": [1, 2, 8, 4],
                    "cache_dtype": "float16",
                    "positions_shape": [1, 8],
                    "positions_dtype": "int64",
                }
            ],
        }
    }
    entries = {entry.spec.input_name: entry for entry in _parse_codec_state_entries(meta_int64)}
    assert entries["transformer_offset_0"].spec.dtype == np.dtype(np.int64)
    assert entries["transformer_offset_0"].nbytes == 8
    assert entries["attn_offset_0"].spec.dtype == np.dtype(np.int64)
    assert entries["attn_offset_0"].nbytes == 8
    assert entries["attn_cached_keys_0"].spec.dtype == np.dtype(np.float16)
    assert entries["attn_cached_keys_0"].nbytes == 1 * 2 * 8 * 4 * 2
    pos_entry = entries["attn_cached_positions_0"]
    assert pos_entry.spec.dtype == np.dtype(np.int64)
    assert pos_entry.nbytes == 8 * 8
    assert pos_entry.fill_value == -1
    assert _resolve_memset_fill_byte(pos_entry) == 0xFF
    assert _resolve_memset_fill_byte(entries["attn_cached_keys_0"]) == 0

    # 无符号整型与浮点状态绝不允许执行 0xFF(-1) 显存填充。
    for bad_dtype in ("uint32", "float32"):
        bad_meta = {
            "streaming_decode": {
                "transformer_offsets": [],
                "attention_caches": [
                    {
                        "offset_input_name": "o",
                        "offset_output_name": "oo",
                        "cached_keys_input_name": "k",
                        "cached_keys_output_name": "ko",
                        "cached_values_input_name": "v",
                        "cached_values_output_name": "vo",
                        "cached_positions_input_name": "p",
                        "cached_positions_output_name": "po",
                        "offset_shape": [1],
                        "cache_shape": [1, 1, 2, 2],
                        "positions_shape": [1, 2],
                        "positions_dtype": bad_dtype,
                    }
                ],
            }
        }
        bad_pos = [e for e in _parse_codec_state_entries(bad_meta) if e.spec.input_name == "p"][0]
        with pytest.raises(TypeError, match="仅支持对有符号整型"):
            _resolve_memset_fill_byte(bad_pos)

    # 3. 验证 MossAudioEncoder 串行化并发编码调用，且 close() 后阻止后续编码。
    bundle = _make_fake_bundle(tmp_path, n_vq=4, vocab_size=32, hidden=8)
    in_flight = {"active": 0, "max_active": 0}

    def _slow_encode(feeds, _opts):
        _ = feeds
        in_flight["active"] += 1
        in_flight["max_active"] = max(in_flight["max_active"], in_flight["active"])
        time.sleep(0.03)
        in_flight["active"] -= 1
        return {
            "audio_codes": np.zeros((1, 2, 4), dtype=np.int32),
            "audio_code_lengths": np.array([2], dtype=np.int32),
        }

    encoder = MossAudioEncoder(
        bundle=bundle,
        codec_encode_runner=FakeOrtRunner(_slow_encode),  # type: ignore[arg-type]
        sp_model=FakeTokenizer(),
    )
    wave = np.zeros((4800,), dtype=np.float32)
    results: list[tuple[int, int]] = []

    def _worker() -> None:
        codes = encoder.encode_reference_audio_array(wave, 48000)
        results.append(codes.shape)

    t1 = threading.Thread(target=_worker)
    t2 = threading.Thread(target=_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert results == [(2, 4), (2, 4)]
    assert in_flight["max_active"] == 1

    encoder.close()
    with pytest.raises(RuntimeError, match="已关闭"):
        encoder.encode_reference_audio_array(wave, 48000)


def test_temperature_overrides_are_independent_and_checked():
    from streamvox.families.moss_tts_nano.family import MossTTSNanoFamily
    family = MossTTSNanoFamily()
    fields = dict(text_temperature=.55, audio_temperature=.8, audio_repetition_penalty=1.1,
                  audio_top_p=.95, audio_top_k=25)
    assert family.normalize_synthesize_kwargs(**fields) == fields
    for key,value in [("text_temperature", True), ("audio_temperature", -1.), ("audio_top_p", 0.),
                      ("audio_top_k", 0.1), ("audio_repetition_penalty", float("nan"))]:
        with pytest.raises((TypeError, ValueError)):
            family.normalize_synthesize_kwargs(**{key:value})
    assert family.normalize_synthesize_kwargs() == {}
