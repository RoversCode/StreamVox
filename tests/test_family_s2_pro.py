"""验证 S2-Pro (4B) 五层统一重构：tail-aware 首包、拆头、双流声码器、L1/L2 解耦与 LoRA 热切。"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Any, Sequence

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from streamvox.assets.model_bundle import write_local_manifest
from streamvox.assets.voice_bundle import VoiceProfile, load_voice_bundle, save_voice_bundle
from streamvox.backends.device import (
    BackendStatus,
    LlamaBackendResolution,
    OnnxBackendResolution,
    PrecisionPolicy,
    build_execution_plan,
)
from streamvox.backends.llama.runtime import LlamaContextConfig
from streamvox.families.base import RuntimeRequest
from streamvox.families.s2_pro import (
    DECODER_STATE_ARRAY_PREFIX,
    DECODER_TAIL_CODES_KEY,
    IM_END_TOKEN,
    S2Pro4BGGUFFamily,
    S2ProAssets,
    S2ProConfig,
    S2ProRuntime,
    S2ProStreamingVocoder,
    S2_PRO_4B_GGUF_SPEC,
    build_decoder_session_config,
    build_encoder_session_config,
    build_role_prefix_prompt,
    build_system_prefix_prompt,
    build_turn_prompt,
    clamp_n_ctx,
    discover_slow_subset_head,
    load_s2_pro_config,
    preprocess_text,
)
from streamvox.families.s2_pro.tokenizer import InferenceTokenizer
from streamvox.families.s2_pro.vocoder import CodecMetaConfig, StateTensorSpec
from streamvox.pipeline.telemetry import StreamTelemetry
from streamvox.stages.base import MountedAdapter


# ---------------------------------------------------------------------------
# 测试夹具与轻量 Fake（模拟本地 S2-Pro 模型目录与原生运行时，零真实权重依赖）
# ---------------------------------------------------------------------------


def _build_mini_tokenizer(
    target_dir: Path,
    *,
    num_semantic: int = 32,
    extra_config_tokens: list[str] | None = None,
) -> tuple[Path, dict[str, int]]:
    """生成可供真实 ``tokenizers.Tokenizer`` 加载的迷你 S2-Pro 分词器。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    vocab: dict[str, int] = {
        "<unk>": 0,
        "system": 1,
        "user": 2,
        "assistant": 3,
        "convert": 4,
        "the": 5,
        "provided": 6,
        "text": 7,
        "to": 8,
        "speech": 9,
        "reference": 10,
        "following:": 11,
        "Text:": 12,
        "Speech:": 13,
        "hello": 14,
        "world": 15,
        "test": 16,
        "voice": 17,
        "\n": 18,
        "[laugh]": 19,
        "<|im_start|>": 20,
        "<|im_end|>": 21,
        "<|voice|>": 22,
        "<|speaker:0|>": 23,
        "<|speaker:1|>": 24,
        "<|speaker:2|>": 25,
        "<|speaker:3|>": 26,
        "<|speaker:4|>": 27,
        "<|speaker:5|>": 28,
        "<|endoftext|>": 29,
        **{f"<|pad_{i}|>": i for i in range(30, 40)},
    }
    sem_start = 40
    for idx in range(num_semantic):
        vocab[f"<|semantic:{idx}|>"] = sem_start + idx

    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    tok.add_special_tokens(
        [
            "<|im_start|>",
            "<|im_end|>",
            "<|voice|>",
            "<|endoftext|>",
            "<|speaker:0|>",
            "<|speaker:1|>",
            "<|speaker:2|>",
            "<|speaker:3|>",
            "<|speaker:4|>",
            "<|speaker:5|>",
            *[f"<|semantic:{idx}|>" for idx in range(num_semantic)],
        ]
    )
    tok_json = target_dir / "tokenizer.json"
    tok.save(str(tok_json))

    config_payload = {
        "eos_token": "<|im_end|>",
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<|voice|>", *(extra_config_tokens or [])],
    }
    (target_dir / "tokenizer_config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return target_dir, {
        "im_end_id": 21,
        "semantic_begin_id": sem_start,
        "semantic_end_id": sem_start + num_semantic - 1,
        "vocab_size": sem_start + num_semantic,
    }


def _create_fake_s2pro_bundle(
    tmp_path: Path,
    *,
    num_codebooks: int = 10,
    codebook_size: int = 32,
    hidden_dim: int = 16,
    frame_length: int = 16,
    stream_code_frames: int = 21,
    with_subset_head: bool = False,
) -> tuple[Path, dict[str, int]]:
    """构建符合 ModelBundle v2 契约的迷你 S2-Pro 目录，供单元测试直接驱动完整初始化。"""
    bundle_root = tmp_path / "s2-pro-4b-gguf"
    ckpt = bundle_root / "ckpt"
    emb_dir = ckpt / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    _tok_dir, tok_meta = _build_mini_tokenizer(ckpt / "tokenizer", num_semantic=codebook_size)
    vocab_size = tok_meta["vocab_size"]

    rng = np.random.default_rng(7)
    np.save(emb_dir / "text_embeddings.npy", rng.standard_normal((vocab_size, hidden_dim)).astype(np.float32))
    np.save(
        emb_dir / "codebook_embeddings.npy",
        rng.standard_normal((num_codebooks * codebook_size, hidden_dim)).astype(np.float32),
    )
    np.save(emb_dir / "fast_embeddings.npy", rng.standard_normal((codebook_size, hidden_dim)).astype(np.float32))

    codec_meta = {
        "sample_rate": 44100,
        "frame_length": frame_length,
        "hop_length": 4,
        "num_codebooks": num_codebooks,
        "stream_code_frames": stream_code_frames,
        "decode_state_specs": [
            {"name": "conv_state_0", "shape": [1, 4, 2], "dtype": "float32"},
            {"name": "cache_pos", "shape": [1], "dtype": "int64"},
        ],
    }
    (ckpt / "codec_true_streaming_meta.json").write_text(json.dumps(codec_meta), encoding="utf-8")

    # 占位二进制文件（测试中通过 monkeypatch 注入假原生引擎，不执行真实 GGUF/ONNX 读取）。
    for filename in ("slow_hf_q8_0.gguf", "fast_hf_q8_0.gguf", "codec_encode.onnx", "codec_decode_stream.onnx"):
        (ckpt / filename).write_bytes(b"fake-model-payload-" + filename.encode("ascii"))

    if with_subset_head:
        (ckpt / "slow_hf_q8_0_subset_head.gguf").write_bytes(b"fake-subset-head-gguf")
        row_indices = [
            tok_meta["im_end_id"],
            *range(tok_meta["semantic_begin_id"], tok_meta["semantic_end_id"] + 1),
        ]
        (ckpt / "slow_hf_q8_0_subset_head_map.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "target": "s2_pro_slow",
                    "orig_vocab_size": vocab_size,
                    "subset_vocab_size": len(row_indices),
                    "row_indices": row_indices,
                }
            ),
            encoding="utf-8",
        )

    all_assets = [path for path in ckpt.rglob("*") if path.is_file()]
    write_local_manifest(
        model=S2_PRO_4B_GGUF_SPEC.model_name,
        root_dir=bundle_root,
        asset_paths=all_assets,
        adapter="S2Pro4BGGUFFamily",
    )
    return bundle_root, tok_meta


class FakeLlamaContext:
    """模拟统一 ``backends/llama/runtime.py`` 的 ``LlamaContext``，精确记录调用轨迹。"""

    def __init__(
        self,
        model: "FakeLlamaModel",
        config: LlamaContextConfig,
        *,
        event_log: list[str],
    ) -> None:
        self.model = model
        self.config = config
        self._event_log = event_log
        self.decode_calls: list[dict[str, Any]] = []
        self.memory_ops: list[tuple[Any, ...]] = []
        self.active_adapters: tuple[tuple[Any, float], ...] = ()
        self.seq_states: dict[int, bytearray] = {}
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
        self.decode_calls.append(
            {
                "shape": tuple(embeddings.shape),
                "positions": np.asarray(positions).tolist(),
                "seq_ids": np.asarray(seq_ids).tolist(),
                "logits_indices": logits_indices,
                "extract_logits": extract_logits,
                "extract_embeddings": extract_embeddings,
                "logit_slice": logit_slice,
                "active_adapters": tuple((h.key.adapter_id, s) for h, s in self.active_adapters),
            }
        )
        indices = tuple(logits_indices or ())
        if not indices:
            return None, None

        selected = np.asarray(embeddings[list(indices)], dtype=np.float32)
        hidden = selected.copy() if extract_embeddings else None
        logits = None
        if extract_logits:
            width = self.model.vocab_size if logit_slice is None else int(logit_slice[1])
            start = 0 if logit_slice is None else int(logit_slice[0])
            logits = self.model.next_logits(width=width, slice_start=start, batch_size=len(indices))
            self._step_counter += 1
        return logits, hidden

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        self.memory_ops.append(("clear_memory", clear_data))

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        self.memory_ops.append(("seq_rm", seq_id, p0, p1))

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.memory_ops.append(("seq_cp", src_seq_id, dst_seq_id, p0, p1))

    def export_seq_state(self, seq_id: int) -> bytearray:
        tag = f"{self.model.role}:seq={seq_id}:adapters={len(self.active_adapters)}".encode("ascii")
        self.memory_ops.append(("export_seq_state", seq_id))
        return bytearray(tag)

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        self.memory_ops.append(("import_seq_state", seq_id, len(data)))
        self.seq_states[seq_id] = bytearray(data)
        return len(data)

    def set_adapters(self, adapters: Sequence[tuple[Any, float]]) -> None:
        self.active_adapters = tuple(adapters)
        self._event_log.append(f"{self.model.role}:set_adapters:{[(h.key.adapter_id, s) for h, s in adapters]}")

    def clear_adapters(self) -> None:
        self.active_adapters = ()
        self._event_log.append(f"{self.model.role}:clear_adapters")

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._event_log.append(f"{self.model.role}_ctx:close")


class FakeLlamaModel:
    """模拟 ``LlamaModel``，支持脚本化 Slow/Fast 确定性输出序列。"""

    def __init__(
        self,
        path: Path,
        *,
        backend: str,
        device_id: int = 0,
        n_gpu_layers: int = -1,
        role: str,
        vocab_size: int,
        n_embd: int,
        n_layer: int,
        scripted_tokens: list[int] | None = None,
        event_log: list[str],
    ) -> None:
        self.path = Path(path)
        self.backend = backend
        self.device_id = device_id
        self.n_gpu_layers = n_gpu_layers
        self.role = role
        self.vocab_size = vocab_size
        self.n_embd = n_embd
        self.n_embd_inp = n_embd
        self.n_embd_out = n_embd
        self.n_layer = n_layer
        self.is_recurrent = False
        self.handle = 1001 if role == "slow" else 2002
        self._scripted_tokens = list(scripted_tokens or [])
        self._script_pos = 0
        self._event_log = event_log
        self.contexts: list[FakeLlamaContext] = []
        self.closed = False

    def reset_script(self, scripted_tokens: list[int]) -> None:
        """重新指定下一次请求将生成的目标 token 序列。"""
        self._scripted_tokens = list(scripted_tokens)
        self._script_pos = 0

    def next_logits(self, *, width: int, slice_start: int, batch_size: int) -> np.ndarray:
        """构造高置信度 logits，确保确定性选中脚本化 token。"""
        logits = np.full((batch_size, width), -20.0, dtype=np.float32)
        if self._scripted_tokens:
            idx = min(self._script_pos, len(self._scripted_tokens) - 1)
            target_global = self._scripted_tokens[idx]
            self._script_pos += 1
            local = target_global - slice_start
            if 0 <= local < width:
                logits[:, local] = 20.0
            else:
                logits[:, 0] = 20.0
        else:
            logits[:, 1 % width] = 20.0
        return logits

    def create_context(self, config: LlamaContextConfig) -> FakeLlamaContext:
        ctx = FakeLlamaContext(self, config, event_log=self._event_log)
        self.contexts.append(ctx)
        return ctx

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.handle = 0
        self._event_log.append(f"{self.role}_model:close")


class FakeAdapterHandle:
    """模拟原生 ``GgufAdapterHandle``。"""

    def __init__(self, key: Any, path: Path) -> None:
        self.key = key
        self.path = Path(path)
        self.size_bytes = 128
        self.handle = abs(hash((key.stage_id, key.adapter_id, key.sha256))) or 1
        self.closed = False

    def close(self) -> None:
        self.closed = True


class FakeGgufAdapterPool:
    """模拟 ``GgufAdapterPool``，追踪加载、驱逐与关闭顺序。"""

    def __init__(self, model: FakeLlamaModel, *, event_log: list[str]) -> None:
        self.model = model
        self._event_log = event_log
        self.entries: dict[Any, FakeAdapterHandle] = {}

    def get_or_load(self, key: Any, path: Path) -> FakeAdapterHandle:
        existing = self.entries.get(key)
        if existing is not None:
            return existing
        handle = FakeAdapterHandle(key, path)
        self.entries[key] = handle
        self._event_log.append(f"{self.model.role}_pool:load:{key.adapter_id}")
        return handle

    def evict(self, key: Any) -> bool:
        entry = self.entries.pop(key, None)
        if entry is None:
            return False
        entry.close()
        self._event_log.append(f"{self.model.role}_pool:evict:{key.adapter_id}")
        return True

    def clear(self) -> None:
        for entry in self.entries.values():
            entry.close()
        self.entries.clear()
        self._event_log.append(f"{self.model.role}_pool:clear")


class FakeCodecEncoder:
    """模拟确定性 ``S2ProCodecEncoder``，按输入采样点数确定性输出码本。"""

    def __init__(
        self,
        model_path: Path,
        meta: CodecMetaConfig,
        *,
        backend: str,
        device_id: int = 0,
        precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
        event_log: list[str],
    ) -> None:
        self.meta = meta
        self.session_config = build_encoder_session_config(
            backend=backend,  # type: ignore[arg-type]
            device_id=device_id,
            precision=precision,
        )
        self.providers = ("CPUExecutionProvider",) if backend == "cpu" else ("CUDAExecutionProvider",)
        self._event_log = event_log
        self.closed = False

    def encode_audio(self, audio: np.ndarray, audio_lengths: np.ndarray | None = None) -> np.ndarray:
        _ = audio_lengths
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        frames = max(1, (arr.size + self.meta.frame_length - 1) // self.meta.frame_length)
        codes = np.arange(self.meta.num_codebooks * frames, dtype=np.int64).reshape(1, self.meta.num_codebooks, frames)
        return codes % 16

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._event_log.append("codec_encoder:close")


class FakeStreamingVocoder:
    """模拟 ``S2ProStreamingVocoder``，真实执行 21 帧拼接与尾帧裁样并记录每个解码窗口。"""

    def __init__(
        self,
        model_path: Path,
        meta: CodecMetaConfig,
        *,
        backend: str,
        device_id: int = 0,
        precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
        stream: Any = None,
        event_log: list[str],
    ) -> None:
        self.meta = meta
        self.sample_rate = meta.sample_rate
        self.frame_length = meta.frame_length
        self.num_codebooks = meta.num_codebooks
        self.stream_code_frames = meta.stream_code_frames
        self.session_config = build_decoder_session_config(
            backend=backend,  # type: ignore[arg-type]
            device_id=device_id,
            precision=precision,
            cuda_stream_ptr=None if stream is None else stream.address,
        )
        self.providers = ("CPUExecutionProvider",) if backend == "cpu" else ("CUDAExecutionProvider",)
        self._event_log = event_log
        self._pending = np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
        self._discard = 0
        self._pos = 0
        self.decoded_windows: list[tuple[np.ndarray, int]] = []
        self.decode_chunk_calls: list[tuple[tuple[int, ...], int, bool]] = []
        self.closed = False
        self.warmed_up = False

    def warmup(self) -> None:
        self.warmed_up = True
        self._event_log.append("vocoder:warmup")

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        self._pos = 0
        tail = None
        if initial_state:
            tail = initial_state.get(DECODER_TAIL_CODES_KEY)
            if "cache_pos" in initial_state:
                self._pos = int(np.asarray(initial_state["cache_pos"]).reshape(-1)[0])
        if tail is not None and tail.size > 0:
            arr = np.asarray(tail, dtype=np.int64)
            if arr.ndim == 2:
                arr = arr[None, ...]
            self._pending = arr.copy()
            self._discard = int(arr.shape[-1])
        else:
            self._pending = np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
            self._discard = 0

    def _run_window(self, window: np.ndarray, valid_frames: int) -> np.ndarray:
        self.decoded_windows.append((window.copy(), valid_frames))
        self._pos += valid_frames
        # 将每帧第 0 码本写入输出波形，便于断言输出采样点与输入帧逐帧对应。
        parts = [np.full((self.frame_length,), float(window[0, 0, i]) / 100.0, dtype=np.float32) for i in range(valid_frames)]
        return np.concatenate(parts, axis=0) if parts else np.empty((0,), dtype=np.float32)

    def decode_chunk(self, codes_or_latent: np.ndarray, *, frame_offset: int, is_final: bool = False) -> np.ndarray:
        arr = np.asarray(codes_or_latent, dtype=np.int64)
        self.decode_chunk_calls.append((tuple(arr.shape), frame_offset, is_final))
        incoming = arr.T[None, ...] if arr.ndim == 2 else arr
        if incoming.shape[-1] > 0:
            self._pending = np.concatenate((self._pending, incoming), axis=-1) if self._pending.shape[-1] else incoming

        outputs: list[np.ndarray] = []
        while self._pending.shape[-1] >= self.stream_code_frames:
            win = self._pending[..., : self.stream_code_frames]
            self._pending = self._pending[..., self.stream_code_frames :]
            pcm = self._run_window(win, self.stream_code_frames)
            if self._discard > 0:
                drop = min(self._discard, self.stream_code_frames)
                self._discard -= drop
                pcm = pcm[drop * self.frame_length :]
            if pcm.size > 0:
                outputs.append(pcm)

        if is_final and self._pending.shape[-1] > 0:
            rem = int(self._pending.shape[-1])
            pcm = self._run_window(self._pending, rem)
            if self._discard > 0:
                drop = min(self._discard, rem)
                self._discard -= drop
                pcm = pcm[drop * self.frame_length :]
            self._pending = np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
            self._discard = 0
            if pcm.size > 0:
                outputs.append(pcm)
        return np.concatenate(outputs, axis=0) if outputs else np.empty((0,), dtype=np.float32)

    def snapshot_state(self) -> dict[str, np.ndarray]:
        return {
            "conv_state_0": np.full((1, 4, 2), float(self._pos), dtype=np.float32),
            "cache_pos": np.asarray([self._pos], dtype=np.int64),
        }

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._event_log.append("vocoder:close")


class FakeCudaStream:
    """模拟 ``CudaStream`` 以验证契约 §6 中 CUDA 流最后释放的顺序。"""

    def __init__(self, device_id: int = 0, *, event_log: list[str]) -> None:
        self.device_id = device_id
        self.address = 0xCAFEBABE
        self._event_log = event_log
        self.closed = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._event_log.append("cuda_stream:close")


def _patch_s2pro_backends(
    monkeypatch: pytest.MonkeyPatch,
    *,
    tok_meta: dict[str, int],
    slow_script: list[int],
    onnx_backend: str = "cpu",
    llama_backend: str = "cpu",
    hidden_dim: int = 16,
    codebook_size: int = 32,
) -> dict[str, Any]:
    """注入全套 Fake 后端并返回追踪容器，便于对每次底层调用做白盒断言。"""
    import streamvox.families.s2_pro.runtime as s2_runtime_mod

    event_log: list[str] = []
    created: dict[str, Any] = {"event_log": event_log, "models": [], "pools": []}

    monkeypatch.setattr(
        s2_runtime_mod,
        "select_llama_backend",
        lambda **kwargs: LlamaBackendResolution(
            backend=llama_backend,  # type: ignore[arg-type]
            gpu_index=0 if llama_backend != "cpu" else None,
            packaged_backends=(llama_backend,) if llama_backend != "cpu" else (),
            reason="unit-test",
        ),
    )
    monkeypatch.setattr(
        s2_runtime_mod,
        "select_onnx_backend",
        lambda **kwargs: OnnxBackendResolution(
            backend=onnx_backend,  # type: ignore[arg-type]
            device_index=0 if onnx_backend != "cpu" else None,
            reason="unit-test",
        ),
    )

    def _make_model(path: Path, **kwargs: Any) -> FakeLlamaModel:
        is_slow = "slow" in Path(path).name
        if is_slow:
            vocab = (
                (tok_meta["semantic_end_id"] - tok_meta["semantic_begin_id"] + 2)
                if "subset_head" in Path(path).name
                else tok_meta["vocab_size"]
            )
            model = FakeLlamaModel(
                path,
                backend=kwargs["backend"],
                device_id=kwargs.get("device_id", 0),
                n_gpu_layers=kwargs.get("n_gpu_layers", 0),
                role="slow",
                vocab_size=vocab,
                n_embd=hidden_dim,
                n_layer=36,
                scripted_tokens=slow_script,
                event_log=event_log,
            )
            created["slow_model"] = model
        else:
            model = FakeLlamaModel(
                path,
                backend=kwargs["backend"],
                device_id=kwargs.get("device_id", 0),
                n_gpu_layers=kwargs.get("n_gpu_layers", 0),
                role="fast",
                vocab_size=codebook_size,
                n_embd=hidden_dim,
                n_layer=4,
                scripted_tokens=[3],
                event_log=event_log,
            )
            created["fast_model"] = model
        created["models"].append(model)
        return model

    def _make_pool(model: FakeLlamaModel, **kwargs: Any) -> FakeGgufAdapterPool:
        _ = kwargs
        pool = FakeGgufAdapterPool(model, event_log=event_log)
        created[f"{model.role}_pool"] = pool
        created["pools"].append(pool)
        return pool

    monkeypatch.setattr(s2_runtime_mod, "LlamaModel", _make_model)
    monkeypatch.setattr(s2_runtime_mod, "GgufAdapterPool", _make_pool)
    monkeypatch.setattr(
        s2_runtime_mod,
        "S2ProCodecEncoder",
        lambda path, meta, **kw: FakeCodecEncoder(path, meta, event_log=event_log, **kw),
    )
    monkeypatch.setattr(
        s2_runtime_mod,
        "S2ProStreamingVocoder",
        lambda path, meta, **kw: FakeStreamingVocoder(path, meta, event_log=event_log, **kw),
    )
    monkeypatch.setattr(
        s2_runtime_mod,
        "CudaStream",
        lambda device_id=0: FakeCudaStream(device_id=device_id, event_log=event_log),
    )
    return created


# ---------------------------------------------------------------------------
# 1. Spec、配置与家族协议测试
# ---------------------------------------------------------------------------


def test_config_yaml_and_family_metadata() -> None:
    """验证 S2-Pro YAML 正确迁移到 families/config/ 并去除了 spawn 与错误 fp16 默认值。"""
    cfg = load_s2_pro_config()
    assert cfg.sample_rate == 44100
    assert cfg.slow_n_batch == 2048
    assert cfg.fast_n_batch == 2
    assert cfg.codec_decode_filename == "codec_decode_stream.onnx"
    assert cfg.codec_stream_code_frames == 21
    assert clamp_n_ctx(cfg, 1024) == cfg.min_n_ctx
    assert clamp_n_ctx(cfg, 999999) == cfg.max_n_ctx

    family = S2Pro4BGGUFFamily()
    assert family.model_name == "s2-pro-4b-gguf"
    assert family.required_backends == ("llama", "onnx")
    assert family.supported_adapter_stages == ("slow", "fast")
    assert family.get_hardware_profile().parameter_billion == 4.5
    assert family.create_default_voice(None) is None  # type: ignore[arg-type]


def test_normalize_synthesize_kwargs_validation() -> None:
    """验证参数归一化过滤无关字段并拒绝布尔/NaN/越界值。"""
    family = S2Pro4BGGUFFamily()
    normalized = family.normalize_synthesize_kwargs(
        max_length=320,
        min_length=20,
        remove_meaningless_chars=True,
        temperature=0.7,
        top_p=0.85,
        top_k=25,
        seed=123,
        ignored_key="drop-me",
    )
    assert normalized == {
        "max_length": 320,
        "min_length": 20,
        "remove_meaningless_chars": True,
        "temperature": 0.7,
        "top_p": 0.85,
        "top_k": 25,
        "seed": 123,
    }

    with pytest.raises(ValueError, match="max_length"):
        family.normalize_synthesize_kwargs(max_length=True)
    with pytest.raises(ValueError, match="top_p"):
        family.normalize_synthesize_kwargs(top_p=1.5)
    with pytest.raises(ValueError, match="temperature"):
        family.normalize_synthesize_kwargs(temperature=float("nan"))
    with pytest.raises(ValueError, match="remove_meaningless_chars"):
        family.normalize_synthesize_kwargs(remove_meaningless_chars="yes")


# ---------------------------------------------------------------------------
# 2. Assets 单帧原地累加快路径与 subset_head 自动探测
# ---------------------------------------------------------------------------


def test_assets_step_fast_path_matches_sequence_embeddings(tmp_path: Path) -> None:
    """验证单帧 T=1 原地累加快路径与序列批量嵌入计算结果逐位一致。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    assets = S2ProAssets(bundle_root / "ckpt", num_codebooks=10)

    sem_token = tok_meta["semantic_begin_id"] + 5
    codes = np.arange(10, dtype=np.int64)
    values = np.zeros((11, 1), dtype=np.int64)
    values[0, 0] = sem_token
    values[1:, 0] = codes

    seq_emb = assets.build_sequence_embeddings(
        values,
        semantic_begin_id=tok_meta["semantic_begin_id"],
        semantic_end_id=tok_meta["semantic_end_id"],
    )
    reusable_buf = np.empty((1, assets.text_embedding_dim), dtype=np.float32)
    step_emb = assets.build_step_embedding(
        sem_token,
        codes,
        semantic_begin_id=tok_meta["semantic_begin_id"],
        semantic_end_id=tok_meta["semantic_end_id"],
        out=reusable_buf,
    )
    assert step_emb is reusable_buf
    np.testing.assert_allclose(step_emb, seq_emb, rtol=1e-6, atol=1e-6)

    # 非语义控制 token 不应叠加声学码本，也不应除以 sqrt(11)。
    ctrl_values = np.zeros((11, 1), dtype=np.int64)
    ctrl_values[0, 0] = tok_meta["im_end_id"]
    ctrl_seq = assets.build_sequence_embeddings(
        ctrl_values,
        semantic_begin_id=tok_meta["semantic_begin_id"],
        semantic_end_id=tok_meta["semantic_end_id"],
    )
    ctrl_step = assets.build_step_embedding(
        tok_meta["im_end_id"],
        codes,
        semantic_begin_id=tok_meta["semantic_begin_id"],
        semantic_end_id=tok_meta["semantic_end_id"],
    )
    np.testing.assert_array_equal(ctrl_step, ctrl_seq)


def test_discover_slow_subset_head_detection_and_fallback(tmp_path: Path) -> None:
    """验证自动探测 *_subset_head.gguf 及缺失映射时的安全回退。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path, with_subset_head=True)
    ckpt = bundle_root / "ckpt"

    variant = discover_slow_subset_head(
        ckpt_root=ckpt,
        slow_filename="slow_hf_q8_0.gguf",
        im_end_id=tok_meta["im_end_id"],
    )
    assert variant is not None
    assert variant.gguf_path.name == "slow_hf_q8_0_subset_head.gguf"
    assert variant.im_end_subset_index == 0
    assert int(variant.row_indices[0]) == tok_meta["im_end_id"]
    assert int(variant.row_indices[1]) == tok_meta["semantic_begin_id"]

    # 移除映射文件后应平滑回退为 None。
    (ckpt / "slow_hf_q8_0_subset_head_map.json").unlink()
    assert (
        discover_slow_subset_head(
            ckpt_root=ckpt,
            slow_filename="slow_hf_q8_0.gguf",
            im_end_id=tok_meta["im_end_id"],
        )
        is None
    )


# ---------------------------------------------------------------------------
# 3. Tokenizer、多说话人预处理与 Prompt 构建
# ---------------------------------------------------------------------------


def test_tokenizer_validation_and_prompt_building(tmp_path: Path) -> None:
    """验证分词器特殊 token 校验、多说话人批处理与纯 LoRA 系统前缀构建。"""
    tok_dir, tok_meta = _build_mini_tokenizer(tmp_path / "tok_ok")
    tokenizer = InferenceTokenizer(str(tok_dir))
    assert tokenizer.semantic_begin_id == tok_meta["semantic_begin_id"]
    assert tokenizer.semantic_end_id == tok_meta["semantic_end_id"]
    assert tokenizer.token_id(IM_END_TOKEN) == tok_meta["im_end_id"]

    # 校验 tokenizer_config.json 中声明但 tokenizer.json 缺失的特殊 token 会被拦断。
    bad_dir, _ = _build_mini_tokenizer(tmp_path / "tok_bad", extra_config_tokens=["<|missing_ctrl|>"])
    with pytest.raises(RuntimeError, match="missing_ctrl"):
        InferenceTokenizer(str(bad_dir))

    # 单说话人自动补 <|speaker:0|>，并保护 [laugh] 内联标签。
    single = preprocess_text(
        "hello [laugh] world!!!",
        tokenizer,
        remove_meaningless_chars=True,
    )
    assert single.segments == ["<|speaker:0|>hello [laugh] world!"]

    # 超过 5 个说话人时按官方限制拆分为多个 batch。
    dialogue = " ".join(f"<|speaker:{i}|> hello" for i in range(6))
    multi = preprocess_text(dialogue, tokenizer, max_length=400)
    assert len(multi.segments) == 2
    assert "<|speaker:4|>" in multi.segments[0]
    assert multi.segments[1].startswith("<|speaker:5|>")

    # 参考音色前缀 vs 免参考纯 LoRA 前缀。
    ref_codes = np.zeros((10, 4), dtype=np.int64)
    role_prompt = build_role_prefix_prompt(tokenizer, 10, ["hello", "world"], [ref_codes])
    assert role_prompt.values.shape[0] == 11
    assert np.count_nonzero(
        (role_prompt.values[0] >= tokenizer.semantic_begin_id) & (role_prompt.values[0] <= tokenizer.semantic_end_id)
    ) == 4

    sys_prompt = build_system_prefix_prompt(tokenizer, 10)
    assert sys_prompt.values.shape[0] == 11
    assert not np.any(sys_prompt.values[1:])
    assert sys_prompt.values.shape[1] < role_prompt.values.shape[1]

    turn = build_turn_prompt(tokenizer, 10, "<|speaker:0|>hello")
    assert turn.values.shape[0] == 11
    assert not np.any(turn.values[1:])


# ---------------------------------------------------------------------------
# 4. 声码器按 Stage 拆分确定性契约与尾帧裁样
# ---------------------------------------------------------------------------


def test_stage_split_determinism_contract() -> None:
    """验证核心契约：CodecEncoder 始终 deterministic=True；CodecDecoder 仅 STRICT_FP32 为 True。"""
    for policy in (PrecisionPolicy.LOSSLESS, PrecisionPolicy.NATIVE_BF16, PrecisionPolicy.STRICT_FP32):
        enc_cfg = build_encoder_session_config(backend="cuda", device_id=0, precision=policy)
        assert enc_cfg.deterministic_compute is True
        assert enc_cfg.use_tf32 is False

    dec_lossless = build_decoder_session_config(backend="cuda", device_id=0, precision=PrecisionPolicy.LOSSLESS)
    dec_bf16 = build_decoder_session_config(backend="cuda", device_id=0, precision=PrecisionPolicy.NATIVE_BF16)
    dec_strict = build_decoder_session_config(backend="cuda", device_id=0, precision=PrecisionPolicy.STRICT_FP32)

    assert dec_lossless.deterministic_compute is False
    assert dec_bf16.deterministic_compute is False
    assert dec_strict.deterministic_compute is True
    assert dec_strict.use_tf32 is False


def test_vocoder_tail_stitching_and_exact_sample_drop(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """验证 S2ProStreamingVocoder 在 tail=16 + 首包 5 帧时与旧版 21 帧解码输入逐位一致。"""
    import streamvox.families.s2_pro.vocoder as vocoder_mod

    recorded_windows: list[tuple[np.ndarray, int]] = []

    class StubOutputMeta:
        def __init__(self, name: str, type_name: str) -> None:
            self.name = name
            self.type = type_name

    class StubSession:
        def get_outputs(self) -> list[StubOutputMeta]:
            return [
                StubOutputMeta("audio_chunk", "tensor(float)"),
                StubOutputMeta("valid_samples", "tensor(int64)"),
                StubOutputMeta("s0_out", "tensor(float)"),
            ]

    class StubGraphRunner:
        def __init__(self, model_path: Path, config: Any) -> None:
            self.model_path = model_path
            self.config = config
            self.providers = ("CPUExecutionProvider",)
            self.output_names = ("audio_chunk", "valid_samples", "s0_out")
            self.session = StubSession()
            self.closed = False

        def run(self, feeds: dict[str, Any]) -> dict[str, Any]:
            indices = np.asarray(feeds["indices_chunk"], dtype=np.int64).copy()
            valid = int(np.asarray(feeds["valid_frames"]).reshape(-1)[0])
            recorded_windows.append((indices[..., :valid].copy(), valid))
            # 每个时间帧产出 16 个采样点，值等于该帧第 0 码本。
            audio = np.zeros((1, 1, 21 * 16), dtype=np.float32)
            for t in range(valid):
                audio[0, 0, t * 16 : (t + 1) * 16] = float(indices[0, 0, t])
            return {
                "audio_chunk": audio,
                "valid_samples": np.asarray([valid * 16], dtype=np.int64),
                "s0_out": np.asarray(feeds["s0"], dtype=np.float32) + 1.0,
            }

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(vocoder_mod, "OrtGraphRunner", StubGraphRunner)

    meta = CodecMetaConfig(
        sample_rate=44100,
        frame_length=16,
        hop_length=4,
        num_codebooks=10,
        stream_code_frames=21,
        state_specs=(StateTensorSpec("s0", "s0_out", (1, 2), np.dtype(np.float32)),),
    )
    vocoder = S2ProStreamingVocoder(
        tmp_path / "decode.onnx",
        meta,
        backend="cpu",
        precision=PrecisionPolicy.LOSSLESS,
    )
    assert vocoder.session_config.deterministic_compute is False

    # 16 帧预热尾帧（值 100..115）+ 5 帧首包生成（值 1..5）。
    tail_codes = np.tile(np.arange(100, 116, dtype=np.int64)[None, :], (10, 1))
    gen_chunk_1 = np.tile(np.arange(1, 6, dtype=np.int64)[:, None], (1, 10))
    vocoder.reset({"s0": np.zeros((1, 2), dtype=np.float32), DECODER_TAIL_CODES_KEY: tail_codes})

    pcm1 = vocoder.decode_chunk(gen_chunk_1, frame_offset=0, is_final=False)
    assert len(recorded_windows) == 1
    win_codes, win_valid = recorded_windows[0]
    assert win_valid == 21
    np.testing.assert_array_equal(win_codes[0, 0, :16], np.arange(100, 116))
    np.testing.assert_array_equal(win_codes[0, 0, 16:], np.arange(1, 6))
    # 精准裁掉 16 帧预热尾帧采样，仅吐出 5 帧生成音频。
    assert pcm1.size == 5 * 16
    assert float(pcm1[0]) == 1.0
    assert float(pcm1[-1]) == 5.0

    # 验证 T == num_codebooks (10, 10) 时严格按时间优先解释无歧义。
    gen_10 = np.tile(np.arange(10, 20, dtype=np.int64)[:, None], (1, 10))
    pcm_final = vocoder.decode_chunk(gen_10, frame_offset=5, is_final=True)
    assert pcm_final.size == 10 * 16
    assert float(pcm_final[0]) == 10.0
    assert float(pcm_final[-1]) == 19.0
    vocoder.close()


# ---------------------------------------------------------------------------
# 5. 端到端 Runtime & Family：Tail-aware 首包、Fast 2-token prefill、L1/L2、LoRA 与关闭顺序
# ---------------------------------------------------------------------------


def test_tail_aware_first_chunk_and_l1_l2_vram_prefix_reuse(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 tail=16 时首包仅 5 帧触发、L1 不含 Slow KV、同角色续请求 VRAM seq_rm 命中。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]

    # 生成 8 帧语音后结束：tail=16 时，Chunk 1 在第 5 帧即刻触发（吐 5 帧），Final 刷出剩余 3 帧。
    script = [sem0 + i for i in range(8)] + [im_end]
    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=script)

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        runtime.warmup_for_init()
        # 校验 Fast AR 止血配置与 Slow n_batch 优化。
        assert runtime.fast_stage is not None and runtime.slow_stage is not None
        assert runtime.fast_stage.context.config.embeddings is False
        assert runtime.fast_stage.context.config.n_batch == 2
        assert runtime.slow_stage.context.config.n_batch == 2048
        assert runtime.fast_merge_prefill is True
        # 静态零反射 BackendStatus 同时暴露 encoder 与 decoder。
        status_dict = runtime.backend_status.to_public_dict()
        assert status_dict["llama"] == "cpu"
        assert status_dict["onnx"] == "cpu"
        assert set(status_dict["onnx_sessions"].keys()) == {"codec_encoder", "codec_decoder"}

        # 构造 142 帧单参考音频（6*21 + 16 -> tail_codes 长度 = 16）。
        ref_audio = np.zeros((142 * 16,), dtype=np.float32)
        voice = family.create_voice(
            runtime,
            voice_id="alice",
            sample_rate=44100,
            audio_data=ref_audio,
            prompt_text="hello world",
        )
        # L1/L2 解耦断言：VoiceProfile 绝不含 slow_prefix_state，且可无损落盘 VoiceBundle v2。
        assert "slow_prefix_state" not in voice.prompt_arrays
        assert voice.prompt_arrays["prompt_codes"].shape == (10, 142)
        assert voice.prompt_arrays["decoder_tail_codes"].shape == (10, 16)
        assert f"{DECODER_STATE_ARRAY_PREFIX}cache_pos" in voice.prompt_arrays

        bundle_dir = tmp_path / "voices" / "alice"
        save_voice_bundle(bundle_dir, voice)
        reloaded_voice = load_voice_bundle(bundle_dir, expected_model=family.model_name, include_references=False)
        assert reloaded_voice.prompt_arrays["decoder_tail_codes"].shape == (10, 16)

        # 第 1 次合成：冷建 L2 PrefixKVCache，验证首包在 5 帧即触发！
        fakes["slow_model"].reset_script(script)
        vocoder: FakeStreamingVocoder = runtime.vocoder  # type: ignore[assignment]
        vocoder.decode_chunk_calls.clear()
        vocoder.decoded_windows.clear()

        telemetry_1 = StreamTelemetry()
        chunks_1 = list(
            family.synthesize(
                runtime,
                text="hello test",
                voice=reloaded_voice,
                telemetry=telemetry_1,
                temperature=0.0,
            )
        )
        assert telemetry_1.prefix_cache_hit is False
        assert telemetry_1.frames_generated == 8
        assert len(chunks_1) == 2
        # 首包收到恰好 5 帧（21 - 16）并吐出 5*16 采样；尾包收到剩余 3 帧并吐出 3*16 采样！
        assert vocoder.decode_chunk_calls[0] == ((5, 10), 0, False)
        assert vocoder.decode_chunk_calls[1] == ((3, 10), 5, True)
        assert chunks_1[0].size == 5 * 16
        assert chunks_1[1].size == 3 * 16

        # 验证 Slow 使用紧凑 logit_slice（覆盖 im_end..semantic_end，不拷全词表）。
        slow_ctx = fakes["slow_model"].contexts[0]
        step_calls = [c for c in slow_ctx.decode_calls if c["extract_logits"]]
        assert all(c["logit_slice"] is not None for c in step_calls)
        assert all(c["logit_slice"][1] < tok_meta["vocab_size"] for c in step_calls)

        # 验证 Fast 在 LOSSLESS 下每帧走 1 次 2-token prefill + 8 次单步 = 9 次（而非 10 次）！
        fast_ctx = fakes["fast_model"].contexts[0]
        fast_ctx.decode_calls.clear()
        fakes["slow_model"].reset_script(script)

        # 第 2 次同角色连续请求：直接命中 VRAM PrefixKVCache（seq_rm <0.05ms，零重新 prefill）。
        telemetry_2 = StreamTelemetry()
        chunks_2 = list(
            family.synthesize(
                runtime,
                text="hello voice",
                voice=reloaded_voice,
                telemetry=telemetry_2,
                temperature=0.0,
            )
        )
        assert telemetry_2.prefix_cache_hit is True
        assert sum(c.size for c in chunks_2) == 8 * 16
        # 8 帧 × 9 次 Fast 调用 = 72 次；首步形状 (2, hidden_dim)！
        assert len(fast_ctx.decode_calls) == 8 * 9
        assert fast_ctx.decode_calls[0]["shape"][0] == 2
        assert any(op[0] == "seq_rm" for op in slow_ctx.memory_ops)
    finally:
        runtime.shutdown()


def test_strict_fp32_splits_fast_prefill_into_two_steps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 STRICT_FP32 档位保留 Fast AR pos=0 / pos=1 两步（每帧 10 次调用）且开启 Decoder 确定性。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=[sem0 + 1, sem0 + 2, im_end])

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.STRICT_FP32)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        assert runtime.fast_merge_prefill is False
        assert runtime.vocoder is not None
        assert runtime.vocoder.session_config.deterministic_compute is True

        ref_audio = np.zeros((21 * 16,), dtype=np.float32)
        voice = family.create_voice(runtime, voice_id="strict", sample_rate=44100, audio_data=ref_audio, prompt_text="hello")

        fast_ctx = fakes["fast_model"].contexts[0]
        fast_ctx.decode_calls.clear()
        chunks = list(family.synthesize(runtime, text="hello", voice=voice, temperature=0.0))
        assert sum(c.size for c in chunks) == 2 * 16
        # STRICT_FP32：每帧 pos=0（1-token, extract_logits=False）+ pos=1..9（9 次单步）= 10 次。
        assert len(fast_ctx.decode_calls) == 2 * 10
        assert fast_ctx.decode_calls[0]["shape"][0] == 1
        assert fast_ctx.decode_calls[0]["extract_logits"] is False
        assert fast_ctx.decode_calls[1]["positions"] == [1]
    finally:
        runtime.shutdown()


def test_subset_head_variant_skips_full_vocab_slicing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证存在 *_subset_head.gguf 时自动启用子集头模型并正确还原全局语义 token ID。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path, with_subset_head=True)
    # row_indices = [im_end, sem_0, sem_1, ...] -> 局部索引 2=sem_1, 3=sem_2, 0=im_end。
    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=[2, 3, 0])

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        assert runtime.subset_variant is not None
        assert fakes["slow_model"].path.name == "slow_hf_q8_0_subset_head.gguf"

        ref_audio = np.zeros((21 * 16,), dtype=np.float32)
        voice = family.create_voice(runtime, voice_id="sub", sample_rate=44100, audio_data=ref_audio, prompt_text="hello")
        telemetry = StreamTelemetry()
        chunks = list(family.synthesize(runtime, text="hello", voice=voice, telemetry=telemetry, temperature=0.0))
        assert telemetry.frames_generated == 2
        assert sum(c.size for c in chunks) == 2 * 16
        # 子集头模式下 GGUF 原生直出 4,097 行，不再设置额外 logit_slice。
        slow_ctx = fakes["slow_model"].contexts[0]
        assert all(c["logit_slice"] is None for c in slow_ctx.decode_calls)
    finally:
        runtime.shutdown()


def test_lora_hot_switch_kv_isolation_and_reference_free_pure_lora(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 Slow+Fast 复数 LoRA 热切、PrefixKVCache 指纹隔离、驱逐安全与免参考纯 LoRA 合成。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    script = [sem0 + 1, sem0 + 2, im_end]
    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=script)

    lora_slow_a = tmp_path / "alice_slow.lora.gguf"
    lora_fast_a = tmp_path / "alice_fast.lora.gguf"
    lora_slow_b = tmp_path / "bob_slow.lora.gguf"
    for p, content in ((lora_slow_a, b"slow-a"), (lora_fast_a, b"fast-a"), (lora_slow_b, b"slow-b")):
        p.write_bytes(content)

    mount_slow_a = MountedAdapter(
        adapter_id="alice:slow",
        stage_id="slow",
        format="gguf_lora",
        path=lora_slow_a,
        sha256=hashlib.sha256(b"slow-a").hexdigest(),
        scale=1.0,
    )
    mount_fast_a = MountedAdapter(
        adapter_id="alice:fast",
        stage_id="fast",
        format="gguf_lora",
        path=lora_fast_a,
        sha256=hashlib.sha256(b"fast-a").hexdigest(),
        scale=0.8,
    )
    mount_slow_b = MountedAdapter(
        adapter_id="bob:slow",
        stage_id="slow",
        format="gguf_lora",
        path=lora_slow_b,
        sha256=hashlib.sha256(b"slow-b").hexdigest(),
        scale=1.0,
    )

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        # 1. 免参考音频纯 LoRA 音色合成（同时挂 slow + fast LoRA）。
        pure_lora_a = VoiceProfile(
            voice_id="alice_lora",
            model=family.model_name,
            kind="lora",
            sample_rate=44100,
            adapters=(mount_slow_a, mount_fast_a),
        )
        runtime.preload_adapters(pure_lora_a.adapters)
        assert len(fakes["slow_pool"].entries) == 1
        assert len(fakes["fast_pool"].entries) == 1

        t1 = StreamTelemetry()
        out1 = list(family.synthesize(runtime, text="hello", voice=pure_lora_a, telemetry=t1, temperature=0.0))
        assert sum(c.size for c in out1) == 2 * 16
        assert t1.prefix_cache_hit is False
        assert t1.active_adapters == ("alice:slow", "alice:fast")

        # 2. 切到 LoRA B（同为纯 LoRA 免参考系统前缀，但 adapter_fingerprint 不同 -> 严禁复用 LoRA A KV）。
        fakes["slow_model"].reset_script(script)
        pure_lora_b = VoiceProfile(
            voice_id="bob_lora",
            model=family.model_name,
            kind="lora",
            sample_rate=44100,
            adapters=(mount_slow_b,),
        )
        t2 = StreamTelemetry()
        out2 = list(family.synthesize(runtime, text="world", voice=pure_lora_b, telemetry=t2, temperature=0.0))
        assert sum(c.size for c in out2) == 2 * 16
        assert t2.prefix_cache_hit is False
        # 切到 LoRA B 时 fast 上已卸载 alice:fast。
        assert fakes["fast_model"].contexts[0].active_adapters == ()

        # 3. 切回 LoRA A：应从 PrefixKVCache 主机温态快照命中，零重新 prefill！
        fakes["slow_model"].reset_script(script)
        t3 = StreamTelemetry()
        out3 = list(family.synthesize(runtime, text="hello", voice=pure_lora_a, telemetry=t3, temperature=0.0))
        assert sum(c.size for c in out3) == 2 * 16
        assert t3.prefix_cache_hit is True

        # 4. 驱逐当前激活音色 alice：必须先从上下文卸载，再调用 pool.evict 释放原生句柄。
        runtime.evict_adapter("alice")
        assert fakes["slow_model"].contexts[0].active_adapters == ()
        assert fakes["fast_model"].contexts[0].active_adapters == ()
        assert len(fakes["slow_pool"].entries) == 1  # 仅余 bob
        assert len(fakes["fast_pool"].entries) == 0

        # 5. 无参考音频且无 LoRA 时必须显式抛错。
        empty_voice = VoiceProfile(voice_id="empty", model=family.model_name, kind="prompt", sample_rate=44100)
        with pytest.raises(ValueError, match="缺少参考音频编码"):
            list(family.synthesize(runtime, text="hello", voice=empty_voice))
    finally:
        runtime.shutdown()


def test_multi_reference_early_close_concurrency_and_strict_shutdown_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证多参考音色创建、提前关闭取消、并发互斥锁与契约 §6 严格逆序 shutdown。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    # 构造长输出序列（50 帧）以测试提前关闭流。
    long_script = [sem0 + (i % 16) for i in range(50)] + [im_end]
    fakes = _patch_s2pro_backends(
        monkeypatch,
        tok_meta=tok_meta,
        slow_script=long_script,
        onnx_backend="cuda",
        llama_backend="cuda",
    )

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("gpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))

    # 多参考音频创建：decoder_state 必须为空且 tail_codes 长度为 0，避免声码器初态偏向单个说话人。
    multi_voice = family.create_voice(
        runtime,
        voice_id="duo",
        sample_rate=44100,
        audio_data=[np.zeros((32 * 16,), dtype=np.float32), np.zeros((24 * 16,), dtype=np.float32)],
        prompt_text=["hello", "world"],
    )
    assert multi_voice.prompt_arrays["prompt_codes"].shape == (10, 56)
    assert multi_voice.prompt_arrays["decoder_tail_codes"].shape == (10, 0)
    assert not any(k.startswith(DECODER_STATE_ARRAY_PREFIX) for k in multi_voice.prompt_arrays)

    # 提前 close() 生成器应安全排空且释放互斥锁，后续请求仍可正常执行。
    with closing(family.synthesize(runtime, text="hello", voice=multi_voice, temperature=0.0)) as stream:
        first_chunk = next(stream)
        assert first_chunk.size == 21 * 16

    # 关流后串行续发新请求应正常完成。
    fakes["slow_model"].reset_script([sem0 + 1, sem0 + 2, im_end])
    pcm_after_close = list(family.synthesize(runtime, text="hello", voice=multi_voice, temperature=0.0))
    assert sum(c.size for c in pcm_after_close) == 2 * 16

    # 严格逆序关闭契约 §6：vocoder -> slow/fast ctx -> adapter pools -> models/encoder -> cuda_stream（最后）。
    fakes["event_log"].clear()
    runtime.shutdown()
    runtime.shutdown()  # 幂等重复调用必须安全。

    log = fakes["event_log"]
    assert log.index("vocoder:close") < log.index("slow_ctx:close")
    assert log.index("slow_ctx:close") < log.index("slow_pool:clear")
    assert log.index("fast_ctx:close") < log.index("fast_pool:clear")
    assert log.index("slow_pool:clear") < log.index("slow_model:close")
    assert log.index("fast_pool:clear") < log.index("fast_model:close")
    assert log[-1] == "cuda_stream:close"


def test_active_stream_rejects_reentry_lora_mutation_and_shutdown_without_freeing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证活动流期间非阻塞拒绝重入合成、LoRA 修改/驱逐与 shutdown，且绝不污染或提前释放资源。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    long_script = [sem0 + (i % 16) for i in range(60)] + [im_end]
    fakes = _patch_s2pro_backends(
        monkeypatch,
        tok_meta=tok_meta,
        slow_script=long_script,
        onnx_backend="cuda",
        llama_backend="cuda",
    )

    lora_a_path = tmp_path / "alice_slow.lora.gguf"
    lora_b_path = tmp_path / "bob_slow.lora.gguf"
    lora_a_path.write_bytes(b"slow-lora-a")
    lora_b_path.write_bytes(b"slow-lora-b")

    mount_a = MountedAdapter(
        adapter_id="alice:slow",
        stage_id="slow",
        format="gguf_lora",
        path=lora_a_path,
        sha256=hashlib.sha256(b"slow-lora-a").hexdigest(),
        scale=1.0,
    )
    mount_b = MountedAdapter(
        adapter_id="bob:slow",
        stage_id="slow",
        format="gguf_lora",
        path=lora_b_path,
        sha256=hashlib.sha256(b"slow-lora-b").hexdigest(),
        scale=1.0,
    )

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("gpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    voice_a = VoiceProfile(
        voice_id="alice",
        model=family.model_name,
        kind="lora",
        sample_rate=44100,
        adapters=(mount_a,),
    )
    voice_b = VoiceProfile(
        voice_id="bob",
        model=family.model_name,
        kind="lora",
        sample_rate=44100,
        adapters=(mount_b,),
    )

    slow_ctx = fakes["slow_model"].contexts[0]
    stream_a = family.synthesize(runtime, text="hello", voice=voice_a, temperature=0.0)
    try:
        # 拉出首块使流 A 进入活跃暂停态（持 _request_lock 且已登记取消令牌）。
        first_chunk = next(stream_a)
        assert first_chunk.size == 21 * 16
        expected_adapters = tuple((h.key.adapter_id, s) for h, s in slow_ctx.active_adapters)
        assert expected_adapters == (("alice:slow", 1.0),)

        # 1. 同线程重入合成带不同 LoRA B：必须立即抛错，且绝不改写流 A 的 LoRA。
        with pytest.raises(RuntimeError, match="活动合成请求"):
            next(family.synthesize(runtime, text="world", voice=voice_b, temperature=0.0))
        assert tuple((h.key.adapter_id, s) for h, s in slow_ctx.active_adapters) == expected_adapters

        # 2. 跨线程并发合成：必须快速失败而非阻塞卡死，且零污染流 A 的 LoRA。
        thread_error: list[BaseException] = []

        def _concurrent_call() -> None:
            try:
                next(family.synthesize(runtime, text="world", voice=voice_b, temperature=0.0))
            except BaseException as exc:
                thread_error.append(exc)

        worker = threading.Thread(target=_concurrent_call)
        worker.start()
        worker.join(timeout=2.0)
        assert not worker.is_alive()
        assert len(thread_error) == 1 and isinstance(thread_error[0], RuntimeError)
        assert tuple((h.key.adapter_id, s) for h, s in slow_ctx.active_adapters) == expected_adapters

        # 3. 活动流期间调用 mount_adapters / evict_adapter / encode / prewarm 均被立即拒绝。
        with pytest.raises(RuntimeError, match="mount_adapters"):
            runtime.mount_adapters((mount_b,))
        assert tuple((h.key.adapter_id, s) for h, s in slow_ctx.active_adapters) == expected_adapters

        with pytest.raises(RuntimeError, match="evict_adapter"):
            runtime.evict_adapter("alice")
        assert tuple((h.key.adapter_id, s) for h, s in slow_ctx.active_adapters) == expected_adapters
        assert len(fakes["slow_pool"].entries) == 1

        with pytest.raises(RuntimeError, match="encode_reference_audio"):
            runtime.encode_reference_audio(np.zeros((16,), dtype=np.float32))

        with pytest.raises(RuntimeError, match="prewarm_vocoder_for_reference"):
            runtime.prewarm_vocoder_for_reference(np.zeros((10, 21), dtype=np.int64))

        # 4. 活动流期间调用 shutdown()：触发取消令牌、拒绝关闭、不置 _closed 且零释放底层句柄。
        with pytest.raises(RuntimeError, match="活动合成请求"):
            runtime.shutdown()
        assert runtime._closed is False
        assert runtime.pipeline is not None
        assert runtime.vocoder is not None and runtime.vocoder.closed is False
        assert slow_ctx.closed is False
        assert fakes["fast_model"].contexts[0].closed is False
        assert fakes["slow_model"].closed is False
        assert fakes["fast_model"].closed is False
        assert runtime.codec_encoder is not None and runtime.codec_encoder.closed is False
        assert runtime.vocoder_stream is not None and runtime.vocoder_stream.closed is False

        # shutdown() 已向活跃令牌发送取消信号，后续继续迭代流 A 会迅速安全退出并释放锁与前缀状态。
        remaining = list(stream_a)
        assert len(remaining) <= 1
    finally:
        stream_a.close()

    assert runtime.slow_stage is not None
    assert runtime.slow_stage.prefix_cache._in_request is False

    # 流结束后所有管理操作与新请求均可正常恢复，随后 shutdown 完整逆序释放。
    runtime.mount_adapters((mount_b,))
    assert tuple((h.key.adapter_id, s) for h, s in slow_ctx.active_adapters) == (("bob:slow", 1.0),)
    runtime.evict_adapter("alice")
    assert len(fakes["slow_pool"].entries) == 1

    fakes["slow_model"].reset_script([sem0 + 1, sem0 + 2, im_end])
    pcm_ok = list(family.synthesize(runtime, text="world", voice=voice_b, temperature=0.0))
    assert sum(c.size for c in pcm_ok) == 2 * 16

    runtime.shutdown()
    assert runtime._closed is True
    assert fakes["slow_model"].closed is True
    assert fakes["fast_model"].closed is True


def test_suffix_prefill_failure_releases_prefix_cache_and_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 turn 后缀预填充抛错后 PrefixKVCache 与请求锁均正确复位，后续请求不卡死。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=[sem0 + 1, sem0 + 2, im_end])

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        ref_audio = np.zeros((21 * 16,), dtype=np.float32)
        voice = family.create_voice(runtime, voice_id="err", sample_rate=44100, audio_data=ref_audio, prompt_text="hello")
        assert runtime.slow_stage is not None

        orig_prefill = runtime.slow_stage.prefill_embeddings
        fail_once = {"armed": True}

        def _flaky_prefill(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("extract_logits") and fail_once["armed"]:
                fail_once["armed"] = False
                raise RuntimeError("模拟 turn prefill 显存不足")
            return orig_prefill(*args, **kwargs)

        monkeypatch.setattr(runtime.slow_stage, "prefill_embeddings", _flaky_prefill)
        with pytest.raises(RuntimeError, match="模拟 turn prefill"):
            list(family.synthesize(runtime, text="hello", voice=voice, temperature=0.0))

        # 异常后前缀缓存绝不能卡在 _in_request=True，下一次正常请求应顺利执行。
        assert runtime.slow_stage.prefix_cache._in_request is False
        fakes["slow_model"].reset_script([sem0 + 1, sem0 + 2, im_end])
        chunks = list(family.synthesize(runtime, text="hello", voice=voice, temperature=0.0))
        assert sum(c.size for c in chunks) == 2 * 16
    finally:
        runtime.shutdown()


def test_subset_head_only_bundle_boots_without_default_slow_gguf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证仅携带 *_subset_head.gguf（移除默认全词表 slow GGUF）的 ModelBundle v2 可正常启动合成。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path, with_subset_head=True)
    ckpt = bundle_root / "ckpt"
    (ckpt / "slow_hf_q8_0.gguf").unlink()
    remaining_assets = [path for path in ckpt.rglob("*") if path.is_file()]
    write_local_manifest(
        model=S2_PRO_4B_GGUF_SPEC.model_name,
        root_dir=bundle_root,
        asset_paths=remaining_assets,
        adapter="S2Pro4BGGUFFamily",
    )

    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=[1, 2, 0])
    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        assert runtime.subset_variant is not None
        assert fakes["slow_model"].path.name == "slow_hf_q8_0_subset_head.gguf"
        ref_audio = np.zeros((21 * 16,), dtype=np.float32)
        voice = family.create_voice(runtime, voice_id="slim", sample_rate=44100, audio_data=ref_audio, prompt_text="hello")
        chunks = list(family.synthesize(runtime, text="hello", voice=voice, temperature=0.0))
        assert sum(c.size for c in chunks) == 2 * 16
    finally:
        runtime.shutdown()


def test_cuda_vocoder_failure_drains_stream_and_poisons_on_sync_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证 CUDA 双槽乒乓声码器在入队/执行异常时排空流，并在 synchronize 失败后毒化禁止复用。"""
    import sys
    import types
    import streamvox.families.s2_pro.vocoder as vocoder_mod

    class _FakePinned:
        def __init__(self, shape: tuple[int, ...], dtype: np.dtype) -> None:
            self.array = np.zeros(shape, dtype=dtype)
            self.data_ptr = int(self.array.ctypes.data)
            self.nbytes = int(self.array.nbytes)

    class _FakeOrtValue:
        def __init__(self, ptr: int) -> None:
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

    class _FakeRunOptions:
        def __init__(self) -> None:
            self.entries: dict[str, str] = {}

        def add_run_config_entry(self, key: str, value: str) -> None:
            self.entries[key] = value

    class _FakeBinding:
        def bind_ortvalue_input(self, name: str, val: object) -> None:
            _ = (name, val)

        def bind_ortvalue_output(self, name: str, val: object) -> None:
            _ = (name, val)

    class _FakeOutMeta:
        def __init__(self, name: str, type_name: str) -> None:
            self.name = name
            self.type = type_name

    state_flags = {
        "fail_run": False,
        "fail_h2d": False,
        "fail_sync": False,
        "sync_count": 0,
    }

    class _FakeSession:
        def get_providers(self) -> list[str]:
            return ["CUDAExecutionProvider"]

        def get_outputs(self) -> list[_FakeOutMeta]:
            return [
                _FakeOutMeta("audio_chunk", "tensor(float)"),
                _FakeOutMeta("valid_samples", "tensor(int64)"),
                _FakeOutMeta("s0_out", "tensor(float)"),
            ]

        def io_binding(self) -> _FakeBinding:
            return _FakeBinding()

        def run_with_iobinding(self, binding: object, run_options: object) -> None:
            _ = (binding, run_options)
            if state_flags["fail_run"]:
                state_flags["fail_run"] = False
                raise RuntimeError("模拟 CUDA 内核执行失败")

    class _FakeStream:
        device_id = 0
        address = 0xDEADBEEF

        def activate(self) -> None:
            pass

        def allocate_host(self, shape: tuple[int, ...], dtype: Any) -> _FakePinned:
            return _FakePinned(shape, np.dtype(dtype))

        def memset_async(self, dst_ptr: int, value: int, nbytes: int) -> None:
            _ = (dst_ptr, value, nbytes)

        def copy_h2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
            _ = (dst_ptr, src_ptr, nbytes)
            if state_flags["fail_h2d"]:
                state_flags["fail_h2d"] = False
                raise RuntimeError("模拟 H2D 异步传输失败")

        def copy_d2h_async(self, dst_ptr: int, src_ptr: int, nbytes: int) -> None:
            _ = (dst_ptr, src_ptr, nbytes)

        def synchronize(self) -> None:
            state_flags["sync_count"] += 1
            if state_flags["fail_sync"]:
                raise RuntimeError("模拟 cudaStreamSynchronize 失败")

    fake_ort = types.ModuleType("onnxruntime")
    ptr_counter = {"next": 4096}

    class _FakeOrtValueCls:
        @staticmethod
        def ortvalue_from_shape_and_type(shape: list[int], dtype: Any, device: str, dev_id: int) -> _FakeOrtValue:
            _ = (shape, dtype, device, dev_id)
            ptr_counter["next"] += 64
            return _FakeOrtValue(ptr_counter["next"])

    fake_ort.OrtValue = _FakeOrtValueCls  # type: ignore[attr-defined]
    fake_ort.RunOptions = _FakeRunOptions  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setattr(vocoder_mod.OrtSessionFactory, "create", staticmethod(lambda path, cfg: _FakeSession()))

    meta = CodecMetaConfig(
        sample_rate=44100,
        frame_length=16,
        hop_length=4,
        num_codebooks=10,
        stream_code_frames=21,
        state_specs=(StateTensorSpec("s0", "s0_out", (1, 2), np.dtype(np.float32)),),
    )
    stream = _FakeStream()
    vocoder = S2ProStreamingVocoder(
        tmp_path / "decode.onnx",
        meta,
        backend="cuda",
        device_id=0,
        precision=PrecisionPolicy.LOSSLESS,
        stream=stream,  # type: ignore[arg-type]
    )

    # 1. _load_cuda_states 中 H2D 失败时必须排空 CUDA 流，排空成功后声码器仍可恢复复用。
    state_flags["fail_h2d"] = True
    sync_before = state_flags["sync_count"]
    with pytest.raises(RuntimeError, match="H2D"):
        vocoder.reset({"s0": np.zeros((1, 2), dtype=np.float32)})
    assert state_flags["sync_count"] == sync_before + 1
    assert vocoder._failed is False

    # 2. _run_cuda_window 中 run_with_iobinding 失败时必须排空 CUDA 流。
    state_flags["fail_run"] = True
    sync_before = state_flags["sync_count"]
    chunk = np.zeros((21, 10), dtype=np.int64)
    with pytest.raises(RuntimeError, match="CUDA 内核"):
        vocoder.decode_chunk(chunk, frame_offset=0, is_final=False)
    assert state_flags["sync_count"] == sync_before + 1
    assert vocoder._failed is False

    # 3. synchronize() 失败时必须将声码器置为毒化态，阻断一切后续复用，且 close() 不再二次同步。
    state_flags["fail_sync"] = True
    with pytest.raises(RuntimeError, match="cudaStreamSynchronize"):
        vocoder.decode_chunk(chunk, frame_offset=0, is_final=False)
    assert vocoder._failed is True

    with pytest.raises(RuntimeError, match="禁止复用"):
        vocoder.reset(None)
    with pytest.raises(RuntimeError, match="禁止复用"):
        vocoder.decode_chunk(chunk, frame_offset=0, is_final=False)
    with pytest.raises(RuntimeError, match="禁止复用"):
        vocoder.snapshot_state()
    with pytest.raises(RuntimeError, match="禁止复用"):
        vocoder.warmup()

    sync_before_close = state_flags["sync_count"]
    vocoder.close()
    assert state_flags["sync_count"] == sync_before_close


def test_multi_batch_context_reset_uses_vram_seq_rm(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证多 batch 长文本临近 n_ctx 阈值时在显存内 seq_rm 回归角色前缀，零 PCIe 重载。"""
    bundle_root, tok_meta = _create_fake_s2pro_bundle(tmp_path)
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    # 两段对话 batch，每段生成 2 帧后结束。
    script = [sem0 + 1, sem0 + 2, im_end, sem0 + 3, sem0 + 4, im_end]
    fakes = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=script)

    family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan))
    try:
        ref_audio = np.zeros((21 * 16,), dtype=np.float32)
        voice = family.create_voice(runtime, voice_id="ctx", sample_rate=44100, audio_data=ref_audio, prompt_text="hello")

        # 构造紧贴 S2_PRO_CONTEXT_RESET_MARGIN 的上下文容量：首段能完整容下，第 2 段必须触发显存 seq_rm 重置。
        import streamvox.families.s2_pro.runtime as s2_runtime_mod

        monkeypatch.setattr(s2_runtime_mod, "S2_PRO_CONTEXT_RESET_MARGIN", 5)
        text = " ".join(f"<|speaker:{i}|> hello" for i in range(6))
        batches = preprocess_text(text, runtime.tokenizer).segments
        assert len(batches) == 2
        role_len = int(
            build_role_prefix_prompt(
                runtime.tokenizer,
                runtime.num_codebooks,
                ["hello"],
                [voice.prompt_arrays["prompt_codes"]],
            ).values.shape[1]
        )
        turn0_len = int(build_turn_prompt(runtime.tokenizer, runtime.num_codebooks, batches[0]).values.shape[1])
        runtime.config.n_ctx = role_len + turn0_len + 8

        slow_ctx = fakes["slow_model"].contexts[0]
        slow_ctx.memory_ops.clear()

        telemetry = StreamTelemetry()
        chunks = list(family.synthesize(runtime, text=text, voice=voice, telemetry=telemetry, temperature=0.0))
        assert telemetry.frames_generated == 4
        assert sum(c.size for c in chunks) == 4 * 16
        # 验证重置走的是 VRAM seq_rm 而非全量 import_seq_state。
        assert any(op[0] == "seq_rm" for op in slow_ctx.memory_ops)
        assert not any(op[0] == "import_seq_state" for op in slow_ctx.memory_ops)
    finally:
        runtime.shutdown()

