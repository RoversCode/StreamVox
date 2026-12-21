"""Qwen3-TTS 五层新架构家族单元测试：覆盖规格、资产、拆头、Prompt、Talker/Predictor、Vocoder、LoRA 与运行时。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from streamvox.assets.safetensors_io import save_safetensors
from streamvox.assets.voice_bundle import VoiceProfile
from streamvox.backends.device import BackendStatus, ExecutionPlan, PrecisionPolicy, build_execution_plan
from streamvox.backends.llama.lora import AdapterKey
from streamvox.backends.llama.runtime import LlamaContextConfig
from streamvox.families.base import RuntimeInfo, RuntimeRequest
from streamvox.families.qwen3 import (
    CODEBOOK_VOCAB_SIZE,
    LANGUAGE_MAP,
    NUM_CODEBOOKS,
    QWEN3_CLONE_06B_SPEC,
    QWEN3_CLONE_17B_SPEC,
    SPECIAL_TOKENS,
    Qwen3Assets,
    Qwen3CodePredictor,
    Qwen3PromptBuilder,
    Qwen3Runtime,
    Qwen3TTSClone06BFamily,
    Qwen3TTSClone17BFamily,
    Qwen3Talker,
    Qwen3Vocoder,
    TalkerPenaltyWindow,
    build_predictor_sampling_params,
    build_talker_sampling_params,
    clamp_n_ctx,
    discover_predictor_split_heads,
    extract_vocoder_state_from_prompt_arrays,
    load_qwen3_config,
    map_language,
    map_speaker,
    pack_vocoder_state_into_prompt_arrays,
    preprocess_qwen3_text,
)
from streamvox.families.qwen3.vocoder import LOOKAHEAD_FRAMES, SAMPLES_PER_FRAME, STATE_INPUT_NAMES, STATE_IO_PAIRS
from streamvox.pipeline.scheduler import UnifiedStreamingPipeline
from streamvox.pipeline.telemetry import StreamTelemetry
from streamvox.stages.base import MountedAdapter
from streamvox.stages.gpu_ops import GpuLinearOps
from streamvox.stages.sampler import UnifiedSampler


class _StubTokenizer:
    """按字符编码的轻量桩分词器，用于验证 Prompt 构造与前缀切分数学等价性。"""

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<|im_start|>": 100,
            "<|im_end|>": 101,
            "assistant": 102,
            "user": 103,
            "\n": 104,
        }

    def encode(self, text: str) -> Any:
        ids: list[int] = []
        cursor = 0
        while cursor < len(text):
            matched = False
            for tok, tid in self._vocab.items():
                if text.startswith(tok, cursor):
                    ids.append(tid)
                    cursor += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(200 + (ord(text[cursor]) % 500))
                cursor += 1
        return type("_Enc", (), {"ids": ids, "offsets": [(i, i + 1) for i in range(len(ids))]})()


def _create_fake_qwen3_core_dir(tmp_path: Path, *, hidden_dim: int = 16, proj_dim: int | None = None) -> Path:
    """在临时目录生成小型合法的 Qwen3 embeddings 资产（支持 0.6B 与 1.7B 投影模式）。"""
    core_dir = tmp_path / ("clone_1.7B" if proj_dim is not None else "clone_0.6B")
    emb_dir = core_dir / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)

    # text_table 需要覆盖 TTS_PAD/TTS_BOS/TTS_EOS (151671..151673)，用小维度保证文件极小且秒级写入。
    text_table = np.zeros((SPECIAL_TOKENS["TTS_EOS"] + 1, hidden_dim), dtype=np.float32)
    text_table[100:800] = rng.standard_normal((700, hidden_dim)).astype(np.float32) * 0.1
    text_table[SPECIAL_TOKENS["TTS_PAD"]] = np.full((hidden_dim,), 0.25, dtype=np.float32)
    text_table[SPECIAL_TOKENS["TTS_BOS"]] = np.full((hidden_dim,), 0.5, dtype=np.float32)
    text_table[SPECIAL_TOKENS["TTS_EOS"]] = np.full((hidden_dim,), 0.75, dtype=np.float32)
    np.save(emb_dir / "text_embedding_projected.npy", text_table)

    if proj_dim is not None:
        proj_w = rng.standard_normal((proj_dim, hidden_dim)).astype(np.float32) * 0.2
        proj_b = rng.standard_normal((proj_dim,)).astype(np.float32) * 0.05
        np.save(emb_dir / "proj_weight.npy", proj_w)
        np.save(emb_dir / "proj_bias.npy", proj_b)

    for q_idx in range(NUM_CODEBOOKS):
        rows = 3072 if q_idx == 0 else CODEBOOK_VOCAB_SIZE
        table = rng.standard_normal((rows, hidden_dim)).astype(np.float32) * 0.1
        np.save(emb_dir / f"codec_embedding_{q_idx}.npy", table)

    return core_dir


class _FakeLlamaContext:
    """记录解码调用、M-RoPE 位置、KV 裁剪与 LoRA 挂载的纯内存桩上下文。"""

    def __init__(self, model: _FakeLlamaModel, config: LlamaContextConfig) -> None:
        self.model = model
        self.config = config
        self.decode_calls: list[dict[str, Any]] = []
        self.seq_rm_calls: list[tuple[int, int, int]] = []
        self.seq_cp_calls: list[tuple[int, int, int, int]] = []
        self.clear_memory_calls: int = 0
        self.active_adapters: list[tuple[Any, float]] = []
        self.closed = False
        self.next_logits_queue: list[np.ndarray] = []
        self.exported_states: dict[int, bytearray] = {}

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
                "embeddings": np.array(embeddings, copy=True),
                "positions": np.array(positions, copy=True),
                "seq_ids": np.array(seq_ids, copy=True),
                "logits_indices": logits_indices,
                "extract_logits": extract_logits,
                "extract_embeddings": extract_embeddings,
                "logit_slice": logit_slice,
                "adapters": list(self.active_adapters),
            }
        )
        n_out = len(logits_indices) if logits_indices is not None else 1
        if n_out == 0:
            return None, None

        logits_out = None
        if extract_logits:
            if self.next_logits_queue:
                base = self.next_logits_queue.pop(0)
            else:
                base = np.zeros((self.model.vocab_size,), dtype=np.float32)
            if logit_slice is not None:
                start, count = logit_slice
                sliced = base[start : start + count]
            else:
                sliced = base
            logits_out = np.tile(sliced[None, :], (n_out, 1)).astype(np.float32)

        emb_out = None
        if extract_embeddings:
            last_vec = np.asarray(embeddings, dtype=np.float32)[-1]
            emb_out = np.tile(last_vec[None, : self.model.n_embd_out], (n_out, 1)).astype(np.float32)
        return logits_out, emb_out

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        _ = clear_data
        self.clear_memory_calls += 1

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        self.seq_rm_calls.append((seq_id, p0, p1))

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.seq_cp_calls.append((src_seq_id, dst_seq_id, p0, p1))

    def export_seq_state(self, seq_id: int) -> bytearray:
        payload = bytearray(f"state-seq-{seq_id}-{len(self.decode_calls)}".encode("ascii"))
        self.exported_states[seq_id] = payload
        return payload

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        _ = seq_id
        return len(data)

    def set_adapters(self, adapters: list[tuple[Any, float]]) -> None:
        self.active_adapters = list(adapters)

    def clear_adapters(self) -> None:
        self.active_adapters = []

    def close(self) -> None:
        self.closed = True


class _FakeLlamaModel:
    """用于单测注入的桩 LlamaModel。"""

    def __init__(self, *, n_embd: int, vocab_size: int, n_layer: int = 4) -> None:
        self.n_embd = n_embd
        self.n_embd_inp = n_embd
        self.n_embd_out = n_embd
        self.vocab_size = vocab_size
        self.n_layer = n_layer
        self.is_recurrent = False
        self.contexts: list[_FakeLlamaContext] = []
        self.closed = False

    def create_context(self, config: LlamaContextConfig) -> _FakeLlamaContext:
        ctx = _FakeLlamaContext(self, config)
        self.contexts.append(ctx)
        return ctx

    def close(self) -> None:
        self.closed = True


class _FakeAdapterPool:
    """记录加载与驱逐的桩 GgufAdapterPool。"""

    def __init__(self) -> None:
        self.loaded: dict[AdapterKey, str] = {}
        self.evicted: list[AdapterKey] = []
        self.cleared = False

    def get_or_load(self, key: AdapterKey, path: Path) -> str:
        handle = f"handle:{key.stage_id}:{key.adapter_id}:{path.name}"
        self.loaded[key] = handle
        return handle

    def evict(self, key: AdapterKey) -> bool:
        self.evicted.append(key)
        return self.loaded.pop(key, None) is not None

    def clear(self) -> None:
        self.cleared = True
        self.loaded.clear()


class _FakeDeviceValue:
    """模拟 CUDA 显存驻留的 OrtValue，记录 .numpy() 调用次数以验证稳态零回传。"""

    def __init__(self, array: np.ndarray) -> None:
        self._array = np.array(array, copy=True)
        self.numpy_calls = 0

    def numpy(self) -> np.ndarray:
        self.numpy_calls += 1
        return self._array.copy()


class _FakeVocoderRunner:
    """模拟 OrtGraphRunner，验证 CUDA 下 19 组状态全程显存驻留、skip_samples 与分块切片。"""

    def __init__(self, *, backend: str = "cuda", float_dtype: np.dtype = np.dtype(np.float16)) -> None:
        self.backend = backend
        self.providers = ("CUDAExecutionProvider", "CPUExecutionProvider") if backend == "cuda" else ("CPUExecutionProvider",)
        self.float_dtype = float_dtype
        self.calls: list[dict[str, Any]] = []
        self.closed = False
        self.session = type(
            "_FakeSession",
            (),
            {
                "get_inputs": lambda _self: [
                    type("_In", (), {"name": "audio_codes", "type": "tensor(int64)"})(),
                    type(
                        "_In",
                        (),
                        {"name": "is_last", "type": "tensor(float16)" if float_dtype == np.float16 else "tensor(float)"},
                    )(),
                ]
            },
        )()

    def run(
        self,
        feeds: dict[str, object],
        *,
        keep_outputs_on_device: bool = False,
        run_options: object | None = None,
    ) -> dict[str, object]:
        _ = run_options
        codes = np.asarray(feeds["audio_codes"])
        n_frames = int(codes.shape[1])
        is_last = float(np.asarray(feeds["is_last"]).reshape(-1)[0]) > 0.5
        self.calls.append(
            {
                "n_frames": n_frames,
                "is_last": is_last,
                "keep_outputs_on_device": keep_outputs_on_device,
                "state_is_device": isinstance(feeds["pre_conv_history"], _FakeDeviceValue),
            }
        )
        # 模拟 Qwen3 声码器行为：每帧 1920 采样点，用帧内码本均值编码波形，便于校验裁切正确性。
        total_samples = n_frames * SAMPLES_PER_FRAME
        wav = np.linspace(0.05, 0.5, total_samples, dtype=np.float32).reshape(1, total_samples)
        valid = np.asarray([total_samples], dtype=np.int64)

        def _wrap(arr: np.ndarray) -> object:
            return _FakeDeviceValue(arr) if keep_outputs_on_device else arr

        outputs: dict[str, object] = {
            "final_wav": _wrap(wav.astype(self.float_dtype)),
            "valid_samples": _wrap(valid),
        }
        next_shapes = {
            "next_pre_conv_history": (1, 512, 2),
            "next_latent_buffer": (1, 1024, 4),
            "next_conv_history": (1, 1024, 4),
        }
        for _in_name, out_name in STATE_IO_PAIRS:
            shape = next_shapes.get(out_name, (1, 16, min(72, n_frames), 64))
            outputs[out_name] = _wrap(np.ones(shape, dtype=self.float_dtype))
        return outputs

    def close(self) -> None:
        self.closed = True


def test_qwen3_specs_and_yaml_configs() -> None:
    """验证 0.6B/1.7B 规格、YAML 配置加载、n_ctx 夹紧与语言/说话人映射。"""
    cfg_06 = load_qwen3_config(QWEN3_CLONE_06B_SPEC)
    cfg_17 = load_qwen3_config(QWEN3_CLONE_17B_SPEC, requested_n_ctx=100000)

    assert cfg_06.sample_rate == 24000
    assert cfg_06.chunk_size == 12
    assert cfg_06.n_ctx == 4096
    assert cfg_17.n_ctx == 32768
    assert clamp_n_ctx(1024, default_n_ctx=4096, min_n_ctx=4096, max_n_ctx=32768) == 4096
    with pytest.raises(ValueError):
        clamp_n_ctx(True, default_n_ctx=4096, min_n_ctx=4096, max_n_ctx=32768)  # type: ignore[arg-type]

    assert map_language("Chinese") == LANGUAGE_MAP["chinese"]
    assert map_language("auto") is None
    assert map_language(2055) == 2055
    assert map_language(9999) is None
    assert map_speaker("Vivian") == 3065
    assert map_speaker(100) is None

    processed = preprocess_qwen3_text("你好，世界！###", remove_meaningless_chars=True, max_length=20, min_length=2)
    assert processed.segments == ["你好，世界！"]


def test_family_declarations_and_normalize_kwargs() -> None:
    """验证家族元数据、默认音色策略与严格参数归一化。"""
    fam_06 = Qwen3TTSClone06BFamily()
    fam_17 = Qwen3TTSClone17BFamily()

    assert fam_06.model_name == "qwen3-tts-clone-0.6b-gguf"
    assert fam_17.model_name == "qwen3-tts-clone-1.7b-gguf"
    assert fam_06.required_backends == ("llama", "onnx")
    assert fam_06.supported_adapter_stages == ("talker", "predictor")
    assert fam_06.get_hardware_profile().parameter_billion == 0.6
    assert fam_17.get_hardware_profile().parameter_billion == 1.7
    assert fam_06.create_default_voice(None) is None  # type: ignore[arg-type]

    normalized = fam_06.normalize_synthesize_kwargs(
        icl=True,
        stream=True,
        language="Chinese",
        max_length=120,
        min_length=20,
        first_chunk_frames=6,
        temperature=0.8,
        top_p=0.95,
        ignored_extra="should-be-filtered",
    )
    assert normalized["language"] == "chinese"
    assert normalized["first_chunk_frames"] == 6
    assert "ignored_extra" not in normalized

    with pytest.raises(ValueError, match="语言"):
        fam_06.normalize_synthesize_kwargs(language="klingon")
    with pytest.raises(ValueError, match="布尔"):
        fam_06.normalize_synthesize_kwargs(icl="yes")
    with pytest.raises(ValueError, match="min_length"):
        fam_06.normalize_synthesize_kwargs(min_length=50, max_length=30)
    with pytest.raises(ValueError, match="first_chunk_frames"):
        fam_06.normalize_synthesize_kwargs(first_chunk_frames=0)


def test_assets_projection_vectorized_icl_and_split_heads_discovery(tmp_path: Path) -> None:
    """验证 1.7B 预转置投影、向量化 16 路码本求和与 *_split_heads 离线拆头自动探测。"""
    core_17 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16, proj_dim=8)
    gpu_ops = GpuLinearOps(backend="cpu")
    assets = Qwen3Assets(core_17, gpu_ops=gpu_ops)

    assert assets.has_projection is True
    assert assets.hidden_dim == 16
    assert assets.predictor_dim == 8

    # 校验预转置投影与朴素矩阵乘逐位对齐。
    hidden = np.arange(16, dtype=np.float32) * 0.1
    raw_w = np.load(core_17 / "embeddings" / "proj_weight.npy")
    raw_b = np.load(core_17 / "embeddings" / "proj_bias.npy")
    np.testing.assert_allclose(assets.project_master_hidden(hidden), hidden @ raw_w.T + raw_b, atol=1e-6)

    # 校验向量化 sum_codec_embeddings_seq 与逐帧逐层参考循环严格等价。
    codes = np.arange(5 * NUM_CODEBOOKS, dtype=np.int64).reshape(5, NUM_CODEBOOKS) % 100
    vec_sum = assets.sum_codec_embeddings_seq(codes)
    ref_sum = np.zeros((5, 16), dtype=np.float32)
    for t in range(5):
        for q in range(NUM_CODEBOOKS):
            ref_sum[t] += assets.emb_tables[q][codes[t, q]]
    np.testing.assert_allclose(vec_sum, ref_sum, atol=1e-6)

    # 校验 *_split_heads 自动探测（先测缺失回退 None，再测配对命中）。
    pred_gguf = core_17 / "qwen3_tts_predictor.q8_0.gguf"
    pred_gguf.write_bytes(b"base")
    assert discover_predictor_split_heads(pred_gguf) is None

    slim_gguf = core_17 / "qwen3_tts_predictor.q8_0_split_heads.gguf"
    slim_gguf.write_bytes(b"slim")
    st_path = core_17 / "qwen3_tts_predictor.q8_0_split_heads.safetensors"
    heads = {f"head_{i}": np.full((16, 8), float(i + 1), dtype=np.float16) for i in range(15)}
    save_safetensors(
        st_path,
        heads,
        metadata={"head_count": "15", "external_dtype": "fp16", "output_ggml_type": "F16"},
    )
    discovered = discover_predictor_split_heads(pred_gguf)
    assert discovered is not None
    assert discovered.slim_gguf_path == slim_gguf
    assert len(discovered.head_weights) == 15
    assert discovered.head_weights[2].dtype == np.float32
    assert float(discovered.head_weights[2][0, 0]) == 3.0
    gpu_ops.close()


def test_prompt_builder_prefix_suffix_split_and_icl_equivalence(tmp_path: Path) -> None:
    """验证 icl=False/True 与 stream=True/False 的前缀切分与共享前缀指纹稳定性。"""
    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16, proj_dim=None)
    assets = Qwen3Assets(core_06)
    builder = Qwen3PromptBuilder(_StubTokenizer(), assets)
    spk = np.ones((16,), dtype=np.float32) * 0.3
    codes = np.zeros((10, NUM_CODEBOOKS), dtype=np.int64)

    # icl=True + stream=True：相同参考文本 + 不同目标文本必须产生完全一致的可复用前缀指纹！
    p1 = builder.build_prompt(
        text="今天天气真好",
        lang_id=LANGUAGE_MAP["chinese"],
        spk_emb=spk,
        ref_text="你好世界",
        codes=codes,
        icl=True,
        stream=True,
    )
    p2 = builder.build_prompt(
        text="明天继续出发",
        lang_id=LANGUAGE_MAP["chinese"],
        spk_emb=spk,
        ref_text="你好世界",
        codes=codes,
        icl=True,
        stream=True,
    )
    assert p1.prefix_fingerprint == p2.prefix_fingerprint
    assert p1.prefix_embd.shape[0] > 9  # 静态前缀 + 4 个参考文本重合位均并入可复用前缀
    assert p1.suffix_embd.shape[0] >= 1
    assert p1.full_embd.shape[0] == p1.total_prompt_tokens

    # icl=False + stream=True：相同 (lang_id, spk_emb) 共享静态前缀，suffix 长度恒为 1。
    p3 = builder.build_prompt(text="第一句", lang_id=LANGUAGE_MAP["chinese"], spk_emb=spk, icl=False, stream=True)
    p4 = builder.build_prompt(text="第二句很长", lang_id=LANGUAGE_MAP["chinese"], spk_emb=spk, icl=False, stream=True)
    assert p3.prefix_fingerprint == p4.prefix_fingerprint
    assert p3.suffix_embd.shape[0] == 1
    assert p3.trailing_text_embd is not None and p3.trailing_text_embd.shape[0] == 3

    # 非流式模式 trailing 为 None。
    p5 = builder.build_prompt(
        text="测试", lang_id=LANGUAGE_MAP["chinese"], spk_emb=spk, ref_text="参考", codes=codes, icl=True, stream=False
    )
    assert p5.trailing_text_embd is None
    assert p5.prefix_embd.shape[0] > 9


def test_talker_mrope_prefix_cache_and_lora_isolation(tmp_path: Path) -> None:
    """验证 Talker M-RoPE 4D、同音色前缀热命中、以及切换 LoRA 后的 KV 严格隔离。"""
    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)
    builder = Qwen3PromptBuilder(_StubTokenizer(), assets)
    model = _FakeLlamaModel(n_embd=16, vocab_size=3072)
    pool = _FakeAdapterPool()

    talker = Qwen3Talker(
        model_id="qwen3-tts-clone-0.6b-gguf",
        model=model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=128, n_batch=64, n_ubatch=64, embeddings=True),
        adapter_pool=pool,  # type: ignore[arg-type]
        max_prefix_host_bytes=1024 * 1024,
    )
    ctx = model.contexts[0]
    spk = np.ones((16,), dtype=np.float32) * 0.2
    p1 = builder.build_prompt(text="你好", lang_id=LANGUAGE_MAP["chinese"], spk_emb=spk, icl=False, stream=True)
    p2 = builder.build_prompt(text="再见", lang_id=LANGUAGE_MAP["chinese"], spk_emb=spk, icl=False, stream=True)

    # 首次请求未命中：2 次 decode（prefix 不抽 logits/hidden + suffix 抽 logits/hidden），且位置为 4D M-RoPE。
    _logits1, _hid1, hit1 = talker.prefill(p1)
    assert hit1 is False
    assert len(ctx.decode_calls) == 2
    assert ctx.decode_calls[0]["extract_logits"] is False
    assert ctx.decode_calls[0]["extract_embeddings"] is False
    assert ctx.decode_calls[0]["positions"].size == p1.prefix_embd.shape[0] * 4
    assert ctx.decode_calls[1]["extract_logits"] is True
    assert ctx.decode_calls[1]["extract_embeddings"] is True
    talker.finish_request(succeeded=True)

    # 同 LoRA（纯底座）第二次请求：必须 VRAM 热命中，仅执行 1 次 suffix decode！
    prev_calls = len(ctx.decode_calls)
    _logits2, _hid2, hit2 = talker.prefill(p2)
    assert hit2 is True
    assert len(ctx.decode_calls) == prev_calls + 1
    assert ctx.seq_rm_calls[-1] == (0, p2.prefix_embd.shape[0], -1)
    talker.finish_request(succeeded=True)

    # 挂载自定义音色 LoRA：adapter_fingerprint 改变，即使 prompt 完全一致也绝不错误复用纯底座 KV！
    lora_file = tmp_path / "voice_a_talker.lora.gguf"
    lora_file.write_bytes(b"fake-lora")
    mount = MountedAdapter(
        adapter_id="alice:talker",
        stage_id="talker",
        format="gguf_lora",
        path=lora_file,
        sha256="a" * 64,
        scale=0.8,
    )
    talker.mount_adapters((mount,))
    assert talker.adapter_fingerprint != "base"
    _logits3, _hid3, hit3 = talker.prefill(p1)
    assert hit3 is False
    assert len(ctx.active_adapters) == 1
    talker.finish_request(succeeded=True)

    # 切回同 LoRA 的第二次请求应命中；卸载回 base 也从主机快照安全恢复。
    _logits4, _hid4, hit4 = talker.prefill(p2)
    assert hit4 is True
    talker.finish_request(succeeded=True)

    talker.unmount_adapters()
    assert talker.adapter_fingerprint == "base"
    _logits5, _hid5, hit5 = talker.prefill(p1)
    assert hit5 is True
    talker.finish_request(succeeded=True)
    talker.close()
    assert ctx.closed is True


def test_talker_penalty_window_no_duplicate_accept() -> None:
    """验证滑动窗口重复惩罚与 UnifiedSampler 白名单采样行为。"""
    window = TalkerPenaltyWindow(window_size=2)
    window.record(10)
    window.record(20)
    assert window.history_set == {10, 20}
    window.record(30)
    assert window.history_set == {20, 30}

    sampler = UnifiedSampler(seed=0)
    logits = np.full((3072,), -10.0, dtype=np.float32)
    logits[2500] = 100.0  # 非白名单区域必须被自动屏蔽
    logits[SPECIAL_TOKENS["EOS"]] = 5.0
    params = build_talker_sampling_params(do_sample=False, temperature=0.0, repeat_penalty=1.05)
    assert sampler.sample(logits, params, history_set=window.history_set) == SPECIAL_TOKENS["EOS"]


def test_predictor_slice_fallback_and_split_heads_modes(tmp_path: Path) -> None:
    """验证 Code Predictor 2048 切片回退模式与外置 15×2048 拆头模式及原地嵌入累加。"""
    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)

    # 1. 存量 30,720 词表切片回退模式
    stock_model = _FakeLlamaModel(n_embd=16, vocab_size=15 * CODEBOOK_VOCAB_SIZE)
    stock_pred = Qwen3CodePredictor(
        model=stock_model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=64, n_batch=2, n_ubatch=2, embeddings=False),
    )
    assert stock_pred.using_split_heads is False
    stock_ctx = stock_model.contexts[0]
    expected_sub_codes = [10 + i for i in range(15)]
    for step_idx, target_code in enumerate(expected_sub_codes):
        vec = np.full((15 * CODEBOOK_VOCAB_SIZE,), -5.0, dtype=np.float32)
        vec[step_idx * CODEBOOK_VOCAB_SIZE + target_code] = 9.0
        stock_ctx.next_logits_queue.append(vec)

    codes, summed = stock_pred.predict_frame(
        np.ones((16,), dtype=np.float32),
        code_0=7,
        sampler=UnifiedSampler(seed=0),
        sampling_params=build_predictor_sampling_params(do_sample=False, temperature=0.0),
    )
    assert codes.tolist() == [7, *expected_sub_codes]
    assert len(stock_ctx.decode_calls) == 15
    assert stock_ctx.decode_calls[0]["logit_slice"] == (0, CODEBOOK_VOCAB_SIZE)
    assert stock_ctx.decode_calls[14]["logit_slice"] == (14 * CODEBOOK_VOCAB_SIZE, CODEBOOK_VOCAB_SIZE)

    ref_sum = np.zeros((16,), dtype=np.float32)
    for q_idx, code in enumerate(codes):
        ref_sum += assets.get_codec_embedding(q_idx, int(code))
    np.testing.assert_allclose(summed, ref_sum, atol=1e-6)
    stock_pred.close()

    # 2. *_split_heads 精简 vocab_size=1 外置拆头模式
    slim_model = _FakeLlamaModel(n_embd=16, vocab_size=1)
    head_weights = []
    for step_idx in range(15):
        w = np.zeros((CODEBOOK_VOCAB_SIZE, 16), dtype=np.float32)
        w[step_idx + 3, :] = 1.0
        head_weights.append(w)
    from streamvox.families.qwen3.assets import PredictorSplitHeadAssets

    split_assets = PredictorSplitHeadAssets(
        slim_gguf_path=tmp_path / "slim.gguf",
        safetensors_path=tmp_path / "slim.safetensors",
        head_weights=tuple(head_weights),
    )
    split_pred = Qwen3CodePredictor(
        model=slim_model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=64, n_batch=2, n_ubatch=2, embeddings=True),
        split_head_assets=split_assets,
    )
    # 固定返回全正隐藏态，确保 w[step_idx + 3] 的内积恒为唯一最大值，独立验证 15 步拆头路由。
    orig_decode = slim_model.contexts[0].decode_embeddings

    def _positive_hidden_decode(*args: Any, **kwargs: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        logits_r, emb_r = orig_decode(*args, **kwargs)
        if emb_r is not None:
            emb_r = np.ones_like(emb_r, dtype=np.float32)
        return logits_r, emb_r

    slim_model.contexts[0].decode_embeddings = _positive_hidden_decode  # type: ignore[method-assign]
    assert split_pred.using_split_heads is True
    split_codes, _ = split_pred.predict_frame(
        np.ones((16,), dtype=np.float32),
        code_0=5,
        sampler=UnifiedSampler(seed=0),
        sampling_params=build_predictor_sampling_params(do_sample=False, temperature=0.0),
    )
    assert split_codes.tolist() == [5, *[i + 3 for i in range(15)]]
    assert slim_model.contexts[0].decode_calls[0]["extract_logits"] is False
    assert slim_model.contexts[0].decode_calls[0]["extract_embeddings"] is True
    split_pred.close()


def test_vocoder_gpu_resident_state_zero_frame_guard_and_skip_samples(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """验证声码器 CUDA 显存常驻 19 状态乒乓、0 帧安全返回、长块自动切分与状态打包还原。"""
    fake_runner = _FakeVocoderRunner(backend="cuda", float_dtype=np.dtype(np.float16))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)

    from streamvox.backends.ort.session import OrtSessionConfig

    vocoder = Qwen3Vocoder(
        tmp_path / "decoder.onnx",
        OrtSessionConfig(backend="cuda"),
        sample_rate=24000,
        chunk_size=12,
    )

    # 0 帧调用严禁触碰 ONNX Conv，直接返回空数组。
    empty = vocoder.decode_chunk(np.empty((0, 16), dtype=np.int64), frame_offset=0, is_final=True)
    assert empty.size == 0
    assert len(fake_runner.calls) == 0

    # 首块从主机空状态开始，次块自动切换为 GPU 显存 OrtValue 原地直连（零 state H2D/D2H）。
    pcm0 = vocoder.decode_chunk(np.zeros((12, 16), dtype=np.int64), frame_offset=0, is_final=False)
    pcm1 = vocoder.decode_chunk(np.zeros((12, 16), dtype=np.int64), frame_offset=12, is_final=True)
    assert pcm0.size == 12 * SAMPLES_PER_FRAME
    assert pcm1.size == 12 * SAMPLES_PER_FRAME
    assert fake_runner.calls[0]["state_is_device"] is False
    assert fake_runner.calls[1]["state_is_device"] is True
    assert fake_runner.calls[1]["keep_outputs_on_device"] is True

    # 导出预热快照后重新 reset，首块必须裁掉 LOOKAHEAD_FRAMES * SAMPLES_PER_FRAME。
    snap = vocoder.snapshot_state()
    packed = pack_vocoder_state_into_prompt_arrays(snap)
    restored = extract_vocoder_state_from_prompt_arrays(packed)
    assert restored is not None
    assert set(STATE_INPUT_NAMES).issubset(restored.keys())

    vocoder.reset(restored)
    pcm_after_prewarm = vocoder.decode_chunk(np.zeros((12, 16), dtype=np.int64), frame_offset=0, is_final=False)
    assert pcm_after_prewarm.size == (12 - LOOKAHEAD_FRAMES) * SAMPLES_PER_FRAME

    # 长参考预热（30 帧）应按 chunk_size=12 自动切分为 12+12+6 三次调用，且仅末块 is_final=True。
    prev = len(fake_runner.calls)
    vocoder.reset(None)
    prewarm_pcm = vocoder.decode_chunk(np.zeros((30, 16), dtype=np.int64), frame_offset=0, is_final=True)
    assert prewarm_pcm.size == 30 * SAMPLES_PER_FRAME
    sub_calls = fake_runner.calls[prev:]
    assert [(c["n_frames"], c["is_last"]) for c in sub_calls] == [(12, False), (12, False), (6, True)]

    vocoder.close()
    assert fake_runner.closed is True


def test_runtime_stream_lora_soft_embedding_eviction_and_shutdown_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """验证完整流式推理、纯 LoRA + soft_embedding 音色合成、驱逐先解绑与 §6 严格逆序关闭。"""
    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)
    tokenizer = _StubTokenizer()
    fake_runner = _FakeVocoderRunner(backend="cpu", float_dtype=np.dtype(np.float32))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)

    from streamvox.backends.ort.session import OrtSessionConfig

    vocoder = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cpu"), chunk_size=4)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)

    talker_model = _FakeLlamaModel(n_embd=16, vocab_size=3072)
    pred_model = _FakeLlamaModel(n_embd=16, vocab_size=15 * CODEBOOK_VOCAB_SIZE)
    talker_pool = _FakeAdapterPool()
    pred_pool = _FakeAdapterPool()
    talker = Qwen3Talker(
        model_id="qwen3-tts-clone-0.6b-gguf",
        model=talker_model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=128, n_batch=64, n_ubatch=64, embeddings=True),
        adapter_pool=talker_pool,  # type: ignore[arg-type]
    )
    predictor = Qwen3CodePredictor(
        model=pred_model,  # type: ignore[arg-type]
        assets=assets,
        context_config=LlamaContextConfig(n_ctx=64, n_batch=2, n_ubatch=2, embeddings=False),
        adapter_pool=pred_pool,  # type: ignore[arg-type]
    )

    # 构造不触发真实文件 IO 的轻量化 Qwen3Runtime 实例，精准测试编排与生命周期契约。
    runtime = Qwen3Runtime.__new__(Qwen3Runtime)
    runtime.model_dir = tmp_path
    runtime.model_spec = QWEN3_CLONE_06B_SPEC
    runtime.model_name = QWEN3_CLONE_06B_SPEC.model_name
    runtime.execution_plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime.precision = PrecisionPolicy.LOSSLESS
    runtime.text_preprocess_config = Qwen3TTSClone06BFamily().get_text_preprocess_config()
    runtime.config = load_qwen3_config(QWEN3_CLONE_06B_SPEC)
    runtime.config.chunk_size = 4
    runtime.sample_rate = 24000
    runtime._closed = False
    runtime._init_warmed = True
    import threading

    runtime._request_lock = threading.Lock()
    runtime._active_token_lock = threading.Lock()
    runtime._active_cancel_token = None
    runtime._active_request_cancel = None
    runtime._active_mounts = ()
    runtime._loaded_talker_keys = set()
    runtime._loaded_predictor_keys = set()
    runtime.gpu_ops = GpuLinearOps(backend="cpu")
    runtime.tokenizer = tokenizer
    runtime.assets = assets
    runtime.prompt_builder = Qwen3PromptBuilder(tokenizer, assets)
    runtime.codec_encoder = None
    runtime.speaker_encoder = None
    runtime.talker_model = talker_model  # type: ignore[assignment]
    runtime.predictor_model = pred_model  # type: ignore[assignment]
    runtime.talker_adapter_pool = talker_pool  # type: ignore[assignment]
    runtime.predictor_adapter_pool = pred_pool  # type: ignore[assignment]
    runtime.talker = talker
    runtime.predictor = predictor
    runtime._cuda_stream = None
    runtime.vocoder = vocoder
    runtime.pipeline = pipeline
    runtime.backend_status = BackendStatus(
        llama_backend="cpu",
        onnx_backend="cpu",
        onnx_sessions={"decoder": ("CPUExecutionProvider",)},
    )
    runtime.runtime_info = RuntimeInfo(
        model=runtime.model_name,
        family="Qwen3TTSClone06BFamily",
        bundle_loaded=True,
        asset_count=1,
        compat_fingerprint="fp-qwen3-test",
    )

    # 准备纯 LoRA 音色 + soft_embedding 零开销说话人锚点（无任何参考音频！）
    talker_lora = tmp_path / "bob_talker.lora.gguf"
    talker_lora.write_bytes(b"talker-lora")
    pred_lora = tmp_path / "bob_pred.lora.gguf"
    pred_lora.write_bytes(b"pred-lora")
    soft_path = tmp_path / "bob_spk.safetensors"
    save_safetensors(soft_path, {"speaker_embedding": np.full((16,), 0.4, dtype=np.float32)})

    voice_lora = VoiceProfile(
        voice_id="bob",
        model=runtime.model_name,
        kind="lora",
        sample_rate=24000,
        base_compat_fingerprint="fp-qwen3-test",
        adapters=(
            MountedAdapter("bob:talker", "talker", "gguf_lora", talker_lora, "1" * 64, 1.0),
            MountedAdapter("bob:predictor", "predictor", "gguf_lora", pred_lora, "2" * 64, 0.7),
            MountedAdapter("bob:spk", "talker", "soft_embedding", soft_path, "3" * 64, 1.0),
        ),
    )

    # 预加载后，安排 Talker 产出 6 帧并在第 7 步输出 EOS。
    runtime.preload_adapters(voice_lora.adapters)
    assert len(talker_pool.loaded) == 1
    assert len(pred_pool.loaded) == 1

    talker_ctx = talker_model.contexts[0]
    for frame_idx in range(6):
        vec = np.full((3072,), -5.0, dtype=np.float32)
        vec[frame_idx + 1] = 10.0
        talker_ctx.next_logits_queue.append(vec)
    eos_vec = np.full((3072,), -5.0, dtype=np.float32)
    eos_vec[SPECIAL_TOKENS["EOS"]] = 10.0
    talker_ctx.next_logits_queue.append(eos_vec)

    family = Qwen3TTSClone06BFamily()
    telemetry = StreamTelemetry()
    chunks = list(
        family.synthesize(
            runtime,
            text="你好世界",
            voice=voice_lora,
            telemetry=telemetry,
            temperature=0.0,
            sub_temperature=0.0,
        )
    )
    assert len(chunks) == 2  # 4 帧首块 + 2 帧尾块
    assert sum(c.size for c in chunks) == 6 * SAMPLES_PER_FRAME
    assert telemetry.frames_generated == 6
    assert telemetry.chunks_emitted == 2
    assert telemetry.audio_seconds == pytest.approx(6 * SAMPLES_PER_FRAME / 24000.0)
    assert set(telemetry.active_adapters) == {"bob:talker", "bob:predictor", "bob:spk"}
    assert len(talker_ctx.active_adapters) == 1
    assert len(pred_model.contexts[0].active_adapters) == 1

    # 驱逐 bob 时必须先自动解绑活跃适配器，再从池中移除。
    runtime.evict_adapter("bob")
    assert talker_ctx.active_adapters == []
    assert pred_model.contexts[0].active_adapters == []
    assert len(talker_pool.loaded) == 0
    assert len(pred_pool.loaded) == 0

    # 验证 §6 严格逆序关闭顺序：pipeline -> talker/predictor -> adapter_pool -> model -> gpu_ops -> cuda_stream。
    close_order: list[str] = []

    class _StreamSpy:
        def close(self) -> None:
            close_order.append("cuda_stream")

    orig_pipe_close = pipeline.close
    orig_talker_close = talker.close
    orig_pred_close = predictor.close
    orig_tpool_clear = talker_pool.clear
    orig_ppool_clear = pred_pool.clear
    orig_tmodel_close = talker_model.close
    orig_pmodel_close = pred_model.close

    pipeline.close = lambda: (close_order.append("pipeline"), orig_pipe_close())[1]  # type: ignore[method-assign]
    talker.close = lambda: (close_order.append("talker"), orig_talker_close())[1]  # type: ignore[method-assign]
    predictor.close = lambda: (close_order.append("predictor"), orig_pred_close())[1]  # type: ignore[method-assign]
    talker_pool.clear = lambda: (close_order.append("talker_pool"), orig_tpool_clear())[1]  # type: ignore[method-assign]
    pred_pool.clear = lambda: (close_order.append("pred_pool"), orig_ppool_clear())[1]  # type: ignore[method-assign]
    talker_model.close = lambda: (close_order.append("talker_model"), orig_tmodel_close())[1]  # type: ignore[method-assign]
    pred_model.close = lambda: (close_order.append("pred_model"), orig_pmodel_close())[1]  # type: ignore[method-assign]
    runtime._cuda_stream = _StreamSpy()  # type: ignore[assignment]

    runtime.shutdown()
    # 再次调用必须幂等不报错。
    runtime.shutdown()
    assert close_order.index("pipeline") < close_order.index("talker")
    assert close_order.index("talker") < close_order.index("talker_pool")
    assert close_order.index("predictor") < close_order.index("pred_pool")
    assert close_order.index("talker_pool") < close_order.index("talker_model")
    assert close_order.index("pred_pool") < close_order.index("pred_model")
    assert close_order[-1] == "cuda_stream"


def test_create_voice_and_voice_bundle_roundtrip_and_early_close(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """验证 create_voice 提取 L1 资产落盘 VoiceBundle v2 往返，以及提前关闭生成器不泄锁。"""
    from streamvox.assets.voice_bundle import load_voice_bundle, save_voice_bundle
    from streamvox.backends.ort.session import OrtSessionConfig

    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)
    fake_runner = _FakeVocoderRunner(backend="cpu", float_dtype=np.dtype(np.float32))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)

    vocoder = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cpu"), chunk_size=4)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    talker_model = _FakeLlamaModel(n_embd=16, vocab_size=3072)
    pred_model = _FakeLlamaModel(n_embd=16, vocab_size=15 * CODEBOOK_VOCAB_SIZE)

    runtime = Qwen3Runtime.__new__(Qwen3Runtime)
    runtime.model_dir = tmp_path
    runtime.model_spec = QWEN3_CLONE_06B_SPEC
    runtime.model_name = QWEN3_CLONE_06B_SPEC.model_name
    runtime.execution_plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime.precision = PrecisionPolicy.LOSSLESS
    runtime.text_preprocess_config = Qwen3TTSClone06BFamily().get_text_preprocess_config()
    runtime.config = load_qwen3_config(QWEN3_CLONE_06B_SPEC)
    runtime.config.chunk_size = 4
    runtime.sample_rate = 24000
    runtime._closed = False
    runtime._init_warmed = True
    import threading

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
    runtime.codec_encoder = type(
        "_StubCodecEnc",
        (),
        {"encode": lambda _s, _wav: np.zeros((6, NUM_CODEBOOKS), dtype=np.int64), "close": lambda _s: None},
    )()  # type: ignore[assignment]
    runtime.speaker_encoder = type(
        "_StubSpkEnc",
        (),
        {"encode": lambda _s, _wav: np.full((16,), 0.25, dtype=np.float32), "close": lambda _s: None},
    )()  # type: ignore[assignment]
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
        compat_fingerprint="fp-qwen3-roundtrip",
    )

    family = Qwen3TTSClone06BFamily()
    wav = np.linspace(-0.2, 0.2, 4800, dtype=np.float32)
    voice = family.create_voice(
        runtime,
        voice_id="alice",
        sample_rate=24000,
        audio_data=wav,
        prompt_text="参考音频",
    )
    assert voice.kind == "prompt"
    assert voice.prompt_arrays["prompt_codes"].shape == (6, NUM_CODEBOOKS)
    assert voice.prompt_arrays["speaker_embedding"].shape == (16,)
    assert extract_vocoder_state_from_prompt_arrays(voice.prompt_arrays) is not None

    # 持久化为 VoiceBundle v2 并热加载（不读 WAV），再测提前 .close() 生成器释放锁。
    bundle_dir = tmp_path / "voice_alice"
    save_voice_bundle(bundle_dir, voice)
    reloaded = load_voice_bundle(bundle_dir, expected_model=runtime.model_name, include_references=False)
    assert reloaded.references == ()
    assert reloaded.prompt_meta["prompt_text"] == "参考音频"

    gen = family.synthesize(
        runtime,
        text="长文本测试",
        voice=reloaded,
        icl=True,
        temperature=0.0,
        sub_temperature=0.0,
        max_new_tokens=20,
    )
    first_chunk = next(gen)
    assert first_chunk.size > 0

    # 活动流暂停期间：二次合成、热切 LoRA、驱逐适配器、shutdown 均须立即拒接且不释放任何资源。
    with pytest.raises(RuntimeError, match="活动流式请求"):
        next(family.synthesize(runtime, text="并发冲突", voice=reloaded, max_new_tokens=4))
    with pytest.raises(RuntimeError, match="活动流式请求"):
        runtime.mount_adapters(())
    with pytest.raises(RuntimeError, match="活动流式请求"):
        runtime.evict_adapter("alice")
    with pytest.raises(RuntimeError, match="活动流式请求"):
        runtime.shutdown()
    assert runtime._closed is False
    assert runtime.pipeline is not None
    assert runtime.talker_model is not None

    gen.close()

    # 提前关闭后锁必须完全释放，下一次请求可直接顺利执行（超过 4 帧 lookahead 裁切窗产出音频）。
    tel2 = StreamTelemetry()
    gen2 = family.synthesize(
        runtime,
        text="二次测试",
        voice=reloaded,
        icl=True,
        telemetry=tel2,
        temperature=0.0,
        sub_temperature=0.0,
        max_new_tokens=8,
    )
    assert next(gen2).size > 0
    assert tel2.first_chunk_ms >= tel2.prefill_ms > 0
    first_prefill = tel2.prefill_ms
    list(gen2)
    assert tel2.prefill_ms == first_prefill
    assert tel2.prefix_cache_hit is False

    # 即使上次请求达到 max_new_tokens 正常结束，同音色 ICL 前缀仍须在显存热命中。
    tel3 = StreamTelemetry()
    gen3 = family.synthesize(
        runtime,
        text="三次测试",
        voice=reloaded,
        icl=True,
        telemetry=tel3,
        temperature=0.0,
        sub_temperature=0.0,
        max_new_tokens=8,
    )
    assert next(gen3).size > 0
    assert tel3.prefix_cache_hit is True
    list(gen3)
    assert tel3.prefix_cache_hit is True
    runtime.shutdown()


def test_vocoder_cuda_sync_failure_poisons_and_blocks_reuse(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """验证独立 CUDA 流同步失败后置毒化位 _failed，阻断后续复用潜在在途 DMA 锁页缓冲。"""
    from streamvox.backends.ort.session import OrtSessionConfig

    fake_runner = _FakeVocoderRunner(backend="cuda", float_dtype=np.dtype(np.float16))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)
    vocoder = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cuda"), chunk_size=4)

    class _BoomStream:
        def __init__(self) -> None:
            self.sync_calls = 0

        def synchronize(self) -> None:
            self.sync_calls += 1
            raise RuntimeError("cudaStreamSynchronize boom")

    boom_stream = _BoomStream()
    vocoder._cuda_stream = boom_stream  # type: ignore[assignment]
    err = RuntimeError("enqueue failure")
    vocoder._drain_cuda_after_failure(err)
    assert boom_stream.sync_calls == 1
    assert vocoder._failed is True

    with pytest.raises(RuntimeError, match="故障"):
        vocoder.decode_chunk(np.zeros((4, 16), dtype=np.int64), frame_offset=0, is_final=False)
    # 毒化态 close() 不应再次调用失败流的 synchronize()。
    vocoder.close()
    assert boom_stream.sync_calls == 1

    # 验证 snapshot_state() 同步失败同样置 _failed=True 并阻断复用。
    vocoder2 = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cuda"), chunk_size=4)
    boom2 = _BoomStream()
    vocoder2._cuda_stream = boom2  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="boom"):
        vocoder2.snapshot_state()
    assert vocoder2._failed is True
    with pytest.raises(RuntimeError, match="故障"):
        vocoder2.reset(None)
    vocoder2.close()
    assert boom2.sync_calls == 1


def test_review_regressions_multiseg_cancel_create_voice_lock_adapter_validation_and_split_only_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """回归覆盖 #83 全部审查项：多段取消不续跑、关后拒调、create_voice 持锁防竞态、非法适配器拒降级与 split_heads 独占目录启动。"""
    import json
    import threading
    from streamvox.backends.ort.session import OrtSessionConfig

    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)
    fake_runner = _FakeVocoderRunner(backend="cpu", float_dtype=np.dtype(np.float32))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)

    vocoder = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cpu"), chunk_size=2)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    talker_model = _FakeLlamaModel(n_embd=16, vocab_size=3072)
    pred_model = _FakeLlamaModel(n_embd=16, vocab_size=15 * CODEBOOK_VOCAB_SIZE)

    encode_calls = {"codec": 0, "speaker": 0}

    class _CountingCodecEnc:
        def encode(self, _wav: np.ndarray) -> np.ndarray:
            encode_calls["codec"] += 1
            return np.zeros((4, NUM_CODEBOOKS), dtype=np.int64)

        def close(self) -> None:
            pass

    class _CountingSpkEnc:
        def encode(self, _wav: np.ndarray) -> np.ndarray:
            encode_calls["speaker"] += 1
            return np.full((16,), 0.2, dtype=np.float32)

        def close(self) -> None:
            pass

    runtime = Qwen3Runtime.__new__(Qwen3Runtime)
    runtime.model_dir = tmp_path
    runtime.model_spec = QWEN3_CLONE_06B_SPEC
    runtime.model_name = QWEN3_CLONE_06B_SPEC.model_name
    runtime.execution_plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    runtime.precision = PrecisionPolicy.LOSSLESS
    runtime.text_preprocess_config = Qwen3TTSClone06BFamily().get_text_preprocess_config()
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
    runtime.codec_encoder = _CountingCodecEnc()  # type: ignore[assignment]
    runtime.speaker_encoder = _CountingSpkEnc()  # type: ignore[assignment]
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
        compat_fingerprint="fp-qwen3-reg",
    )

    # 1. 非法 LoRA stage_id 或 format 必须显式报错，绝不静默降级纯底模。
    dummy_lora = tmp_path / "bad.lora.gguf"
    dummy_lora.write_bytes(b"bad")
    bad_stage = MountedAdapter("v:backbone", "backbone", "gguf_lora", dummy_lora, "a" * 64, 1.0)
    bad_format = MountedAdapter("v:talker", "talker", "onnx_adapter", dummy_lora, "b" * 64, 1.0)
    zero_scale = MountedAdapter("v:ignored", "backbone", "onnx_adapter", dummy_lora, "c" * 64, 0.0)
    with pytest.raises(ValueError, match="适配器阶段"):
        runtime.mount_adapters((bad_stage,))
    with pytest.raises(ValueError, match="适配器格式"):
        runtime.mount_adapters((bad_format,))
    with pytest.raises(ValueError, match="适配器格式"):
        runtime.preload_adapters((bad_format,))
    runtime.mount_adapters((zero_scale,))

    # 2. 多段流暂停于第 0 段时：create_voice 被立即拒绝且不调编码器；shutdown() 触发请求级取消后不续跑第 1 段。
    family = Qwen3TTSClone06BFamily()
    voice = VoiceProfile(
        voice_id="v1",
        model=runtime.model_name,
        kind="prompt",
        sample_rate=24000,
        prompt_arrays={"speaker_embedding": np.full((16,), 0.2, dtype=np.float32)},
    )
    built_segments: list[str] = []
    orig_build = runtime.prompt_builder.build_prompt

    def _spy_build(*args: Any, **kwargs: Any) -> Any:
        built_segments.append(str(kwargs.get("text", "")))
        return orig_build(*args, **kwargs)

    runtime.prompt_builder.build_prompt = _spy_build  # type: ignore[method-assign]

    gen = family.synthesize(
        runtime,
        text="第一句内容较长。第二句绝不应被执行。",
        voice=voice,
        max_length=10,
        min_length=2,
        temperature=0.0,
        sub_temperature=0.0,
        max_new_tokens=6,
    )
    first = next(gen)
    assert first.size > 0
    assert len(built_segments) == 1

    # 活动流期间调用 create_voice 须立即拒绝，且编码器零调用。
    with pytest.raises(RuntimeError, match="活动流式请求"):
        family.create_voice(
            runtime,
            voice_id="concurrent",
            sample_rate=24000,
            audio_data=np.zeros((2400,), dtype=np.float32),
        )
    assert encode_calls == {"codec": 0, "speaker": 0}

    # 活动流期间调用 shutdown() 触发取消但拒关；随后耗尽生成器时第 1 段绝不可被启动。
    with pytest.raises(RuntimeError, match="活动流式请求"):
        runtime.shutdown()
    assert list(gen) == []
    assert len(built_segments) == 1

    # 正常关闭（验证 assets memmap 也同步释放）后再次合成须直接报已关闭，而非 tokenizer=None 误导错误。
    runtime.shutdown()
    assert assets._closed is True
    with pytest.raises(RuntimeError, match="已经关闭"):
        next(family.synthesize(runtime, text="已关机测试", voice=voice))

    # 3. 仅含 *_split_heads.{gguf,safetensors}、不含原版 30,720 词表 predictor GGUF 的精简目录必须可正常启动。
    slim_root = tmp_path / "slim_bundle"
    ckpt = slim_root / "ckpt"
    core = ckpt / "clone_0.6B"
    emb_dir = core / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    # 复用已生成的轻量 embedding 文件
    for npy_file in (core_06 / "embeddings").glob("*.npy"):
        (emb_dir / npy_file.name).write_bytes(npy_file.read_bytes())
    (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
    (ckpt / "qwen3_tts_decoder.fp16.onnx").write_bytes(b"onnx")
    (core / "qwen3_tts_talker.q5_k.gguf").write_bytes(b"talker")
    # 故意不创建 qwen3_tts_predictor.q8_0.gguf，仅提供 *_split_heads 配对资产！
    slim_pred = core / "qwen3_tts_predictor.q8_0_split_heads.gguf"
    slim_pred.write_bytes(b"slim-pred")
    slim_st = core / "qwen3_tts_predictor.q8_0_split_heads.safetensors"
    save_safetensors(
        slim_st,
        {f"head_{i}": np.zeros((16, 16), dtype=np.float16) for i in range(15)},
        metadata={"head_count": "15", "external_dtype": "fp16", "output_ggml_type": "F16"},
    )
    (slim_root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "model": QWEN3_CLONE_06B_SPEC.model_name,
                "assets": [
                    {"path": "ckpt/tokenizer.json", "sha256": "0" * 64, "role": "runtime_required"},
                    {"path": "ckpt/qwen3_tts_decoder.fp16.onnx", "sha256": "0" * 64, "role": "runtime_required"},
                    {"path": "ckpt/clone_0.6B/qwen3_tts_talker.q5_k.gguf", "sha256": "0" * 64, "role": "runtime_required"},
                    {
                        "path": "ckpt/clone_0.6B/qwen3_tts_predictor.q8_0_split_heads.gguf",
                        "sha256": "0" * 64,
                        "role": "runtime_optional",
                        "variant": "split_heads",
                    },
                    {
                        "path": "ckpt/clone_0.6B/qwen3_tts_predictor.q8_0_split_heads.safetensors",
                        "sha256": "0" * 64,
                        "role": "runtime_optional",
                        "variant": "split_heads",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    loaded_gguf_paths: list[Path] = []

    def _fake_llama_model_ctor(path: Path, **_kw: Any) -> _FakeLlamaModel:
        loaded_gguf_paths.append(Path(path))
        return _FakeLlamaModel(n_embd=16, vocab_size=1 if "split_heads" in Path(path).name else 3072)

    monkeypatch.setattr("streamvox.families.qwen3.runtime.Tokenizer.from_file", lambda _p: _StubTokenizer())
    monkeypatch.setattr("streamvox.families.qwen3.runtime.LlamaModel", _fake_llama_model_ctor)
    monkeypatch.setattr("streamvox.families.qwen3.runtime.GgufAdapterPool", lambda *_a, **_kw: _FakeAdapterPool())

    slim_rt = family.load_runtime(
        RuntimeRequest(
            model_dir=slim_root,
            execution_plan=build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS),
            verify_model_sha256=False,
        )
    )
    try:
        assert slim_rt.runtime_info.metadata["predictor_mode"] == "split_heads"
        assert slim_pred.resolve() in {p.resolve() for p in loaded_gguf_paths}
    finally:
        slim_rt.shutdown()


def test_qwen3_none_kwargs_filtered_and_runtime_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """验证归一化过滤非可空 None 参数，且运行时直传 None 仍能安全回落默认配置并正常产出音频。"""
    import threading
    from streamvox.backends.ort.session import OrtSessionConfig

    family = Qwen3TTSClone06BFamily()
    normalized = family.normalize_synthesize_kwargs(
        icl=None,
        stream=None,
        language=None,
        max_length=None,
        min_length=None,
        remove_meaningless_chars=None,
        first_chunk_frames=None,
        temperature=None,
        top_p=None,
        top_k=None,
        min_p=None,
        repeat_penalty=None,
        penalty_last_n=None,
        seed=None,
        sub_temperature=None,
        sub_top_p=None,
        sub_top_k=None,
        sub_seed=None,
        max_new_tokens=None,
    )
    # 仅显式可空键保留 None，其余非可空参数均应被过滤以避免覆盖运行时默认值。
    assert normalized == {"first_chunk_frames": None, "seed": None, "sub_seed": None}

    core_06 = _create_fake_qwen3_core_dir(tmp_path, hidden_dim=16)
    assets = Qwen3Assets(core_06)
    fake_runner = _FakeVocoderRunner(backend="cpu", float_dtype=np.dtype(np.float32))
    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: fake_runner)

    vocoder = Qwen3Vocoder(tmp_path / "decoder.onnx", OrtSessionConfig(backend="cpu"), chunk_size=2)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    talker_model = _FakeLlamaModel(n_embd=16, vocab_size=3072)
    pred_model = _FakeLlamaModel(n_embd=16, vocab_size=15 * CODEBOOK_VOCAB_SIZE)

    runtime = Qwen3Runtime.__new__(Qwen3Runtime)
    runtime.model_dir = tmp_path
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
        compat_fingerprint="fp-qwen3-none-fallback",
    )

    # 注入 6 步高置信度有效帧与第 7 步 EOS，确保 max_new_tokens=None 时按 EOS 收敛并越过 lookahead 产出音频。
    frame_logits = np.full((3072,), -100.0, dtype=np.float32)
    frame_logits[5] = 100.0
    eos_logits = np.full((3072,), -100.0, dtype=np.float32)
    eos_logits[SPECIAL_TOKENS["EOS"]] = 100.0
    talker_model.contexts[0].next_logits_queue.extend([frame_logits] * 6 + [eos_logits])

    captured_preprocess: dict[str, Any] = {}
    captured_prompt: dict[str, Any] = {}
    captured_talker_sampling: dict[str, Any] = {}
    captured_pred_sampling: dict[str, Any] = {}

    orig_preprocess = preprocess_qwen3_text
    orig_build_prompt = runtime.prompt_builder.build_prompt
    orig_talker_params = build_talker_sampling_params
    orig_pred_params = build_predictor_sampling_params

    def _spy_preprocess(text: str, **kwargs: Any) -> Any:
        captured_preprocess.update(kwargs)
        return orig_preprocess(text, **kwargs)

    def _spy_build_prompt(*args: Any, **kwargs: Any) -> Any:
        captured_prompt.update(kwargs)
        return orig_build_prompt(*args, **kwargs)

    def _spy_talker_params(**kwargs: Any) -> Any:
        captured_talker_sampling.update(kwargs)
        return orig_talker_params(**kwargs)

    def _spy_pred_params(**kwargs: Any) -> Any:
        captured_pred_sampling.update(kwargs)
        return orig_pred_params(**kwargs)

    monkeypatch.setattr("streamvox.families.qwen3.runtime.preprocess_qwen3_text", _spy_preprocess)
    monkeypatch.setattr("streamvox.families.qwen3.runtime.build_talker_sampling_params", _spy_talker_params)
    monkeypatch.setattr("streamvox.families.qwen3.runtime.build_predictor_sampling_params", _spy_pred_params)
    runtime.prompt_builder.build_prompt = _spy_build_prompt  # type: ignore[method-assign]

    voice = VoiceProfile(
        voice_id="ref_none",
        model=runtime.model_name,
        kind="prompt",
        sample_rate=24000,
        prompt_arrays={"speaker_embedding": np.full((16,), 0.2, dtype=np.float32)},
    )
    try:
        # 绕过归一化直接传入全 None 选项，验证 runtime 侧双重兜底不崩溃且默认值不被破坏。
        chunks = list(
            runtime.synthesize_stream(
                text="你好，空值参数兜底验证。",
                voice=voice,
                options={
                    "language": None,
                    "icl": None,
                    "stream": None,
                    "remove_meaningless_chars": None,
                    "max_length": None,
                    "min_length": None,
                    "first_chunk_frames": None,
                    "temperature": None,
                    "top_p": None,
                    "top_k": None,
                    "min_p": None,
                    "repeat_penalty": None,
                    "penalty_last_n": None,
                    "seed": None,
                    "sub_temperature": None,
                    "sub_top_p": None,
                    "sub_top_k": None,
                    "sub_seed": None,
                    "max_new_tokens": None,
                },
            )
        )
        assert len(chunks) >= 1
        assert sum(chunk.size for chunk in chunks) > 0
        assert captured_preprocess["language"] == "auto"
        assert captured_preprocess["max_length"] == runtime.config.max_length
        assert captured_preprocess["min_length"] == runtime.config.min_length
        assert captured_preprocess["remove_meaningless_chars"] is False
        assert captured_prompt["stream"] is True
        assert captured_prompt["icl"] is False
        sc = runtime.config.sample_config
        assert captured_talker_sampling == {
            "temperature": sc.temperature,
            "top_p": sc.top_p,
            "top_k": sc.top_k,
            "min_p": sc.min_p,
            "repeat_penalty": sc.repeat_penalty,
        }
        assert captured_pred_sampling == {
            "temperature": sc.sub_temperature,
            "top_p": sc.sub_top_p,
            "top_k": sc.sub_top_k,
        }
    finally:
        runtime.shutdown()






def test_apple_preload_upgrades_only_legacy_causal_history_and_reuses_it():
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock

    from streamvox.families.qwen3.vocoder import STATE_INPUT_NAMES

    runtime = Qwen3Runtime.__new__(Qwen3Runtime)
    runtime._request_lock = threading.Lock()
    runtime._closed = False
    runtime.precision = PrecisionPolicy.APPLE_MIXED
    runtime.vocoder = SimpleNamespace(causal=True)
    runtime._causal_prompt = None
    state = {"apple_frame_position": np.array([8])}
    warm = Mock(return_value=(None, state))
    runtime.pipeline = SimpleNamespace(prewarm_vocoder=warm)
    codes = np.arange(128, dtype=np.int32).reshape(8, 16)
    legacy = SimpleNamespace(prompt_arrays={"prompt_codes": codes})
    runtime.prepare_reference(legacy)
    runtime.prepare_reference(legacy)
    assert runtime._reference_state_locked(legacy) is state
    warm.assert_called_once()
    assert warm.call_args.args[0].dtype == np.int64
    assert list(legacy.prompt_arrays) == ["prompt_codes"]
    # Even a reused voice ID can change recordings. Cache by contents.
    codes[0, 0] += 1
    runtime.prepare_reference(legacy)
    assert warm.call_count == 2
    native = {f"decoder_state__{k}": np.zeros(1) for k in STATE_INPUT_NAMES}
    native["decoder_state__apple_frame_position"] = np.array([17])
    native["prompt_codes"] = codes
    runtime.prepare_reference(SimpleNamespace(prompt_arrays=native))
    assert runtime._reference_state_locked(SimpleNamespace(prompt_arrays=native))["apple_frame_position"].item() == 17
    assert warm.call_count == 2
    assert runtime._causal_prompt is None
    with runtime._request_lock, pytest.raises(RuntimeError, match="prepare_reference"):
        runtime.prepare_reference(legacy)
    warm.side_effect = ValueError("bad reference")
    with pytest.raises(ValueError, match="bad reference"):
        runtime.prepare_reference(legacy)
    assert not runtime._request_lock.locked() and runtime._causal_prompt is None
