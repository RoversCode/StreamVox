"""Breeze TTS 2 新五层家族架构单元测试（覆盖精度分流、零壳查表、CFG 前缀共享、拆头、双图声码器与 LoRA 隔离）。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pytest

from streamvox.assets.model_bundle import write_local_manifest
from streamvox.assets.safetensors_io import save_safetensors
from streamvox.assets.voice_bundle import MountedAdapter, VoiceProfile
from streamvox.backends.device import (
    ExecutionPlan,
    ExecutionTarget,
    LlamaBackendResolution,
    OnnxBackendResolution,
    PrecisionPolicy,
    build_execution_plan,
)
from streamvox.backends.llama.native import GGML_TYPE_F16, GGML_TYPE_F32
from streamvox.families.base import RuntimeRequest
from streamvox.families.breeze import (
    BREEZE_TTS_2_GGUF_SPEC,
    BreezeRuntime,
    BreezeTTS2GGUFFamily,
    resolve_breeze_precision_config,
)
from streamvox.families.breeze.runtime import (
    _build_compat_fingerprint,
    _dequantize_external_weight,
    _extract_onnx_single_f32_span,
)
from streamvox.families.breeze.templates import (
    ReferencePrefixCache,
    build_reference_prefix,
    build_target_embeddings,
    normalize_speaker_slot,
)
from streamvox.families.breeze.text import CpuTextEncoder, HybridTextEncoder
from streamvox.families.breeze.vocoder import BreezeStreamingVocoder
from streamvox.pipeline.telemetry import StreamTelemetry


def _encode_varint(value: int) -> bytes:
    """编码无符号 protobuf varint，供测试构造极简标准 ONNX 二进制使用。"""
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def _encode_len_field(field_num: int, payload: bytes) -> bytes:
    """编码 wire_type=2 的 protobuf 长度分隔字段。"""
    return _encode_varint((field_num << 3) | 2) + _encode_varint(len(payload)) + payload


def _build_single_f32_onnx(tensor: np.ndarray, *, packed_dims: bool = True) -> bytes:
    """构造仅含单个内嵌 FP32 初始化张量的合法极简 ONNX ModelProto 字节流。"""
    arr = np.ascontiguousarray(tensor, dtype="<f4")
    tp = bytearray()
    if packed_dims:
        packed = b"".join(_encode_varint(int(dim)) for dim in arr.shape)
        tp += _encode_len_field(1, packed)
    else:
        for dim in arr.shape:
            tp += _encode_varint((1 << 3) | 0) + _encode_varint(int(dim))
    tp += _encode_varint((2 << 3) | 0) + _encode_varint(1)  # FLOAT
    tp += _encode_len_field(9, arr.tobytes(order="C"))     # raw_data
    graph = _encode_len_field(5, bytes(tp))                # GraphProto.initializer
    return _encode_len_field(7, graph)                     # ModelProto.graph


class _FakeTokenizer:
    """轻量确定性分词器替身，验证官方分段边界与说话人槽位拼接。"""

    def __init__(self) -> None:
        self.encode_calls: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> Any:
        self.encode_calls.append(text)

        class _Enc:
            def __init__(self, ids: list[int]) -> None:
                self.ids = ids

        # 按字符编码为稳定 token ID（避开 0 填充位）
        ids = [10 + (ord(ch) % 90) for ch in text]
        return _Enc(ids if ids else [10])

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(32 + (int(item) % 60)) for item in ids)


class _FakeTextEncoder:
    """轻量文本编码器替身，记录输入形状与调用次数。"""

    def __init__(self, hidden_size: int = 8) -> None:
        self.hidden_size = hidden_size
        self.calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.soft_overrides: dict[int, np.ndarray] = {}
        self.providers = ("CPUExecutionProvider",)
        self.uses_bf16 = False
        self.closed = False

    def set_soft_token_overrides(self, overrides: dict[int, np.ndarray] | None) -> None:
        self.soft_overrides = dict(overrides or {})

    def run(self, feeds: dict[str, object]) -> dict[str, np.ndarray]:
        ids = np.asarray(feeds["input_ids"], dtype=np.int64)
        mask = np.asarray(feeds["attention_mask"], dtype=np.int64)
        self.calls.append((ids.shape, mask.shape))
        out = np.zeros((ids.shape[0], ids.shape[1], self.hidden_size), dtype=np.float32)
        out[..., 0] = ids.astype(np.float32) * 0.01
        return {"embeddings": out}

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. 精度策略分流测试
# ---------------------------------------------------------------------------


def test_resolve_breeze_precision_config_separates_strict_and_max_perf() -> None:
    """STRICT_FP32 保持 n_ubatch=2/F32/FA=False；Q8_0 下 LOSSLESS/NATIVE_BF16 全面解锁。"""
    strict_cuda = resolve_breeze_precision_config(
        PrecisionPolicy.STRICT_FP32,
        llama_backend="cuda",
        onnx_backend="cuda",
        weight_precision="q8_0",
    )
    assert strict_cuda.backbone_n_ubatch == 2
    assert strict_cuda.depth_n_ubatch == 2
    assert strict_cuda.kv_type == GGML_TYPE_F32
    assert strict_cuda.flash_attn is False
    assert strict_cuda.use_tf32 is False
    assert strict_cuda.prefix_alignment == 2
    assert strict_cuda.allow_cuda_bf16_text is False

    lossless_q8 = resolve_breeze_precision_config(
        PrecisionPolicy.LOSSLESS,
        llama_backend="cuda",
        onnx_backend="cuda",
        weight_precision="q8_0",
    )
    assert lossless_q8.backbone_n_ubatch == 512
    assert lossless_q8.kv_type == GGML_TYPE_F16
    assert lossless_q8.flash_attn is True
    assert lossless_q8.prefix_alignment == 1
    assert lossless_q8.allow_cuda_bf16_text is False

    # FP32 基准权重包在 LOSSLESS 档下仍保守维持 FP32 护栏，不静默降低参考精度。
    lossless_fp32 = resolve_breeze_precision_config(
        PrecisionPolicy.LOSSLESS,
        llama_backend="cuda",
        onnx_backend="cuda",
        weight_precision="float32",
    )
    assert lossless_fp32.backbone_n_ubatch == 2
    assert lossless_fp32.kv_type == GGML_TYPE_F32
    assert lossless_fp32.flash_attn is False

    bf16_cuda = resolve_breeze_precision_config(
        PrecisionPolicy.NATIVE_BF16,
        llama_backend="cuda",
        onnx_backend="cuda",
        weight_precision="q8_0",
    )
    assert bf16_cuda.backbone_n_ubatch == 512
    assert bf16_cuda.kv_type == GGML_TYPE_F16
    assert bf16_cuda.flash_attn is True
    assert bf16_cuda.allow_cuda_bf16_text is True

    bf16_cpu = resolve_breeze_precision_config(
        PrecisionPolicy.NATIVE_BF16,
        llama_backend="cpu",
        onnx_backend="cpu",
        weight_precision="q8_0",
    )
    assert bf16_cpu.allow_cuda_bf16_text is False


# ---------------------------------------------------------------------------
# 2. 模板、说话人槽位与参考前缀缓存测试
# ---------------------------------------------------------------------------


def test_speaker_slot_and_reference_prefix_cache_skips_recompute() -> None:
    """校验 [S0]..[S9] 合法性及参考前缀缓存命中时跳过重复编码与音频查表。"""
    assert normalize_speaker_slot(None) == "[S0]"
    assert normalize_speaker_slot("[S9]") == "[S9]"
    with pytest.raises(ValueError):
        normalize_speaker_slot("[S10]")
    with pytest.raises(TypeError):
        normalize_speaker_slot(123)  # type: ignore[arg-type]

    tokenizer = _FakeTokenizer()
    text_enc = _FakeTextEncoder(hidden_size=8)
    embed_calls = 0

    def _embed_audio(codes: np.ndarray) -> np.ndarray:
        nonlocal embed_calls
        embed_calls += 1
        return np.ones((codes.shape[0], 8), dtype=np.float32)

    cache = ReferencePrefixCache(max_bytes=1024 * 1024)
    codes = np.arange(32, dtype=np.int64).reshape(2, 16)

    first = build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=text_enc,
        audio_embed_fn=_embed_audio,
        prompt_text="测试参考语音",
        audio_codes=codes,
        hidden_size=8,
        eos_code=0,
        num_codebooks=16,
        speaker_slot="[S1]",
        prefix_cache=cache,
    )
    second = build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=text_enc,
        audio_embed_fn=_embed_audio,
        prompt_text="测试参考语音",
        audio_codes=codes,
        hidden_size=8,
        eos_code=0,
        num_codebooks=16,
        speaker_slot="[S1]",
        prefix_cache=cache,
    )
    assert first is not None and second is not None
    assert first.prompt_fingerprint == second.prompt_fingerprint
    # 第二次命中缓存，不再重复调文本编码与音频查表。
    assert len(text_enc.calls) == 1
    assert embed_calls == 1

    # 切换说话人槽位必须产生新指纹并重新编码。
    other_slot = build_reference_prefix(
        tokenizer=tokenizer,
        text_encoder=text_enc,
        audio_embed_fn=_embed_audio,
        prompt_text="测试参考语音",
        audio_codes=codes,
        hidden_size=8,
        eos_code=0,
        num_codebooks=16,
        speaker_slot="[S2]",
        prefix_cache=cache,
    )
    assert other_slot is not None
    assert other_slot.prompt_fingerprint != first.prompt_fingerprint
    assert len(text_enc.calls) == 2

    # 目标文本 CFG 正负分支打包单次编码且各自截断为独立真实长度。
    branches = build_target_embeddings(
        tokenizer=tokenizer,
        text_encoder=text_enc,
        text="你好世界",
        instructions=["温柔女声", ""],
        hidden_size=8,
        speaker_slot="[S1]",
    )
    assert len(branches) == 2
    assert branches[0].shape[0] > branches[1].shape[0]
    assert branches[0].shape[1] == 8 and branches[1].shape[1] == 8


# ---------------------------------------------------------------------------
# 3. 零 ORT 查表壳 HybridTextEncoder 与 BF16 变体选择测试
# ---------------------------------------------------------------------------


def test_hybrid_text_encoder_memmap_lookup_soft_override_and_bf16_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 HybridTextEncoder 直接 memmap 查表、软嵌入覆写及按 PrecisionPolicy 选 BF16 变体。"""
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    table = np.arange(16 * 4, dtype="<f4").reshape(16, 4)
    (ckpt / "text_encoder_embed.bin").write_bytes(table.tobytes(order="C"))
    (ckpt / "text_encoder_trunk.onnx").write_bytes(b"fp32-trunk")
    (ckpt / "text_encoder_trunk.cuda_bf16.onnx").write_bytes(b"bf16-trunk")
    (ckpt / "text_encoder_lookup.json").write_text(
        json.dumps(
            {
                "version": 1,
                "lookup_input_name": "/embed/Gather_0",
                "embedding": {
                    "location": "text_encoder_embed.bin",
                    "offset": 0,
                    "length": int(table.nbytes),
                    "shape": [16, 4],
                    "dtype": "float32",
                    "initializer_name": "embed.weight",
                },
            }
        ),
        encoding="utf-8",
    )

    captured: dict[str, Any] = {}

    class _StubRunner:
        def __init__(self, model_path: Path, config: Any) -> None:
            captured["model_path"] = model_path
            captured["config"] = config
            self.providers = ("CUDAExecutionProvider", "CPUExecutionProvider")
            self.closed = False

        def run(self, feeds: dict[str, object], *, keep_outputs_on_device: bool = False) -> dict[str, object]:
            captured["feeds"] = feeds
            captured["keep_on_device"] = keep_outputs_on_device
            return {"embeddings": np.asarray(feeds["/embed/Gather_0"], dtype=np.float32)}

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr("streamvox.families.breeze.text.OrtGraphRunner", _StubRunner)

    # LOSSLESS 不启用 BF16 变体。
    enc_fp32 = HybridTextEncoder(ckpt, device_id=0, precision=PrecisionPolicy.LOSSLESS)
    assert enc_fp32.uses_bf16 is False
    assert captured["model_path"].name == "text_encoder_trunk.onnx"
    enc_fp32.close()

    # NATIVE_BF16 自动选中 text_encoder_trunk.cuda_bf16.onnx，并验证 memmap 与软嵌入覆盖。
    enc_bf16 = HybridTextEncoder(ckpt, device_id=0, precision=PrecisionPolicy.NATIVE_BF16)
    assert enc_bf16.uses_bf16 is True
    assert captured["model_path"].name == "text_encoder_trunk.cuda_bf16.onnx"

    ids = np.array([[2, 5]], dtype=np.int64)
    out = enc_bf16.run({"input_ids": ids, "attention_mask": np.ones_like(ids)})["embeddings"]
    np.testing.assert_array_equal(out[0, 0], table[2])
    np.testing.assert_array_equal(out[0, 1], table[5])

    override = np.array([99.0, 98.0, 97.0, 96.0], dtype=np.float32)
    enc_bf16.set_soft_token_overrides({5: override})
    out_soft = enc_bf16.run({"input_ids": ids, "attention_mask": np.ones_like(ids)})["embeddings"]
    np.testing.assert_array_equal(out_soft[0, 0], table[2])
    np.testing.assert_array_equal(out_soft[0, 1], override)
    enc_bf16.close()

    # CPU 完整图对文本级软嵌入显式抛错，禁止静默忽略。
    (ckpt / "text_encoder.onnx").write_bytes(b"cpu-text")
    cpu_enc = CpuTextEncoder(ckpt)
    with pytest.raises(ValueError):
        cpu_enc.set_soft_token_overrides({5: override})
    cpu_enc.close()


# ---------------------------------------------------------------------------
# 4. 轻量 ONNX 单权重提取与 Q8_0 / BF16 拆头反量化测试
# ---------------------------------------------------------------------------


def test_onnx_single_f32_span_extractor_and_q8_dequantization(tmp_path: Path) -> None:
    """验证零拷贝 ONNX 初始化张量提取与离线拆头 raw Q8_0/BF16 反量化精确度。"""
    weight = np.arange(8 * 4, dtype="<f4").reshape(8, 4)
    for packed in (True, False):
        onnx_path = tmp_path / f"single_{packed}.onnx"
        onnx_path.write_bytes(_build_single_f32_onnx(weight, packed_dims=packed))
        span = _extract_onnx_single_f32_span(onnx_path, (8, 4))
        assert span is not None
        offset, nbytes = span
        assert nbytes == weight.nbytes
        mapped = np.memmap(onnx_path, dtype="<f4", mode="r", offset=offset, shape=(8, 4))
        np.testing.assert_array_equal(mapped, weight)
        mapped._mmap.close()
        assert _extract_onnx_single_f32_span(onnx_path, (4, 8)) is None

    # 构造 2 行 × 32 维的 GGML Q8_0 原始块（每块 2B float16 scale + 32B int8）
    scales = np.array([[0.5], [2.0]], dtype="<f2")
    quants = np.vstack([np.arange(-16, 16, dtype=np.int8), np.full(32, 3, dtype=np.int8)])
    raw_q8 = np.concatenate([scales.view(np.uint8), quants.view(np.uint8)], axis=1)
    deq = _dequantize_external_weight(raw_q8, external_dtype="raw", ggml_type="Q8_0", n_embd=32)
    expected = scales.astype(np.float32) * quants.astype(np.float32)
    np.testing.assert_allclose(deq, expected, atol=0.0, rtol=0.0)

    # 验证 BF16 还原
    src_f32 = np.array([[1.5, -2.25, 0.0, 4.0]], dtype=np.float32)
    raw_bf16 = (src_f32.view(np.uint32) >> 16).astype("<u2")
    deq_bf16 = _dequantize_external_weight(raw_bf16, external_dtype="raw", ggml_type="BF16", n_embd=4)
    np.testing.assert_array_equal(deq_bf16, src_f32)


# ---------------------------------------------------------------------------
# 5. 双图 Ping-Pong 声码器单元测试
# ---------------------------------------------------------------------------


def test_breeze_streaming_vocoder_cuda_pingpong_and_cpu_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 CUDA 声码器绑定 StatefulCudaGraphRunner（零拷贝 reset/step/逆序 close）与 CPU 路径。"""
    state_specs = [{"name": f"state_{i}", "shape": [1, 2], "dtype": "float32"} for i in range(37)]
    (tmp_path / "codec_metadata.json").write_text(
        json.dumps(
            {
                "sample_rate": 24000,
                "samples_per_frame": 4,
                "num_codebooks": 16,
                "state_specs": state_specs,
            }
        ),
        encoding="utf-8",
    )
    decoder_path = tmp_path / "decoder_step.onnx"
    decoder_path.write_bytes(b"fp32-decoder")

    events: list[str] = []

    class _StubStream:
        def __init__(self, device_id: int) -> None:
            self.device_id = device_id
            self.address = 0x1234

        def close(self) -> None:
            events.append("stream_close")

    class _StubCudaRunner:
        def __init__(self, model_path: Path, config: Any, **kwargs: Any) -> None:
            assert model_path.name == "decoder_step.onnx"
            assert config.enable_cuda_graph is True
            assert len(kwargs["state_specs"]) == 37
            self.providers = ("CUDAExecutionProvider",)
            self.positions: list[int] = []

        def warmup(self) -> None:
            events.append("warmup")

        def reset_states_zero(self) -> None:
            events.append("reset_zero")

        def load_initial_states(self, host_states: dict[str, np.ndarray]) -> None:
            events.append(f"load_states:{len(host_states)}")

        def step(self, host_inputs: dict[str, np.ndarray], *, copy_outputs_to_host: Sequence[str] = ()) -> dict[str, object]:
            assert copy_outputs_to_host == ("audio",)
            pos = int(host_inputs["position"][0])
            self.positions.append(pos)
            return {"audio": np.full((1, 4), float(pos + 1), dtype=np.float32)}

        def snapshot_states(self) -> dict[str, np.ndarray]:
            return {spec["name"]: np.ones((1, 2), dtype=np.float32) for spec in state_specs}

        def close(self) -> None:
            events.append("runner_close")

    monkeypatch.setattr("streamvox.families.breeze.vocoder.CudaStream", _StubStream)
    monkeypatch.setattr("streamvox.families.breeze.vocoder.StatefulCudaGraphRunner", _StubCudaRunner)

    cuda_vocoder = BreezeStreamingVocoder(decoder_path, backend="cuda", device_id=0)
    cuda_vocoder.warmup()
    cuda_vocoder.reset(None)
    pcm_one = cuda_vocoder.decode_chunk(np.zeros((1, 16), dtype=np.int64), frame_offset=0)
    assert pcm_one.shape == (4,) and float(pcm_one[0]) == 1.0
    pcm_two = cuda_vocoder.decode_chunk(np.zeros((2, 16), dtype=np.int64), frame_offset=1)
    assert pcm_two.shape == (8,)
    np.testing.assert_array_equal(pcm_two[:4], np.full(4, 2.0, dtype=np.float32))
    np.testing.assert_array_equal(pcm_two[4:], np.full(4, 3.0, dtype=np.float32))
    assert len(cuda_vocoder.snapshot_state()) == 37
    cuda_vocoder.close()
    cuda_vocoder.close()  # 幂等关闭
    assert events == ["warmup", "reset_zero", "runner_close", "stream_close"]

    # CPU 路径验证状态连续传递
    class _StubSyncRunner:
        def __init__(self, model_path: Path, config: Any) -> None:
            assert config.backend == "cpu"
            self.providers = ("CPUExecutionProvider",)

        def run(self, feeds: dict[str, object]) -> dict[str, object]:
            pos = int(np.asarray(feeds["position"])[0])
            out: dict[str, object] = {"audio": np.full((1, 4), float(pos + 10), dtype=np.float32)}
            for spec in state_specs:
                out[f"next_{spec['name']}"] = np.asarray(feeds[spec["name"]], dtype=np.float32) + 1.0
            return out

        def close(self) -> None:
            pass

    monkeypatch.setattr("streamvox.families.breeze.vocoder.OrtGraphRunner", _StubSyncRunner)
    cpu_vocoder = BreezeStreamingVocoder(decoder_path, backend="cpu")
    cpu_vocoder.reset(None)
    out_cpu = cpu_vocoder.decode_chunk(np.zeros((2, 16), dtype=np.int64), frame_offset=0)
    np.testing.assert_array_equal(out_cpu[:4], np.full(4, 10.0, dtype=np.float32))
    np.testing.assert_array_equal(out_cpu[4:], np.full(4, 11.0, dtype=np.float32))
    snap = cpu_vocoder.snapshot_state()
    np.testing.assert_array_equal(snap["state_0"], np.full((1, 2), 2.0, dtype=np.float32))
    cpu_vocoder.close()


# ---------------------------------------------------------------------------
# 6. 端到端 Runtime（CFG 前缀共享、LoRA 防污染隔离、拆头自动探测、取消与逆序释放）
# ---------------------------------------------------------------------------


def _build_fake_breeze_bundle(
    root: Path,
    *,
    with_split_heads: bool = False,
    packed_v2: bool = False,
    hidden_size: int = 8,
    depth_hidden: int = 4,
    vocab_size: int = 10,
    codebook_size: int = 8,
) -> Path:
    """在临时目录构造合法的 Breeze ModelBundle v2 资产目录（零真实大模型依赖）。"""
    ckpt = root / "ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)
    num_codebooks = 16

    config = {
        "hidden_size": hidden_size,
        "num_codebooks": num_codebooks,
        "vocab_size": vocab_size,
        "codebook_eos_token_id": 0,
        "codec_config": {"codebook_size": codebook_size, "sampling_rate": 24000},
        "backbone_config": {"model_type": "qwen3", "num_hidden_layers": 2, "max_position_embeddings": 4096},
        "depth_decoder_config": {"hidden_size": depth_hidden, "num_hidden_layers": 2},
        "text_encoder_special_tokens_config": {"token_ids": {f"[S{i}]": 100 + i for i in range(10)}},
    }
    (ckpt / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
    state_specs = [{"name": f"state_{i}", "shape": [1, 2], "dtype": "float32"} for i in range(37)]
    (ckpt / "codec_metadata.json").write_text(
        json.dumps({"sample_rate": 24000, "samples_per_frame": 4, "num_codebooks": 16, "state_specs": state_specs}),
        encoding="utf-8",
    )
    (ckpt / "backbone.gguf").write_bytes(b"GGUF-BACKBONE")
    (ckpt / "depth.gguf").write_bytes(b"GGUF-DEPTH")
    (ckpt / "audio_encoder.onnx").write_bytes(b"ONNX-AUDIO-ENC")
    (ckpt / "decoder_step.onnx").write_bytes(b"ONNX-DECODER-STEP")

    # 写入真实可被 _extract_onnx_single_f32_span 零拷贝解析的轻量 ONNX 文件！
    dc_weight = np.eye(hidden_size, depth_hidden, dtype="<f4")
    (ckpt / "depth_conditioner.onnx").write_bytes(_build_single_f32_onnx(dc_weight))
    ae_table = np.ones((num_codebooks * vocab_size, hidden_size), dtype="<f4") * 0.25
    (ckpt / "audio_embedding.onnx").write_bytes(_build_single_f32_onnx(ae_table))

    assets: list[Path] = [
        ckpt / "config.json",
        ckpt / "tokenizer.json",
        ckpt / "codec_metadata.json",
        ckpt / "backbone.gguf",
        ckpt / "depth.gguf",
        ckpt / "audio_encoder.onnx",
        ckpt / "decoder_step.onnx",
        ckpt / "depth_conditioner.onnx",
        ckpt / "audio_embedding.onnx",
    ]
    if packed_v2:
        # 模拟 tools/convert_assets/pack_breeze_weights.py 产物：无 export-report.json 与 4GB text_encoder.onnx。
        table = np.arange(128 * hidden_size, dtype="<f4").reshape(128, hidden_size)
        embed_bin = ckpt / "text_encoder_embed.bin"
        embed_bin.write_bytes(table.tobytes())
        trunk_onnx = ckpt / "text_encoder_trunk.onnx"
        trunk_onnx.write_bytes(b"ONNX-TEXT-TRUNK")
        lookup_json = ckpt / "text_encoder_lookup.json"
        lookup_json.write_text(
            json.dumps({
                "version": 1,
                "lookup_input_name": "hidden_states",
                "embedding": {
                    "location": "text_encoder_embed.bin",
                    "dtype": "float32",
                    "shape": [128, hidden_size],
                    "offset": 0,
                    "length": int(table.nbytes),
                },
            }),
            encoding="utf-8",
        )
        assets.extend([embed_bin, trunk_onnx, lookup_json])
    else:
        (ckpt / "export-report.json").write_text(
            json.dumps({"tiny": False, "generation": {"validated": True, "precision": "q8_0"}, "files": {}}),
            encoding="utf-8",
        )
        (ckpt / "text_encoder.onnx").write_bytes(b"ONNX-TEXT")
        # 离线大文件应由 ModelBundle v2 自动跳过。
        (ckpt / "decoder.onnx").write_bytes(b"OFFLINE-UNUSED")
        (ckpt / "q8-validation.json").write_bytes(b"{}")
        assets.extend([
            ckpt / "export-report.json",
            ckpt / "text_encoder.onnx",
            ckpt / "decoder.onnx",
            ckpt / "q8-validation.json",
        ])
    if with_split_heads:
        split_gguf = ckpt / "depth_split_heads.gguf"
        split_st = ckpt / "depth_split_heads.safetensors"
        split_gguf.write_bytes(b"GGUF-DEPTH-SLIM")
        tensors: dict[str, np.ndarray] = {
            "token_embd": np.ones((num_codebooks * vocab_size, depth_hidden), dtype=np.float32) * 0.1
        }
        for head_idx in range(num_codebooks - 1):
            w = np.zeros((vocab_size, depth_hidden), dtype=np.float32)
            w[(head_idx + 1) % codebook_size, 0] = 5.0
            tensors[f"head_{head_idx}"] = w
        save_safetensors(
            split_st,
            tensors,
            metadata={
                "external_dtype": "fp32",
                "n_embd": str(depth_hidden),
                "head_count": str(num_codebooks - 1),
                "head_size": str(vocab_size),
                "token_embd_ggml_type": "F32",
                "output_ggml_type": "F32",
            },
        )
        assets.extend([split_gguf, split_st])

    write_local_manifest(
        BREEZE_TTS_2_GGUF_SPEC.model_name,
        root,
        assets,
        adapter="BreezeTTS2GGUFFamily",
        compat_fingerprint=_build_compat_fingerprint(config),
    )
    return root


class _FakeLlamaContext:
    """记录解码、前缀复制/截断与 LoRA 热切换轨迹的原生上下文替身。"""

    def __init__(self, model: _FakeLlamaModel, config: Any) -> None:
        self.model = model
        self.config = config
        self.active_adapters: tuple[tuple[str, float], ...] = ()
        self.decode_calls: list[dict[str, Any]] = []
        self.seq_cp_calls: list[tuple[int, int, int, int]] = []
        self.seq_rm_calls: list[tuple[int, int, int]] = []
        self.step_counter = 0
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
        self.decode_calls.append({
            "kind": "embd",
            "n_tokens": int(embeddings.shape[0]),
            "seq_ids": seq_ids.tolist(),
            "logits_indices": logits_indices,
            "extract_logits": extract_logits,
            "extract_embeddings": extract_embeddings,
            "adapters": self.active_adapters,
        })
        if not logits_indices:
            return None, None
        n_out = len(logits_indices)
        logits = None
        hidden = None
        if extract_logits:
            size = self.model.vocab_size if logit_slice is None else logit_slice[1]
            logits = np.full((n_out, size), -5.0, dtype=np.float32)
            # 生成 2 帧后在第 3 步输出 EOS (index = vocab_size - 1 = 10)
            target_tok = self.model.vocab_size - 1 if self.step_counter >= 2 else (self.step_counter % 4) + 1
            logits[:, min(target_tok, size - 1)] = 5.0
            self.step_counter += 1
        if extract_embeddings:
            hidden = np.ones((n_out, self.model.n_embd_out), dtype=np.float32)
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
        self.decode_calls.append({
            "kind": "tok",
            "tokens": tokens.tolist(),
            "seq_ids": seq_ids.tolist(),
            "logit_slice": logit_slice,
            "adapters": self.active_adapters,
        })
        n_out = len(logits_indices or ())
        size = self.model.vocab_size if logit_slice is None else logit_slice[1]
        logits = np.full((n_out, size), -5.0, dtype=np.float32)
        logits[:, 2] = 5.0
        return (logits if extract_logits else None), (np.ones((n_out, self.model.n_embd_out), dtype=np.float32) if extract_embeddings else None)

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        del clear_data

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        self.seq_rm_calls.append((seq_id, p0, p1))
        if seq_id == 0 and p0 > 0:
            self.step_counter = 0

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        self.seq_cp_calls.append((src_seq_id, dst_seq_id, p0, p1))

    def export_seq_state(self, seq_id: int) -> bytearray:
        return bytearray(f"state:{seq_id}:{self.active_adapters}".encode("utf-8"))

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        del seq_id
        return len(data)

    def set_adapters(self, adapters: Sequence[tuple[Any, float]]) -> None:
        self.active_adapters = tuple((handle.key.adapter_id, round(float(scale), 4)) for handle, scale in adapters)

    def clear_adapters(self) -> None:
        self.active_adapters = ()

    def close(self) -> None:
        self.model.close_log.append(f"ctx_close:{self.model.path.name}")
        self.closed = True


class _FakeLlamaModel:
    """记录生命周期逆序关闭的 GGUF 模型替身。"""

    def __init__(self, path: Path, *, backend: str, device_id: int = 0, close_log: list[str] | None = None) -> None:
        self.path = Path(path)
        self.backend = backend
        self.device_id = device_id
        self.close_log = close_log if close_log is not None else []
        is_backbone = "backbone" in self.path.name
        self.n_embd_inp = 8 if is_backbone else 4
        self.n_embd_out = 8 if is_backbone else 4
        self.vocab_size = 11 if is_backbone else (1 if "split_heads" in self.path.name else 160)
        self.is_recurrent = False
        self.contexts: list[_FakeLlamaContext] = []
        self.closed = False

    def create_context(self, config: Any) -> _FakeLlamaContext:
        ctx = _FakeLlamaContext(self, config)
        self.contexts.append(ctx)
        return ctx

    def close(self) -> None:
        self.close_log.append(f"model_close:{self.path.name}")
        self.closed = True


class _FakeAdapterPool:
    """轻量 LoRA 池替身，验证热切加载、驱逐与关闭顺序。"""

    def __init__(self, model: _FakeLlamaModel, close_log: list[str]) -> None:
        self._model = model
        self._close_log = close_log
        self.loaded: dict[Any, Any] = {}
        self.evicted: list[Any] = []

    def get_or_load(self, key: Any, path: Path) -> Any:
        if key not in self.loaded:
            class _Handle:
                def __init__(self, k: Any, p: Path) -> None:
                    self.key = k
                    self.path = p

            self.loaded[key] = _Handle(key, path)
        return self.loaded[key]

    def evict(self, key: Any) -> bool:
        self.evicted.append(key)
        return self.loaded.pop(key, None) is not None

    def clear(self) -> None:
        self._close_log.append(f"pool_clear:{self._model.path.name}")
        self.loaded.clear()


class _FakeVocoder:
    """轻量流式声码器替身，验证双流异步流水线与逆序释放。"""

    def __init__(self, close_log: list[str]) -> None:
        self.sample_rate = 24000
        self.providers = ("CPUExecutionProvider",)
        self._close_log = close_log
        self.decoded_chunks: list[tuple[tuple[int, ...], int]] = []

    def warmup(self) -> None:
        pass

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        del initial_state

    def decode_chunk(self, codes: np.ndarray, *, frame_offset: int, is_final: bool = False) -> np.ndarray:
        del is_final
        self.decoded_chunks.append((codes.shape, frame_offset))
        return np.zeros((codes.shape[0] * 4,), dtype=np.float32)

    def snapshot_state(self) -> dict[str, np.ndarray]:
        return {}

    def close(self) -> None:
        self._close_log.append("vocoder_close")


@pytest.mark.parametrize("with_split_heads", [False, True])
def test_breeze_runtime_cfg_prefix_share_lora_isolation_split_heads_and_shutdown_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    with_split_heads: bool,
) -> None:
    """全面验证：零 CPU ORT 壳、CFG seq_cp 前缀共享、LoRA 防污染隔离、拆头自动探测、早停与逆序释放。"""
    bundle_dir = _build_fake_breeze_bundle(tmp_path / "bundle", with_split_heads=with_split_heads)
    close_log: list[str] = []
    created_models: list[_FakeLlamaModel] = []

    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_llama_backend",
        lambda **_: LlamaBackendResolution("cpu", None, (), "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_onnx_backend",
        lambda **_: OnnxBackendResolution("cpu", None, "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.Tokenizer.from_file",
        staticmethod(lambda _p: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.CpuTextEncoder",
        lambda *_a, **_kw: _FakeTextEncoder(hidden_size=8),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.BreezeStreamingVocoder",
        lambda *_a, **_kw: _FakeVocoder(close_log),
    )

    def _make_model(path: Path, *, backend: str, device_id: int = 0) -> _FakeLlamaModel:
        model = _FakeLlamaModel(path, backend=backend, device_id=device_id, close_log=close_log)
        created_models.append(model)
        return model

    monkeypatch.setattr("streamvox.families.breeze.runtime.LlamaModel", _make_model)
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.GgufAdapterPool",
        lambda model: _FakeAdapterPool(model, close_log),
    )

    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    family = BreezeTTS2GGUFFamily()
    runtime = family.load_runtime(
        RuntimeRequest(model_dir=bundle_dir, execution_plan=plan, verify_model_sha256=True, fast_verify=True)
    )

    # 1. 确认零拷贝提取生效（无 audio_embedding / depth_conditioner 回退 ORT 会话）与拆头探测准确。
    assert "audio_embedding" not in runtime.backend_status.onnx_sessions
    assert "depth_conditioner" not in runtime.backend_status.onnx_sessions
    assert runtime.runtime_info.metadata["depth_split_heads"] == ("true" if with_split_heads else "false")
    assert runtime.backend_status.llama_backend == "cpu"

    backbone_ctx = created_models[0].contexts[-1]
    assert backbone_ctx.config.n_ubatch == 512
    assert backbone_ctx.config.flash_attn is True
    assert backbone_ctx.config.kv_type == GGML_TYPE_F16

    # 2. 预热参考前缀后执行 Clone + CFG=4：必须命中热缓存并通过 seq_cp 扇出到 seq 1，且单次 ragged prefill。
    ref_codes = np.full((3, 16), 2, dtype=np.int64)
    voice = VoiceProfile(
        voice_id="alice",
        model=BREEZE_TTS_2_GGUF_SPEC.model_name,
        kind="prompt",
        sample_rate=24000,
        prompt_arrays={"audio_codes": ref_codes},
        prompt_meta={"prompt_text": "参考音频转录"},
        trigger_slot="[S1]",
    )
    runtime.prepare_reference(voice)
    # 初始即按 1280×2 分配上下文，prepare_reference 不应触发销毁重建。
    assert len(created_models[0].contexts) == 1
    backbone_ctx = created_models[0].contexts[-1]
    backbone_ctx.step_counter = 0

    telemetry_hit = StreamTelemetry()
    chunks = list(
        family.synthesize(
            runtime,
            text="目标合成句子",
            voice=voice,
            telemetry=telemetry_hit,
            instruction="语气活泼",
            cfg_scale=4.0,
            max_new_tokens=5,
            chunk_frames=2,
            first_chunk_frames=1,
            do_sample=False,
        )
    )
    assert len(chunks) == 2  # first_chunk_frames=1 + 第 2 帧尾块
    assert telemetry_hit.prefix_cache_hit is True
    assert telemetry_hit.frames_generated == 2
    assert any(src == 0 and dst == 1 for src, dst, _p0, _p1 in backbone_ctx.seq_cp_calls)

    # 3. 挂载 Backbone + Depth LoRA 后再跑同一参考：必须因 adapter_fingerprint 变更未命中旧 KV，彻底防污染！
    lora_bb = tmp_path / "backbone.lora.gguf"
    lora_dp = tmp_path / "depth.lora.gguf"
    lora_bb.write_bytes(b"LORA-BB")
    lora_dp.write_bytes(b"LORA-DP")
    mounts = (
        MountedAdapter("alice:backbone", "backbone", "gguf_lora", lora_bb, hashlib.sha256(b"LORA-BB").hexdigest(), 0.8),
        MountedAdapter("alice:depth", "depth", "gguf_lora", lora_dp, hashlib.sha256(b"LORA-DP").hexdigest(), 0.8),
    )
    backbone_ctx.step_counter = 0
    telemetry_lora = StreamTelemetry()
    list(
        family.synthesize(
            runtime,
            text="带音色 LoRA 合成",
            voice=voice,
            adapters=mounts,
            telemetry=telemetry_lora,
            instruction="冷静沉稳",
            cfg_scale=3.0,
            max_new_tokens=4,
            do_sample=False,
        )
    )
    assert telemetry_lora.prefix_cache_hit is False
    assert telemetry_lora.active_adapters == ("alice:backbone", "alice:depth")

    # 再次使用相同 LoRA + 相同 scale 必须热命中隔离后的新 KV！
    backbone_ctx.step_counter = 0
    telemetry_lora_hit = StreamTelemetry()
    list(
        family.synthesize(
            runtime,
            text="再次复用同 LoRA",
            voice=voice,
            adapters=mounts,
            telemetry=telemetry_lora_hit,
            max_new_tokens=4,
            do_sample=False,
        )
    )
    assert telemetry_lora_hit.prefix_cache_hit is True

    # 4. 提前关闭生成器后可干净释放锁与资源，并验证契约 §6 严格逆序释放。
    backbone_ctx.step_counter = 0
    gen = family.synthesize(
        runtime,
        text="早停测试",
        voice=family.create_default_voice(runtime),
        max_new_tokens=10,
        chunk_frames=1,
        do_sample=False,
    )
    first_chunk = next(gen)
    assert first_chunk.size == 4
    gen.close()

    runtime.evict_adapter("alice")
    runtime.shutdown()
    runtime.shutdown()  # 幂等

    # 逆序验证：vocoder_close -> ctx_close -> pool_clear -> model_close
    voc_idx = close_log.index("vocoder_close")
    bb_ctx_idx = close_log.index("ctx_close:backbone.gguf")
    bb_pool_idx = close_log.index("pool_clear:backbone.gguf")
    bb_model_idx = close_log.index("model_close:backbone.gguf")
    assert voc_idx < bb_ctx_idx < bb_pool_idx < bb_model_idx


# ---------------------------------------------------------------------------
# 7. Family 参数校验与 create_voice 契约测试
# ---------------------------------------------------------------------------


def test_breeze_family_param_validation_and_create_voice(tmp_path: Path) -> None:
    """校验 BreezeTTS2GGUFFamily 严格拒绝未知参数、布尔数值与非法参考输入。"""
    family = BreezeTTS2GGUFFamily()
    assert family.get_text_preprocess_config() is None
    assert family.get_hardware_profile().profile_id == "breeze-tts-2-gguf"

    params = family.normalize_synthesize_kwargs(
        instruction="低沉男声",
        cfg_scale=4,
        first_chunk_frames=1,
        speaker_slot="[S3]",
        max_length=200,  # 引擎通用字段，应安全忽略
    )
    assert params["cfg_scale"] == 4.0
    assert params["first_chunk_frames"] == 1
    assert params["speaker_slot"] == "[S3]"

    with pytest.raises(ValueError, match="unsupported"):
        family.normalize_synthesize_kwargs(unknown_flag=True)
    with pytest.raises(TypeError):
        family.normalize_synthesize_kwargs(temperature=True)
    with pytest.raises(ValueError):
        family.normalize_synthesize_kwargs(cfg_scale=float("nan"))
    with pytest.raises(ValueError):
        family.normalize_synthesize_kwargs(first_chunk_frames=0)
    with pytest.raises(ValueError):
        family.normalize_synthesize_kwargs(chunk_frames=26)

    class _StubRuntime:
        sample_rate = 24000
        runtime_info = type("Info", (), {"compat_fingerprint": "fp-123"})()
        prepared: list[VoiceProfile] = []

        def encode_reference(self, audio: np.ndarray) -> np.ndarray:
            assert audio.ndim == 1
            return np.full((3, 16), 5, dtype=np.int64)

        def prepare_reference(self, voice: VoiceProfile) -> None:
            self.prepared.append(voice)

    stub_rt = _StubRuntime()
    profile = family.create_voice(
        stub_rt,  # type: ignore[arg-type]
        voice_id="bob",
        sample_rate=24000,
        audio_data=np.zeros(2400, dtype=np.float32),
        prompt_text="完整参考文本",
    )
    assert profile.voice_id == "bob"
    assert profile.prompt_arrays["audio_codes"].shape == (3, 16)
    assert profile.prompt_meta["prompt_text"] == "完整参考文本"
    assert len(profile.references) == 1
    assert stub_rt.prepared == [profile]

    with pytest.raises(ValueError, match="exactly one reference"):
        family.create_voice(
            stub_rt,  # type: ignore[arg-type]
            voice_id="bad",
            sample_rate=[24000],
            audio_path=[str(tmp_path / "a.wav")],
            prompt_text=["hi"],
        )


# ---------------------------------------------------------------------------
# 8. pack_breeze_weights 打包目录（无 export-report.json / 无 text_encoder.onnx）与并发保护回归
# ---------------------------------------------------------------------------


def test_breeze_packed_v2_bundle_cpu_split_text_and_no_export_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """校验 pack_breeze_weights 跳过 export-report.json 与 text_encoder.onnx 后 CPU 正常启动与合成。"""
    bundle_dir = _build_fake_breeze_bundle(tmp_path / "packed_v2", packed_v2=True)
    assert not (bundle_dir / "ckpt" / "export-report.json").exists()
    assert not (bundle_dir / "ckpt" / "text_encoder.onnx").exists()

    close_log: list[str] = []
    seen_text_cfg: list[Any] = []

    class _StubTrunkRunner:
        def __init__(self, model_path: Path, config: Any) -> None:
            seen_text_cfg.append((model_path.name, config))
            self.providers = ("CPUExecutionProvider",)

        def run(self, feeds: dict[str, object], *, keep_outputs_on_device: bool = False) -> dict[str, object]:
            del keep_outputs_on_device
            return {"embeddings": np.asarray(feeds["hidden_states"], dtype=np.float32)}

        def close(self) -> None:
            pass

    monkeypatch.setattr("streamvox.families.breeze.text.OrtGraphRunner", _StubTrunkRunner)
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_llama_backend",
        lambda **_: LlamaBackendResolution("cpu", None, (), "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_onnx_backend",
        lambda **_: OnnxBackendResolution("cpu", None, "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.Tokenizer.from_file",
        staticmethod(lambda _p: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.BreezeStreamingVocoder",
        lambda *_a, **_kw: _FakeVocoder(close_log),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.LlamaModel",
        lambda path, *, backend, device_id=0: _FakeLlamaModel(path, backend=backend, device_id=device_id, close_log=close_log),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.GgufAdapterPool",
        lambda model: _FakeAdapterPool(model, close_log),
    )

    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    family = BreezeTTS2GGUFFamily()
    runtime = family.load_runtime(
        RuntimeRequest(model_dir=bundle_dir, execution_plan=plan, verify_model_sha256=True, fast_verify=False)
    )
    assert isinstance(runtime._text_encoder, HybridTextEncoder)
    assert runtime._text_encoder.backend == "cpu"
    assert runtime._text_encoder.uses_bf16 is False
    assert seen_text_cfg and seen_text_cfg[0][0] == "text_encoder_trunk.onnx"
    assert seen_text_cfg[0][1].backend == "cpu"

    chunks = list(
        family.synthesize(
            runtime,
            text="打包产物 CPU 合成测试",
            voice=family.create_default_voice(runtime),
            max_new_tokens=4,
            chunk_frames=1,
            do_sample=False,
        )
    )
    assert len(chunks) == 2
    runtime.shutdown()


def test_breeze_active_stream_nonblocking_guard_and_prefill_error_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证流式请求期间并发重入/热切/驱逐/关闭均立即抛错不死锁，且后缀 Prefill 报错不卡死前缀缓存。"""
    bundle_dir = _build_fake_breeze_bundle(tmp_path / "guard_bundle")
    close_log: list[str] = []
    created_models: list[_FakeLlamaModel] = []

    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_llama_backend",
        lambda **_: LlamaBackendResolution("cpu", None, (), "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_onnx_backend",
        lambda **_: OnnxBackendResolution("cpu", None, "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.Tokenizer.from_file",
        staticmethod(lambda _p: _FakeTokenizer()),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.CpuTextEncoder",
        lambda *_a, **_kw: _FakeTextEncoder(hidden_size=8),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.BreezeStreamingVocoder",
        lambda *_a, **_kw: _FakeVocoder(close_log),
    )

    def _make_model(path: Path, *, backend: str, device_id: int = 0) -> _FakeLlamaModel:
        model = _FakeLlamaModel(path, backend=backend, device_id=device_id, close_log=close_log)
        created_models.append(model)
        return model

    monkeypatch.setattr("streamvox.families.breeze.runtime.LlamaModel", _make_model)
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.GgufAdapterPool",
        lambda model: _FakeAdapterPool(model, close_log),
    )

    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)
    family = BreezeTTS2GGUFFamily()
    runtime = family.load_runtime(
        RuntimeRequest(model_dir=bundle_dir, execution_plan=plan, verify_model_sha256=True, fast_verify=False)
    )
    backbone_ctx = created_models[0].contexts[-1]

    lora_a = tmp_path / "alice_bb.lora.gguf"
    lora_b = tmp_path / "bob_bb.lora.gguf"
    lora_a.write_bytes(b"LORA-ALICE")
    lora_b.write_bytes(b"LORA-BOB")
    mount_a = (MountedAdapter("alice:backbone", "backbone", "gguf_lora", lora_a, hashlib.sha256(b"LORA-ALICE").hexdigest(), 0.7),)
    mount_b = (MountedAdapter("bob:backbone", "backbone", "gguf_lora", lora_b, hashlib.sha256(b"LORA-BOB").hexdigest(), 0.9),)
    voice = VoiceProfile(
        voice_id="alice",
        model=BREEZE_TTS_2_GGUF_SPEC.model_name,
        kind="prompt",
        sample_rate=24000,
        prompt_arrays={"audio_codes": np.full((3, 16), 2, dtype=np.int64)},
        prompt_meta={"prompt_text": "参考转录"},
        trigger_slot="[S0]",
    )

    # 1. 启动流式生成器 A 并拉取首块（持锁暂停），同线程所有并发/切换/关闭调用必须立即抛 RuntimeError 不死锁！
    gen_a = family.synthesize(
        runtime,
        text="活动流测试",
        voice=voice,
        adapters=mount_a,
        max_new_tokens=5,
        chunk_frames=1,
        do_sample=False,
    )
    chunk_0 = next(gen_a)
    assert chunk_0.size == 4
    assert backbone_ctx.active_adapters == (("alice:backbone", 0.7),)

    with pytest.raises(RuntimeError, match="禁止并发"):
        next(family.synthesize(runtime, text="重入", voice=voice, adapters=mount_b, max_new_tokens=2, do_sample=False))
    with pytest.raises(RuntimeError, match="禁止并发"):
        runtime.mount_adapters(mount_b)
    with pytest.raises(RuntimeError, match="禁止并发"):
        runtime.evict_adapter("alice")
    with pytest.raises(RuntimeError, match="禁止并发"):
        runtime.prepare_reference(voice)
    with pytest.raises(RuntimeError, match="仍有活动合成请求"):
        runtime.shutdown()

    # 确认 A 的适配器与运行态毫发无损，可顺利吐完剩余块。
    assert runtime._closed is False
    assert backbone_ctx.active_adapters == (("alice:backbone", 0.7),)
    rest = list(gen_a)
    assert len(rest) == 1
    assert backbone_ctx.active_adapters == (("alice:backbone", 0.7),)

    # 流结束后 mount_adapters 与 evict_adapter 恢复正常。
    runtime.mount_adapters(mount_b)
    assert backbone_ctx.active_adapters == (("bob:backbone", 0.9),)
    runtime.evict_adapter("bob")
    assert backbone_ctx.active_adapters == ()

    # 2. 模拟后缀 prefill 在 prepare_for_request 成功后抛错，PrefixKVCache 必须释放 _in_request 不永久卡死！
    assert runtime._backbone_stage is not None
    orig_prefill = runtime._backbone_stage.prefill_embeddings
    fail_once = {"armed": True}

    def _flaky_prefill(*args: Any, **kwargs: Any) -> Any:
        if fail_once["armed"] and kwargs.get("extract_logits"):
            fail_once["armed"] = False
            raise RuntimeError("模拟后缀 KV 溢出")
        return orig_prefill(*args, **kwargs)

    monkeypatch.setattr(runtime._backbone_stage, "prefill_embeddings", _flaky_prefill)
    with pytest.raises(RuntimeError, match="模拟后缀 KV 溢出"):
        list(family.synthesize(runtime, text="触发后缀失败", voice=voice, max_new_tokens=3, do_sample=False))

    # 下一请求必须正常执行而非报“上一请求尚未完成 KV 前缀收尾”。
    backbone_ctx.step_counter = 0
    recovered = list(family.synthesize(runtime, text="恢复后正常合成", voice=voice, max_new_tokens=3, do_sample=False))
    assert len(recovered) >= 1
    runtime.shutdown()
