"""基于统一五层架构实现 Breeze TTS 2 高性能混合推理运行时与多音色 LoRA 热切换。"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import mmap
from pathlib import Path
from threading import Lock
import time
from typing import Iterator, Literal, Mapping, Sequence

import numpy as np
from tokenizers import Tokenizer

from ...assets.bfloat import open_table
from ...assets.model_bundle import BundleValidationResult, ModelBundleError, apple_components, validate_local_bundle
from ...assets.safetensors_io import load_safetensors
from ...assets.voice_bundle import VoiceProfile
from ...backends.core_native import (
    GGML_Q8_0_BLOCK_BYTES,
    GGML_Q8_0_BLOCK_SIZE,
    NativeCoreBridge,
    bind_native_core_for_model,
    load_native_core,
)
from ...backends.device import (
    BackendStatus,
    ExecutionPlan,
    PrecisionPolicy,
    resolve_cpu_thread_plan,
    select_llama_backend,
    select_onnx_backend,
)
from ...backends.llama.lora import AdapterKey, GgufAdapterPool
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...backends.ort.graph_runner import OrtGraphRunner
from ...backends.ort.session import OrtSessionConfig
from ...pipeline.chunking import ChunkPolicy
from ...pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline
from ...pipeline.telemetry import StreamTelemetry
from ...stages.autoregressive import AutoregressiveStage
from ...stages.base import MountedAdapter, compute_adapter_fingerprint
from ...stages.depth_predictor import DepthLoopSpec, DepthPredictorStage, SplitHeadProjector
from ...stages.gpu_ops import GpuLinearOps
from ...stages.sampler import SamplingParams, UnifiedSampler
from ..base import RuntimeInfo
from .spec import BREEZE_TTS_2_GGUF_SPEC, resolve_breeze_precision_config
from .templates import (
    ReferencePrefixCache,
    build_reference_prefix,
    build_target_embeddings,
    normalize_speaker_slot,
)
from .text import CpuTextEncoder, HybridTextEncoder
from .vocoder import BreezeStreamingVocoder

_REQUIRED_CORE_ASSETS: frozenset[str] = frozenset({
    "config.json",
    "tokenizer.json",
    "codec_metadata.json",
    "backbone.gguf",
    "depth_conditioner.onnx",
    "audio_embedding.onnx",
    "audio_encoder.onnx",
    "decoder_step.onnx",
})
_FAST_TEXT_ASSETS: tuple[str, ...] = (
    "text_encoder_trunk.onnx",
    "text_encoder_lookup.onnx",
    "text_encoder_lookup.json",
)


def _read_varint(buf: mmap.mmap, pos: int, end: int) -> tuple[int, int]:
    """从 protobuf 字节流解析无符号变长整数并返回 ``(值, 新位置)``。"""
    value = 0
    shift = 0
    while pos < end:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError("protobuf varint 超过 64 位上限。")
    raise ValueError("protobuf varint 意外截断。")


def _skip_protobuf_field(buf: mmap.mmap, pos: int, end: int, wire_type: int) -> int:
    """按 protobuf wire_type 跳过当前字段并返回下一字段偏移。"""
    if wire_type == 0:
        _, next_pos = _read_varint(buf, pos, end)
        return next_pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, payload_pos = _read_varint(buf, pos, end)
        return payload_pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"不支持的 protobuf wire_type: {wire_type}")


def _parse_tensor_proto_f32_span(buf: mmap.mmap, start: int, end: int) -> tuple[tuple[int, ...], int, int] | None:
    """从单个 ONNX TensorProto 切片中解析内嵌 FP32 ``raw_data`` 的形状与文件字节区间。"""
    dims: list[int] = []
    data_type = 0
    data_location = 0
    raw_span: tuple[int, int] | None = None

    pos = start
    while pos < end:
        tag, pos = _read_varint(buf, pos, end)
        field_num, wire_type = tag >> 3, tag & 0x07
        if field_num == 1 and wire_type == 0:
            dim, pos = _read_varint(buf, pos, end)
            dims.append(int(dim))
            continue
        if field_num == 1 and wire_type == 2:
            packed_len, pos = _read_varint(buf, pos, end)
            packed_end = pos + packed_len
            while pos < packed_end:
                dim, pos = _read_varint(buf, pos, packed_end)
                dims.append(int(dim))
            continue
        if field_num == 2 and wire_type == 0:
            data_type, pos = _read_varint(buf, pos, end)
            continue
        if field_num == 9 and wire_type == 2:
            raw_len, payload_pos = _read_varint(buf, pos, end)
            raw_span = (payload_pos, int(raw_len))
            pos = payload_pos + raw_len
            continue
        if field_num == 13 and wire_type == 0:
            data_location, pos = _read_varint(buf, pos, end)
            continue
        pos = _skip_protobuf_field(buf, pos, end, wire_type)

    if data_type != 1 or data_location != 0 or raw_span is None:
        return None
    return tuple(dims), raw_span[0], raw_span[1]


def _extract_onnx_single_f32_span(path: Path, expected_shape: tuple[int, ...]) -> tuple[int, int] | None:
    """零拷贝扫描单权重 ONNX 文件，定位唯一内嵌 FP32 初始化张量的字节偏移与长度。

    业务意图：
    ``audio_embedding.onnx``（256 MiB 查表）与 ``depth_conditioner.onnx``（8 MiB 单层矩阵乘）
    均为单初始化张量轻量图；直接定位其 ``raw_data`` 偏移即可通过 ``np.memmap`` / ``GpuLinearOps``
    零开销执行，彻底免除两个常驻 CPU ORT 会话与 256 MiB 私有内存复制。
    若图使用外部权重或非预期布局，返回 ``None`` 令调用方回退至 ``OrtGraphRunner``。
    """
    expected_bytes = int(np.prod(expected_shape, dtype=np.int64)) * 4
    try:
        with path.open("rb") as handle:
            size = path.stat().st_size
            if size <= 0:
                return None
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                pos = 0
                graph_span: tuple[int, int] | None = None
                while pos < size:
                    tag, pos = _read_varint(mm, pos, size)
                    field_num, wire_type = tag >> 3, tag & 0x07
                    if field_num == 7 and wire_type == 2:
                        g_len, g_start = _read_varint(mm, pos, size)
                        graph_span = (g_start, g_start + g_len)
                        break
                    pos = _skip_protobuf_field(mm, pos, size, wire_type)

                if graph_span is None:
                    return None

                matched: list[tuple[int, int]] = []
                g_pos, g_end = graph_span
                while g_pos < g_end:
                    tag, g_pos = _read_varint(mm, g_pos, g_end)
                    field_num, wire_type = tag >> 3, tag & 0x07
                    if field_num == 5 and wire_type == 2:
                        t_len, t_start = _read_varint(mm, g_pos, g_end)
                        parsed = _parse_tensor_proto_f32_span(mm, t_start, t_start + t_len)
                        g_pos = t_start + t_len
                        if parsed is None:
                            continue
                        shape, offset, nbytes = parsed
                        if shape == expected_shape and nbytes == expected_bytes:
                            matched.append((offset, nbytes))
                        continue
                    g_pos = _skip_protobuf_field(mm, g_pos, g_end, wire_type)

                return matched[0] if len(matched) == 1 else None
    except Exception:
        return None


def _dequantize_external_weight(
    tensor: np.ndarray,
    *,
    external_dtype: str,
    ggml_type: str,
    n_embd: int,
) -> np.ndarray:
    """将离线拆头产出的外部权重（raw Q8_0 / BF16 / F16 / F32）无依赖还原为连续 FP32 矩阵。"""
    dtype_mode = external_dtype.strip().lower()
    ggml_name = ggml_type.strip().upper()
    if dtype_mode in {"fp32", "fp16"} or (dtype_mode == "raw" and ggml_name in {"F32", "F16"}):
        return np.ascontiguousarray(tensor, dtype=np.float32)

    if ggml_name == "Q8_0":
        raw = np.ascontiguousarray(tensor, dtype=np.uint8)
        if n_embd % 32 != 0:
            raise ValueError(f"Q8_0 行宽 {n_embd} 无法被 32 整除。")
        n_rows = int(raw.shape[0])
        blocks = raw.reshape(n_rows, n_embd // 32, 34)
        scales = np.ascontiguousarray(blocks[:, :, :2]).view("<f2").astype(np.float32)
        quants = blocks[:, :, 2:].view(np.int8).astype(np.float32)
        return np.ascontiguousarray((scales * quants).reshape(n_rows, n_embd), dtype=np.float32)

    if ggml_name == "BF16":
        u16 = np.ascontiguousarray(tensor).view("<u2").reshape(-1, n_embd)
        return np.ascontiguousarray((u16.astype(np.uint32) << 16).view(np.float32), dtype=np.float32)

    raise ValueError(f"暂不支持的拆头外部权重格式：external_dtype={external_dtype!r}, ggml_type={ggml_type!r}")


def _build_compat_fingerprint(config: Mapping[str, object]) -> str:
    """基于 Breeze 底座架构与维度计算确定性兼容性指纹，用于校验 LoRA 音色包匹配。"""
    backbone_cfg = config.get("backbone_config", {})
    depth_cfg = config.get("depth_decoder_config", {})
    codec_cfg = config.get("codec_config", {})
    payload = {
        "model": BREEZE_TTS_2_GGUF_SPEC.model_name,
        "hidden_size": int(config["hidden_size"]),  # type: ignore[arg-type]
        "num_codebooks": int(config["num_codebooks"]),  # type: ignore[arg-type]
        "vocab_size": int(config["vocab_size"]),  # type: ignore[arg-type]
        "backbone_type": str(backbone_cfg.get("model_type", "qwen3")) if isinstance(backbone_cfg, Mapping) else "qwen3",
        "backbone_layers": int(backbone_cfg.get("num_hidden_layers", 28)) if isinstance(backbone_cfg, Mapping) else 28,
        "depth_hidden": int(depth_cfg.get("hidden_size", 1024)) if isinstance(depth_cfg, Mapping) else 1024,
        "depth_layers": int(depth_cfg.get("num_hidden_layers", 12)) if isinstance(depth_cfg, Mapping) else 12,
        "codebook_size": int(codec_cfg.get("codebook_size", 2048)) if isinstance(codec_cfg, Mapping) else 2048,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


class BreezeRuntime:
    """基于五层统一底座的 Breeze TTS 2 高性能混合运行时。

    核心优化与能力：
    1. **快速冷启动**：接入 ``ModelBundle v2`` 并发 SHA256 与 ``fast_verify``（跳过 473 MiB 离线资产）、
       并行加载 GGUF/ONNX/Tokenizer、直接按目标 ``n_ctx`` 创建上下文消除 ``warmup_for_init`` 销毁重建；
    2. **Backbone + Depth 全链路提速**：接入 ``AutoregressiveStage`` 与 ``DepthPredictorStage``
       （精确末位 ``logits_indices``、``n_ubatch=512`` / ``F16`` KV / ``FA`` 精度档分流、CFG ragged 单次
       Prefill 与 ``seq_cp`` 前缀共享、自动探测 ``depth_split_heads`` 消除 15/16 lm_head 废算、
       ``GpuLinearOps`` + ``np.memmap`` 取代三套 CPU ORT 壳）；
    3. **双图 Ping-Pong 异步流式声码器**：``BreezeStreamingVocoder`` + ``UnifiedStreamingPipeline``；
    4. **多音色 LoRA 热切换**：原生支持 ``backbone`` + ``depth`` GGUF LoRA（复数 ``llama_set_adapters_lora``）、
       ``[S0]..[S9]`` 槽位与轻量 ``soft_embedding`` 锚点，KV 缓存强制绑定 ``adapter_fingerprint`` 防污染。

    Args:
        model_dir: 包含 ``manifest.json`` 与 ``ckpt/`` 的 Breeze 模型目录。
        execution_plan: 包含 ``llama`` 与 ``onnx`` 目标及 ``PrecisionPolicy`` 的统一执行计划。
        verify_model_sha256: 启动时是否核对运行期资产 SHA256。
        fast_verify: 是否允许命中同清单与文件元数据票据时跳过全盘重复哈希。
        n_ctx: 单个条件分支允许的最大上下文位置数（1..40960）。
        text_encoder_backend: 文本主干后端（``auto`` / ``cpu`` / ``cuda``）。
        audio_encoder_backend: 参考音频编码器后端（``auto`` / ``cpu`` / ``cuda``）。
    """

    _apple_worker = None

    def __init__(
        self,
        *,
        model_dir: Path,
        execution_plan: ExecutionPlan,
        verify_model_sha256: bool = True,
        fast_verify: bool = False,
        n_ctx: int | None = None,
        text_encoder_backend: Literal["auto", "cpu", "cuda"] = "auto",
        audio_encoder_backend: Literal["auto", "cpu", "cuda"] = "auto",
    ) -> None:
        if text_encoder_backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("text_encoder_backend 必须为 auto、cpu 或 cuda。")
        if audio_encoder_backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("audio_encoder_backend 必须为 auto、cpu 或 cuda。")

        self.model_name = BREEZE_TTS_2_GGUF_SPEC.model_name
        self.sample_rate = BREEZE_TTS_2_GGUF_SPEC.sample_rate
        self.precision: PrecisionPolicy = execution_plan.precision
        self._lock = Lock()
        self._closed = False
        self._warmed_up = False

        # 预置所有句柄为空，确保部分初始化异常时 shutdown() 可安全逆序回收。
        self._pipeline: UnifiedStreamingPipeline | None = None
        self._vocoder: BreezeStreamingVocoder | None = None
        self._backbone_stage: AutoregressiveStage | None = None
        self._depth_stage: DepthPredictorStage | None = None
        self._backbone_adapter_pool: GgufAdapterPool | None = None
        self._depth_adapter_pool: GgufAdapterPool | None = None
        self._backbone_model: LlamaModel | None = None
        self._depth_model: LlamaModel | None = None
        self._text_encoder: HybridTextEncoder | CpuTextEncoder | None = None
        self._audio_encoder_runner: OrtGraphRunner | None = None
        self._audio_embedding_fallback: OrtGraphRunner | None = None
        self._depth_conditioner_fallback: OrtGraphRunner | None = None
        self._linear_ops: GpuLinearOps | None = None
        self._native_core: NativeCoreBridge | None = None
        self._audio_embed_table: np.memmap | None = None
        self._depth_token_embd: np.ndarray | None = None
        self._tokenizer: Tokenizer | None = None
        self._reference_cache = ReferencePrefixCache()
        self._voice_adapter_keys: dict[str, set[tuple[str, AdapterKey]]] = {}
        self._active_voice_owners: set[str] = set()
        self._active_soft_voice_owners: set[str] = set()
        self._active_soft_fingerprint: str = "base"
        self._active_backbone_soft_prefix: np.ndarray | None = None
        self._active_text_soft_overrides: dict[int, np.ndarray] = {}
        self._audio_encoder_providers: tuple[str, ...] = ()
        self._has_full_cpu_text_asset: bool = False

        bundle = validate_local_bundle(
            model_dir,
            self.model_name,
            verify_model_sha256=verify_model_sha256,
            fast_verify=fast_verify,
        )
        self.ckpt = Path(model_dir).expanduser().resolve() / "ckpt"
        self._native = apple_components(
            bundle, self.ckpt, "breeze_text", "breeze_backbone", "breeze_depth", "breeze_decoder",
            enabled=self.precision is PrecisionPolicy.APPLE_MIXED,
        )
        self._native.update(apple_components(bundle,self.ckpt,"mimi_encoder",enabled=bool(self._native)))
        self._validate_required_assets(bundle)

        self.config = json.loads((self.ckpt / "config.json").read_text(encoding="utf-8"))
        self.codec_metadata = json.loads((self.ckpt / "codec_metadata.json").read_text(encoding="utf-8"))
        report_path = self.ckpt / "export-report.json"
        report: Mapping[str, object] = {}
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self._validate_export_report(bundle, report)

        self.hidden_size = int(self.config["hidden_size"])
        self.num_codebooks = int(self.config["num_codebooks"])
        self.codebook_size = int(self.config["codec_config"]["codebook_size"])
        self.vocab_size = int(self.config["vocab_size"])
        self.eos_token = self.vocab_size
        self.eos_code = int(self.config["codebook_eos_token_id"])
        self.depth_hidden_size = int(self.config["depth_decoder_config"]["hidden_size"])
        self._suppressed_tokens: tuple[int, ...] = tuple(range(self.codebook_size, self.vocab_size))
        self._codebook_offsets = np.arange(self.num_codebooks, dtype=np.int64) * self.vocab_size
        self._speaker_token_ids: dict[str, int] = self._extract_speaker_token_ids(self.config)

        max_pos = int(self.config["backbone_config"]["max_position_embeddings"])
        if n_ctx is not None and (n_ctx <= 0 or n_ctx > max_pos):
            raise ValueError(f"Breeze n_ctx 必须位于 1..{max_pos}。")
        self.n_ctx = int(n_ctx) if n_ctx is not None else max_pos

        llama_target, onnx_target = execution_plan.get("llama"), execution_plan.get("onnx")
        if llama_target is None or onnx_target is None:
            raise ValueError("Breeze 执行计划必须包含 llama 与 onnx 两个目标。")

        llama_res = select_llama_backend(target=llama_target, model_label=self.model_name, strict_explicit=True)
        onnx_res = select_onnx_backend(target=onnx_target, model_label=self.model_name)
        self.gguf_backend = llama_res.backend
        self.llama_device_id = 0 if llama_res.gpu_index is None else int(llama_res.gpu_index)
        self.onnx_backend = onnx_res.backend
        self.onnx_device_id = 0 if onnx_res.device_index is None else int(onnx_res.device_index)

        generation_meta = report.get("generation", {})
        weight_precision = str(generation_meta.get("precision", "")) if isinstance(generation_meta, Mapping) else ""
        self.precision_config = resolve_breeze_precision_config(
            self.precision,
            llama_backend=self.gguf_backend,
            onnx_backend=self.onnx_backend,
            weight_precision=weight_precision,
        )

        self.text_encoder_backend = self._resolve_text_encoder_backend(bundle, text_encoder_backend)
        self.audio_encoder_backend = (
            "mlx" if "mimi_encoder" in self._native else self._resolve_audio_encoder_backend(audio_encoder_backend)
        )

        self._split_heads_enabled = False
        self._text_variant_map = self._build_text_variant_map(bundle)
        self._split_head_paths = self._discover_depth_split_head_paths(bundle)
        self._thread_plan = resolve_cpu_thread_plan(is_gpu=(self.gguf_backend != "cpu"))

        try:
            self._load_all_components(bundle)
        except BaseException:
            self.shutdown()
            raise

        compat_fp = bundle.compat_fingerprint or _build_compat_fingerprint(self.config)
        self.backend_status = self._build_backend_status()
        self.runtime_info = RuntimeInfo(
            model=self.model_name,
            family=BREEZE_TTS_2_GGUF_SPEC.family_name,
            bundle_loaded=True,
            asset_count=len(bundle.asset_paths),
            compat_fingerprint=compat_fp,
            metadata={
                "gguf_backend": self.backend_status.llama_backend or "mlx",
                "onnx_backend": self.backend_status.onnx_backend or "none",
                "precision_policy": self.precision.value,
                "precision": self.precision.value,
                "mlx_stages": ",".join(self.backend_status.mlx_stages),
                "text_encoder_backend": self.text_encoder_backend,
                "text_encoder_bf16": str(bool(self._text_encoder and self._text_encoder.uses_bf16)).lower(),
                "audio_encoder_backend": self.audio_encoder_backend,
                "depth_split_heads": str(self._split_heads_enabled).lower(),
                "native_core": str(self._native_core is not None).lower(),
                "backbone_n_ubatch": str(self.precision_config.backbone_n_ubatch),
                "flash_attn": str(self.precision_config.flash_attn).lower(),
                "kv_precision": "float32" if self.precision_config.kv_type == 0 else "float16",
                "weight_precision": weight_precision,
                "fast_verified": str(bundle.fast_verified).lower(),
            },
        )

    def _validate_required_assets(self, bundle: BundleValidationResult) -> None:
        """核对核心运行资产均已纳入已校验清单，并允许单/双路径文本与拆头变体。"""
        declared = {path.resolve() for path in bundle.asset_paths}
        if getattr(self, "_native", None):
            encoder="mimi_encoder.mlx.json" if "mimi_encoder" in self._native else "audio_encoder.onnx"
            required = {"config.json", "tokenizer.json", "codec_metadata.json", encoder,
                        "breeze_lookup.npy", "breeze_audio.npy", "breeze_conditioner.npy"}
            if any(self.ckpt / name not in declared for name in required):
                raise ModelBundleError("Breeze 原生模型缺少必要的查表、投影或编码文件")
            return
        missing = [name for name in sorted(_REQUIRED_CORE_ASSETS) if (self.ckpt / name).resolve() not in declared]
        has_depth = (self.ckpt / "depth.gguf").resolve() in declared or (
            self.ckpt / "depth_split_heads.gguf"
        ).resolve() in declared
        if not has_depth:
            missing.append("depth.gguf")
        has_text = (self.ckpt / "text_encoder.onnx").resolve() in declared or all(
            (self.ckpt / name).resolve() in declared for name in ("text_encoder_trunk.onnx", "text_encoder_lookup.json")
        )
        if not has_text:
            missing.append("text_encoder.onnx")
        if missing:
            raise ModelBundleError(f"Breeze 模型清单缺少运行期必需资产：{', '.join(sorted(missing))}")

    def _validate_export_report(self, bundle: BundleValidationResult, report: Mapping[str, object]) -> None:
        """校验导出报告合法性，拒绝将随机 tiny 数值测试权重当作正式模型加载。"""
        if report.get("tiny"):
            raise ValueError("随机小模型只能用于数值测试，不能作为 Breeze TTS 权重加载。")
        generation = report.get("generation", {})
        if not isinstance(generation, Mapping) or generation.get("validated") is not True:
            raise ModelBundleError("Breeze GGUF 生成组件尚未完成数值验收。")

        declared = {path.resolve() for path in bundle.asset_paths}
        skipped = {item.replace("\\", "/") for item in bundle.skipped_assets}
        files = report.get("files", {})
        if not isinstance(files, Mapping):
            return
        for rel_name in files:
            rel_posix = f"ckpt/{str(rel_name).replace('\\', '/')}"
            if rel_posix in skipped:
                continue
            path = (self.ckpt / str(rel_name)).resolve()
            if not path.is_relative_to(self.ckpt):
                raise ModelBundleError(f"Breeze 导出资产路径越界：{rel_name}")
            if path.is_file() and path not in declared and path.name not in {"decoder.onnx", "q8-validation.json"}:
                # 兼容打包合并后 290 个旧碎片路径不再存在的场景：仅对仍存在却未进清单的文件告警阻断。
                if "text_encoder.weights" in rel_posix:
                    continue
                raise ModelBundleError(f"Breeze 导出资产未纳入清单：{rel_name}")

    @staticmethod
    def _extract_speaker_token_ids(config: Mapping[str, object]) -> dict[str, int]:
        """从 config.json 提取内置 ``[S0]..[S9]`` 说话人特殊 token ID 映射。"""
        special = config.get("text_encoder_special_tokens_config", {})
        if not isinstance(special, Mapping):
            return {}
        token_ids = special.get("token_ids", {})
        if not isinstance(token_ids, Mapping):
            return {}
        return {str(key): int(val) for key, val in token_ids.items() if str(key).startswith("[S")}

    def _resolve_text_encoder_backend(
        self,
        bundle: BundleValidationResult,
        requested: Literal["auto", "cpu", "cuda"],
    ) -> Literal["cpu", "cuda"]:
        """结合快速文本资产可用性与显式偏好解析文本主干后端。"""
        declared = {path.resolve() for path in bundle.asset_paths}
        if getattr(self, "_native", None):
            if requested != "auto":
                raise ValueError("Breeze 原生包只支持自动选择 MLX 文本编码器")
            return "mlx"
        self._has_full_cpu_text_asset = (self.ckpt / "text_encoder.onnx").resolve() in declared
        fast_available = all(
            (self.ckpt / name).resolve() in declared for name in ("text_encoder_trunk.onnx", "text_encoder_lookup.json")
        )
        if requested == "cuda":
            if not fast_available:
                raise ModelBundleError("Breeze CUDA 文本主干缺少快速拆分资产（text_encoder_trunk.onnx / lookup.json）。")
            self._verify_lookup_table_declared(declared)
            return "cuda"
        if requested == "auto" and self.onnx_backend == "cuda" and fast_available:
            self._verify_lookup_table_declared(declared)
            return "cuda"
        if not self._has_full_cpu_text_asset:
            if not fast_available:
                raise ModelBundleError("Breeze CPU 文本编码缺少 text_encoder.onnx 与快速拆分资产。")
            self._verify_lookup_table_declared(declared)
        return "cpu"

    def _verify_lookup_table_declared(self, declared: set[Path]) -> None:
        """核对 text_encoder_lookup.json 指向的嵌入权重文件已纳入已校验清单。"""
        lookup = json.loads((self.ckpt / "text_encoder_lookup.json").read_text(encoding="utf-8"))
        location = lookup.get("embedding", {}).get("location")
        if not isinstance(location, str) or (self.ckpt / location).resolve() not in declared:
            raise ModelBundleError("Breeze 文本查表权重未纳入模型清单。")

    def _resolve_audio_encoder_backend(self, requested: Literal["auto", "cpu", "cuda"]) -> Literal["cpu", "cuda"]:
        """解析参考音频编码器后端；非 STRICT_FP32 的 CUDA 环境下默认走 CUDA 加速 create_voice。"""
        if requested == "cpu":
            return "cpu"
        if requested == "cuda":
            if self.onnx_backend != "cuda":
                raise RuntimeError("请求 audio_encoder 使用 CUDA，但当前 ONNX 后端非 CUDA。")
            return "cuda"
        if self.onnx_backend == "cuda" and self.precision != PrecisionPolicy.STRICT_FP32:
            return "cuda"
        return "cpu"

    def _build_text_variant_map(self, bundle: BundleValidationResult) -> dict[str, Path]:
        """从 ModelBundle v2 可选变体中收集 text_encoder_trunk 的 CUDA BF16 资产映射。"""
        base = self.ckpt / "text_encoder_trunk.onnx"
        variant_map: dict[str, Path] = {"default": base}
        for rel, path in bundle.variants.items():
            if Path(rel).name == "text_encoder_trunk.cuda_bf16.onnx" and path.is_file():
                variant_map["cuda_bf16"] = path
                break
        return variant_map

    def _discover_depth_split_head_paths(self, bundle: BundleValidationResult) -> tuple[Path, Path] | None:
        """探测离线拆头工具产出的 ``depth_split_heads.{gguf,safetensors}`` 变体对。"""
        gguf_path: Path | None = None
        ext_path: Path | None = None
        for rel, path in bundle.variants.items():
            name = Path(rel).name
            if name == "depth_split_heads.gguf" and path.is_file():
                gguf_path = path
            elif name == "depth_split_heads.safetensors" and path.is_file():
                ext_path = path
        if gguf_path is None and (self.ckpt / "depth_split_heads.gguf").is_file():
            gguf_path = (self.ckpt / "depth_split_heads.gguf").resolve()
        if ext_path is None and (self.ckpt / "depth_split_heads.safetensors").is_file():
            ext_path = (self.ckpt / "depth_split_heads.safetensors").resolve()
        if gguf_path is not None and ext_path is not None:
            return gguf_path, ext_path
        return None

    def _load_all_components(self, bundle: BundleValidationResult) -> None:
        """并行加载 Tokenizer、文本主干、流式声码器与双 GGUF 模型以最大化压缩初始化耗时。"""
        del bundle
        linear_backend: Literal["cpu", "cuda", "dml"] = "cuda" if self.onnx_backend == "cuda" else "cpu"
        self._linear_ops = GpuLinearOps(
            backend=linear_backend,
            device_id=self.onnx_device_id,
            use_tf32=self.precision_config.use_tf32,
        )

        if self.precision is PrecisionPolicy.APPLE_MIXED:
            self._init_apple_stages()
            return

        # 一次性按默认最大生成长度计算初始每分支上下文容量（1280），消除 warmup 与首次请求的上下文销毁重建。
        default_per_seq = ((BREEZE_TTS_2_GGUF_SPEC.max_new_tokens + 255) // 256 + 1) * 256
        initial_per_seq = min(self.n_ctx, default_per_seq)

        def _load_tokenizer() -> Tokenizer:
            return Tokenizer.from_file(str(self.ckpt / "tokenizer.json"))

        def _load_text_encoder() -> HybridTextEncoder | CpuTextEncoder:
            if self.text_encoder_backend == "cuda":
                return HybridTextEncoder(
                    self.ckpt,
                    backend="cuda",
                    device_id=self.onnx_device_id,
                    precision=self.precision,
                    use_tf32=self.precision_config.use_tf32,
                    variant_map=self._text_variant_map,
                )
            if self._has_full_cpu_text_asset:
                return CpuTextEncoder(self.ckpt, intra_op_threads=self._thread_plan.n_threads)
            # pack_breeze_weights 打包目录跳过 4GB 重复 text_encoder.onnx，CPU 下直接走拆分主干 + memmap。
            return HybridTextEncoder(
                self.ckpt,
                backend="cpu",
                precision=self.precision,
                intra_op_threads=self._thread_plan.n_threads,
            )

        def _load_vocoder_pipeline() -> tuple[BreezeStreamingVocoder, UnifiedStreamingPipeline]:
            vocoder = BreezeStreamingVocoder(
                self.ckpt / "decoder_step.onnx",
                backend=self.onnx_backend,
                device_id=self.onnx_device_id,
                use_tf32=self.precision_config.use_tf32,
                cpu_threads=self._thread_plan.n_threads,
            )
            pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2, thread_name_prefix="breeze-vocoder")
            return vocoder, pipeline

        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="breeze-init") as pool:
            tok_fut: Future[Tokenizer] = pool.submit(_load_tokenizer)
            text_fut: Future[HybridTextEncoder | CpuTextEncoder] = pool.submit(_load_text_encoder)
            voc_fut: Future[tuple[BreezeStreamingVocoder, UnifiedStreamingPipeline]] = pool.submit(
                _load_vocoder_pipeline
            )

            # 主线程同步完成零拷贝轻量权重提取与双 GGUF 加载，避免多线程并发竞争 llama 后端注册。
            self._init_lightweight_ops()
            self._init_llama_stages(initial_per_seq=initial_per_seq)

            # 即使某个并行任务失败，也收割其余已完成句柄赋到 self 以便 shutdown() 干净释放。
            first_error: BaseException | None = None
            for slot_name, future in (("tokenizer", tok_fut), ("text", text_fut), ("vocoder", voc_fut)):
                try:
                    value = future.result()
                except BaseException as exc:
                    if first_error is None:
                        first_error = exc
                    continue
                if slot_name == "tokenizer":
                    self._tokenizer = value
                elif slot_name == "text":
                    self._text_encoder = value
                else:
                    self._vocoder, self._pipeline = value

            if first_error is not None:
                raise first_error

        # CUDA Graph 捕获处于全局模式，禁止其他线程同时向同卡提交 cudaStreamSynchronize，
        # 因此必须在所有模型加载汇合后再独占执行双图预捕获。
        assert self._pipeline is not None
        self._pipeline.warmup_vocoder()

    def _init_apple_stages(self) -> None:
        from ...backends.apple.breeze_backbone import BreezeBackbone
        from ...backends.apple.breeze_depth import BreezeDepth
        from ...backends.apple.breeze_text import BreezeTextEncoder
        from ...backends.apple.inference_thread import InferenceThread

        if not self._native and (not self._has_full_cpu_text_asset or self._split_head_paths):
            raise ValueError("apple_mixed 需要完整的 Breeze 原始 GGUF 和 text_encoder.onnx，拆分包请用 lossless")
        self._apple_worker = worker = InferenceThread("breeze")
        self.default_chunk_options = {"first_chunk_frames": 1, "chunk_frames": 1}
        self._tokenizer = Tokenizer.from_file(str(self.ckpt / "tokenizer.json"))
        if self._native:
            self._audio_embed_table = open_table(
                self.ckpt / "breeze_audio.npy", shape=(self.num_codebooks * self.vocab_size, self.hidden_size)
            )
        else:
            self._init_lightweight_ops()
        self.text_encoder_backend = "mlx"
        self._text_encoder = worker.call(
            BreezeTextEncoder, self._native.get("breeze_text", self.ckpt / "text_encoder.onnx"), worker
        )
        self._backbone_stage = worker.call(
            BreezeBackbone, self._native.get("breeze_backbone", self.ckpt / "backbone.gguf"), self.n_ctx, worker
        )
        self._depth_stage = worker.call(BreezeDepth, self._native.get("breeze_depth", self.ckpt / "depth.gguf"))
        self._vocoder = BreezeStreamingVocoder(
            self._native.get("breeze_decoder", self.ckpt / "decoder_step.onnx"), backend="mlx"
        )
        self._pipeline = UnifiedStreamingPipeline(
            self._vocoder, max_inflight_chunks=1, thread_name_prefix="breeze-vocoder",
            frame_executor=worker.executor,
        )
        self._pipeline.warmup_vocoder()

    def _init_lightweight_ops(self) -> None:
        """零拷贝映射音频嵌入表并载入深度条件投影矩阵，取代两套低效 CPU ORT 会话。"""
        assert self._linear_ops is not None

        # 1. depth_conditioner.onnx: [2048, 1024] FP32 单 MatMul 权重（原始即已转置的 P.T）。
        dc_path = self.ckpt / "depth_conditioner.onnx"
        dc_span = _extract_onnx_single_f32_span(dc_path, (self.hidden_size, self.depth_hidden_size))
        if dc_span is not None:
            dc_offset, dc_length = dc_span
            with dc_path.open("rb") as handle:
                handle.seek(dc_offset)
                raw = handle.read(dc_length)
            weight_p_t = np.frombuffer(raw, dtype="<f4").reshape(self.hidden_size, self.depth_hidden_size)
            # GpuLinearOps.register_linear 期望 [out_features, in_features] 并内部预转置为连续布局。
            self._linear_ops.register_linear("depth_conditioner", np.ascontiguousarray(weight_p_t.T))
        else:
            self._depth_conditioner_fallback = OrtGraphRunner(
                dc_path,
                OrtSessionConfig(backend="cpu", intra_op_threads=1, allow_spinning=False),
            )

        # 2. audio_embedding.onnx: [16 * vocab_size, hidden_size] FP32 查表求和（零私有内存提交 memmap）。
        ae_path = self.ckpt / "audio_embedding.onnx"
        table_rows = self.num_codebooks * self.vocab_size
        ae_span = _extract_onnx_single_f32_span(ae_path, (table_rows, self.hidden_size))
        if ae_span is not None:
            ae_offset, _ae_length = ae_span
            self._audio_embed_table = np.memmap(
                ae_path,
                dtype="<f4",
                mode="r",
                offset=ae_offset,
                shape=(table_rows, self.hidden_size),
                order="C",
            )
        else:
            self._audio_embedding_fallback = OrtGraphRunner(
                ae_path,
                OrtSessionConfig(backend="cpu", intra_op_threads=1, allow_spinning=False),
            )

    def _init_llama_stages(self, *, initial_per_seq: int) -> None:
        """初始化 Backbone 与 Depth 双 GGUF 模型、LoRA 池与推理阶段（支持自动启用拆头变体）。"""
        assert self._linear_ops is not None

        self._backbone_model = LlamaModel(
            self.ckpt / "backbone.gguf",
            backend=self.gguf_backend,
            device_id=self.llama_device_id,
        )
        # 自动探测并幂等绑定可选 streamvox_core；缺失或失败时为 None，零开销回退纯 Python/cuBLAS。
        self._native_core = bind_native_core_for_model(load_native_core(), self._backbone_model)
        self._backbone_adapter_pool = GgufAdapterPool(self._backbone_model)
        # llama.cpp 的 n_ctx 为全部 n_seq_max 序列共享总槽位数，CFG batch=2 须按 2 倍分配。
        backbone_cfg = LlamaContextConfig(
            n_ctx=int(initial_per_seq) * 2,
            n_batch=min(512, int(initial_per_seq) * 2),
            n_ubatch=self.precision_config.backbone_n_ubatch,
            n_seq_max=2,
            embeddings=True,
            flash_attn=self.precision_config.flash_attn,
            kv_type=self.precision_config.kv_type,
            offload_kqv=True,
            op_offload=True,
            kv_unified=True,
            yarn_ext_factor=0.0,
        )
        self._backbone_stage = AutoregressiveStage(
            stage_id="backbone",
            model_id=self.model_name,
            model=self._backbone_model,
            context_config=backbone_cfg,
            adapter_pool=self._backbone_adapter_pool,
        )

        split_projector: SplitHeadProjector | None = None
        depth_gguf_path = self.ckpt / "depth.gguf"
        if self._split_head_paths is not None:
            loaded = self._try_load_depth_split_heads(*self._split_head_paths)
            if loaded is not None:
                depth_gguf_path, self._depth_token_embd, split_projector = loaded
                self._split_heads_enabled = True

        self._depth_model = LlamaModel(
            depth_gguf_path,
            backend=self.gguf_backend,
            device_id=self.llama_device_id,
        )
        self._native_core = bind_native_core_for_model(self._native_core, self._depth_model)
        self._depth_adapter_pool = GgufAdapterPool(self._depth_model)

        depth_total_ctx = self.num_codebooks * 2
        depth_cfg = LlamaContextConfig(
            n_ctx=depth_total_ctx,
            n_batch=depth_total_ctx,
            n_ubatch=min(depth_total_ctx, self.precision_config.depth_n_ubatch),
            n_seq_max=2,
            embeddings=self._split_heads_enabled,
            flash_attn=self.precision_config.flash_attn,
            kv_type=self.precision_config.kv_type,
            offload_kqv=True,
            op_offload=True,
            kv_unified=True,
            yarn_ext_factor=0.0,
        )
        loop_spec = DepthLoopSpec(
            num_codebooks=self.num_codebooks,
            prefill_tokens=1,
            token_offset_stride=0 if self._split_heads_enabled else self.vocab_size,
            logit_slice_size=None if self._split_heads_enabled else self.vocab_size,
            use_external_split_heads=self._split_heads_enabled,
        )
        self._depth_stage = DepthPredictorStage(
            stage_id="depth",
            model=self._depth_model,
            context_config=depth_cfg,
            loop_spec=loop_spec,
            adapter_pool=self._depth_adapter_pool,
            split_heads=split_projector,
            native_core=self._native_core,
        )

    @property
    def native_core(self) -> NativeCoreBridge | None:
        """返回可选探测并绑定的 ``NativeCoreBridge``，未启用时返回 None。"""
        return getattr(self, "_native_core", None)

    def _try_load_depth_split_heads(
        self,
        gguf_path: Path,
        ext_path: Path,
    ) -> tuple[Path, np.ndarray, SplitHeadProjector] | None:
        """尝试加载离线拆头产出的 ``depth_split_heads`` 外置词表与 15 组位置输出头。"""
        assert self._linear_ops is not None
        tensors, meta = load_safetensors(ext_path, mmap=False)
        head_count = int(meta.get("head_count", self.num_codebooks - 1))
        head_size = int(meta.get("head_size", self.vocab_size))
        n_embd = int(meta.get("n_embd", self.depth_hidden_size))
        if head_count != self.num_codebooks - 1 or head_size != self.vocab_size or n_embd != self.depth_hidden_size:
            return None
        if "token_embd" not in tensors:
            return None

        ext_dtype = str(meta.get("external_dtype", "raw"))
        emb_ggml_type = str(meta.get("token_embd_ggml_type", "Q8_0"))
        out_ggml_type = str(meta.get("output_ggml_type", "Q8_0"))
        token_embd = _dequantize_external_weight(
            tensors["token_embd"],
            external_dtype=ext_dtype,
            ggml_type=emb_ggml_type,
            n_embd=n_embd,
        )

        # 命中 streamvox_core 且拆头为原始 Q8_0 块时保留原块字节，零 FP32 展开直通原生 GEMV。
        use_raw_q8_0 = (
            self._native_core is not None
            and ext_dtype.strip().lower() == "raw"
            and out_ggml_type.strip().upper() == "Q8_0"
            and n_embd % GGML_Q8_0_BLOCK_SIZE == 0
        )
        if use_raw_q8_0:
            expected_bytes = head_size * (n_embd // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
            raw_heads: list[np.ndarray] = []
            for idx in range(head_count):
                key = f"head_{idx}"
                if key not in tensors:
                    return None
                raw = np.ascontiguousarray(tensors[key], dtype=np.uint8)
                if raw.nbytes != expected_bytes:
                    return None
                raw_heads.append(raw)
            projector = SplitHeadProjector.from_q8_0(
                raw_heads,
                hidden_dim=n_embd,
                head_vocab_size=head_size,
                gpu_ops=None,
                op_prefix="breeze_depth_head",
                native_core=self._native_core,
            )
            return gguf_path, token_embd, projector

        heads: list[np.ndarray] = []
        for idx in range(head_count):
            key = f"head_{idx}"
            if key not in tensors:
                return None
            heads.append(
                _dequantize_external_weight(
                    tensors[key],
                    external_dtype=ext_dtype,
                    ggml_type=out_ggml_type,
                    n_embd=n_embd,
                )
            )
        projector = SplitHeadProjector(
            heads,
            gpu_ops=None if self._native_core is not None else self._linear_ops,
            op_prefix="breeze_depth_head",
            native_core=self._native_core,
        )
        return gguf_path, token_embd, projector

    def _build_backend_status(self) -> BackendStatus:
        """构建静态零反射后端快照，包含进程内全部活跃 ONNX 会话。"""
        sessions: dict[str, tuple[str, ...]] = {}
        if self._vocoder is not None and self._vocoder.providers:
            sessions["vocoder"] = self._vocoder.providers
        if self._text_encoder is not None and self._text_encoder.providers:
            sessions["text_encoder"] = self._text_encoder.providers
        if self._audio_encoder_providers:
            sessions["audio_encoder"] = self._audio_encoder_providers
        if self._audio_embedding_fallback is not None:
            sessions["audio_embedding"] = self._audio_embedding_fallback.providers
        if self._depth_conditioner_fallback is not None:
            sessions["depth_conditioner"] = self._depth_conditioner_fallback.providers
        has_onnx = self._apple_worker is None or bool(sessions)
        return BackendStatus(
            llama_backend=self.gguf_backend if self._apple_worker is None else None,
            llama_device_id=self.llama_device_id if self.gguf_backend != "cpu" and self._apple_worker is None else None,
            mlx_stages=(("text_encoder", "backbone", "depth", "vocoder")
                        + (("audio_encoder",) if "mimi_encoder" in self._native else ())) if self._apple_worker is not None else (),
            onnx_backend=self.onnx_backend if has_onnx else None,
            onnx_device_id=self.onnx_device_id if has_onnx and self.onnx_backend != "cpu" else None,
            onnx_sessions=sessions,
        )

    def _embed_audio_codes(self, codes: np.ndarray) -> np.ndarray:
        """将形状为 ``[16]`` 或 ``[T, 16]`` 的码本映射为连续 FP32 主干嵌入。"""
        arr = np.asarray(codes, dtype=np.int64)
        if self._audio_embed_table is not None and self._linear_ops is not None:
            return self._linear_ops.gather_sum(self._audio_embed_table, arr + self._codebook_offsets)
        if self._audio_embedding_fallback is None:
            raise RuntimeError("Breeze 音频嵌入模块未初始化。")
        batched = arr.reshape(1, 1, self.num_codebooks) if arr.ndim == 1 else arr[None, :, :]
        out = np.asarray(self._audio_embedding_fallback.run({"codes": batched})["embeddings"], dtype=np.float32)
        return out[0, 0] if arr.ndim == 1 else out[0]

    def _project_depth_condition(self, hidden: np.ndarray) -> np.ndarray:
        """将主干隐藏态 ``[B, 2048]`` 投影为深度条件向量 ``[B, 1024]``。"""
        if self._linear_ops is not None and self._linear_ops.has_linear("depth_conditioner"):
            return self._linear_ops.linear("depth_conditioner", hidden)
        if self._depth_conditioner_fallback is None:
            raise RuntimeError("Breeze 深度条件投影模块未初始化。")
        out = self._depth_conditioner_fallback.run({"backbone_hidden": np.ascontiguousarray(hidden, dtype=np.float32)})
        return np.asarray(out["embeddings"], dtype=np.float32)

    def encode_reference(self, audio: np.ndarray) -> np.ndarray:
        """按需加载 Mimi 音频编码器（FP32，支持 CUDA），将参考波形编码为 16 码本帧。

        Args:
            audio: 24kHz 单声道 ``float32`` 参考音频波形。

        Returns:
            形状为 ``[T_ref, 16]`` 的 ``int64`` 音频码本数组。
        """
        with self._exclusive_guard("encode_reference"):
            self._ensure_open()
            if "mimi_encoder" in getattr(self, "_native", {}):
                from ...backends.apple.mimi import encode_reference

                return self._apple_worker.call(encode_reference, self._native["mimi_encoder"], audio)
            if self._audio_encoder_runner is None:
                # audio_encoder.onnx 包含 1D 卷积，严格使用原始 FP32 图避开 ORT CUDA BF16 Conv 限制。
                cfg = OrtSessionConfig(
                    backend=self.audio_encoder_backend,
                    device_id=self.onnx_device_id if self.audio_encoder_backend == "cuda" else 0,
                    intra_op_threads=1 if self.audio_encoder_backend == "cuda" else self._thread_plan.n_threads,
                    inter_op_threads=1,
                    allow_spinning=False,
                    enable_mem_pattern=False,
                    use_tf32=self.precision_config.use_tf32,
                )
                self._audio_encoder_runner = OrtGraphRunner(self.ckpt / "audio_encoder.onnx", cfg)
                self._audio_encoder_providers = self._audio_encoder_runner.providers
                self.backend_status = self._build_backend_status()

            waveform = np.ascontiguousarray(audio, dtype=np.float32).reshape(1, -1)
            try:
                output = self._audio_encoder_runner.run({"audio": waveform}, keep_outputs_on_device=False)
                codes = np.ascontiguousarray(output["codes"][0], dtype=np.int64)
                return codes.copy() if self._apple_worker is not None else codes
            finally:
                if self._apple_worker is not None:
                    # 只有创建音色才需要原始参考编码器。解除 ORT 对工作区和权重的引用。
                    self._audio_encoder_runner.close()
                    self._audio_encoder_runner = None
                    self._audio_encoder_providers = ()
                    self.backend_status = self._build_backend_status()

    def prepare_reference(self, voice: VoiceProfile, *, adapters: Sequence[MountedAdapter] = ()) -> None:
        """在角色准备阶段提前编码参考并预热主干 KV 前缀，首句克隆直接热命中。

        Args:
            voice: 包含 ``audio_codes`` 与 ``prompt_text`` 的 ``VoiceProfile``。
            adapters: 可选额外挂载的 LoRA 适配器。
        """
        with self._exclusive_guard("prepare_reference"):
            self._ensure_open()
            assert self._backbone_stage is not None
            assert self._tokenizer is not None and self._text_encoder is not None

            effective_mounts = self._merge_mounts(voice.adapters, adapters)
            self._mount_adapters_locked(effective_mounts, speaker_slot=normalize_speaker_slot(voice.trigger_slot))

            audio_codes = np.asarray(
                voice.prompt_arrays.get("audio_codes", np.empty((0, self.num_codebooks), dtype=np.int64)),
                dtype=np.int64,
            )
            prompt_text = voice.prompt_meta.get("prompt_text")
            slot = normalize_speaker_slot(voice.trigger_slot)
            ref_prefix = build_reference_prefix(
                tokenizer=self._tokenizer,
                text_encoder=self._text_encoder,
                audio_embed_fn=self._embed_audio_codes,
                prompt_text=prompt_text,
                audio_codes=audio_codes,
                hidden_size=self.hidden_size,
                eos_code=self.eos_code,
                num_codebooks=self.num_codebooks,
                speaker_slot=slot,
                prefix_cache=self._reference_cache,
                soft_prefix=self._active_backbone_soft_prefix,
                conditioning_fingerprint=self._active_soft_fingerprint,
            )
            if ref_prefix is None:
                return
            if ref_prefix.length >= self.n_ctx:
                raise ValueError("Breeze 参考前缀已达到 n_ctx 上限，无法容纳目标文本。")

            required_per_seq = ref_prefix.length + BREEZE_TTS_2_GGUF_SPEC.max_new_tokens
            self._reserve_backbone_per_seq(required_per_seq)

            aligned_len = ref_prefix.length - (ref_prefix.length % self.precision_config.prefix_alignment)
            if aligned_len <= 0:
                return

            cache_key = self._backbone_stage.make_prefix_cache_key(ref_prefix.prompt_fingerprint)

            def _fill_prefix(primary_seq: int) -> int:
                assert self._backbone_stage is not None
                self._backbone_stage.prefill_embeddings(
                    [ref_prefix.embeddings[:aligned_len]],
                    start_positions=[0],
                    seq_ids=[primary_seq],
                    extract_logits=False,
                    extract_embeddings=False,
                )
                return aligned_len

            self._backbone_stage.prefix_cache.prepare_for_request(
                cache_key,
                target_seq_ids=(0,),
                prefill_fn=_fill_prefix,
            )
            self._backbone_stage.prefix_cache.finish_request(succeeded=True, target_seq_ids=(0,))

    def warmup_for_init(self) -> None:
        """在初始化阶段最小化预热 CUDA 文本、主干与 CFG=1/4 两种深度分支形状。"""
        if self._warmed_up:
            return
        if self._apple_worker is None and (self.gguf_backend != "cuda" or self.onnx_backend != "cuda"):
            return
        if self._closed:
            return
        try:
            default_voice = VoiceProfile(
                voice_id="__warmup__",
                model=self.model_name,
                kind="prompt",
                sample_rate=self.sample_rate,
                prompt_arrays={"audio_codes": np.empty((0, self.num_codebooks), dtype=np.int64)},
                prompt_meta={"prompt_text": None},
                trigger_slot=BREEZE_TTS_2_GGUF_SPEC.default_speaker_slot,
            )
            # 上下文已在 __init__ 直接按目标容量创建，此处各跑 1 步覆盖 batch=1 与 batch=2 内核即可。
            for scale in (1.0, 4.0):
                list(
                    self.synthesize(
                        text="你好，欢迎使用语音合成。",
                        voice=default_voice,
                        instruction="声音清晰自然。",
                        cfg_scale=scale,
                        max_new_tokens=1,
                        do_sample=self._apple_worker is not None,
                        seed=0,
                        stream=False,
                    )
                )
            self._warmed_up = True
        except BaseException as error:
            try:
                self.shutdown()
            except BaseException as cleanup_error:
                error.add_note(f"Breeze 初始化预热失败后的资源清理发生异常：{cleanup_error}")
            raise

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换当前运行时的多 Stage LoRA 与轻量软嵌入适配器，底座零重载。"""
        with self._exclusive_guard("mount_adapters"):
            self._ensure_open()
            self._mount_adapters_locked(mounts, speaker_slot=BREEZE_TTS_2_GGUF_SPEC.default_speaker_slot)

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """将音色绑定的 GGUF LoRA 预载入 LRU 句柄池，消除首次热切磁盘与显存拷贝抖动。"""
        with self._exclusive_guard("preload_adapters"):
            self._ensure_open()
            if self._apple_worker is not None:
                from ...backends.apple import check_no_adapters

                return check_no_adapters(mounts)
            for mount in mounts:
                if mount.format != "gguf_lora" or round(mount.scale, 4) == 0.0:
                    continue
                pool = self._pool_for_stage(mount.stage_id)
                if pool is None:
                    continue
                key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
                pool.get_or_load(key, mount.path)
                voice_owner = mount.adapter_id.split(":", 1)[0]
                self._voice_adapter_keys.setdefault(voice_owner, set()).add((mount.stage_id, key))

    def evict_adapter(self, voice_id: str) -> None:
        """从运行时适配器池中驱逐指定音色关联的全部 GGUF LoRA 句柄与活动软嵌入状态。"""
        with self._exclusive_guard("evict_adapter"):
            self._ensure_open()
            assert self._backbone_stage is not None and self._depth_stage is not None
            tracked = self._voice_adapter_keys.pop(voice_id, set())
            # 仅当目标音色当前正处于挂载状态时才卸载上下文，避免驱逐闲置音色触发额外图重捕。
            if voice_id in self._active_voice_owners:
                self._backbone_stage.unmount_adapters()
                self._depth_stage.unmount_adapters()
                self._active_voice_owners.clear()
            if voice_id in self._active_soft_voice_owners:
                self._apply_soft_embeddings_locked(
                    (),
                    soft_fp="base",
                    speaker_slot=BREEZE_TTS_2_GGUF_SPEC.default_speaker_slot,
                )
                self._active_soft_voice_owners.clear()
            for stage_id, key in tracked:
                pool = self._pool_for_stage(stage_id)
                if pool is not None:
                    pool.evict(key)

    def synthesize(
        self,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        instruction: str = "",
        cfg_scale: float = 1.0,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        depth_temperature: float = 0.9,
        depth_top_k: int = 50,
        depth_top_p: float = 1.0,
        repetition_penalty: float = 1.1,
        max_new_tokens: int = BREEZE_TTS_2_GGUF_SPEC.max_new_tokens,
        seed: int | None = None,
        do_sample: bool = True,
        chunk_frames: int = BREEZE_TTS_2_GGUF_SPEC.default_chunk_frames,
        first_chunk_frames: int | None = None,
        speaker_slot: str | None = None,
        stream: bool = True,
    ) -> Iterator[np.ndarray]:
        """执行 Breeze TTS 2 流式或整句合成，内置双流声码器重叠、CFG 前缀共享与 LoRA 隔离。

        Args:
            text: 保留事件标记的目标文本。
            voice: 目标音色资产（L1 克隆 / L2 LoRA / Hybrid / 默认无参考音色）。
            adapters: 可选请求级叠加适配器。
            telemetry: 可选结构化性能埋点对象。
            instruction: 自然语言声音设计或表现指令。
            cfg_scale: 条件引导强度；无指令时必须为 1.0。
            temperature: 主干首码本采样温度。
            top_k: 主干 top-k 截断数。
            top_p: 主干 top-p 截断阈值。
            depth_temperature: 深度解码器其余 15 码本采样温度。
            depth_top_k: 深度解码器 top-k 截断数。
            depth_top_p: 深度解码器 top-p 截断阈值。
            repetition_penalty: 仅作用于第一码本的重复惩罚系数。
            max_new_tokens: 最大生成帧数（1..750）。
            seed: 随机种子，None 表示非确定性随机流。
            do_sample: 是否采样；False 走贪心 argmax。
            chunk_frames: 稳态每块合并帧数（1..25）。
            first_chunk_frames: 首块独立帧数（1..25）；None 表示沿用 ``chunk_frames``。
            speaker_slot: 覆盖说话人槽位（``[S0]..[S9]``）；None 沿用 ``voice.trigger_slot``。
            stream: 为 True 时逐块 yield；为 False 时汇总单次完整波形 yield。

        Yields:
            单声道 ``float32`` PCM 音频块数组。
        """
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Breeze 目标文本不能为空。")
        if cfg_scale != 1.0 and not instruction:
            raise ValueError("Breeze cfg_scale 不为 1.0 时必须提供非空 instruction。")

        branch_instructions = [instruction]
        if instruction and cfg_scale == 0.0:
            branch_instructions = [""]
        elif instruction and cfg_scale != 1.0:
            branch_instructions.append("")

        slot = normalize_speaker_slot(speaker_slot if speaker_slot is not None else voice.trigger_slot)
        effective_mounts = self._merge_mounts(voice.adapters, adapters)

        t_req_start = time.perf_counter()
        with self._exclusive_guard("synthesize"):
            self._ensure_open()
            assert self._backbone_stage is not None
            assert self._depth_stage is not None
            assert self._pipeline is not None
            assert self._tokenizer is not None and self._text_encoder is not None

            self._mount_adapters_locked(effective_mounts, speaker_slot=slot)

            audio_codes = np.asarray(
                voice.prompt_arrays.get("audio_codes", np.empty((0, self.num_codebooks), dtype=np.int64)),
                dtype=np.int64,
            )
            prompt_text = voice.prompt_meta.get("prompt_text")
            ref_prefix = build_reference_prefix(
                tokenizer=self._tokenizer,
                text_encoder=self._text_encoder,
                audio_embed_fn=self._embed_audio_codes,
                prompt_text=prompt_text,
                audio_codes=audio_codes,
                hidden_size=self.hidden_size,
                eos_code=self.eos_code,
                num_codebooks=self.num_codebooks,
                speaker_slot=slot,
                prefix_cache=self._reference_cache,
                soft_prefix=self._active_backbone_soft_prefix,
                conditioning_fingerprint=self._active_soft_fingerprint,
            )
            target_branches = build_target_embeddings(
                tokenizer=self._tokenizer,
                text_encoder=self._text_encoder,
                text=text,
                instructions=branch_instructions,
                hidden_size=self.hidden_size,
                speaker_slot=slot,
            )

            ref_len = 0 if ref_prefix is None else ref_prefix.length
            branch_lengths = [ref_len + int(branch.shape[0]) for branch in target_branches]
            required_per_seq = max(branch_lengths) + int(max_new_tokens)
            if required_per_seq > self.n_ctx:
                raise ValueError("Breeze 提示与生成长度超过 n_ctx；请缩短输入或增大上下文上限。")

            self._reserve_backbone_per_seq(required_per_seq)
            self._depth_stage.reset_frame()

            batch_size = len(target_branches)
            seq_ids = tuple(range(batch_size))
            succeeded = False
            try:
                logits, hidden, cache_hit = self._prefill_branches(
                    ref_prefix=ref_prefix,
                    target_branches=target_branches,
                    seq_ids=seq_ids,
                )
                prefill_ms = (time.perf_counter() - t_req_start) * 1000.0
                if telemetry is not None:
                    telemetry.prefill_ms = prefill_ms
                    telemetry.prefix_cache_hit = cache_hit
                    telemetry.active_adapters = tuple(
                        m.adapter_id for m in effective_mounts if round(m.scale, 4) != 0.0
                    )

                sampler = UnifiedSampler(seed=seed, native_core=getattr(self, "_native_core", None))
                backbone_params = SamplingParams(
                    do_sample=do_sample,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    repetition_penalty=repetition_penalty,
                    suppressed_tokens=self._suppressed_tokens,
                    cfg_scale=cfg_scale,
                    cfg_depth_order=False,
                )
                depth_params = SamplingParams(
                    do_sample=do_sample,
                    temperature=depth_temperature,
                    top_k=depth_top_k,
                    top_p=depth_top_p,
                    repetition_penalty=1.0,
                    suppressed_tokens=self._suppressed_tokens,
                    cfg_scale=cfg_scale,
                    cfg_depth_order=(batch_size > 1),
                )

                def _produce_frames(cancel_token: CancellationToken) -> Iterator[np.ndarray]:
                    cur_logits = logits
                    cur_hidden = hidden
                    cur_lengths = list(branch_lengths)
                    history_set: set[int] = set()

                    for frame_idx in range(int(max_new_tokens)):
                        if cancel_token.is_cancelled:
                            break
                        neg_logits = None if batch_size == 1 else cur_logits[1]
                        first_code = sampler.sample(
                            cur_logits[0],
                            backbone_params,
                            negative_logits=neg_logits,
                            history_set=history_set,
                        )
                        if first_code == self.eos_token:
                            break

                        frame_codes = self._decode_depth_frame(
                            first_code=first_code,
                            backbone_hidden=cur_hidden,
                            seq_ids=seq_ids,
                            sampler=sampler,
                            depth_params=depth_params,
                        )
                        history_set.add(first_code)
                        yield frame_codes

                        if cancel_token.is_cancelled or frame_idx + 1 == int(max_new_tokens):
                            break

                        frame_emb = self._embed_audio_codes(frame_codes)
                        step_input = np.repeat(frame_emb[None, :], batch_size, axis=0)
                        assert self._backbone_stage is not None
                        next_logits, next_hidden = self._backbone_stage.step_embeddings(
                            step_input,
                            positions=cur_lengths,
                            seq_ids=seq_ids,
                            extract_logits=True,
                            extract_embeddings=True,
                        )
                        if next_logits is None or next_hidden is None:
                            raise RuntimeError("Breeze 主干单步解码未返回 logits 或 hidden。")
                        cur_logits, cur_hidden = next_logits, next_hidden
                        cur_lengths = [length + 1 for length in cur_lengths]

                policy = ChunkPolicy(steady_frames=int(chunk_frames), first_chunk_frames=first_chunk_frames)
                audio_iter = self._pipeline.run_stream(
                    frame_producer=_produce_frames,
                    chunk_policy=policy,
                    telemetry=telemetry,
                    stream_started_at=t_req_start,
                )
                if stream:
                    yield from audio_iter
                else:
                    collected = list(audio_iter)
                    if collected:
                        yield np.concatenate(collected)
                succeeded = True
            finally:
                self._backbone_stage.prefix_cache.finish_request(succeeded=succeeded, target_seq_ids=seq_ids)
                self._depth_stage.reset_frame()

    def _prefill_branches(
        self,
        *,
        ref_prefix: object | None,
        target_branches: list[np.ndarray],
        seq_ids: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """执行带 PrefixKVCache 复用（含 CFG ``seq_cp`` 扇出）与 ragged 单次打包的联合 Prefill。"""
        assert self._backbone_stage is not None
        batch_size = len(target_branches)

        if ref_prefix is None:
            empty_key = self._backbone_stage.make_prefix_cache_key("__no_reference__")
            _, cache_hit = self._backbone_stage.prefix_cache.prepare_for_request(
                empty_key,
                target_seq_ids=seq_ids,
                prefill_fn=lambda _seq: 0,
            )
            logits, hidden = self._backbone_stage.prefill_embeddings(
                target_branches,
                start_positions=[0] * batch_size,
                seq_ids=seq_ids,
                extract_logits=True,
                extract_embeddings=True,
            )
            if logits is None or hidden is None:
                raise RuntimeError("Breeze 主干 Prefill 未返回 logits 或 hidden。")
            return logits, hidden, cache_hit

        ref_embeddings: np.ndarray = ref_prefix.embeddings  # type: ignore[attr-defined]
        ref_length: int = ref_prefix.length  # type: ignore[attr-defined]
        ref_fp: str = ref_prefix.prompt_fingerprint  # type: ignore[attr-defined]
        aligned_len = ref_length - (ref_length % self.precision_config.prefix_alignment)

        cache_key = self._backbone_stage.make_prefix_cache_key(ref_fp)

        def _prefill_ref(primary_seq: int) -> int:
            assert self._backbone_stage is not None
            if aligned_len <= 0:
                return 0
            self._backbone_stage.prefill_embeddings(
                [ref_embeddings[:aligned_len]],
                start_positions=[0],
                seq_ids=[primary_seq],
                extract_logits=False,
                extract_embeddings=False,
            )
            return aligned_len

        prefix_len, cache_hit = self._backbone_stage.prefix_cache.prepare_for_request(
            cache_key,
            target_seq_ids=seq_ids,
            prefill_fn=_prefill_ref,
        )

        # 若 STRICT_FP32 对齐留下奇数末词，将其拼到各分支目标前缀首部随 ragged batch 一次性重算。
        ref_tail = ref_embeddings[prefix_len:] if prefix_len < ref_length else None
        suffixes = (
            [np.concatenate((ref_tail, branch), axis=0) for branch in target_branches]
            if ref_tail is not None
            else target_branches
        )
        logits, hidden = self._backbone_stage.prefill_embeddings(
            suffixes,
            start_positions=[prefix_len] * batch_size,
            seq_ids=seq_ids,
            extract_logits=True,
            extract_embeddings=True,
        )
        if logits is None or hidden is None:
            raise RuntimeError("Breeze 主干后缀 Prefill 未返回 logits 或 hidden。")
        return logits, hidden, cache_hit

    def _decode_depth_frame(
        self,
        *,
        first_code: int,
        backbone_hidden: np.ndarray,
        seq_ids: tuple[int, ...],
        sampler: UnifiedSampler,
        depth_params: SamplingParams,
    ) -> np.ndarray:
        """在单帧内补齐其余 15 个声学码本，自动走原生整帧循环、拆头嵌入路径或联合词表切片路径。"""
        assert self._depth_stage is not None
        batch_size = len(seq_ids)
        condition = backbone_hidden if getattr(self, "_native", None) else self._project_depth_condition(backbone_hidden)
        if self._apple_worker is not None:
            return self._apple_worker.call(
                self._depth_stage.frame, condition, first_code, sampler, depth_params,
            )

        # 命中 streamvox_core 且已拆头（非 STRICT_FP32 档）时，合并 [condition, first_code_emb] 走单次 C 紧循环。
        if (
            self._depth_stage.uses_native_core
            and self._depth_token_embd is not None
            and self.precision != PrecisionPolicy.STRICT_FP32
        ):
            prefill = np.empty((batch_size, 2, self.depth_hidden_size), dtype=np.float32)
            prefill[:, 0, :] = condition
            prefill[:, 1, :] = self._depth_token_embd[int(first_code)]
            embed_slice = self._depth_token_embd[self.vocab_size : (self.num_codebooks - 1) * self.vocab_size]
            sub_codes, _accum, _steps = self._depth_stage.decode_frame(
                prefill,
                n_steps=self.num_codebooks - 1,
                sampler=sampler,
                sampling_params=depth_params,
                seq_ids=seq_ids,
                step_input_mode="embed",
                embed_tables=embed_slice,
                embed_stride_elems=self.vocab_size * self.depth_hidden_size,
            )
            frame = np.empty((self.num_codebooks,), dtype=np.int64)
            frame[0] = int(first_code)
            frame[1:] = sub_codes
            return frame

        self._depth_stage.reset_frame()
        self._depth_stage.prefill_frame(condition[:, None, :], seq_ids=seq_ids, extract_output=False)

        frame = np.empty((self.num_codebooks,), dtype=np.int64)
        frame[0] = int(first_code)
        prev_code = int(first_code)

        for step_idx in range(self.num_codebooks - 1):
            position = step_idx + 1
            if self._depth_token_embd is not None:
                row_idx = step_idx * self.vocab_size + prev_code
                step_emb = np.repeat(self._depth_token_embd[row_idx][None, :], batch_size, axis=0)
                step_logits, _ = self._depth_stage.step_embedding(
                    step_emb,
                    position=position,
                    seq_ids=seq_ids,
                    step_index=step_idx,
                )
            else:
                step_tokens = np.full((batch_size,), prev_code, dtype=np.int32)
                step_logits, _ = self._depth_stage.step_token(
                    step_tokens,
                    position=position,
                    seq_ids=seq_ids,
                    step_index=step_idx,
                )
            neg = None if batch_size == 1 else step_logits[1]
            prev_code = sampler.sample(step_logits[0], depth_params, negative_logits=neg)
            frame[position] = prev_code

        return frame

    def _reserve_backbone_per_seq(self, required_per_seq: int) -> None:
        """按 256 对齐扩容每分支主干上下文容量，不重载底座权重。"""
        assert self._backbone_stage is not None
        target_per_seq = min(self.n_ctx, ((int(required_per_seq) + 255) // 256) * 256)
        self._backbone_stage.reserve_ctx(target_per_seq * 2)

    def _pool_for_stage(self, stage_id: str) -> GgufAdapterPool | None:
        """按阶段标识返回对应的 GGUF LoRA 句柄池。"""
        if stage_id == "backbone":
            return self._backbone_adapter_pool
        if stage_id == "depth":
            return self._depth_adapter_pool
        return None

    @staticmethod
    def _merge_mounts(
        voice_mounts: Sequence[MountedAdapter],
        extra_mounts: Sequence[MountedAdapter],
    ) -> tuple[MountedAdapter, ...]:
        """合并音色默认适配器与请求级叠加适配器。"""
        if not voice_mounts and not extra_mounts:
            return ()
        return tuple(voice_mounts) + tuple(extra_mounts)

    def _mount_adapters_locked(self, mounts: Sequence[MountedAdapter], *, speaker_slot: str) -> None:
        """在持锁状态下同步热切换 Backbone/Depth GGUF LoRA 与轻量软嵌入锚点。"""
        assert self._backbone_stage is not None and self._depth_stage is not None
        if self._apple_worker is not None:
            from ...backends.apple import check_no_adapters

            return check_no_adapters(mounts)
        self._backbone_stage.mount_adapters(mounts)
        self._depth_stage.mount_adapters(mounts)

        active_owners: set[str] = set()
        for mount in mounts:
            if mount.format != "gguf_lora" or round(mount.scale, 4) == 0.0:
                continue
            if mount.stage_id in {"backbone", "depth"}:
                key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
                voice_owner = mount.adapter_id.split(":", 1)[0]
                active_owners.add(voice_owner)
                self._voice_adapter_keys.setdefault(voice_owner, set()).add((mount.stage_id, key))
        self._active_voice_owners = active_owners

        soft_mounts = tuple(m for m in mounts if m.format == "soft_embedding" and round(m.scale, 4) != 0.0)
        self._active_soft_voice_owners = {m.adapter_id.split(":", 1)[0] for m in soft_mounts}
        raw_soft_fp = compute_adapter_fingerprint(soft_mounts)
        soft_fp = "base" if raw_soft_fp == "base" else f"{raw_soft_fp}:{speaker_slot}"
        if soft_fp == self._active_soft_fingerprint:
            return

        self._apply_soft_embeddings_locked(soft_mounts, soft_fp=soft_fp, speaker_slot=speaker_slot)

    def _apply_soft_embeddings_locked(
        self,
        soft_mounts: Sequence[MountedAdapter],
        *,
        soft_fp: str,
        speaker_slot: str,
    ) -> None:
        """载入或卸载 ``soft_embedding`` 说话人触发锚点（支持 text_encoder 查表覆写与 backbone 软前缀）。"""
        assert self._text_encoder is not None
        if not soft_mounts:
            self._active_backbone_soft_prefix = None
            self._active_text_soft_overrides.clear()
            self._text_encoder.set_soft_token_overrides(None)
            self._active_soft_fingerprint = "base"
            return

        backbone_prefixes: list[np.ndarray] = []
        text_overrides: dict[int, np.ndarray] = {}
        for mount in soft_mounts:
            tensors, meta = load_safetensors(mount.path, mmap=False)
            if not tensors:
                raise ValueError(f"soft_embedding 权重文件为空：{mount.path}")
            raw_tensor = (
                tensors.get("embedding")
                if "embedding" in tensors
                else tensors.get("prefix_embeddings", next(iter(tensors.values())))
            )
            scaled = np.ascontiguousarray(raw_tensor, dtype=np.float32) * float(mount.scale)
            if mount.stage_id == "text_encoder":
                token_id_raw = meta.get("token_id")
                token_id = int(token_id_raw) if token_id_raw is not None else self._speaker_token_ids.get(speaker_slot)
                if token_id is None:
                    raise ValueError(f"无法解析说话人槽位 {speaker_slot!r} 对应的文本 token_id。")
                vec = scaled.reshape(-1)
                text_overrides[token_id] = text_overrides[token_id] + vec if token_id in text_overrides else vec
            elif mount.stage_id == "backbone":
                mat = scaled.reshape(1, -1) if scaled.ndim == 1 else scaled
                backbone_prefixes.append(mat)
            else:
                raise ValueError(f"Breeze 不支持的 soft_embedding 目标阶段：{mount.stage_id!r}")

        self._text_encoder.set_soft_token_overrides(text_overrides or None)
        self._active_text_soft_overrides = text_overrides
        self._active_backbone_soft_prefix = (
            np.ascontiguousarray(np.concatenate(backbone_prefixes, axis=0), dtype=np.float32)
            if backbone_prefixes
            else None
        )
        self._active_soft_fingerprint = soft_fp

    @contextmanager
    def _exclusive_guard(self, operation: str) -> Iterator[None]:
        """非阻塞获取运行时独占锁，防止活动流式请求期间同线程死锁或并发状态竞态。"""
        if not self._lock.acquire(blocking=False):
            raise RuntimeError(f"Breeze 正在执行活动请求，禁止并发执行 {operation}。")
        try:
            yield
        finally:
            self._lock.release()

    def _ensure_open(self) -> None:
        """拒绝对已关闭运行时发起推理或状态操作。"""
        if self._closed:
            raise RuntimeError("BreezeRuntime 已经关闭。")

    def shutdown(self) -> None:
        """严格按契约 §6 逆序幂等释放所有资源，防止原生句柄析构顺序崩溃。"""
        if self._closed:
            return
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("Breeze 仍有活动合成请求，请先关闭音频生成器再关闭运行时。")
        try:
            self._closed = True
            self._reference_cache.clear()
            self._voice_adapter_keys.clear()
            self._active_voice_owners.clear()
            self._active_soft_voice_owners.clear()
            self._active_backbone_soft_prefix = None
            self._active_text_soft_overrides.clear()
            self._active_soft_fingerprint = "base"

            # 1. 先停流水线并关闭其独占的声码器（含 CUDA Graph 与自有 CudaStream）。
            if self._pipeline is not None:
                self._pipeline.close()
                self._pipeline = None
                self._vocoder = None
            elif self._vocoder is not None:
                self._vocoder.close()
                self._vocoder = None

            # 2. 关闭 Stage（触发 PrefixKVCache.invalidate_all -> clear_adapters -> LlamaContext.close）。
            if self._depth_stage is not None:
                self._depth_stage.close()
                self._depth_stage = None
            if self._backbone_stage is not None:
                self._backbone_stage.close()
                self._backbone_stage = None

            # 3. 释放 GGUF LoRA 句柄池（必须在上下文关闭之后、LlamaModel.close 之前）。
            if self._depth_adapter_pool is not None:
                self._depth_adapter_pool.clear()
                self._depth_adapter_pool = None
            if self._backbone_adapter_pool is not None:
                self._backbone_adapter_pool.clear()
                self._backbone_adapter_pool = None

            # 4. 释放底座模型、ONNX 会话、线性算子与只读 memmap 句柄。
            for attr in (
                "_depth_model",
                "_backbone_model",
                "_text_encoder",
                "_audio_encoder_runner",
                "_audio_embedding_fallback",
                "_depth_conditioner_fallback",
                "_linear_ops",
            ):
                resource = getattr(self, attr, None)
                if resource is not None:
                    resource.close()
                    setattr(self, attr, None)

            if self._audio_embed_table is not None:
                mmap_obj = getattr(self._audio_embed_table, "_mmap", None)
                if mmap_obj is not None:
                    mmap_obj.close()
                self._audio_embed_table = None
            self._depth_token_embd = None
            self._native_core = None
            self._tokenizer = None
        finally:
            if self._apple_worker is not None:
                self._apple_worker.close()
                self._apple_worker = None
            self._lock.release()


__all__ = ["BreezeRuntime"]
