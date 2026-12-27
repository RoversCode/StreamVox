"""实现 Qwen3-TTS 五层统一运行时：单进程双流流水线、LoRA 热切换与严格逆序释放。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator, Sequence

import numpy as np
from tokenizers import Tokenizer

from ...assets.model_bundle import BundleValidationResult, apple_components, validate_local_bundle
from ...assets.safetensors_io import load_safetensors
from ...assets.voice_bundle import VoiceProfile
from ...backends.core_native import NativeCoreBridge, bind_native_core_for_model, load_native_core
from ...backends.cuda import CudaStream
from ...backends.device import (
    BackendStatus,
    ExecutionPlan,
    ExecutionTarget,
    PrecisionPolicy,
    resolve_cpu_thread_plan,
    select_llama_backend,
    select_onnx_backend,
)
from ...backends.llama.lora import AdapterKey, GgufAdapterPool
from ...backends.llama.native import GGML_TYPE_F16, GGML_TYPE_F32
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory
from ...pipeline.chunking import ChunkPolicy
from ...pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ...stages.gpu_ops import GpuLinearOps
from ...stages.sampler import UnifiedSampler
from ...utils.log import logger
from ..base import RuntimeInfo
from ..text_processing import TextPreprocessConfig
from .assets import (
    Qwen3Assets,
    Qwen3CodecEncoder,
    Qwen3SpeakerEncoder,
    discover_predictor_split_heads,
)
from .predictor import Qwen3CodePredictor, build_predictor_sampling_params
from .prompt_builder import Qwen3PromptBuilder, Qwen3PromptData
from .spec import (
    LANGUAGE_MAP,
    QWEN3_TEXT_PREPROCESS_CONFIG,
    SPECIAL_TOKENS,
    Qwen3CloneModelSpec,
    Qwen3RuntimeConfig,
    load_qwen3_config,
    map_language,
    map_speaker,
    preprocess_qwen3_text,
)
from .talker import Qwen3Talker, TalkerPenaltyWindow, build_talker_sampling_params
from .vocoder import SAMPLES_PER_FRAME, Qwen3Vocoder, extract_vocoder_state_from_prompt_arrays


def _read_env_positive_int(name: str) -> int:
    """读取可选正整数环境变量；空串或非法值安全返回 0。"""
    raw = os.getenv(name, "").strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("[qwen3] 忽略非法整型环境变量 %s=%r", name, raw)
        return 0


if TYPE_CHECKING:
    from ...backends.apple.qwen_indexed import IndexedDepth
    from ...backends.apple.qwen_talker import IndexedTalker
    from ...backends.apple.qwen_lora import QwenAdapters


def _compute_compat_fingerprint(
    model_name: str,
    talker_model: LlamaModel | IndexedTalker,
    predictor_model: LlamaModel | IndexedDepth,
) -> str:
    """基于 Talker/Predictor 架构维度计算确定性底座兼容性指纹（兼容离线拆头变体）。"""
    payload = {
        "model": model_name,
        "talker": {
            "n_embd": int(talker_model.n_embd),
            "n_embd_inp": int(talker_model.n_embd_inp),
            "n_embd_out": int(talker_model.n_embd_out),
            "n_layer": int(talker_model.n_layer),
            "vocab_size": int(talker_model.vocab_size),
        },
        # 离线 *_split_heads 变体会将 Predictor vocab_size 变为 1 但保持主干维度与 LoRA 兼容。
        "predictor": {
            "n_embd": int(predictor_model.n_embd),
            "n_embd_inp": int(predictor_model.n_embd_inp),
            "n_embd_out": int(predictor_model.n_embd_out),
            "n_layer": int(predictor_model.n_layer),
        },
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


_VALID_ADAPTER_STAGES: frozenset[str] = frozenset({"talker", "predictor"})
_VALID_ADAPTER_FORMATS: frozenset[str] = frozenset({"gguf_lora", "soft_embedding"})


def _validate_adapter_mounts(mounts: Sequence[MountedAdapter]) -> None:
    """校验非零缩放适配器挂载项的逻辑阶段与载体格式，杜绝非法配置静默降级纯底模。"""
    for mount in mounts:
        if round(float(mount.scale), 4) == 0.0:
            continue
        if mount.stage_id not in _VALID_ADAPTER_STAGES:
            raise ValueError(
                f"Qwen3 不支持的适配器阶段：{mount.stage_id!r}，仅支持 {sorted(_VALID_ADAPTER_STAGES)}。"
            )
        if mount.format not in _VALID_ADAPTER_FORMATS:
            raise ValueError(
                f"Qwen3 不支持的适配器格式：{mount.format!r}（阶段 {mount.stage_id!r}），"
                f"仅支持 {sorted(_VALID_ADAPTER_FORMATS)}。"
            )


def _merge_mounts(
    voice_adapters: Sequence[MountedAdapter],
    request_adapters: Sequence[MountedAdapter],
) -> tuple[MountedAdapter, ...]:
    """合并音色默认适配器与请求级覆盖适配器（按 ``(stage_id, adapter_id, sha256)`` 去重覆盖）。"""
    merged: dict[tuple[str, str, str], MountedAdapter] = {}
    for item in voice_adapters:
        merged[(item.stage_id, item.adapter_id, item.sha256)] = item
    for item in request_adapters:
        merged[(item.stage_id, item.adapter_id, item.sha256)] = item
    return tuple(merged.values())


def _load_soft_embedding(mounts: Sequence[MountedAdapter], *, hidden_dim: int) -> np.ndarray | None:
    """从激活适配器中的 ``soft_embedding`` Safetensors 提取零开销说话人锚点向量。"""
    for mount in mounts:
        if mount.format != "soft_embedding" or round(float(mount.scale), 4) == 0.0:
            continue
        tensors, _meta = load_safetensors(mount.path, mmap=False)
        raw = tensors.get("speaker_embedding")
        if raw is None and tensors:
            raw = next(iter(tensors.values()))
        if raw is None:
            continue
        vec = np.ascontiguousarray(raw, dtype=np.float32).reshape(-1)
        if vec.size != hidden_dim:
            raise ValueError(
                f"soft_embedding {mount.path.name} 维度 {vec.size} 与 Qwen3 hidden_dim={hidden_dim} 不一致。"
            )
        scale = float(mount.scale)
        return vec if scale == 1.0 else np.ascontiguousarray(vec * scale, dtype=np.float32)
    return None


class Qwen3Runtime:
    """Qwen3-TTS 统一运行时，实现 Layer 4 ``ModelRuntime`` 协议。

    架构职责：
    1. 统一接入 Layer 1（``LlamaModel`` / ``GgufAdapterPool`` / ``OrtSessionFactory`` / ``CudaStream``）、
       Layer 2（``Qwen3Talker`` / ``Qwen3CodePredictor`` / ``Qwen3Vocoder``）与 Layer 3（``UnifiedStreamingPipeline``）；
    2. 彻底消灭跨进程 ``spawn`` Worker，主线程运行 Talker + Predictor，唯一持久 Vocoder 线程在独立
       ``CudaStream`` 上并行解码并维持 19 组状态常驻显存；
    3. 完整支持 ``talker`` 与 ``predictor`` 双阶段 GGUF LoRA 热切换、预加载与驱逐，并自动把
       ``adapter_fingerprint`` 绑定进 ``PrefixKVCache`` 主键隔离跨音色 KV；
    4. 严格按契约 §6 逆序幂等释放全部原生句柄、上下文、适配器池、模型与 CUDA 流。

    Args:
        model_dir: 本地 Qwen3 ModelBundle 根目录。
        model_spec: 目标模型规格（0.6B 或 1.7B）。
        execution_plan: 包含 ``llama`` 与 ``onnx`` 设备目标和精度策略的执行计划。
        n_ctx: 可选调用方显式请求的上下文容量。
        verify_model_sha256: 是否执行运行期资产 SHA256 完整性校验。
        fast_verify: 是否允许命中本地校验票据时跳过重复哈希。
        text_preprocess_config: 可选自定义文本预处理保留规则。
        config_path: 可选 YAML 配置文件覆盖路径。
    """

    _reference_paths: tuple[Path, Path] | None = None

    def __init__(
        self,
        *,
        model_dir: Path,
        model_spec: Qwen3CloneModelSpec,
        execution_plan: ExecutionPlan,
        n_ctx: int | None = None,
        verify_model_sha256: bool = True,
        fast_verify: bool = False,
        text_preprocess_config: TextPreprocessConfig | None = None,
        config_path: Path | None = None,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.model_spec = model_spec
        self.model_name = model_spec.model_name
        self.execution_plan = execution_plan
        self.precision = execution_plan.precision
        self.text_preprocess_config = text_preprocess_config or QWEN3_TEXT_PREPROCESS_CONFIG

        # 先声明全部可释放资源为 None，保证初始化中途失败时 shutdown() 可安全逆序清理。
        self._closed = False
        self._init_warmed = False
        # 使用非重入互斥锁严格禁止同线程与跨线程在活动流期间篡改 LoRA、重入合成或提前释放底层句柄。
        self._request_lock = threading.Lock()
        self._active_token_lock = threading.Lock()
        self._active_cancel_token: CancellationToken | None = None
        self._active_request_cancel: threading.Event | None = None
        self._active_mounts: tuple[MountedAdapter, ...] = ()
        self._loaded_talker_keys: set[AdapterKey] = set()
        self._loaded_predictor_keys: set[AdapterKey] = set()

        self.gpu_ops: GpuLinearOps | None = None
        self.native_core: NativeCoreBridge | None = None
        self.tokenizer: Tokenizer | None = None
        self.assets: Qwen3Assets | None = None
        self.prompt_builder: Qwen3PromptBuilder | None = None
        self.codec_encoder: Qwen3CodecEncoder | None = None
        self.speaker_encoder: Qwen3SpeakerEncoder | None = None
        self.talker_model: LlamaModel | IndexedTalker | None = None
        self.predictor_model: LlamaModel | IndexedDepth | None = None
        self.talker_adapter_pool: GgufAdapterPool | QwenAdapters | None = None
        self.predictor_adapter_pool: GgufAdapterPool | QwenAdapters | None = None
        self.talker: Qwen3Talker | None = None
        self.predictor: Qwen3CodePredictor | None = None
        self._cuda_stream: CudaStream | None = None
        self.vocoder: Qwen3Vocoder | None = None
        self.pipeline: UnifiedStreamingPipeline | None = None
        self._frame_worker: ThreadPoolExecutor | None = None

        try:
            validation = validate_local_bundle(
                self.model_dir,
                model=self.model_name,
                verify_model_sha256=verify_model_sha256,
                fast_verify=fast_verify,
            )
            self.config: Qwen3RuntimeConfig = load_qwen3_config(
                model_spec,
                config_path=config_path,
                requested_n_ctx=n_ctx,
            )
            self.sample_rate: int = self.config.sample_rate
            self._init_components(validation)
        except BaseException:
            self.shutdown()
            raise

    def _init_components(self, validation: BundleValidationResult) -> None:
        """按设备决议、资产、GGUF 模型/Stage、ONNX Vocoder 与流水线的顺序初始化全部组件。"""
        ckpt_dir = self.model_dir / "ckpt"
        apple = self.precision is PrecisionPolicy.APPLE_MIXED
        native = apple_components(validation, ckpt_dir, "qwen_decoder", enabled=apple)
        mode = json.loads(validation.manifest_path.read_bytes())["apple"]["mode"] if native else ""
        native_talker = mode in {"bf16-indexed-stream", "bf16-indexed-stream32"}
        llama_target = self.execution_plan.get("llama") or ExecutionTarget(family="llama", mode="auto")
        onnx_target = self.execution_plan.get("onnx") or ExecutionTarget(family="onnx", mode="auto")

        llama_res = (
            None
            if native_talker
            else select_llama_backend(
                target=llama_target,
                model_label=self.model_name,
                strict_explicit=True,
            )
        )
        onnx_res = (
            None
            if apple
            else select_onnx_backend(
                target=onnx_target,
                model_label=self.model_name,
            )
        )

        is_llama_gpu = llama_res is None or llama_res.backend != "cpu"
        llama_dev_id = 0 if llama_res is None or llama_res.gpu_index is None else int(llama_res.gpu_index)

        thread_plan = resolve_cpu_thread_plan(
            is_gpu=is_llama_gpu,
            configured_threads=self.config.llama_cpu_threads,
            configured_threads_batch=self.config.llama_cpu_threads_batch,
        )

        core_dir = ckpt_dir / self.model_spec.core_subdir
        paths = self.config.paths

        tokenizer_path = ckpt_dir / paths.tokenizer_filename
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"缺失 Qwen3 tokenizer 文件：{tokenizer_path}")
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

        ops_backend = "cuda" if llama_res and llama_res.backend == "cuda" else "cpu"
        self.gpu_ops = GpuLinearOps(
            backend=ops_backend,
            device_id=llama_dev_id,
            use_tf32=False,
        )
        talker_path = core_dir / paths.talker_filename
        predictor_path = core_dir / paths.predictor_filename
        precomputed = False
        fused = False
        indexed = False
        self._causal_prompt = None
        if native:
            indexed = native_talker or mode == "fp16-indexed-stream"
            fused = indexed or mode in {
                "fp16-mlx",
                "q8-mlx",
                "fp16-stream",
                "q8-stream",
                "fp16-stream32",
                "q8-stream32",
            }
            declared = set(validation.asset_paths)
            choices = [ext for ext in ("f16", "q8_0") if core_dir / f"qwen3_tts_talker.{ext}.gguf" in declared]
            if native_talker:
                matrices = apple_components(
                    validation, ckpt_dir, "qwen_talker", "qwen_predictor", enabled=apple
                )
                if not matrices or choices:
                    raise ValueError("Incomplete or mixed Qwen Talker formats")
                talker_path = matrices["qwen_talker"]
                predictor_path = matrices["qwen_predictor"]
                precomputed = True
            elif choices:
                dtype = choices[0]
                talker_path = core_dir / f"qwen3_tts_talker.{dtype}.gguf"
                pred_dtype = "f16" if fused else dtype
                predictor_path = core_dir / f"qwen3_tts_predictor.{pred_dtype}.gguf"
                if indexed:
                    if dtype != "f16":
                        raise ValueError("Indexed predictor requires the F16 Talker")
                    indexed_assets = apple_components(validation, ckpt_dir, "qwen_predictor", enabled=apple)
                    if not indexed_assets:
                        raise ValueError("Qwen3 原生包缺少预测器")
                    predictor_path = indexed_assets["qwen_predictor"]
                if len(choices) != 1 or predictor_path not in declared:
                    raise ValueError("Qwen3 Talker 与 Predictor 原生精度版本不符")
                precomputed = True
            elif talker_path not in declared or predictor_path not in declared:
                raise ValueError("原生包未登记 Qwen3 的两个 GGUF 主干")
        fused_predictor = predictor_path if fused and precomputed and not indexed else None
        self.assets = Qwen3Assets(
            core_dir, gpu_ops=self.gpu_ops, precomputed=precomputed, fused_predictor=fused_predictor
        )
        self.prompt_builder = Qwen3PromptBuilder(self.tokenizer, self.assets)

        encoder = apple_components(validation, ckpt_dir, "mimi_encoder", enabled=bool(native))
        codec_enc_path = encoder.get("mimi_encoder", ckpt_dir / paths.codec_encoder_filename)
        speaker = apple_components(validation, ckpt_dir, "speaker_encoder", enabled=bool(native))
        spk_enc_path = speaker.get("speaker_encoder", core_dir / paths.speaker_encoder_filename)
        if native and (codec_enc_path not in declared or spk_enc_path not in declared):
            raise ValueError("Qwen3 native checkpoint is missing a reference encoder")
        if apple:
            # 读取已有音色时不启动参考音频和说话人编码器。
            self._reference_paths = codec_enc_path, spk_enc_path
        else:
            if codec_enc_path.is_file():
                self.codec_encoder = Qwen3CodecEncoder(codec_enc_path)
            if spk_enc_path.is_file():
                self.speaker_encoder = Qwen3SpeakerEncoder(spk_enc_path, sample_rate=self.sample_rate)

        if not talker_path.is_file():
            raise FileNotFoundError(f"缺失 Qwen3 Talker 权重：{talker_path}")

        # 自动探测可选 Phase 2 纯 C-ABI 原生核心；缺失时为 None，零开销回退现有 Python/cuBLAS 路径。
        self.native_core = None if native_talker else load_native_core()

        # 先探测 *_split_heads 精简变体，兼容移除原版 30,720 词表 GGUF 的 ModelBundle v2 目录。
        split_head_assets = (
            None
            if indexed
            else discover_predictor_split_heads(
                predictor_path,
                variants=validation.variants,
                preserve_raw_q8_0=self.native_core is not None,
            )
        )
        if split_head_assets is None and not predictor_path.is_file():
            raise FileNotFoundError(f"缺失 Qwen3 Predictor 权重：{predictor_path}")
        effective_predictor_path = (
            split_head_assets.slim_gguf_path if split_head_assets is not None else predictor_path
        )

        pool_bytes = self.config.adapter_pool_mb * 1024 * 1024
        if native_talker:
            from ...backends.apple.qwen_talker import IndexedTalker as Talker

            self.talker_model = Talker(
                talker_path, self.assets.hidden_dim, max_bytes=pool_bytes, n_ctx=self.config.n_ctx
            )
            self.talker_adapter_pool = self.talker_model.adapters
        else:
            assert llama_res is not None
            self.talker_model = LlamaModel(
                talker_path,
                backend=llama_res.backend,
                device_id=llama_dev_id,
                n_gpu_layers=self.config.talker_n_gpu_layers,
            )
            self.talker_adapter_pool = GgufAdapterPool(self.talker_model, max_bytes=pool_bytes)
        if indexed:
            from ...backends.apple.qwen_indexed import IndexedDepth as Predictor

            self.predictor_model = Predictor(predictor_path, self.assets, max_bytes=pool_bytes)
            self.predictor_adapter_pool = self.predictor_model.adapters
            if not native_talker:
                self.native_core = bind_native_core_for_model(self.native_core, self.talker_model)
        else:
            assert llama_res is not None
            self.predictor_model = LlamaModel(
                effective_predictor_path,
                backend=llama_res.backend,
                device_id=llama_dev_id,
                n_gpu_layers=self.config.predictor_n_gpu_layers,
            )
            self.native_core = bind_native_core_for_model(self.native_core, self.predictor_model)
            self.predictor_adapter_pool = GgufAdapterPool(self.predictor_model, max_bytes=pool_bytes)

        strict_fp32 = self.precision == PrecisionPolicy.STRICT_FP32
        kv_type = GGML_TYPE_F32 if strict_fp32 else GGML_TYPE_F16
        flash_attn = not strict_fp32

        talker_ctx_cfg = LlamaContextConfig(
            n_ctx=self.config.n_ctx,
            n_batch=min(self.config.n_ctx, 512),
            # 统一内存中缩小 Metal 工作区，保持逻辑批大小和可用上下文不变。
            n_ubatch=min(self.config.n_ctx, 128 if apple else 512),
            n_seq_max=1,
            embeddings=True,
            flash_attn=flash_attn,
            kv_type=kv_type,
            n_threads=thread_plan.n_threads,
            n_threads_batch=thread_plan.n_threads_batch,
        )
        self.talker = Qwen3Talker(
            model_id=self.model_name,
            model=self.talker_model,
            assets=self.assets,
            context_config=talker_ctx_cfg,
            adapter_pool=self.talker_adapter_pool,
            indexed=native_talker,
            max_prefix_host_bytes=self.config.prefix_cache_host_mb * 1024 * 1024,
        )

        # Predictor 每帧仅 2-token prefill + 14 步单 token，紧凑配置 n_ctx=64, n_batch=2, n_ubatch=2。
        predictor_ctx_cfg = LlamaContextConfig(
            n_ctx=64,
            n_batch=2,
            n_ubatch=2,
            n_seq_max=1,
            embeddings=bool(split_head_assets is not None),
            flash_attn=flash_attn,
            kv_type=kv_type,
            n_threads=thread_plan.n_threads,
            n_threads_batch=thread_plan.n_threads_batch,
        )
        self.predictor = Qwen3CodePredictor(
            model=self.predictor_model,
            assets=self.assets,
            context_config=predictor_ctx_cfg,
            adapter_pool=self.predictor_adapter_pool,
            split_head_assets=split_head_assets,
            gpu_ops=self.gpu_ops,
            native_core=self.native_core,
            fused_predictor=fused_predictor,
            indexed=indexed,
        )

        raw_decoder_path = native.get("qwen_decoder", ckpt_dir / paths.decoder_filename)
        if not raw_decoder_path.is_file():
            raise FileNotFoundError(f"缺失 Qwen3 Decoder 权重：{raw_decoder_path}")
        decoder_path = raw_decoder_path
        vocoder_cfg = None
        if onnx_res is not None:
            onnx_dev_id = 0 if onnx_res.device_index is None else int(onnx_res.device_index)
            decoder_path = OrtSessionFactory.select_variant_path(
                raw_decoder_path,
                backend=onnx_res.backend,
                precision=self.precision,
            )

            if onnx_res.backend == "cuda":
                self._cuda_stream = CudaStream(device_id=onnx_dev_id)

            decoder_intra_threads = _read_env_positive_int("STREAMVOX_DECODER_ORT_INTRA_THREADS")
            decoder_inter_threads = _read_env_positive_int("STREAMVOX_DECODER_ORT_INTER_THREADS") or 1
            vocoder_cfg = OrtSessionConfig(
                backend=onnx_res.backend,
                device_id=onnx_dev_id,
                intra_op_threads=decoder_intra_threads,
                inter_op_threads=decoder_inter_threads,
                allow_spinning=False,
                deterministic_compute=strict_fp32,
                use_tf32=False,
                enable_cuda_graph=False,
            )
        self.vocoder = Qwen3Vocoder(
            decoder_path,
            vocoder_cfg,
            cuda_stream=self._cuda_stream,
            sample_rate=self.sample_rate,
            chunk_size=self.config.chunk_size,
            use_mlx=apple,
            causal=mode.endswith(("-stream", "-stream32")),
            full_decoder=mode.endswith("-stream32"),
        )
        if apple and native_talker and self.vocoder.causal:
            # 所有帧在同一线程推进。先放行首包，再将下一帧与当前包的声码器计算重叠。
            self._frame_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="streamvox-qwen3-frames")
        # 同卡 CUDA 上解码与图捕获需要错开。逐包收取结果，避免已解码的第二包
        # 被后续一整块的帧生成阻塞。其他设备仍可使用双缓冲。
        shared_cuda = (
            llama_res is not None
            and llama_res.backend == "cuda"
            and vocoder_cfg is not None
            and vocoder_cfg.backend in {"cuda", "tensorrt"}
            and llama_dev_id == vocoder_cfg.device_id
        )
        self.pipeline = UnifiedStreamingPipeline(
            self.vocoder,
            max_inflight_chunks=1 if apple or shared_cuda else 2,
            thread_name_prefix="streamvox-qwen3-vocoder",
            frame_executor=self._frame_worker,
            prefetch_first_chunk=False,
        )

        onnx_sessions: dict[str, tuple[str, ...]] = {} if apple else {"decoder": self.vocoder.providers}
        if self.codec_encoder is not None:
            onnx_sessions["codec_encoder"] = self.codec_encoder.providers
        if self.speaker_encoder is not None:
            onnx_sessions["speaker_encoder"] = self.speaker_encoder.providers

        self.backend_status = BackendStatus(
            llama_backend=None if llama_res is None else llama_res.backend,
            llama_device_id=None if llama_res is None else llama_res.gpu_index,
            onnx_backend=None if onnx_res is None else onnx_res.backend,
            onnx_device_id=None if onnx_res is None else onnx_res.device_index,
            onnx_sessions=onnx_sessions,
            mlx_stages=(("talker",) if native_talker else ())
            + (("predictor", "codec_decoder") if fused else (("codec_decoder",) if apple else ()))
            + (("codec_encoder",) if encoder else ())
            + (("speaker_encoder",) if speaker else ()),
        )

        compat_fp = validation.compat_fingerprint or _compute_compat_fingerprint(
            self.model_name, self.talker_model, self.predictor_model
        )
        self.runtime_info = RuntimeInfo(
            model=self.model_name,
            family=self.model_spec.family_name,
            bundle_loaded=True,
            asset_count=len(validation.asset_paths),
            compat_fingerprint=compat_fp,
            metadata={
                "size_label": self.model_spec.size_label,
                "precision": self.precision.value,
                "n_ctx": str(self.config.n_ctx),
                "chunk_size": str(self.config.chunk_size),
                "mlx_stages": ",".join(self.backend_status.mlx_stages),
                "predictor_mode": "mlx_indexed_bf16"
                if native_talker
                else "mlx_indexed_f16"
                if indexed
                else "mlx_f16"
                if fused
                else ("split_heads" if self.predictor.using_split_heads else "slice_2048"),
                "native_core": str(self.native_core is not None).lower(),
                "fast_verified": str(validation.fast_verified).lower(),
            },
        )
        logger.info(
            "[qwen3] 运行时初始化完成：model=%s llama=%s onnx=%s predictor=%s n_ctx=%s",
            self.model_name,
            self.backend_status.llama_backend,
            self.backend_status.onnx_backend,
            self.runtime_info.metadata["predictor_mode"],
            self.config.n_ctx,
        )

    def _require_open(self) -> None:
        """卫语句校验运行时未关闭。"""
        if self._closed:
            raise RuntimeError("Qwen3Runtime 已经关闭。")

    def _acquire_request_lock(self, action: str) -> None:
        """非阻塞获取请求级非重入锁，活动流期间立即拒绝并发调用防死锁与跨请求污染。"""
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError(f"Qwen3Runtime 当前仍有活动流式请求，拒绝并发执行 {action}。")

    def warmup_for_init(self) -> None:
        """执行全链路最小合法初始化预热（Vocoder 线程 + 编码器 + Talker/Predictor 单帧）；失败时自动清理。"""
        self._acquire_request_lock("warmup_for_init")
        failed = False
        try:
            self._require_open()
            if self._init_warmed:
                return
            assert self.pipeline is not None
            assert self.assets is not None
            assert self.prompt_builder is not None
            assert self.talker is not None
            assert self.predictor is not None

            try:
                self.pipeline.warmup_vocoder()
                silence = np.zeros((self.sample_rate,), dtype=np.float32)

                if self.codec_encoder is not None:
                    prompt_codes = self.codec_encoder.encode(silence)
                    if prompt_codes.size == 0 or prompt_codes.ndim != 2:
                        raise RuntimeError("Qwen3 CodecEncoder 预热输出为空码本。")
                else:
                    prompt_codes = np.zeros((1, self.assets.num_codebooks), dtype=np.int64)

                if self.speaker_encoder is not None:
                    speaker_embedding = self.speaker_encoder.encode(silence)
                else:
                    speaker_embedding = np.zeros((self.assets.hidden_dim,), dtype=np.float32)

                self.pipeline.prewarm_vocoder(prompt_codes, initial_state=None, is_final=True)

                prompt_data = self.prompt_builder.build_prompt(
                    text="a",
                    lang_id=LANGUAGE_MAP["english"],
                    spk_emb=speaker_embedding,
                    icl=False,
                    stream=True,
                )
                try:
                    _logits, master_hidden, _hit = self.talker.prefill(prompt_data, seq_id=0)
                    code_0 = int(prompt_codes[0, 0]) if prompt_codes.size > 0 else 0
                    warmup_sampler = UnifiedSampler(seed=0, native_core=getattr(self, "native_core", None))
                    self.predictor.predict_frame(
                        master_hidden,
                        code_0,
                        sampler=warmup_sampler,
                        sampling_params=build_predictor_sampling_params(do_sample=False, temperature=0.0),
                    )
                finally:
                    self.talker.reset_all()
                    self.predictor.reset_frame()

                self._init_warmed = True
                logger.info("[qwen3] 初始化预热完成：%s", self.model_name)
            except BaseException:
                failed = True
                self._shutdown_locked()
                raise
        finally:
            if not failed or self._request_lock.locked():
                self._request_lock.release()

    def _mount_adapters_locked(self, mounts: Sequence[MountedAdapter]) -> None:
        """在已持有 ``_request_lock`` 的前提下校验并热切换双阶段 GGUF LoRA 适配器。"""
        assert self.talker is not None and self.predictor is not None
        normalized = tuple(mounts)
        _validate_adapter_mounts(normalized)
        self._record_adapter_keys(normalized)
        self.talker.mount_adapters(normalized)
        self.predictor.mount_adapters(normalized)
        self._active_mounts = normalized

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 ``talker`` 与 ``predictor`` 阶段的动态 GGUF LoRA 适配器组合，底座零重载。

        Args:
            mounts: 需要生效的跨阶段适配器列表；空序列表示卸载全部动态 LoRA 回归纯底座。
        """
        self._acquire_request_lock("mount_adapters")
        try:
            self._require_open()
            self._mount_adapters_locked(mounts)
        finally:
            self._request_lock.release()

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """提前将指定 GGUF LoRA 载入对应阶段的 LRU 句柄池，消除首次热切 IO 抖动。

        Args:
            mounts: 待预热的适配器挂载序列。
        """
        self._acquire_request_lock("preload_adapters")
        try:
            self._require_open()
            _validate_adapter_mounts(mounts)
            assert self.talker_adapter_pool is not None and self.predictor_adapter_pool is not None
            for mount in mounts:
                if mount.format != "gguf_lora":
                    continue
                key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
                if mount.stage_id == "talker":
                    self.talker_adapter_pool.get_or_load(key, mount.path)
                    self._loaded_talker_keys.add(key)
                elif mount.stage_id == "predictor":
                    self.predictor_adapter_pool.get_or_load(key, mount.path)
                    self._loaded_predictor_keys.add(key)
        finally:
            self._request_lock.release()

    def evict_adapter(self, voice_id: str) -> None:
        """驱逐指定音色关联的 LoRA 句柄（若当前处于挂载态则先安全解绑，防释放悬垂指针）。

        Args:
            voice_id: 音色唯一标识，会匹配 ``adapter_id == voice_id`` 或 ``"{voice_id}:*"`` 前缀。
        """
        self._acquire_request_lock("evict_adapter")
        try:
            self._require_open()
            assert self.talker_adapter_pool is not None and self.predictor_adapter_pool is not None

            def _matches(adapter_id: str) -> bool:
                return adapter_id == voice_id or adapter_id.startswith(f"{voice_id}:")

            if any(_matches(mount.adapter_id) for mount in self._active_mounts):
                remaining = tuple(mount for mount in self._active_mounts if not _matches(mount.adapter_id))
                self._mount_adapters_locked(remaining)

            for key in [item for item in self._loaded_talker_keys if _matches(item.adapter_id)]:
                self.talker_adapter_pool.evict(key)
                self._loaded_talker_keys.discard(key)

            for key in [item for item in self._loaded_predictor_keys if _matches(item.adapter_id)]:
                self.predictor_adapter_pool.evict(key)
                self._loaded_predictor_keys.discard(key)
        finally:
            self._request_lock.release()

    def _record_adapter_keys(self, mounts: Sequence[MountedAdapter]) -> None:
        """记录经挂载进入池内的 GGUF LoRA 键，供 ``evict_adapter`` 精准驱逐。"""
        for mount in mounts:
            if mount.format != "gguf_lora":
                continue
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            if mount.stage_id == "talker":
                self._loaded_talker_keys.add(key)
            elif mount.stage_id == "predictor":
                self._loaded_predictor_keys.add(key)

    def extract_voice_features(
        self,
        wav: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """在非阻塞请求锁保护下原子完成参考音频编码与声码器热态预热。

        业务意图：
        将 ``codec_encoder``、``speaker_encoder`` 与 ``pipeline.prewarm_vocoder`` 统一收口到
        ``_request_lock`` 内，避免活动流期间空耗编码算力、多线程竞争 ONNX 会话或与并发 ``shutdown()`` 竞态。

        Args:
            wav: 已重采样至 ``sample_rate`` 的单声道 ``float32`` 参考音频波形。

        Returns:
            ``(prompt_codes, speaker_embedding, vocoder_state_snapshot)`` 三元组。

        Raises:
            RuntimeError: 运行时已关闭、仍有活动流式请求或缺少编码器资产时抛出。
        """
        self._acquire_request_lock("extract_voice_features")
        try:
            self._require_open()
            assert self.pipeline is not None
            if self._reference_paths is not None:
                # 逐个释放临时会话，复制少量特征，避免输出张量继续持有整个 ORT 工作区。
                codec_path, speaker_path = self._reference_paths
                if codec_path.name == "mimi_encoder.mlx.json":
                    from ...backends.apple.mimi import encode_reference

                    prompt_codes = encode_reference(codec_path,wav)
                else:
                    with closing(Qwen3CodecEncoder(codec_path)) as codec:
                        prompt_codes = codec.encode(wav).copy()
                if speaker_path.name == "speaker_encoder.mlx.json":
                    from ...backends.apple.speaker import embed

                    speaker_embedding = embed(speaker_path, wav)
                else:
                    with closing(Qwen3SpeakerEncoder(speaker_path, sample_rate=self.sample_rate)) as speaker:
                        speaker_embedding = speaker.encode(wav).copy()
            else:
                if self.codec_encoder is None or self.speaker_encoder is None:
                    raise RuntimeError("Qwen3 create_voice 需要同时加载 CodecEncoder 与 SpeakerEncoder。")
                prompt_codes = self.codec_encoder.encode(wav)
                speaker_embedding = self.speaker_encoder.encode(wav)
            _audio, state_snapshot = self.pipeline.prewarm_vocoder(
                np.asarray(prompt_codes, dtype=np.int64),
                initial_state=None,
                is_final=True,
            )
            return prompt_codes, speaker_embedding, state_snapshot
        finally:
            self._request_lock.release()

    def prewarm_vocoder_state(self, prompt_codes: np.ndarray) -> dict[str, np.ndarray]:
        """在唯一持久 Vocoder 线程上使用参考码本预热声码器并返回可序列化状态快照。

        Args:
            prompt_codes: 参考音频码本矩阵 ``[T, 16]``。

        Returns:
            包含 19 组状态数组与 ``skip_samples`` 的主机字典。
        """
        self._acquire_request_lock("prewarm_vocoder_state")
        try:
            self._require_open()
            assert self.pipeline is not None
            _audio, state_snapshot = self.pipeline.prewarm_vocoder(
                np.asarray(prompt_codes, dtype=np.int64),
                initial_state=None,
                is_final=True,
            )
            return state_snapshot
        finally:
            self._request_lock.release()

    def _reference_state_locked(self, voice: VoiceProfile) -> dict[str, np.ndarray] | None:
        """旧音色从参考码本恢复因果解码历史。最多缓存一个参考，不改写音色文件。"""
        state = extract_vocoder_state_from_prompt_arrays(voice.prompt_arrays)
        if self.precision is not PrecisionPolicy.APPLE_MIXED or not getattr(self.vocoder, "causal", False):
            return state
        prompt = voice.prompt_arrays.get("prompt_codes")
        if (state and "apple_frame_position" in state) or prompt is None or not np.asarray(prompt).size:
            self._causal_prompt = None
            return state
        codes = np.ascontiguousarray(prompt, dtype=np.int64)
        key = hashlib.sha256(memoryview(codes).cast("B")).digest()
        if self._causal_prompt is None or self._causal_prompt[0] != key:
            assert self.pipeline is not None
            _, state = self.pipeline.prewarm_vocoder(codes, initial_state=None, is_final=True)
            self._causal_prompt = (key, state)
        return self._causal_prompt[1]

    def prepare_reference(self, voice: VoiceProfile) -> None:
        """预加载旧版音色的解码状态，避免第一次合成阻塞在参考音解码上。"""
        self._acquire_request_lock("prepare_reference")
        try:
            self._require_open()
            self._reference_state_locked(voice)
        finally:
            self._request_lock.release()

    def synthesize_stream(
        self,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        options: dict[str, Any] | None = None,
    ) -> Iterator[np.ndarray]:
        """执行完整流式文本到语音合成：文本分段、LoRA 挂载、前缀缓存复用与双流异步声码器解码。

        Args:
            text: 待合成原始文本。
            voice: L1 克隆、L2 纯 LoRA 或混合音色资产对象。
            adapters: 可选请求级动态适配器覆盖列表。
            telemetry: 可选结构化埋点容器，将在流结束时原位回填统计指标。
            options: 经 ``normalize_synthesize_kwargs`` 归一化后的模型参数字典。

        Yields:
            非空连续 1D ``float32`` PCM 音频块。
        """
        opts = options or {}
        # 对非可空覆盖参数统一做显式 None 兜底，防止绕过归一化或透传 None 导致强转异常与语义漂移。
        language = "auto" if opts.get("language") is None else str(opts["language"])
        icl = False if opts.get("icl") is None else bool(opts["icl"])
        stream_mode = True if opts.get("stream") is None else bool(opts["stream"])
        remove_meaningless = (
            False if opts.get("remove_meaningless_chars") is None else bool(opts["remove_meaningless_chars"])
        )
        max_length = self.config.max_length if opts.get("max_length") is None else int(opts["max_length"])
        min_length = self.config.min_length if opts.get("min_length") is None else int(opts["min_length"])
        first_chunk_frames = opts.get("first_chunk_frames")

        if (
            voice.kind in {"lora", "hybrid"}
            and voice.base_compat_fingerprint
            and voice.base_compat_fingerprint != self.runtime_info.compat_fingerprint
        ):
            raise ValueError(
                f"音色底座兼容性指纹不匹配：期望 {self.runtime_info.compat_fingerprint!r}，"
                f"实际 {voice.base_compat_fingerprint!r}。"
            )

        effective_mounts = _merge_mounts(voice.adapters, adapters)
        prompt_codes = voice.prompt_arrays.get("prompt_codes")
        prompt_text = voice.prompt_meta.get("prompt_text") if isinstance(voice.prompt_meta, dict) else None
        if prompt_text is not None and not isinstance(prompt_text, str):
            prompt_text = str(prompt_text)

        if icl and (prompt_codes is None or np.asarray(prompt_codes).size == 0):
            raise ValueError("启用 icl=True 需要音色资产提供非空 prompt_codes。")

        apple = self.precision is PrecisionPolicy.APPLE_MIXED
        causal = apple and getattr(self.vocoder, "causal", False)
        short_opening = causal and first_chunk_frames is None
        if short_opening:
            first_chunk_frames = 2
        if apple and first_chunk_frames is None:
            # 4 帧为预读区，另积累 3 帧用于首包播放。
            first_chunk_frames = 7
        chunk_policy = ChunkPolicy(
            steady_frames=4 if apple else self.config.chunk_size,
            second_chunk_frames=2 if causal else None,
            # 开头约一秒连续交付 160 ms，避免刚起播就等待第一个 320 ms 长包。
            second_chunk_count=5 if short_opening else 1,
            first_chunk_frames=None if first_chunk_frames is None else int(first_chunk_frames),
        )
        if causal and telemetry is not None and chunk_policy.second_chunk_frames is not None:
            ms = 1000.0 * SAMPLES_PER_FRAME / self.sample_rate
            telemetry.packet_schedule_ms = (
                (chunk_policy.first_trigger_frames * ms,)
                + (chunk_policy.second_chunk_frames * ms,) * chunk_policy.second_chunk_count
                + (chunk_policy.steady_frames * ms,)
            )

        # 非阻塞占用非重入请求锁，覆盖文本分词与多段生成全生命周期，防止关机竞态、并发重入与中途篡改 LoRA。
        self._acquire_request_lock("synthesize_stream")
        req_start = time.perf_counter()
        request_cancelled = threading.Event()
        first_chunk_recorded = False
        total_prefill_ms = 0.0
        total_ar_ms = 0.0
        total_vocoder_ms = 0.0
        total_frames = 0
        total_chunks = 0
        total_audio_seconds = 0.0
        any_prefix_hit = False

        try:
            self._require_open()
            assert self.assets is not None
            assert self.prompt_builder is not None
            assert self.pipeline is not None

            with self._active_token_lock:
                self._active_request_cancel = request_cancelled
                self._active_cancel_token = None

            processed = preprocess_qwen3_text(
                text,
                language=language,
                max_length=max_length,
                min_length=min_length,
                tokenizer=self.tokenizer,
                config=self.text_preprocess_config,
                remove_meaningless_chars=remove_meaningless,
            )
            if not processed.segments:
                raise ValueError("文本预处理后未产出可合成的分段。")

            lang_id = map_language(language) or map_language(processed.language) or LANGUAGE_MAP["chinese"]
            self._mount_adapters_locked(effective_mounts)
            spk_emb, spk_id = self._resolve_speaker_anchor(voice, effective_mounts)

            initial_vocoder_state = self._reference_state_locked(voice)

            for segment in processed.segments:
                if request_cancelled.is_set():
                    break
                prompt_data = self.prompt_builder.build_prompt(
                    text=segment,
                    lang_id=lang_id,
                    spk_emb=spk_emb,
                    spk_id=spk_id,
                    ref_text=prompt_text,
                    codes=prompt_codes,
                    icl=icl,
                    stream=stream_mode,
                )
                seg_telemetry = StreamTelemetry()
                seg_prefill_box = [0.0, False]

                def _make_producer(
                    cancel_token: CancellationToken,
                    pdata: Qwen3PromptData = prompt_data,
                    prefill_box: list[Any] = seg_prefill_box,
                ) -> Iterator[np.ndarray]:
                    with self._active_token_lock:
                        self._active_cancel_token = cancel_token
                        if request_cancelled.is_set():
                            cancel_token.cancel()
                    return self._produce_segment_frames(
                        prompt_data=pdata,
                        cancel_token=cancel_token,
                        options=opts,
                        prefill_box=prefill_box,
                    )

                seg_start = req_start if not first_chunk_recorded else time.perf_counter()
                try:
                    for audio_chunk in self.pipeline.run_stream(
                        frame_producer=_make_producer,
                        chunk_policy=chunk_policy,
                        initial_vocoder_state=initial_vocoder_state,
                        telemetry=seg_telemetry,
                        emit_empty_final_flush=apple,
                        stream_started_at=seg_start,
                    ):
                        if not first_chunk_recorded and telemetry is not None:
                            telemetry.first_chunk_ms = seg_telemetry.first_chunk_ms
                            telemetry.prefill_ms = total_prefill_ms + float(seg_prefill_box[0])
                            telemetry.prefix_cache_hit = any_prefix_hit or bool(seg_prefill_box[1])
                        first_chunk_recorded = True
                        yield audio_chunk
                finally:
                    with self._active_token_lock:
                        self._active_cancel_token = None
                    total_prefill_ms += float(seg_prefill_box[0])
                    any_prefix_hit = any_prefix_hit or bool(seg_prefill_box[1])
                    total_ar_ms += seg_telemetry.ar_ms
                    total_vocoder_ms += seg_telemetry.vocoder_ms
                    total_frames += seg_telemetry.frames_generated
                    total_chunks += seg_telemetry.chunks_emitted
                    total_audio_seconds += seg_telemetry.audio_seconds
        finally:
            with self._active_token_lock:
                self._active_cancel_token = None
                self._active_request_cancel = None
            if telemetry is not None:
                telemetry.prefill_ms = total_prefill_ms
                telemetry.total_ms = (time.perf_counter() - req_start) * 1000.0
                telemetry.ar_ms = total_ar_ms
                telemetry.vocoder_ms = total_vocoder_ms
                telemetry.frames_generated = total_frames
                telemetry.chunks_emitted = total_chunks
                telemetry.audio_seconds = total_audio_seconds
                telemetry.prefix_cache_hit = any_prefix_hit
                telemetry.active_adapters = tuple(
                    m.adapter_id for m in effective_mounts if round(float(m.scale), 4) != 0.0
                )
            self._request_lock.release()

    def _resolve_speaker_anchor(
        self,
        voice: VoiceProfile,
        mounts: Sequence[MountedAdapter],
    ) -> tuple[np.ndarray | None, int | None]:
        """按优先级解析说话人锚点：VoiceProfile ``speaker_embedding`` -> ``soft_embedding`` -> ``trigger_slot`` -> 无锚点。"""
        assert self.assets is not None
        spk_arr = voice.prompt_arrays.get("speaker_embedding")
        if spk_arr is not None:
            return np.ascontiguousarray(spk_arr, dtype=np.float32), None

        soft_emb = _load_soft_embedding(mounts, hidden_dim=self.assets.hidden_dim)
        if soft_emb is not None:
            return soft_emb, None

        if voice.trigger_slot:
            spk_id = map_speaker(voice.trigger_slot)
            if spk_id is not None:
                return None, spk_id

        return None, None

    def _produce_segment_frames(
        self,
        *,
        prompt_data: Qwen3PromptData,
        cancel_token: CancellationToken,
        options: dict[str, Any],
        prefill_box: list[Any],
    ) -> Iterator[np.ndarray]:
        """单段文本的自回归帧生产循环：Talker + Code Predictor 逐帧生成 ``[16]`` 码本。"""
        assert self.talker is not None and self.predictor is not None
        sc = self.config.sample_config
        max_ctx_steps = self.talker.n_ctx - prompt_data.total_prompt_tokens - 1

        # 采样与生成上限参数统一对 None 回落默认配置；seed 与 sub_seed 保留显式 None 表示关闭固定种子。
        talker_params = build_talker_sampling_params(
            temperature=sc.temperature if options.get("temperature") is None else float(options["temperature"]),
            top_p=sc.top_p if options.get("top_p") is None else float(options["top_p"]),
            top_k=sc.top_k if options.get("top_k") is None else int(options["top_k"]),
            min_p=sc.min_p if options.get("min_p") is None else float(options["min_p"]),
            repeat_penalty=(
                sc.repeat_penalty if options.get("repeat_penalty") is None else float(options["repeat_penalty"])
            ),
        )
        pred_params = build_predictor_sampling_params(
            temperature=(
                sc.sub_temperature if options.get("sub_temperature") is None else float(options["sub_temperature"])
            ),
            top_p=sc.sub_top_p if options.get("sub_top_p") is None else float(options["sub_top_p"]),
            top_k=sc.sub_top_k if options.get("sub_top_k") is None else int(options["sub_top_k"]),
        )
        penalty_last_n = (
            sc.penalty_last_n if options.get("penalty_last_n") is None else int(options["penalty_last_n"])
        )
        seed = options.get("seed", sc.seed)
        sub_seed = options.get("sub_seed", sc.sub_seed)
        raw_max_steps = options.get("max_new_tokens")
        max_steps = max_ctx_steps if raw_max_steps is None else int(raw_max_steps)
        max_steps = max(0, min(max_steps, max_ctx_steps))

        native_core = getattr(self, "native_core", None)
        talker_sampler = UnifiedSampler(seed=None if seed is None else int(seed), native_core=native_core)
        predictor_sampler = UnifiedSampler(seed=None if sub_seed is None else int(sub_seed), native_core=native_core)
        penalty_window = TalkerPenaltyWindow(penalty_last_n)

        t_prefill0 = time.perf_counter()
        logits, master_hidden, cache_hit = self.talker.prefill(prompt_data, seq_id=0)
        prefill_box[0] = (time.perf_counter() - t_prefill0) * 1000.0
        prefill_box[1] = cache_hit

        eos_token = SPECIAL_TOKENS["EOS"]
        succeeded = False
        try:
            for _step in range(max_steps):
                if cancel_token.is_cancelled:
                    break
                code_0 = talker_sampler.sample(
                    logits,
                    talker_params,
                    history_set=penalty_window.history_set,
                )
                penalty_window.record(code_0)
                if code_0 == eos_token:
                    succeeded = True
                    break

                frame_codes, summed_embed = self.predictor.predict_frame(
                    master_hidden,
                    code_0,
                    sampler=predictor_sampler,
                    sampling_params=pred_params,
                )
                yield frame_codes

                if cancel_token.is_cancelled:
                    break
                if _step + 1 >= max_steps:
                    succeeded = True
                    break
                logits, master_hidden = self.talker.decode_step(summed_embed, seq_id=0)
            else:
                succeeded = not cancel_token.is_cancelled
        finally:
            self.talker.finish_request(succeeded=succeeded, seq_id=0)

    def _shutdown_locked(self) -> None:
        """在已持有 ``_request_lock`` 的前提下按契约 §6 严格逆序释放全部资源。"""
        if self._closed:
            return
        # 先关闭流水线（若流水线仍被占用则直接上抛，不置 _closed 也不释放任何原生句柄，杜绝 use-after-free）。
        if self.pipeline is not None:
            self.pipeline.close()
            self.pipeline = None
            self.vocoder = None
        if getattr(self, "_frame_worker", None) is not None:
            self._frame_worker.shutdown(wait=True)
            self._frame_worker = None

        self._closed = True
        self._active_mounts = ()
        self._loaded_talker_keys.clear()
        self._causal_prompt = None
        self._loaded_predictor_keys.clear()

        # 严格逆序释放顺序：剩余 vocoder -> Stage(含上下文与PrefixCache) -> LoRA池 -> Model -> 辅助资源(含 memmap) -> CudaStream。
        release_steps = (
            ("vocoder", self.vocoder),
            ("talker", self.talker),
            ("predictor", self.predictor),
            ("talker_adapter_pool", self.talker_adapter_pool),
            ("predictor_adapter_pool", self.predictor_adapter_pool),
            ("talker_model", self.talker_model),
            ("predictor_model", self.predictor_model),
            ("codec_encoder", self.codec_encoder),
            ("speaker_encoder", self.speaker_encoder),
            ("assets", self.assets),
            ("gpu_ops", self.gpu_ops),
            ("cuda_stream", self._cuda_stream),
        )
        self.vocoder = None
        self.talker = None
        self.predictor = None
        self.talker_adapter_pool = None
        self.predictor_adapter_pool = None
        self.talker_model = None
        self.predictor_model = None
        self.codec_encoder = None
        self.speaker_encoder = None
        self.gpu_ops = None
        self.native_core = None
        self._cuda_stream = None
        self.prompt_builder = None
        self.assets = None
        self.tokenizer = None

        for name, resource in release_steps:
            if resource is None:
                continue
            try:
                if hasattr(resource, "clear") and name.endswith("_pool"):
                    resource.clear()  # type: ignore[union-attr]
                elif hasattr(resource, "close"):
                    resource.close()  # type: ignore[union-attr]
            except Exception as exc:
                logger.warning("[qwen3] 释放资源 %s 时出现异常：%s", name, exc)

    def shutdown(self) -> None:
        """严格按契约 §6 逆序幂等释放流水线、阶段、适配器池、模型、编码器与 CUDA 流。

        若当前仍有未关闭的活动流式请求，先向其发出请求级与段级双重取消信号并立即抛出 ``RuntimeError``，
        不置 ``_closed`` 也不释放任何原生句柄，杜绝跨线程/同线程 use-after-free。
        """
        if self._closed:
            return
        with self._active_token_lock:
            if self._active_request_cancel is not None:
                self._active_request_cancel.set()
            if self._active_cancel_token is not None:
                self._active_cancel_token.cancel()
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("Qwen3Runtime 当前仍有活动流式请求，请先关闭音频生成器再调用 shutdown()。")
        try:
            self._shutdown_locked()
        finally:
            self._request_lock.release()


__all__ = [
    "Qwen3Runtime",
]
