"""S2-Pro (4B) 五层统一运行时：Slow/Fast AR、双层 L1/L2 前缀缓存、LoRA 热切与双流声码器。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading
import time
from typing import Iterator, Sequence

import numpy as np

from ...assets.model_bundle import apple_components, validate_local_bundle
from ...assets.safetensors_io import load_safetensors
from ...assets.voice_bundle import VoiceProfile
from ...backends.core_native import NativeCoreBridge, bind_native_core_for_model, load_native_core
from ...backends.cuda import CudaStream
from ...backends.device import (
    BackendStatus,
    ExecutionPlan,
    PrecisionPolicy,
    select_llama_backend,
    select_onnx_backend,
)
from ...backends.llama.lora import AdapterKey, GgufAdapterPool
from ...backends.llama.native import GGML_TYPE_F16, GGML_TYPE_F32
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...pipeline.chunking import ChunkPolicy
from ...pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline
from ...pipeline.telemetry import StreamTelemetry
from ...stages.autoregressive import AutoregressiveStage, PositionLayout, SubsetHeadProjector
from ...stages.base import MountedAdapter
from ...stages.depth_predictor import DepthLoopSpec, DepthPredictorStage
from ...stages.sampler import SamplingParams, UnifiedSampler
from ...utils.log import logger
from ..base import RuntimeInfo, RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .assets import S2ProAssets, SlowSubsetHeadVariant, discover_slow_subset_head
from .prompt_builder import (
    IM_END_TOKEN,
    S2_PRO_TEXT_PREPROCESS_CONFIG,
    build_role_prefix_prompt,
    build_system_prefix_prompt,
    build_text_values,
    build_turn_prompt,
    preprocess_text,
)
from .spec import (
    CONFIG_DIR,
    S2ProConfig,
    S2ProModelSpec,
    S2_PRO_4B_GGUF_SPEC,
    S2_PRO_CONTEXT_RESET_MARGIN,
    clamp_n_ctx,
    load_s2_pro_config,
)
from .tokenizer import InferenceTokenizer
from .vocoder import (
    DECODER_TAIL_CODES_KEY,
    S2ProCodecEncoder,
    S2ProStreamingVocoder,
    load_codec_meta,
)

# S2-Pro 支持热挂载的 GGUF LoRA 逻辑阶段白名单。
SUPPORTED_ADAPTER_STAGES: tuple[str, ...] = ("slow", "fast")

# 声码器预热状态在 VoiceProfile.prompt_arrays 中的统一键前缀。
DECODER_STATE_ARRAY_PREFIX = "decoder_state__"


def compute_prompt_fingerprint(prompt_text: Sequence[str], prompt_codes: np.ndarray) -> str:
    """计算 L1 参考文本与声学码本的稳定 SHA256 指纹，供 L2 PrefixKVCache 索引。

    Args:
        prompt_text: 规范化后的参考文本序列。
        prompt_codes: 形状为 ``(num_codebooks, T)`` 的参考声学码本矩阵。

    Returns:
        64 位小写十六进制 SHA256 字符串。
    """
    codes = np.ascontiguousarray(prompt_codes, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(json.dumps(list(prompt_text), ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    digest.update(str(tuple(codes.shape)).encode("ascii"))
    digest.update(codes.tobytes(order="C"))
    return digest.hexdigest()


class S2ProRuntime:
    """S2-Pro (4B) 统一模型运行时，实现 Layer 4 ``ModelRuntime`` 协议。

    架构亮点：
    1. **双 AR 止血**：接入统一 ``backends/llama``（最优 CPU ISA、``ReusableBatch``、
       ``llama_memory_clear(mem, False)``、Slow ``n_batch=2048``、Fast 关闭误开的 ``embeddings=True``
       并在非 ``STRICT_FP32`` 档合并 2-token prefill）；
    2. **Slow 4,097 专属头**：自动发现 ``*_subset_head`` 变体；存量包自动按最小紧凑区间切片
       4,129 logits 并以 ``UnifiedSampler.sample_with_ras`` 复用已排序 top-k；
    3. **同进程双流流水线**：彻底消灭 ``spawn`` Worker；``CodecEncoder`` 强制确定性、
       ``CodecDecoder`` 按精度策略拆分确定性并在 CUDA 下启用 24 状态 GPU 双槽乒乓；
    4. **L1/L2 解耦与 LoRA 热切**：L1 ``VoiceProfile`` 不绑定 Slow KV；L2 ``PrefixKVCache``
       按 ``adapter_fingerprint`` 强隔离，同角色直接 VRAM ``seq_rm``（<0.05ms），支持 ``slow`` +
       可选 ``fast`` 复数 LoRA 及免参考音频纯 LoRA 音色合成。

    Args:
        request: 引擎构造的统一 ``RuntimeRequest``。
        model_spec: 可选模型规格覆盖，默认 ``S2_PRO_4B_GGUF_SPEC``。
    """

    _apple_worker = None

    def __init__(
        self,
        request: RuntimeRequest,
        *,
        model_spec: S2ProModelSpec | None = None,
    ) -> None:
        started_at = time.perf_counter()
        self.model_spec = model_spec or S2_PRO_4B_GGUF_SPEC
        self.model_name = self.model_spec.model_name
        self.bundle_root = Path(request.model_dir).expanduser().resolve()
        self.ckpt_root = self.bundle_root / "ckpt"
        self.execution_plan: ExecutionPlan = request.execution_plan
        self.precision: PrecisionPolicy = self.execution_plan.precision
        self.text_preprocess_config: TextPreprocessConfig = (
            request.text_preprocess_config or S2_PRO_TEXT_PREPROCESS_CONFIG
        )

        self.config: S2ProConfig = load_s2_pro_config(CONFIG_DIR / self.model_spec.config_filename)
        self.config.n_ctx = clamp_n_ctx(
            self.config,
            request.n_ctx if request.n_ctx is not None else self.config.n_ctx,
        )

        self._request_lock = threading.Lock()
        self._active_token_lock = threading.Lock()
        self._active_cancel_token: CancellationToken | None = None
        self._active_shutdown_flag: threading.Event | None = None
        self._closed = False
        self._init_warmed = False
        self._active_adapters: tuple[MountedAdapter, ...] = ()
        self._known_adapter_keys: dict[str, set[AdapterKey]] = {}

        # 按严格逆序释放契约预先声明全部可释放成员，确保部分初始化异常时 shutdown 安全幂等。
        self.vocoder_stream: CudaStream | None = None
        self.codec_encoder: S2ProCodecEncoder | None = None
        self.vocoder: S2ProStreamingVocoder | None = None
        self.pipeline: UnifiedStreamingPipeline | None = None
        self.slow_model: LlamaModel | None = None
        self.fast_model: LlamaModel | None = None
        self.slow_adapter_pool: GgufAdapterPool | None = None
        self.fast_adapter_pool: GgufAdapterPool | None = None
        self.slow_stage: AutoregressiveStage | None = None
        self.fast_stage: DepthPredictorStage | None = None
        self.native_core: NativeCoreBridge | None = None
        self._fast_embed_table_f32: np.ndarray | None = None

        try:
            self._initialize(request, started_at)
        except BaseException:
            self.shutdown()
            raise

    def _initialize(self, request: RuntimeRequest, started_at: float) -> None:
        """执行清单校验、后端解析与各阶段组件初始化。"""
        llama_target = self.execution_plan.get("llama")
        onnx_target = self.execution_plan.get("onnx")
        if llama_target is None or onnx_target is None:
            raise ValueError("S2-Pro 执行计划必须同时包含 llama 与 onnx 目标。")

        self.llama_resolution = select_llama_backend(
            target=llama_target,
            model_label=self.model_name,
            strict_explicit=True,
        )
        self.onnx_resolution = select_onnx_backend(
            target=onnx_target,
            model_label=self.model_name,
        )

        bundle_result = validate_local_bundle(
            self.bundle_root,
            self.model_name,
            verify_model_sha256=request.verify_model_sha256,
            fast_verify=request.fast_verify,
        )

        self.paths = {
            "slow_gguf": self.ckpt_root / self.config.slow_filename,
            "fast_gguf": self.ckpt_root / self.config.fast_filename,
            "tokenizer": self.ckpt_root / self.config.tokenizer_dirname,
            "codec_encode": self.ckpt_root / self.config.codec_encode_filename,
            "codec_decode": self.ckpt_root / self.config.codec_decode_filename,
            "codec_meta": self.ckpt_root / self.config.codec_meta_filename,
        }
        native = apple_components(
            bundle_result, self.ckpt_root, "s2_slow", "s2_fast", "s2_decoder",
            enabled=self.precision is PrecisionPolicy.APPLE_MIXED,
        )
        if native:
            encoder=apple_components(bundle_result,self.ckpt_root,"s2_encoder",enabled=True)
            if encoder:
                self.paths["codec_encode"]=encoder["s2_encoder"]
            elif self.paths["codec_encode"] not in bundle_result.asset_paths:
                raise ValueError("未声明 S2 音色编码器")
            self.paths.update(slow_gguf=native["s2_slow"], fast_gguf=native["s2_fast"], codec_decode=native["s2_decoder"])
        core_required = ("fast_gguf", "tokenizer", "codec_encode", "codec_decode", "codec_meta")
        missing = [name for name in core_required if not self.paths[name].exists()]
        if missing:
            raise FileNotFoundError(f"S2-Pro 模型目录 {self.bundle_root} 缺少运行期资产：{missing}")

        self.codec_meta = load_codec_meta(self.paths["codec_meta"])
        self.sample_rate = int(self.codec_meta.sample_rate)
        self.num_codebooks = int(self.codec_meta.num_codebooks)
        self.stream_code_frames = int(self.codec_meta.stream_code_frames)

        self.tokenizer = InferenceTokenizer(str(self.paths["tokenizer"]))
        self.im_end_id = self.tokenizer.token_id(IM_END_TOKEN)
        if self.im_end_id < 0:
            raise RuntimeError("S2-Pro 分词器缺少 <|im_end|> 结束符。")

        self.subset_variant: SlowSubsetHeadVariant | None = discover_slow_subset_head(
            ckpt_root=self.ckpt_root,
            slow_filename=self.config.slow_filename,
            im_end_id=self.im_end_id,
            variants=bundle_result.variants,
        )
        if self.subset_variant is None and not self.paths["slow_gguf"].is_file():
            raise FileNotFoundError(
                f"S2-Pro 模型目录 {self.bundle_root} 缺少默认 Slow 模型：{self.paths['slow_gguf']}"
            )
        if self.precision is PrecisionPolicy.APPLE_MIXED and self.subset_variant is not None:
            raise ValueError("apple_mixed 需要原版 S2 GGUF 和词嵌入，外置子集头请用 lossless")
        self.assets = S2ProAssets(
            self.ckpt_root,
            num_codebooks=self.num_codebooks,
            external_text_embd_path=None if self.subset_variant is None else self.subset_variant.token_embd_path,
        )
        self.codebook_size = self.assets.codebook_size

        if self.precision is PrecisionPolicy.APPLE_MIXED:
            self._init_apple_stages()
        else:
            self._init_codec_and_pipeline()
            self._init_ar_stages()
            self._configure_slow_logit_mapping()

        # 预分配单帧与 Fast 预填充复用缓冲，消除逐帧临时数组分配。
        self._slow_step_buf = np.empty((1, self.assets.text_embedding_dim), dtype=np.float32)
        self._fast_prefill_buf = np.empty((1, 2, self.assets.fast_embedding_dim), dtype=np.float32)
        self._fast_single_buf = np.empty((1, 1, self.assets.fast_embedding_dim), dtype=np.float32)
        self._end_turn_values = build_text_values(self.tokenizer, self.num_codebooks, f"{IM_END_TOKEN}\n")
        self._end_turn_embeddings = self.assets.build_sequence_embeddings(
            self._end_turn_values,
            semantic_begin_id=self.tokenizer.semantic_begin_id,
            semantic_end_id=self.tokenizer.semantic_end_id,
        )

        assert self.codec_encoder is not None and self.vocoder is not None
        if self._apple_worker is not None:
            self.backend_status = BackendStatus(mlx_stages=("slow", "fast", "codec_encoder", "codec_decoder"))
            compat_fp = bundle_result.compat_fingerprint or (
                f"s2-pro:slow=36x2560:fast=4x2560:cb={self.num_codebooks}x{self.codebook_size}"
            )
        else:
            self.backend_status = BackendStatus(
                llama_backend=self.llama_resolution.backend,
                llama_device_id=self.llama_resolution.gpu_index,
                onnx_backend=self.onnx_resolution.backend,
                onnx_device_id=self.onnx_resolution.device_index,
                onnx_sessions={
                    "codec_encoder": self.codec_encoder.providers,
                    "codec_decoder": self.vocoder.providers,
                },
            )

            assert self.slow_model is not None and self.fast_model is not None
            compat_fp = bundle_result.compat_fingerprint or (
                f"s2-pro:slow={self.slow_model.n_layer}x{self.slow_model.n_embd}"
                f":fast={self.fast_model.n_layer}x{self.fast_model.n_embd}"
                f":cb={self.num_codebooks}x{self.codebook_size}"
            )
        self.runtime_info = RuntimeInfo(
            model=self.model_name,
            family=self.model_spec.family_name,
            bundle_loaded=True,
            asset_count=len(bundle_result.asset_paths),
            compat_fingerprint=compat_fp,
            metadata={
                "bundle_root": str(self.bundle_root),
                "precision": self.precision.value,
                "llama_backend": self.backend_status.llama_backend or "mlx",
                "onnx_backend": self.backend_status.onnx_backend or "mlx",
                "mlx_stages": ",".join(self.backend_status.mlx_stages),
                "slow_subset_head": str(self.subset_variant is not None),
                "fast_merge_prefill": str(self.fast_merge_prefill),
                "native_core": str(self.native_core is not None).lower(),
                "init_seconds": f"{time.perf_counter() - started_at:.3f}",
            },
        )

    def _init_apple_stages(self) -> None:
        from ...backends.apple.inference_thread import InferenceThread
        from .apple import AppleEncoder, AppleFastStage, AppleSlowStage, AppleVocoder

        self._apple_worker = worker = InferenceThread("s2")
        self.codec_encoder = AppleEncoder(self.paths["codec_encode"], self.codec_meta, worker)
        self.vocoder = AppleVocoder(self.paths["codec_decode"], self.codec_meta)
        self.pipeline = UnifiedStreamingPipeline(
            self.vocoder, max_inflight_chunks=1, thread_name_prefix="streamvox-s2pro-vocoder",
            frame_executor=worker.executor,
        )
        self.slow_stage = worker.call(AppleSlowStage, self, worker)
        self.fast_stage = worker.call(AppleFastStage, self, worker)
        self.fast_merge_prefill = True
        self._subset_row_indices = self.slow_stage.row_indices
        self._slow_logit_slice = self._slow_allowed_range = None
        self._slow_slice_offset = 0
        self._slow_im_end_local = self.codebook_size
        self._slow_allowed_extras = ()

    def _init_codec_and_pipeline(self) -> None:
        """初始化确定性编码器、独立 CUDA 流声码器与同进程双流调度流水线。"""
        onnx_backend = self.onnx_resolution.backend
        onnx_device = 0 if self.onnx_resolution.device_index is None else int(self.onnx_resolution.device_index)

        if onnx_backend == "cuda":
            self.vocoder_stream = CudaStream(device_id=onnx_device)

        self.codec_encoder = S2ProCodecEncoder(
            self.paths["codec_encode"],
            self.codec_meta,
            backend=onnx_backend,
            device_id=onnx_device,
            precision=self.precision,
        )
        self.vocoder = S2ProStreamingVocoder(
            self.paths["codec_decode"],
            self.codec_meta,
            backend=onnx_backend,
            device_id=onnx_device,
            precision=self.precision,
            stream=self.vocoder_stream,
        )
        self.pipeline = UnifiedStreamingPipeline(
            self.vocoder,
            max_inflight_chunks=2,
            thread_name_prefix="streamvox-s2pro-vocoder",
        )

    def _init_ar_stages(self) -> None:
        """初始化 Slow/Fast GGUF 模型、LoRA 句柄池与统一推理 Stage。"""
        llama_backend = self.llama_resolution.backend
        llama_device = 0 if self.llama_resolution.gpu_index is None else int(self.llama_resolution.gpu_index)
        is_gpu = llama_backend != "cpu"
        n_threads = self.config.llama_cpu_threads if self.config.llama_cpu_threads > 0 else None
        n_threads_batch = self.config.llama_cpu_threads_batch if self.config.llama_cpu_threads_batch > 0 else None
        kv_type = GGML_TYPE_F32 if self.precision == PrecisionPolicy.STRICT_FP32 else GGML_TYPE_F16

        slow_gguf_path = self.paths["slow_gguf"] if self.subset_variant is None else self.subset_variant.gguf_path
        self.slow_model = LlamaModel(
            slow_gguf_path,
            backend=llama_backend,
            device_id=llama_device,
            n_gpu_layers=self.config.slow_n_gpu_layers if is_gpu else 0,
        )
        self.fast_model = LlamaModel(
            self.paths["fast_gguf"],
            backend=llama_backend,
            device_id=llama_device,
            n_gpu_layers=self.config.fast_n_gpu_layers if is_gpu else 0,
        )
        # 自动探测并幂等绑定可选 streamvox_core；缺失时为 None，零开销回退现有 Python 路径。
        self.native_core = bind_native_core_for_model(load_native_core(), self.fast_model)
        self._fast_embed_table_f32 = (
            np.ascontiguousarray(self.assets.fast_embeddings, dtype=np.float32)
            if self.native_core is not None
            else None
        )

        self.slow_adapter_pool = GgufAdapterPool(self.slow_model)
        self.fast_adapter_pool = GgufAdapterPool(self.fast_model)

        subset_projector = self._load_external_subset_projector()
        slow_n_batch = min(int(self.config.slow_n_batch), int(self.config.n_ctx))
        slow_n_ubatch = min(int(self.config.slow_n_ubatch), slow_n_batch)
        slow_ctx_cfg = LlamaContextConfig(
            n_ctx=int(self.config.n_ctx),
            n_batch=slow_n_batch,
            n_ubatch=slow_n_ubatch,
            n_seq_max=1,
            embeddings=True,
            flash_attn=(self.precision != PrecisionPolicy.STRICT_FP32),
            kv_type=kv_type,
            offload_kqv=is_gpu,
            op_offload=is_gpu,
            kv_unified=True,
            n_threads=n_threads,
            n_threads_batch=n_threads_batch,
        )
        self.slow_stage = AutoregressiveStage(
            stage_id="slow",
            model_id=self.model_name,
            model=self.slow_model,
            context_config=slow_ctx_cfg,
            position_layout=PositionLayout.STANDARD_1D,
            adapter_pool=self.slow_adapter_pool,
            subset_head=subset_projector,
        )

        # STRICT_FP32 严格保留 pos=0 / pos=1 两步以保比特轨迹；其余档位合并 2-token prefill 省 10% Fast 带宽。
        self.fast_merge_prefill = self.precision != PrecisionPolicy.STRICT_FP32
        fast_ctx_cfg = LlamaContextConfig(
            n_ctx=max(int(self.config.fast_n_ctx), self.num_codebooks + 2),
            n_batch=max(2, int(self.config.fast_n_batch)),
            n_ubatch=max(2, int(self.config.fast_n_ubatch)),
            n_seq_max=1,
            # 修复旧版 Fast 误开 embeddings=True 导致每帧 10 次无意义 hidden 拷贝的缺陷。
            embeddings=False,
            # 实测 RTX 4090 b8683：开启 2-token 合并 prefill 时须同步启用 flash_attn，
            # 否则非 FA 路径会在 2->1 步切换中触发 ~5ms/帧 的重调度退化。
            flash_attn=self.fast_merge_prefill,
            kv_type=kv_type,
            offload_kqv=is_gpu,
            op_offload=is_gpu,
            kv_unified=True,
            n_threads=n_threads,
            n_threads_batch=n_threads_batch,
        )
        fast_loop_spec = DepthLoopSpec(
            num_codebooks=self.num_codebooks,
            prefill_tokens=2 if self.fast_merge_prefill else 1,
        )
        self.fast_stage = DepthPredictorStage(
            stage_id="fast",
            model=self.fast_model,
            context_config=fast_ctx_cfg,
            loop_spec=fast_loop_spec,
            adapter_pool=self.fast_adapter_pool,
            native_core=self.native_core,
        )

    def _load_external_subset_projector(self) -> SubsetHeadProjector | None:
        """若存在外置浮点子集头权重文件（配合 ``vocab_size=1`` 瘦身 GGUF），自动构造投影器。"""
        if self.subset_variant is None or self.subset_variant.external_head_path is None:
            return None
        tensors, _meta = load_safetensors(self.subset_variant.external_head_path, mmap=False)
        weight = tensors.get("subset_head")
        if weight is None:
            weight = tensors.get("output")
        if weight is None:
            return None
        bias = tensors.get("bias")
        return SubsetHeadProjector(weight, bias=bias)

    def _configure_slow_logit_mapping(self) -> None:
        """配置 Slow 紧凑 logits 切片（存量包）或 4,097 行子集头直出索引映射。"""
        assert self.slow_model is not None and self.slow_stage is not None
        if self.subset_variant is not None:
            expected_rows = int(self.subset_variant.row_indices.size)
            if self.slow_stage.subset_head is None and self.slow_model.vocab_size != expected_rows:
                raise RuntimeError(
                    f"Slow 子集头 GGUF 词表数 {self.slow_model.vocab_size} 与映射行数 {expected_rows} 不一致。"
                )
            self._subset_row_indices: np.ndarray | None = self.subset_variant.row_indices
            self._slow_logit_slice: tuple[int, int] | None = None
            self._slow_slice_offset = 0
            self._slow_im_end_local = int(self.subset_variant.im_end_subset_index)
            self._slow_allowed_range: tuple[int, int] | None = None
            self._slow_allowed_extras: tuple[int, ...] = ()
            logger.info(
                "[s2-pro] 已启用 Slow 子集音频头加速（%d 行专属 output.weight）",
                expected_rows,
            )
            return

        # 存量全词表 GGUF：仅切片拷贝覆盖 <|im_end|> 与 semantic:0..4095 的最小连续区间（约 4,129 float），
        # 避免每步从原生缓冲拷贝完整 155,776 词表（623 KB -> 16.5 KB）。
        slice_start = min(self.im_end_id, self.tokenizer.semantic_begin_id)
        slice_end = max(self.im_end_id, self.tokenizer.semantic_end_id) + 1
        if slice_end > self.slow_model.vocab_size:
            raise RuntimeError(
                f"Slow 模型词表大小 {self.slow_model.vocab_size} 小于所需语义 token 上界 {slice_end}。"
            )
        self._subset_row_indices = None
        self._slow_logit_slice = (slice_start, slice_end - slice_start)
        self._slow_slice_offset = slice_start
        self._slow_im_end_local = self.im_end_id - slice_start
        self._slow_allowed_range = (
            self.tokenizer.semantic_begin_id - slice_start,
            self.tokenizer.semantic_end_id - slice_start + 1,
        )
        self._slow_allowed_extras = (self._slow_im_end_local,)

    def _ensure_open(self) -> None:
        """卫语句校验运行时未关闭。"""
        if self._closed:
            raise RuntimeError("S2ProRuntime 已关闭。")

    def _acquire_request_lock(self, action: str) -> None:
        """非阻塞获取请求级独占互斥锁，杜绝活动流期间同线程重入污染与跨线程卡死。"""
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError(f"S2ProRuntime 仍有活动合成请求，禁止并发执行 {action}。")

    def _set_active_stream_cancel(
        self,
        token: CancellationToken | None,
        shutdown_flag: threading.Event | None,
    ) -> None:
        """在细粒度锁保护下登记或清除当前活跃流式请求的取消令牌与关闭标记。"""
        with self._active_token_lock:
            self._active_cancel_token = token
            self._active_shutdown_flag = shutdown_flag

    def _cancel_active_stream(self) -> None:
        """向当前正在运行的流式请求发送取消信号（若存在）。"""
        with self._active_token_lock:
            token = self._active_cancel_token
            flag = self._active_shutdown_flag
        if flag is not None:
            flag.set()
        if token is not None:
            token.cancel()

    def _validate_adapter_mounts(self, mounts: Sequence[MountedAdapter]) -> None:
        """校验全部适配器挂载项的 stage 与格式是否受 S2-Pro 支持。"""
        for mount in mounts:
            if mount.stage_id not in SUPPORTED_ADAPTER_STAGES:
                raise ValueError(
                    f"S2-Pro 仅支持挂载到 {SUPPORTED_ADAPTER_STAGES} 阶段，收到非法 stage_id={mount.stage_id!r}。"
                )
            if mount.format != "gguf_lora":
                raise ValueError(f"S2-Pro 仅支持 gguf_lora 格式适配器，收到 format={mount.format!r}。")

    def _record_adapter_keys(self, mounts: Sequence[MountedAdapter]) -> None:
        """记录音色标识到 ``AdapterKey`` 的索引，供 ``evict_adapter`` 精准淘汰。"""
        for mount in mounts:
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            owner_voice = mount.adapter_id.split(":", 1)[0]
            self._known_adapter_keys.setdefault(mount.adapter_id, set()).add(key)
            self._known_adapter_keys.setdefault(owner_voice, set()).add(key)

    def _mount_adapters_locked(self, mounts: Sequence[MountedAdapter]) -> None:
        """在已持有 ``_request_lock`` 的前提下热切换 Slow/Fast GGUF LoRA 适配器。"""
        if self._apple_worker is not None:
            from ...backends.apple import check_no_adapters

            return check_no_adapters(mounts)
        assert self.slow_stage is not None and self.fast_stage is not None
        self._validate_adapter_mounts(mounts)
        self._record_adapter_keys(mounts)
        self.slow_stage.mount_adapters(mounts)
        self.fast_stage.mount_adapters(mounts)
        self._active_adapters = tuple(mounts)

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 Slow 与可选 Fast 阶段的 GGUF LoRA 适配器组合，底座零重载。

        Args:
            mounts: 目标激活的适配器挂载序列；空序列表示卸载全部 LoRA 回到纯底座。

        Raises:
            RuntimeError: 运行时已关闭或存在活动流式请求时抛出。
        """
        self._acquire_request_lock("mount_adapters")
        try:
            self._ensure_open()
            self._mount_adapters_locked(mounts)
        finally:
            self._request_lock.release()

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """将指定 LoRA 权重提前载入 Slow/Fast LRU 句柄池，不改变当前激活适配器。

        Args:
            mounts: 待预热的适配器挂载序列。

        Raises:
            RuntimeError: 运行时已关闭或存在活动流式请求时抛出。
        """
        self._acquire_request_lock("preload_adapters")
        try:
            self._ensure_open()
            if self._apple_worker is not None:
                from ...backends.apple import check_no_adapters

                return check_no_adapters(mounts)
            assert self.slow_adapter_pool is not None and self.fast_adapter_pool is not None
            self._validate_adapter_mounts(mounts)
            self._record_adapter_keys(mounts)
            for mount in mounts:
                key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
                pool = self.slow_adapter_pool if mount.stage_id == "slow" else self.fast_adapter_pool
                pool.get_or_load(key, mount.path)
        finally:
            self._request_lock.release()

    def evict_adapter(self, voice_id: str) -> None:
        """从 Slow/Fast 适配器池中安全驱逐指定音色关联的 LoRA 句柄。

        若待驱逐适配器当前正处于激活状态，先在上下文中卸载再释放原生句柄，防止悬垂指针。

        Args:
            voice_id: 音色标识或适配器标识。

        Raises:
            RuntimeError: 存在活动流式请求时抛出，防止推理中途释放正在使用的原生句柄。
        """
        self._acquire_request_lock("evict_adapter")
        try:
            if self._closed or self._apple_worker is not None:
                return
            assert self.slow_adapter_pool is not None and self.fast_adapter_pool is not None

            keys = self._known_adapter_keys.pop(voice_id, set())
            if not keys:
                return

            # 若活跃挂载中包含即将释放的适配器，先从上下文摘除，再调用 llama_adapter_lora_free。
            affected = any(
                AdapterKey(m.stage_id, m.adapter_id, m.sha256) in keys for m in self._active_adapters
            )
            if affected:
                remaining = tuple(
                    m for m in self._active_adapters if AdapterKey(m.stage_id, m.adapter_id, m.sha256) not in keys
                )
                self._mount_adapters_locked(remaining)

            for key in keys:
                pool = self.slow_adapter_pool if key.stage_id == "slow" else self.fast_adapter_pool
                pool.evict(key)
        finally:
            self._request_lock.release()

    def encode_reference_audio(self, audio_mono_44k: np.ndarray) -> np.ndarray:
        """将单声道 44.1kHz 参考音频编码为 ``(num_codebooks, T)`` 离散码本矩阵。

        Args:
            audio_mono_44k: 已重采样至 ``self.sample_rate`` 的一维 ``float32`` 波形。

        Returns:
            形状为 ``(num_codebooks, T)`` 的 ``int64`` 码本数组。
        """
        self._acquire_request_lock("encode_reference_audio")
        try:
            self._ensure_open()
            assert self.codec_encoder is not None
            encoded = self.codec_encoder.encode_audio(audio_mono_44k)
            return np.ascontiguousarray(encoded[0], dtype=np.int64)
        finally:
            self._request_lock.release()

    def prewarm_vocoder_for_reference(self, prompt_codes: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """在持久 Vocoder 线程上使用单条参考码本预热声码器状态并切出不足一窗的尾帧。

        Args:
            prompt_codes: 形状为 ``(num_codebooks, T)`` 的参考声学码本矩阵。

        Returns:
            ``(decoder_state, decoder_tail_codes)`` 二元组；当参考不足一个流式窗口时
            ``decoder_state`` 为空字典、全部参考帧落入 ``decoder_tail_codes``。
        """
        self._acquire_request_lock("prewarm_vocoder_for_reference")
        try:
            self._ensure_open()
            assert self.pipeline is not None
            codes = np.asarray(prompt_codes, dtype=np.int64)
            if codes.ndim != 2 or codes.shape[0] != self.num_codebooks:
                raise ValueError(f"期望 prompt_codes 形状为 ({self.num_codebooks}, T)，实际为 {codes.shape}。")

            total_frames = int(codes.shape[1])
            full_frames = (total_frames // self.stream_code_frames) * self.stream_code_frames
            if self._apple_worker is not None:
                full_frames = total_frames
            tail_codes = np.ascontiguousarray(codes[:, full_frames:], dtype=np.int64)
            if full_frames == 0:
                return {}, tail_codes

            full_codes_tc = np.ascontiguousarray(codes[:, :full_frames].T, dtype=np.int64)
            _audio, state = self.pipeline.prewarm_vocoder(full_codes_tc, initial_state=None, is_final=False)
            return state, tail_codes
        finally:
            self._request_lock.release()

    def warmup_for_init(self) -> None:
        """执行最小合法全链路预热（Encoder + 持久线程 Vocoder + Slow/Fast），失败即清理。"""
        self._acquire_request_lock("warmup_for_init")
        try:
            self._ensure_open()
            if self._init_warmed:
                return
            assert (
                self.codec_encoder is not None
                and self.pipeline is not None
                and self.slow_stage is not None
                and self.fast_stage is not None
            )
            logger.info(
                "[s2-pro] 正在预热解码器及 Slow/Fast 生成网络，使用 %s",
                "MLX Metal" if self._apple_worker is not None else "GGUF",
            )
            try:
                warmup_audio = np.zeros((1, 1, self.codec_meta.frame_length), dtype=np.float32)
                if self._apple_worker is None:
                    self.codec_encoder.encode_audio(warmup_audio)
                self.pipeline.warmup_vocoder()

                min_token = self.im_end_id
                if min_token < 0:
                    encoded = self.tokenizer.encode("a")
                    if not encoded:
                        raise RuntimeError("S2-Pro 预热无法找到合法的最小文本 token。")
                    min_token = int(encoded[0])

                slow_values = np.zeros((self.num_codebooks + 1, 1), dtype=np.int64)
                slow_values[0, 0] = min_token
                slow_emb = self.assets.build_sequence_embeddings(
                    slow_values,
                    semantic_begin_id=self.tokenizer.semantic_begin_id,
                    semantic_end_id=self.tokenizer.semantic_end_id,
                )
                try:
                    self.slow_stage.prefill_embeddings(
                        [slow_emb],
                        start_positions=(0,),
                        seq_ids=(0,),
                        extract_logits=True,
                        extract_embeddings=True,
                        logit_slice=self._slow_logit_slice,
                    )
                    fast_hidden = np.zeros((self.assets.fast_embedding_dim,), dtype=np.float32)
                    warmup_sampler = UnifiedSampler(seed=0, native_core=getattr(self, "native_core", None))
                    warmup_fast_params = SamplingParams(
                        do_sample=True,
                        temperature=self.config.generation_sample.temperature,
                        top_k=self.config.generation_sample.top_k,
                        top_p=self.config.generation_sample.top_p,
                    )
                    self.generate_fast_codes(
                        self.tokenizer.semantic_begin_id,
                        fast_hidden,
                        sampler=warmup_sampler,
                        fast_params=warmup_fast_params,
                    )
                finally:
                    # 预热状态严禁残留到首次真实推理请求。
                    self.slow_stage.prefix_cache.invalidate_all()
                    self.fast_stage.reset_frame()
            except BaseException:
                self._shutdown_locked()
                raise

            self._init_warmed = True
            logger.info("[s2-pro] 初始化预热完成")
        finally:
            self._request_lock.release()

    def _sample_semantic_token(
        self,
        logits: np.ndarray,
        sampler: UnifiedSampler,
        primary_params: SamplingParams,
        ras_params: SamplingParams,
        recent_local_history: list[int],
        *,
        win_size: int,
        tau_r: float,
    ) -> int:
        """从 Slow 输出 logits 采样下一帧语义 token（含 RAS 零重排回退）并还原全局 token ID。"""
        local_token = sampler.sample_with_ras(
            logits,
            primary_params,
            ras_params,
            recent_window=recent_local_history,
            win_size=win_size,
            tau_r=tau_r,
            eos_token=self._slow_im_end_local,
        )
        recent_local_history.append(local_token)
        if self._subset_row_indices is not None:
            return int(self._subset_row_indices[local_token])
        return int(local_token + self._slow_slice_offset)

    def generate_fast_codes(
        self,
        semantic_token: int,
        hidden_state: np.ndarray,
        *,
        sampler: UnifiedSampler,
        fast_params: SamplingParams,
    ) -> np.ndarray:
        """根据 Slow 语义 token 与隐藏态展开单帧 10 层声学码本。

        Args:
            semantic_token: Slow 采样出的当前帧全局语义 token ID。
            hidden_state: Slow 当前步末位隐藏态，形状 ``(hidden_dim,)``。
            sampler: 请求级统一采样器。
            fast_params: Fast 采样配置。

        Returns:
            长度为 ``num_codebooks`` 的独立 ``int64`` 一维码本向量。
        """
        assert self.fast_stage is not None
        if self._apple_worker is not None:
            return self.fast_stage.generate(semantic_token, hidden_state, sampler, fast_params)
        codes = np.empty((self.num_codebooks,), dtype=np.int64)
        first_code = int(np.clip(semantic_token - self.tokenizer.semantic_begin_id, 0, self.codebook_size - 1))
        codes[0] = first_code
        if self.num_codebooks <= 1:
            return codes

        # 非 STRICT_FP32 档且命中 streamvox_core 时，单次 C-ABI 紧循环跑完 2-token prefill + 8 步 Fast 深度解码。
        if self.fast_merge_prefill and self.fast_stage.uses_native_core and self._fast_embed_table_f32 is not None:
            self._fast_prefill_buf[0, 0] = hidden_state
            self._fast_prefill_buf[0, 1] = self.assets.get_fast_embedding(first_code)
            sub_codes, _accum, _steps = self.fast_stage.decode_frame(
                self._fast_prefill_buf,
                n_steps=self.num_codebooks - 1,
                sampler=sampler,
                sampling_params=fast_params,
                seq_ids=(0,),
                step_input_mode="embed",
                embed_tables=self._fast_embed_table_f32,
                embed_stride_elems=0,
            )
            codes[1:] = sub_codes
            return codes

        self.fast_stage.reset_frame()

        if self.fast_merge_prefill:
            # 非 STRICT_FP32 档将 pos=0 (hidden) 与 pos=1 (first_code) 合并为单次 2-token prefill，
            # 省去 1/10 Fast 权重带宽（430.5 MB/帧）并直接得到第 1 层码本 logits。
            self._fast_prefill_buf[0, 0] = hidden_state
            self._fast_prefill_buf[0, 1] = self.assets.get_fast_embedding(first_code)
            logits_2d, _hidden = self.fast_stage.prefill_frame(
                self._fast_prefill_buf,
                seq_ids=(0,),
                extract_output=True,
                step_index=0,
            )
            if logits_2d is None:
                raise RuntimeError("Fast AR 2-token prefill 未返回 logits。")
            prev_code = sampler.sample(logits_2d[0], fast_params)
            codes[1] = prev_code
            start_pos = 2
        else:
            # STRICT_FP32 档保持 pos=0 与 pos=1 两步拆分以对齐单步 MMVQ 浮点轨迹。
            self._fast_single_buf[0, 0] = hidden_state
            self.fast_stage.prefill_frame(self._fast_single_buf, seq_ids=(0,), extract_output=False)
            prev_code = first_code
            start_pos = 1

        for position in range(start_pos, self.num_codebooks):
            logits_2d, _hidden = self.fast_stage.step_embedding(
                self.assets.get_fast_embedding(prev_code),
                position=position,
                seq_ids=(0,),
                step_index=position - 1,
            )
            prev_code = sampler.sample(logits_2d[0], fast_params)
            codes[position] = prev_code

        return codes

    def _extract_voice_l1_assets(
        self,
        voice: VoiceProfile,
        effective_adapters: Sequence[MountedAdapter],
    ) -> tuple[list[str], np.ndarray | None, dict[str, np.ndarray], np.ndarray | None, str]:
        """从 ``VoiceProfile`` 解析 L1 参考码本、声码器预热态、尾帧与前缀指纹。"""
        raw_codes = voice.prompt_arrays.get("prompt_codes")
        has_reference = raw_codes is not None and int(np.asarray(raw_codes).size) > 0

        if not has_reference:
            has_active_lora = any(round(float(m.scale), 4) != 0.0 for m in effective_adapters)
            if not has_active_lora:
                raise ValueError("S2-Pro 缺少参考音频编码，且未挂载有效 LoRA 适配器。")
            return [], None, {}, None, "s2pro:system_only"

        prompt_codes = np.ascontiguousarray(raw_codes, dtype=np.int64)
        if prompt_codes.ndim != 2 or prompt_codes.shape[0] != self.num_codebooks:
            raise ValueError(f"VoiceProfile.prompt_codes 形状非法：{prompt_codes.shape}")

        raw_texts = voice.prompt_meta.get("prompt_text")
        if isinstance(raw_texts, str):
            prompt_texts = [raw_texts]
        elif isinstance(raw_texts, list) and all(isinstance(item, str) for item in raw_texts):
            prompt_texts = list(raw_texts)
        else:
            raise ValueError("S2-Pro 参考音色缺少有效的 prompt_meta['prompt_text']。")
        if not prompt_texts or any(not item.strip() for item in prompt_texts):
            raise ValueError("S2-Pro prompt_text 必须为非空字符串列表。")

        decoder_state: dict[str, np.ndarray] = {}
        for key, arr in voice.prompt_arrays.items():
            if key.startswith(DECODER_STATE_ARRAY_PREFIX):
                state_name = key[len(DECODER_STATE_ARRAY_PREFIX) :]
                decoder_state[state_name] = np.asarray(arr)

        tail_raw = voice.prompt_arrays.get("decoder_tail_codes")
        tail_codes = (
            np.ascontiguousarray(tail_raw, dtype=np.int64)
            if tail_raw is not None and int(np.asarray(tail_raw).size) > 0
            else None
        )

        prompt_fp = str(voice.prompt_meta.get("prompt_fingerprint", "") or "")
        if not prompt_fp or self._apple_worker is not None:
            prompt_fp = compute_prompt_fingerprint(prompt_texts, prompt_codes)
        return prompt_texts, prompt_codes, decoder_state, tail_codes, prompt_fp

    def _prepare_prefix(
        self, prompt_texts: Sequence[str], prompt_codes: np.ndarray | None, prompt_fp: str,
    ) -> tuple[int, bool]:
        """在请求锁内建立或复用当前角色的前缀。"""
        assert self.slow_stage is not None
        cache_key = self.slow_stage.make_prefix_cache_key(prompt_fp)

        def _prefill_role_prefix(seq_id: int) -> int:
            assert self.slow_stage is not None
            if prompt_codes is not None:
                built = build_role_prefix_prompt(
                    self.tokenizer,
                    self.num_codebooks,
                    prompt_texts,
                    [prompt_codes],
                )
            else:
                built = build_system_prefix_prompt(self.tokenizer, self.num_codebooks)

            prefix_len = int(built.values.shape[1])
            if prefix_len + S2_PRO_CONTEXT_RESET_MARGIN >= self.config.n_ctx:
                raise ValueError("S2-Pro 参考前缀过长，超出当前配置的 n_ctx 安全预算。")
            emb = self.assets.build_sequence_embeddings(
                built.values,
                semantic_begin_id=self.tokenizer.semantic_begin_id,
                semantic_end_id=self.tokenizer.semantic_end_id,
            )
            # 前缀尾部紧接 turn_prompt，无需白算 prefix 末位 logits/hidden。
            self.slow_stage.prefill_embeddings(
                [emb],
                start_positions=(0,),
                seq_ids=(seq_id,),
                extract_logits=False,
                extract_embeddings=False,
            )
            return prefix_len

        return self.slow_stage.prefix_cache.prepare_for_request(
            cache_key,
            target_seq_ids=(0,),
            prefill_fn=_prefill_role_prefix,
        )

    def prepare_reference(self, voice: VoiceProfile) -> None:
        """Apple Silicon 上预填充一份角色 KV，持久化音色仍只保存可跨设备复用的数据。"""
        if self._apple_worker is None:
            return
        self._acquire_request_lock("prepare_reference")
        try:
            self._ensure_open()
            self._mount_adapters_locked(voice.adapters)
            texts, codes, _, _, fingerprint = self._extract_voice_l1_assets(voice, voice.adapters)
            self._prepare_prefix(texts, codes, fingerprint)
            assert self.slow_stage is not None
            self.slow_stage.prefix_cache.finish_request(succeeded=True, target_seq_ids=(0,))
        finally:
            self._request_lock.release()

    def stream_synthesis(
        self,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        max_length: int | None = None,
        min_length: int | None = None,
        remove_meaningless_chars: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = 42,
        ras_win_size: int | None = None,
        ras_tau_r: float | None = None,
    ) -> Iterator[np.ndarray]:
        """执行 S2-Pro 线程安全双流异步流式合成，逐块产出单声道 ``float32`` PCM。

        Args:
            text: 待合成目标文本（支持单说话人及 ``<|speaker:i|>`` 多说话人对话）。
            voice: 音色资产对象（支持 L1 参考音色、L2 纯 LoRA 音色及混合音色）。
            adapters: 额外叠加的动态 LoRA 适配器序列。
            telemetry: 可选结构化埋点容器，原位记录 TTFB/RTF/缓存命中等指标。
            max_length: 可选单批字节上限覆盖。
            min_length: 可选短段合并下限覆盖。
            remove_meaningless_chars: 是否按允许字符白名单清理无意义符号。
            temperature: 可选采样温度覆盖。
            top_p: 可选 nucleus sampling 阈值覆盖。
            top_k: 可选 top-k 截断覆盖。
            seed: 采样随机数种子，默认 42（对齐旧版复现基线）。
            ras_win_size: 可选 RAS 重复检测滑窗长度覆盖。
            ras_tau_r: 可选 RAS 重复占比触发阈值覆盖。

        Yields:
            非空一维连续 ``float32`` PCM 音频块数组。
        """
        stream_started_at = time.perf_counter()
        self._acquire_request_lock("stream_synthesis")
        prefix_prepared = False
        succeeded = False
        shutdown_flag = threading.Event()
        self._set_active_stream_cancel(None, shutdown_flag)

        try:
            self._ensure_open()
            assert self.slow_stage is not None and self.fast_stage is not None and self.pipeline is not None

            effective_adapters = tuple((*voice.adapters, *adapters))
            prompt_texts, prompt_codes, decoder_state, tail_codes, prompt_fp = self._extract_voice_l1_assets(
                voice,
                effective_adapters,
            )

            processed = preprocess_text(
                text,
                self.tokenizer,
                max_length=self.config.max_length if max_length is None else int(max_length),
                min_length=self.config.min_length if min_length is None else int(min_length),
                config=self.text_preprocess_config,
                remove_meaningless_chars=remove_meaningless_chars,
            )
            batches = processed.segments
            if not batches:
                raise ValueError("文本预处理未产出可合成片段。")

            # 1. 在持锁后切换 LoRA 适配器，再按新的 adapter_fingerprint 访问 L2 PrefixKVCache，彻底杜绝跨音色 KV 污染。
            self._mount_adapters_locked(effective_adapters)
            if telemetry is not None:
                telemetry.active_adapters = tuple(
                    m.adapter_id for m in effective_adapters if round(float(m.scale), 4) != 0.0
                )

            t_prefix0 = time.perf_counter()
            role_prefix_len, cache_hit = self._prepare_prefix(prompt_texts, prompt_codes, prompt_fp)
            prefix_prepared = True
            prefill_elapsed_ms = (time.perf_counter() - t_prefix0) * 1000.0
            if telemetry is not None:
                telemetry.prefix_cache_hit = cache_hit
                telemetry.prefill_ms = prefill_elapsed_ms

            # 2. 构造 tail-aware 首包触发策略：若声码器已有 16 帧预热尾帧，仅需攒 5 帧即刻送解（比特等价立省 ~258ms）。
            tail_frames = int(tail_codes.shape[1]) if tail_codes is not None else 0
            if self._apple_worker is not None:
                chunk_policy = ChunkPolicy(steady_frames=4, first_chunk_frames=1, second_chunk_frames=2)
            else:
                chunk_policy = ChunkPolicy(
                    steady_frames=self.stream_code_frames,
                    initial_buffered_frames=tail_frames,
                )
            initial_vocoder_state: dict[str, np.ndarray] | None = None
            if decoder_state or tail_codes is not None:
                initial_vocoder_state = dict(decoder_state)
                if tail_codes is not None:
                    initial_vocoder_state[DECODER_TAIL_CODES_KEY] = tail_codes

            gen_temp = self.config.generation_sample.temperature if temperature is None else float(temperature)
            gen_top_p = self.config.generation_sample.top_p if top_p is None else float(top_p)
            gen_top_k = self.config.generation_sample.top_k if top_k is None else int(top_k)
            win_size = self.config.ras_sample.win_size if ras_win_size is None else int(ras_win_size)
            tau_r = self.config.ras_sample.tau_r if ras_tau_r is None else float(ras_tau_r)

            slow_params = SamplingParams(
                do_sample=gen_temp > 0.0,
                temperature=gen_temp,
                top_k=gen_top_k,
                top_p=gen_top_p,
                allowed_range=self._slow_allowed_range,
                allowed_extra_tokens=self._slow_allowed_extras,
            )
            ras_params = SamplingParams(
                do_sample=self.config.ras_sample.temperature > 0.0,
                temperature=self.config.ras_sample.temperature,
                top_k=self.config.ras_sample.top_k,
                top_p=self.config.ras_sample.top_p,
                allowed_range=self._slow_allowed_range,
                allowed_extra_tokens=self._slow_allowed_extras,
            )
            fast_params = SamplingParams(
                do_sample=gen_temp > 0.0,
                temperature=gen_temp,
                top_k=gen_top_k,
                top_p=gen_top_p,
            )

            producer_cancelled = False
            producer_completed = False

            def _produce_frames(token: CancellationToken) -> Iterator[np.ndarray]:
                nonlocal producer_cancelled, producer_completed
                self._set_active_stream_cancel(token, shutdown_flag)
                if shutdown_flag.is_set():
                    token.cancel()
                    producer_cancelled = True
                    return
                assert self.slow_stage is not None
                sampler = UnifiedSampler(seed=seed, native_core=getattr(self, "native_core", None))
                prefix_pos = role_prefix_len

                for batch_idx, batch_text in enumerate(batches):
                    if token.is_cancelled:
                        producer_cancelled = True
                        break
                    logger.info("[s2-pro] 正在推理第 %d 段文本（长度 %d 字符）", batch_idx, len(batch_text))
                    turn_prompt = build_turn_prompt(self.tokenizer, self.num_codebooks, batch_text)
                    turn_len = int(turn_prompt.values.shape[1])

                    if prefix_pos + turn_len + S2_PRO_CONTEXT_RESET_MARGIN >= self.config.n_ctx:
                        # 直接在显存内截断后缀回归角色前缀，零 PCIe 重载。
                        self.slow_stage.context.seq_rm(0, role_prefix_len, -1)
                        prefix_pos = role_prefix_len
                        if prefix_pos + turn_len + S2_PRO_CONTEXT_RESET_MARGIN >= self.config.n_ctx:
                            raise ValueError("S2-Pro 文本批在重置上下文后仍超出 n_ctx 限制。")

                    turn_emb = self.assets.build_sequence_embeddings(
                        turn_prompt.values,
                        semantic_begin_id=self.tokenizer.semantic_begin_id,
                        semantic_end_id=self.tokenizer.semantic_end_id,
                    )
                    t_turn0 = time.perf_counter()
                    logits_2d, hidden_2d = self.slow_stage.prefill_embeddings(
                        [turn_emb],
                        start_positions=(prefix_pos,),
                        seq_ids=(0,),
                        extract_logits=True,
                        extract_embeddings=True,
                        logit_slice=self._slow_logit_slice,
                    )
                    if telemetry is not None:
                        telemetry.prefill_ms += (time.perf_counter() - t_turn0) * 1000.0
                    if logits_2d is None or hidden_2d is None:
                        raise RuntimeError("Slow AR turn prefill 未返回 logits 或 hidden。")

                    prompt_len = prefix_pos + turn_len
                    limit = self.config.n_ctx - prompt_len
                    if limit <= 0:
                        continue

                    recent_local_history: list[int] = []
                    semantic = self._sample_semantic_token(
                        logits_2d[0],
                        sampler,
                        slow_params,
                        ras_params,
                        recent_local_history,
                        win_size=win_size,
                        tau_r=tau_r,
                    )
                    hidden = hidden_2d[0]
                    step = 0

                    while step < limit and semantic != self.im_end_id:
                        if token.is_cancelled:
                            producer_cancelled = True
                            break
                        codes = self.generate_fast_codes(
                            semantic,
                            hidden,
                            sampler=sampler,
                            fast_params=fast_params,
                        )
                        # 产出当前帧后即可立即触发首包解码，无需先多等一轮下一帧的 Slow step。
                        yield codes
                        if token.is_cancelled:
                            producer_cancelled = True
                            break

                        step_emb = self.assets.build_step_embedding(
                            semantic,
                            codes,
                            semantic_begin_id=self.tokenizer.semantic_begin_id,
                            semantic_end_id=self.tokenizer.semantic_end_id,
                            out=self._slow_step_buf,
                        )
                        logits_2d, hidden_2d = self.slow_stage.step_embeddings(
                            step_emb,
                            positions=(prompt_len + step,),
                            seq_ids=(0,),
                            extract_logits=True,
                            extract_embeddings=True,
                            logit_slice=self._slow_logit_slice,
                        )
                        step += 1
                        if step >= limit:
                            semantic = self.im_end_id
                            break
                        if logits_2d is None or hidden_2d is None:
                            raise RuntimeError("Slow AR 单步解码未返回 logits 或 hidden。")
                        hidden = hidden_2d[0]
                        semantic = self._sample_semantic_token(
                            logits_2d[0],
                            sampler,
                            slow_params,
                            ras_params,
                            recent_local_history,
                            win_size=win_size,
                            tau_r=tau_r,
                        )

                    if producer_cancelled or token.is_cancelled:
                        producer_cancelled = True
                        break

                    prefix_pos = prompt_len + step
                    if prefix_pos >= self.config.n_ctx - S2_PRO_CONTEXT_RESET_MARGIN:
                        self.slow_stage.context.seq_rm(0, role_prefix_len, -1)
                        prefix_pos = role_prefix_len
                        continue
                    end_len = int(self._end_turn_values.shape[1])
                    if step > 0 and prefix_pos + end_len < self.config.n_ctx:
                        self.slow_stage.prefill_embeddings(
                            [self._end_turn_embeddings],
                            start_positions=(prefix_pos,),
                            seq_ids=(0,),
                            extract_logits=False,
                            extract_embeddings=False,
                        )
                        prefix_pos += end_len

                if not producer_cancelled and not token.is_cancelled:
                    producer_completed = True

            yield from self.pipeline.run_stream(
                frame_producer=_produce_frames,
                chunk_policy=chunk_policy,
                initial_vocoder_state=initial_vocoder_state,
                telemetry=telemetry,
                emit_empty_final_flush=False,
                stream_started_at=stream_started_at,
            )
            succeeded = producer_completed and not shutdown_flag.is_set()
        finally:
            self._set_active_stream_cancel(None, None)
            try:
                if prefix_prepared and self.slow_stage is not None and not self._closed:
                    self.slow_stage.prefix_cache.finish_request(succeeded=succeeded, target_seq_ids=(0,))
            finally:
                self._request_lock.release()

    def shutdown(self) -> None:
        """按契约 §6 严格逆序幂等释放全部原生资源与 CUDA 流，支持部分初始化失败后安全调用。

        若仍有活动流式请求，先向活跃取消令牌发取消信号并拒绝关闭（不置 ``_closed``、
        不释放任何底层句柄），防止原生 use-after-free。

        Raises:
            RuntimeError: 存在尚未关闭的活动合成请求时抛出。
        """
        if self._closed:
            return
        self._cancel_active_stream()
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("S2ProRuntime 仍有活动合成请求，请先关闭音频生成器再关闭运行时。")
        try:
            self._shutdown_locked()
        finally:
            self._request_lock.release()

    def _shutdown_locked(self) -> None:
        """在已持有 ``_request_lock`` 的前提下按契约 §6 严格逆序幂等释放全部资源。"""
        if self._closed:
            return
        # 必须先关闭流水线并确保无活动请求；严禁吞掉 pipeline.close() 异常后继续销毁底层句柄。
        if self.pipeline is not None:
            self.pipeline.close()
            self.pipeline = None

        self._closed = True
        self._init_warmed = False
        self._active_adapters = ()
        self._known_adapter_keys.clear()
        self._set_active_stream_cancel(None, None)

        # 严格逆序：Vocoder -> Stages(含 PrefixKVCache & Context) -> AdapterPool -> Models/Encoder -> CudaStream。
        cleanup_targets = (
            ("vocoder", self.vocoder, "close"),
            ("slow_stage", self.slow_stage, "close"),
            ("fast_stage", self.fast_stage, "close"),
            ("slow_adapter_pool", self.slow_adapter_pool, "clear"),
            ("fast_adapter_pool", self.fast_adapter_pool, "clear"),
            ("slow_model", self.slow_model, "close"),
            ("fast_model", self.fast_model, "close"),
            ("codec_encoder", self.codec_encoder, "close"),
            ("vocoder_stream", self.vocoder_stream, "close"),
        )
        for name, obj, method in cleanup_targets:
            if obj is None:
                continue
            try:
                getattr(obj, method)()
            except Exception as exc:
                logger.warning("[s2-pro] 关闭 %s 时发生异常：%s", name, exc)

        if self._apple_worker is not None:
            self._apple_worker.close()
            self._apple_worker = None
        self.vocoder = None
        self.slow_stage = None
        self.fast_stage = None
        self.slow_adapter_pool = None
        self.fast_adapter_pool = None
        self.slow_model = None
        self.fast_model = None
        self.codec_encoder = None
        self.vocoder_stream = None
        self.native_core = None
        self._fast_embed_table_f32 = None


__all__ = [
    "DECODER_STATE_ARRAY_PREFIX",
    "SUPPORTED_ADAPTER_STAGES",
    "S2ProRuntime",
    "compute_prompt_fingerprint",
]
