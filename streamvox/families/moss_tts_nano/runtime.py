"""编排 MOSS-TTS-Nano 双路径运行时（GGUF 优先 / ONNX 兼容）、异步声码器与严格逆序资源释放。"""

from __future__ import annotations

from functools import partial
import os
from pathlib import Path
import threading
import time
from typing import TYPE_CHECKING, Iterator, Literal, Sequence

if TYPE_CHECKING:
    from .apple import MossAppleRunner

import numpy as np

from ...assets.model_bundle import apple_components, validate_local_bundle
from ...backends.device import (
    BackendStatus,
    ExecutionPlan,
    ExecutionTarget,
    LlamaBackendResolution,
    OnnxBackendResolution,
    PrecisionPolicy,
    packaged_llama_gpu_backends,
    select_llama_backend,
    select_onnx_backend,
)
from ...backends.ort.graph_runner import OrtGraphRunner
from ...backends.ort.session import OrtSessionConfig
from ...pipeline.chunking import ChunkPolicy
from ...pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ...utils.log import logger
from ..base import RuntimeInfo
from ..text_processing import TextPreprocessConfig
from .common import (
    MossGgufAssets,
    MossOnnxBundle,
    compute_moss_compat_fingerprint,
    discover_moss_gguf_assets,
    load_moss_onnx_bundle,
    resolve_llama_bin_dir,
    resolve_moss_cpu_thread_partition,
)
from .gguf_runner import MossGenerationOptions, MossGgufRunner
from .onnx_runner import MossOnnxRunner
from .prompt_builder import MossAudioEncoder, MossPromptBuilder
from .spec import (
    MOSS_TTS_NANO_ONNX_SPEC,
    MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG,
    MossTTSNanoConfig,
    MossTTSNanoModelSpec,
    load_moss_tts_nano_config,
    preprocess_moss_text,
)
from .vocoder import MossStreamingVocoder


def _resolve_codec_decode_backend(
    onnx_resolution: OnnxBackendResolution,
    onnx_target: ExecutionTarget,
) -> Literal["cpu", "cuda", "dml", "tensorrt"]:
    """为 MOSS Codec Decode Step 确定稳定后端（Windows 自动选到 DML 时定向回退 CPU，显式请求不回退）。"""
    if os.name == "nt" and onnx_resolution.backend == "dml" and onnx_target.backend_preference is None:
        logger.info("[Moss Nano] Windows 自动模式检测到 DirectML，将 Codec Decode Step 定向回退到 CPU。")
        return "cpu"
    return onnx_resolution.backend


def _derive_llama_target(execution_plan: ExecutionPlan, onnx_target: ExecutionTarget) -> ExecutionTarget:
    """从执行计划获取 ``llama`` 目标；若调用方仅提供 ``onnx`` 目标，则按其设备模式安全推导。"""
    existing = execution_plan.get("llama")
    if existing is not None:
        return existing
    return ExecutionTarget(
        family="llama",
        mode=onnx_target.mode,
        device_index=onnx_target.device_index,
        backend_preference=None,
    )


class MossTTSNanoRuntime:
    """实现 ``ModelRuntime`` 协议的 MOSS-TTS-Nano 五层统一运行时。

    核心职责：
    1. 自动探测目录中的 ``starcoder2`` GGUF 四件套（或按 ``gguf_dir`` 显式指定），优先启用
       ``MossGgufRunner``（``AutoregressiveStage`` + ``PrefixKVCache`` + ``DepthPredictorStage`` +
       ``llama_set_adapters_lora``）；未转换存量包自动无缝切入深度优化的 ``MossOnnxRunner``；
    2. 通过 ``UnifiedStreamingPipeline``（同进程单持久 Vocoder 线程 + 独立 ``CudaStream``）
       与 ``MossStreamingVocoder``（GPU 常驻 52 状态乒乓缓冲）实现双流真并行重叠；
    3. 初始化阶段构建 O(1) 静态 ``BackendStatus``（零热路径反射），关闭阶段严格遵守契约 §6 逆序释放。

    Args:
        model_dir: 本地 MOSS 模型 bundle 根目录。
        execution_plan: 跨组件设备意图与精度门禁计划。
        model_spec: 模型规格描述。
        n_ctx: 可选 Global 上下文容量覆盖。
        verify_model_sha256: 是否执行运行期资产 SHA256 校验。
        fast_verify: 是否启用快速校验票据。
        text_preprocess_config: 可选覆盖的分段规则配置。
        gguf_dir: 可选显式指定的 ``starcoder2`` GGUF 四件套目录。
        force_onnx: 为 True 时跳过 GGUF 自动探测，强制使用存量 ONNX 执行器。
        llama_bin_dir: 可选显式 ``llama.cpp`` 原生库目录（兼容 git worktree）。
        config: 可选注入的 ``MossTTSNanoConfig``。
    """

    _second_chunk_frames: int | None = None

    def __init__(
        self,
        *,
        model_dir: Path,
        execution_plan: ExecutionPlan,
        model_spec: MossTTSNanoModelSpec = MOSS_TTS_NANO_ONNX_SPEC,
        n_ctx: int | None = None,
        verify_model_sha256: bool = True,
        fast_verify: bool = False,
        text_preprocess_config: TextPreprocessConfig | None = None,
        gguf_dir: Path | None = None,
        force_onnx: bool = False,
        llama_bin_dir: Path | None = None,
        config: MossTTSNanoConfig | None = None,
    ) -> None:
        self.model_name = model_spec.model_name
        self.model_spec = model_spec
        self.bundle_root = Path(model_dir).expanduser().resolve()
        self.ckpt_root = self.bundle_root / "ckpt"
        self.execution_plan = execution_plan
        self.precision: PrecisionPolicy = execution_plan.precision
        self.text_preprocess_config = text_preprocess_config or MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG
        self.config = load_moss_tts_nano_config() if config is None else config

        # 所有持有的资源句柄先置空，保证部分初始化失败时 shutdown() 可安全逆序清理。
        self.prompt_builder: MossPromptBuilder | None = None
        self.runner: MossGgufRunner | MossOnnxRunner | MossAppleRunner | None = None
        self.vocoder: MossStreamingVocoder | None = None
        self.pipeline: UnifiedStreamingPipeline | None = None
        self.gguf_assets: MossGgufAssets | None = None
        self.execution_mode: Literal["gguf", "onnx", "mlx"] = "onnx"
        self._request_lock = threading.Lock()
        self._active_token: CancellationToken | None = None
        self._warmed_up = False
        self._closed = False

        try:
            validation = validate_local_bundle(
                self.bundle_root,
                self.model_name,
                verify_model_sha256=verify_model_sha256,
                fast_verify=fast_verify,
            )
            self.bundle: MossOnnxBundle = load_moss_onnx_bundle(self.ckpt_root)

            onnx_target = execution_plan.get("onnx")
            if onnx_target is None:
                raise ValueError("MOSS-TTS-Nano 执行计划缺少 onnx 目标。")
            onnx_res = select_onnx_backend(target=onnx_target, model_label=self.model_name)
            codec_decode_backend = _resolve_codec_decode_backend(onnx_res, onnx_target)
            onnx_device_id = 0 if onnx_res.device_index is None else int(onnx_res.device_index)
            use_tf32 = False

            native = apple_components(
                validation, self.ckpt_root, "moss_transformer",
                enabled=self.precision is PrecisionPolicy.APPLE_MIXED and not force_onnx and gguf_dir is None,
            )
            audio_native=apple_components(validation,self.ckpt_root,"moss_codec",enabled=bool(native))
            if not force_onnx and not native:
                self.gguf_assets = discover_moss_gguf_assets(
                    self.ckpt_root,
                    config=self.config,
                    explicit_dir=gguf_dir,
                    variants=validation.variants,
                )

            llama_res: LlamaBackendResolution | None = None
            if native:
                self.execution_mode = "mlx"
                is_llm_gpu = True
            elif self.gguf_assets is not None:
                self.execution_mode = "gguf"
                llama_target = _derive_llama_target(execution_plan, onnx_target)
                bin_dir = resolve_llama_bin_dir(llama_bin_dir)
                packaged = packaged_llama_gpu_backends(bin_dir) if bin_dir is not None else None
                llama_res = select_llama_backend(
                    target=llama_target,
                    model_label=self.model_name,
                    strict_explicit=True,
                    packaged_backends=packaged,
                )
                is_llm_gpu = llama_res.backend != "cpu"
            else:
                if self.precision is PrecisionPolicy.APPLE_MIXED:
                    logger.warning(
                        "[Moss Nano] 当前模型包仅使用原版 ONNX。需要 Metal 时请加载含 ckpt/gguf 的完整模型包。"
                    )
                self.execution_mode = "onnx"
                is_llm_gpu = onnx_res.backend != "cpu"

            thread_partition = resolve_moss_cpu_thread_partition(
                is_llm_gpu=is_llm_gpu,
                is_codec_gpu=(codec_decode_backend != "cpu"),
            )

            # 参考音频编码器仅在 create_voice 冷路径运行，按分区线程配置即可。
            codec_dir = self.bundle.codec_meta_path.parent
            encode_cfg = OrtSessionConfig(
                backend=onnx_res.backend,
                device_id=onnx_device_id,
                intra_op_threads=thread_partition.llm_threads if onnx_res.backend == "cpu" else 1,
                inter_op_threads=1,
                allow_spinning=(onnx_res.backend == "cpu"),
                enable_mem_pattern=True,
                use_tf32=use_tf32,
            )
            make_encoder = partial(OrtGraphRunner, codec_dir / self.bundle.codec_meta["files"]["encode"], encode_cfg)
            if audio_native:
                from ...backends.apple.moss_codec import MossEncoder
                make_encoder=partial(MossEncoder,audio_native["moss_codec"])
            apple_gpu = self.execution_mode in {"mlx", "gguf"} and self.precision is PrecisionPolicy.APPLE_MIXED
            encoder = MossAudioEncoder(
                bundle=self.bundle,
                codec_encode_runner=None if apple_gpu else make_encoder(),
                codec_encode_factory=make_encoder if apple_gpu else None,
            )
            self.prompt_builder = MossPromptBuilder(bundle=self.bundle, encoder=encoder)

            if native:
                from .apple import MossAppleRunner
                self.runner = MossAppleRunner(native["moss_transformer"], self.config)
            elif self.gguf_assets is not None:
                assert llama_res is not None
                llama_target = _derive_llama_target(execution_plan, onnx_target)
                self.runner = MossGgufRunner(
                    model_name=self.model_name,
                    bundle=self.bundle,
                    gguf_assets=self.gguf_assets,
                    config=self.config,
                    llama_target=llama_target,
                    precision=self.precision,
                    thread_partition=thread_partition,
                    n_ctx=n_ctx,
                    llama_bin_dir=llama_bin_dir,
                    llama_resolution=llama_res,
                )
            else:
                self.runner = MossOnnxRunner(
                    bundle=self.bundle,
                    shared_onnx=self.precision is PrecisionPolicy.APPLE_MIXED,
                    config=self.config,
                    backend=onnx_res.backend,
                    device_id=onnx_device_id,
                    thread_partition=thread_partition,
                    use_tf32=use_tf32,
                )

            warmup_sizes = (self.config.first_chunk_frames, self.config.steady_chunk_frames)
            # 默认首包只覆盖 80 ms，第二包先交付两帧再恢复四帧，避免等待整块耗尽首包。
            self._second_chunk_frames = 2 if apple_gpu and warmup_sizes == (1, 4) else None
            if self._second_chunk_frames is not None:
                warmup_sizes += (self._second_chunk_frames,)
            if audio_native:
                from ...backends.apple.moss_codec import MossDecoder
                self.vocoder=MossDecoder(audio_native["moss_codec"],warmup_sizes)
            else:
                self.vocoder = MossStreamingVocoder(
                    bundle=self.bundle,
                    backend=codec_decode_backend,
                    device_id=onnx_device_id,
                    intra_op_threads=thread_partition.codec_threads,
                    use_tf32=use_tf32,
                    warmup_chunk_sizes=warmup_sizes,
                )
            self.pipeline = UnifiedStreamingPipeline(
                self.vocoder,
                max_inflight_chunks=(
                    1 if self.precision is PrecisionPolicy.APPLE_MIXED else self.config.max_inflight_chunks
                ),
                thread_name_prefix="streamvox-moss-vocoder",
            )

            self.sample_rate = int(self.vocoder.sample_rate)
            compat_fp = validation.compat_fingerprint or compute_moss_compat_fingerprint(
                self.bundle, self.gguf_assets, native=bool(native)
            )

            # 初始化阶段一次性构建静态后端事实快照，彻底杜绝热路径反射遍历。
            onnx_sessions: dict[str, tuple[str, ...]] = {} if audio_native else {
                "codec_decode_step": self.vocoder.providers,
            }
            if encoder.providers:
                onnx_sessions["codec_encode"] = encoder.providers
            if isinstance(self.runner, MossOnnxRunner):
                onnx_sessions.update(self.runner.session_providers)

            self.backend_status = BackendStatus(
                llama_backend=self.runner.llama_backend if isinstance(self.runner, MossGgufRunner) else None,
                llama_device_id=self.runner.llama_device_id if isinstance(self.runner, MossGgufRunner) else None,
                onnx_backend=None if audio_native else onnx_res.backend,
                onnx_device_id=onnx_res.device_index,
                onnx_sessions=onnx_sessions,
                mlx_stages=(("global_lm", "local_lm", "audio_heads")
                             + (("codec_encoder","codec_decoder") if audio_native else ())) if native else (),
            )

            self.runtime_info = RuntimeInfo(
                model=self.model_name,
                family=model_spec.family_name,
                bundle_loaded=True,
                asset_count=len(validation.asset_paths),
                compat_fingerprint=compat_fp,
                metadata={
                    "model_dir": str(self.bundle_root),
                    "engine_mode": self.execution_mode,
                    "shared_onnx": str(
                        self.execution_mode == "onnx" and self.precision is PrecisionPolicy.APPLE_MIXED
                    ).lower(),
                    "llama_backend": str(self.backend_status.llama_backend or "none"),
                    "onnx_backend": str(self.backend_status.onnx_backend or "none"),
                    "sample_rate": str(self.sample_rate),
                    "precision": self.precision.value,
                },
            )
            logger.info(
                "[Moss Nano] 运行时就绪：模式=%s llama=%s onnx=%s sample_rate=%d P核分区(llm=%d, codec=%d)",
                self.execution_mode,
                self.backend_status.llama_backend or "none",
                self.backend_status.onnx_backend or "none",
                self.sample_rate,
                thread_partition.llm_threads,
                thread_partition.codec_threads,
            )
        except BaseException:
            self.shutdown()
            raise

    def warmup_for_init(self) -> None:
        """在引擎初始化收口前执行最小单帧与双流声码器预热，失败时负责清理自身并上抛。"""
        self._ensure_open()
        if self._warmed_up:
            return
        assert self.prompt_builder is not None and self.runner is not None and self.pipeline is not None
        try:
            logger.info("[Moss Nano] 开始初始化预热（模式=%s）", self.execution_mode)
            warmup_req = self.prompt_builder.build_request(
                text="。",
                mode="continuation",
                prompt_text=None,
                prompt_audio_codes=None,
            )
            self.runner.warmup(warmup_req)
            self.pipeline.warmup_vocoder()
            self._warmed_up = True
            logger.info("[Moss Nano] 初始化预热完成")
        except BaseException:
            self.shutdown()
            raise

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 ``global_lm`` / ``local_lm`` 阶段的动态 LoRA 适配器。

        Args:
            mounts: 待生效的适配器挂载序列。

        Raises:
            RuntimeError: 运行时已关闭，或存在活动流式请求时抛出（防止解码中途切换 LoRA 污染当前音色）。
        """
        self._ensure_open()
        assert self.runner is not None
        # 与流式合成共用请求锁：活动请求期间切换 LoRA 会让剩余解码步跑在错误音色上，并与原生解码竞态。
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("MOSS-TTS-Nano 存在活动流式请求，禁止中途切换 LoRA。")
        try:
            self._ensure_open()
            assert self.runner is not None
            self.runner.mount_adapters(mounts)
        finally:
            self._request_lock.release()

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """提前将指定音色的 LoRA 权重载入 LRU 句柄池。

        Args:
            mounts: 待预热的适配器挂载序列。

        Raises:
            RuntimeError: 运行时已关闭，或存在活动流式请求时抛出（防止预热触发 LRU 淘汰释放活动句柄）。
        """
        self._ensure_open()
        # 预热可能触发适配器池 LRU 淘汰并释放活动上下文正在引用的原生句柄，必须与流式合成互斥。
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("MOSS-TTS-Nano 存在活动流式请求，禁止中途预热 LoRA。")
        try:
            self._ensure_open()
            assert self.runner is not None
            self.runner.preload_adapters(mounts)
        finally:
            self._request_lock.release()

    def evict_adapter(self, voice_id: str) -> None:
        """从运行时适配器池中驱逐指定音色关联的 LoRA 句柄。

        Args:
            voice_id: 待驱逐的音色标识。

        Raises:
            RuntimeError: 运行时已关闭，或存在活动流式请求时抛出（防止释放正在解码中使用的 LoRA 句柄）。
        """
        self._ensure_open()
        assert self.runner is not None
        # 驱逐会释放原生 LoRA 句柄，活动请求期间执行将导致解码访问已释放权重。
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("MOSS-TTS-Nano 存在活动流式请求，禁止中途驱逐 LoRA。")
        try:
            self._ensure_open()
            assert self.runner is not None
            self.runner.evict_adapter(voice_id)
        finally:
            self._request_lock.release()

    def synthesize_stream(
        self,
        *,
        text: str,
        mode: str,
        prompt_audio_codes: np.ndarray | None,
        prompt_text: str | None = None,
        adapters: Sequence[MountedAdapter] = (),
        options: MossGenerationOptions,
        max_length: int,
        min_length: int,
        remove_meaningless_chars: bool = False,
        balanced_phrases: bool = False,
        first_chunk_frames: int | None = None,
        steady_chunk_frames: int | None = None,
        telemetry: StreamTelemetry | None = None,
    ) -> Iterator[np.ndarray]:
        """执行文本分段、适配器挂载与双流异步声码器解码，逐块产出单声道 ``float32`` PCM。

        Args:
            text: 待合成目标文本。
            mode: ``voice_clone`` 或 ``continuation``。
            prompt_audio_codes: 可选参考音频码本 ``[T, 16]``。
            prompt_text: 可选 ``continuation`` 模式参考文本。
            adapters: 本次请求要挂载的全部适配器序列。
            options: 采样参数与最大帧数配置。
            max_length: 文本分段最大 token 预算。
            min_length: 过短分段合并下限。
            remove_meaningless_chars: 是否过滤无意义符号。
            first_chunk_frames: 可选覆盖的首包帧数。
            steady_chunk_frames: 可选覆盖的稳态每块帧数。
            telemetry: 可选结构化埋点对象，由调用方传入并原地汇总。

        Yields:
            非空连续一维 ``float32`` 48kHz 单声道 PCM 音频块。
        """
        self._ensure_open()
        assert self.prompt_builder is not None and self.runner is not None and self.pipeline is not None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text 必须为非空字符串。")

        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError("MOSS-TTS-Nano 当前已有活动流式请求，禁止并发重入。")

        request_t0 = time.perf_counter()
        first_chunk_recorded = False
        if telemetry is not None:
            telemetry.prefill_ms = 0.0
            telemetry.first_chunk_ms = 0.0
            telemetry.total_ms = 0.0
            telemetry.audio_seconds = 0.0
            telemetry.frames_generated = 0
            telemetry.chunks_emitted = 0
            telemetry.ar_ms = 0.0
            telemetry.vocoder_ms = 0.0
            telemetry.prefix_cache_hit = False

        try:
            self._ensure_open()
            self.runner.mount_adapters(adapters)
            if telemetry is not None:
                telemetry.active_adapters = self.runner.active_adapter_ids

            preprocess_res = preprocess_moss_text(
                text=text,
                tokenizer=self.prompt_builder.sp_model,
                max_length=max_length,
                min_length=min_length,
                config=self.text_preprocess_config,
                remove_meaningless_chars=remove_meaningless_chars,
            )
            if not preprocess_res.segments:
                raise ValueError("文本预处理后无有效可合成内容。")

            chunk_policy = ChunkPolicy(
                steady_frames=int(steady_chunk_frames or self.config.steady_chunk_frames),
                first_chunk_frames=int(first_chunk_frames or self.config.first_chunk_frames),
                second_chunk_frames=(
                    self._second_chunk_frames
                    if first_chunk_frames is None and steady_chunk_frames is None else None
                ),
            )

            segments=preprocess_res.segments
            if balanced_phrases:
                from .phrases import balanced
                segments=balanced(preprocess_res.cleaned_text,self.prompt_builder.sp_model,max_length)
            for seg_idx, segment in enumerate(segments):
                if self._closed:
                    break
                request = self.prompt_builder.build_request(
                    text=segment,
                    mode=mode,
                    prompt_text=prompt_text,
                    prompt_audio_codes=prompt_audio_codes,
                )
                seg_options = MossGenerationOptions(
                    max_new_frames=options.max_new_frames,
                    do_sample=options.do_sample,
                    text_temperature=options.text_temperature,
                    audio_temperature=options.audio_temperature,
                    audio_top_p=options.audio_top_p,
                    audio_top_k=options.audio_top_k,
                    audio_repetition_penalty=options.audio_repetition_penalty,
                    # 仅在首个分段重置随机数种子，后续分段延续同一确定性 RNG 序列。
                    seed=options.seed if seg_idx == 0 else None,
                    end_guard=options.end_guard,
                )
                previous_prefill = telemetry.prefill_ms if telemetry is not None else 0.0
                seg_tel = StreamTelemetry() if telemetry is not None else None

                def _make_producer(token: CancellationToken, req=request, opts=seg_options, st=seg_tel):
                    self._active_token = token
                    assert self.runner is not None
                    return self.runner.generate_frames(
                        req,
                        options=opts,
                        cancel_token=token,
                        telemetry=st,
                    )

                stream_iter = self.pipeline.run_stream(
                    frame_producer=_make_producer,
                    chunk_policy=chunk_policy,
                    telemetry=seg_tel,
                    stream_started_at=request_t0 if seg_idx == 0 else None,
                )
                try:
                    for audio_chunk in stream_iter:
                        if not first_chunk_recorded and telemetry is not None:
                            first_chunk_recorded = True
                            telemetry.first_chunk_ms = (time.perf_counter() - request_t0) * 1000.0
                            # 播放端收到首包时即区分预填充和持续生成成本。
                            assert seg_tel is not None
                            telemetry.prefill_ms = previous_prefill + seg_tel.prefill_ms
                            telemetry.prefix_cache_hit |= seg_tel.prefix_cache_hit
                        yield audio_chunk
                finally:
                    stream_iter.close()
                    self._active_token = None
                    if telemetry is not None and seg_tel is not None:
                        telemetry.prefill_ms = previous_prefill + seg_tel.prefill_ms
                        telemetry.ar_ms += seg_tel.ar_ms
                        telemetry.vocoder_ms += seg_tel.vocoder_ms
                        telemetry.frames_generated += seg_tel.frames_generated
                        telemetry.chunks_emitted += seg_tel.chunks_emitted
                        telemetry.audio_seconds += seg_tel.audio_seconds
                        telemetry.prefix_cache_hit = bool(telemetry.prefix_cache_hit or seg_tel.prefix_cache_hit)
        finally:
            self._active_token = None
            if telemetry is not None:
                telemetry.total_ms = (time.perf_counter() - request_t0) * 1000.0
            self._request_lock.release()

    def _ensure_open(self) -> None:
        """卫语句拦截关闭后的调用。"""
        if self._closed:
            raise RuntimeError("MOSS-TTS-Nano 运行时已关闭。")

    def shutdown(self) -> None:
        """严格按契约 §6 逆序幂等释放全部资源，并允许部分初始化失败后安全调用。

        Raises:
            RuntimeError: 存在活动流式请求时先发送取消信号并拒绝释放，防止底层原生对象 use-after-free。
        """
        if self._closed:
            return

        # 1. 立即通知在途生成器取消。
        token = self._active_token
        if token is not None:
            token.cancel()

        # 若仍有流式生成器持锁，严禁置 _closed 或释放原生资源，防止跨线程 use-after-free。
        if not self._request_lock.acquire(blocking=False):
            raise RuntimeError(
                "MOSS-TTS-Nano 仍有活动合成请求，已发送取消信号，请先关闭音频生成器后再调用 shutdown()。"
            )
        try:
            if self._closed:
                return
            self._closed = True
            self._release_resources_locked()
        finally:
            self._request_lock.release()

    def _release_resources_locked(self) -> None:
        """在持有请求互斥锁的前提下按契约 §6 逆序释放全部底层资源。"""
        # 2. 关闭异步流水线（等待 Vocoder 线程排空并关闭声码器及其独立 CudaStream）。
        if self.pipeline is not None:
            try:
                self.pipeline.close()
            except Exception as exc:
                logger.warning("[Moss Nano] 关闭异步声码器流水线时忽略异常：%s", exc)
            self.pipeline = None
            self.vocoder = None
        elif self.vocoder is not None:
            try:
                self.vocoder.close()
            except Exception as exc:
                logger.warning("[Moss Nano] 关闭声码器时忽略异常：%s", exc)
            self.vocoder = None

        # 3-7. 关闭主执行器（内部按 PrefixCache -> Context/Adapters -> AdapterPool -> Models/ORT -> CudaStream 逆序）。
        if self.runner is not None:
            try:
                self.runner.close()
            except Exception as exc:
                logger.warning("[Moss Nano] 关闭主执行器时忽略异常：%s", exc)
            self.runner = None

        # 关闭参考音频编码器会话。
        if self.prompt_builder is not None:
            try:
                self.prompt_builder.close()
            except Exception as exc:
                logger.warning("[Moss Nano] 关闭参考编码器时忽略异常：%s", exc)
            self.prompt_builder = None


__all__ = ["MossTTSNanoRuntime"]
