"""StreamVox 统一语音合成引擎门面（五层架构、底座常驻、多音色/LoRA 热切换与双流异步流式合成）。"""

from __future__ import annotations

from .runtime_compat import ensure_openmp_runtime_compat

# 直接 `from streamvox.engine import TTSEngine` 时不会经过包级 `__init__`，
# 因此必须在加载 numpy 与原生推理库前最先执行幂等 OpenMP 兼容注入。
ensure_openmp_runtime_compat(source="streamvox.engine")

import math
from pathlib import Path
from typing import Iterator, Sequence
import uuid

import numpy as np

from .assets.model_bundle import ModelBundleError, load_local_manifest, manifest_path_for
from .assets.voice_bundle import (
    AdapterMount,
    MountedAdapter,
    VoiceProfile,
    load_voice_bundle,
    validate_voice_id,
    voice_manifest_path_for,
)
from .assets.voice_store import VoiceStore
from .backends.device import (
    BackendStatus,
    LlamaBackendName,
    OnnxProviderName,
    PrecisionPolicy,
    build_execution_plan,
    default_engine_precision,
    normalize_llama_backend,
    normalize_onnx_provider,
    normalize_precision_policy,
)
from .families import BaseModelFamily, FamilyRegistry, ModelRuntime, RuntimeInfo, RuntimeRequest, default_registry
from .hardware import assess_and_log_hardware
from .paths import get_default_model_root
from .pipeline.telemetry import StreamTelemetry
from .utils.log import logger
from .variants import canonical_model_id, family_id, manifest_id, select_id


class TTSEngine:
    """StreamVox 统一语音合成引擎。

    提供底座模型常驻加载、L1 克隆音色提取、L2/Hybrid LoRA 音色包热切换与同进程异步流式合成能力。
    """

    model: str
    model_id: str
    model_dir: Path
    sample_rate: int
    family: BaseModelFamily
    runtime: ModelRuntime
    runtime_info: RuntimeInfo
    voices: VoiceStore
    last_telemetry: StreamTelemetry | None

    def __init__(
        self,
        model: str | Path,
        *,
        variant: str = "auto",
        device: str = "auto",
        llama_backend: LlamaBackendName | None = None,
        onnx_provider: OnnxProviderName | None = None,
        precision: PrecisionPolicy | str | None = None,
        n_ctx: int | None = None,
        verify_model_sha256: bool = True,
        fast_verify: bool = False,
        voice_store_dir: str | Path | None = None,
        registry: FamilyRegistry | None = None,
    ) -> None:
        """初始化底座模型运行时、音色仓库与执行计划。

        仅 ``model`` 允许位置传参，其余全部为 keyword-only 参数；初始化收口前会做一次
        O(1) 静态后端核验，显式指定的后端发生回退时立即释放运行时并抛出异常。

        Args:
            model: 已注册模型名、特化版 ID 或本地模型 bundle 目录路径。
            variant: auto 保留所选版本。original 明确选原版，realtime 选择 Mac 实时版。
            device: 通用设备意图（``auto``、``cpu``、``gpu``、``gpu:<N>``）。
            llama_backend: 显式指定的 llama.cpp 后端（``cpu``/``cuda``/``vulkan``/``metal``）。
            onnx_provider: 显式指定的 ONNX Runtime 提供程序（``cpu``/``cuda``/``directml``/``tensorrt``）。
            precision: 精度策略。Apple Silicon 的内置模型默认使用 apple_mixed，其他情况使用 lossless。
            n_ctx: 可选覆盖模型的默认上下文窗口容量。
            verify_model_sha256: 加载前是否核对运行期模型文件 SHA256。
            fast_verify: 是否允许命中已校验元数据票据时跳过全盘重复哈希。
            voice_store_dir: 可选自定义音色存储根目录，默认使用 ``<STREAMVOX_HOME>/voices``，实时版在专属目录中保存。
            registry: 可选自定义模型家族注册表，省略时使用内置共享注册表。

        Raises:
            TypeError: 任一参数类型非法。
            ValueError: 模型名未注册、本地清单缺失或后端/设备参数非法。
            RuntimeError: 显式请求的后端在初始化后发生回退。
        """
        self.device = device
        self.llama_backend = normalize_llama_backend(llama_backend)
        self.onnx_provider = normalize_onnx_provider(onnx_provider)
        if precision is None:
            precision = (
                default_engine_precision(
                    device, llama_backend=self.llama_backend, onnx_provider=self.onnx_provider,
                )
                if registry is None or registry is default_registry else PrecisionPolicy.LOSSLESS
            )
        self.precision = normalize_precision_policy(precision)
        self.n_ctx = self._validate_n_ctx(n_ctx)
        if not isinstance(verify_model_sha256, bool):
            raise TypeError("verify_model_sha256 must be a boolean")
        if not isinstance(fast_verify, bool):
            raise TypeError("fast_verify must be a boolean")
        self.verify_model_sha256 = verify_model_sha256
        self.fast_verify = fast_verify
        self.registry = default_registry if registry is None else registry
        self.last_telemetry = None
        self._closed = False
        self._defer_fallback_shutdown = False

        self.model_id, resolved_model_dir = self._resolve_model_init(model=model, variant=variant)
        resolved_model_name = family_id(self.model_id)
        if self.model_id != resolved_model_name:
            from .breeze_realtime.runtime import realtime_registry
            from .paths import get_streamvox_home

            if self.registry is default_registry:
                self.registry = realtime_registry()
            if voice_store_dir is None:
                voice_store_dir = get_streamvox_home() / self.model_id / "voices"
        # VoiceProfile.model and family validation refer to the shared voice format.
        self.model = resolved_model_name
        self.model_dir = resolved_model_dir
        self.family = self.registry.get(resolved_model_name)

        voice_root = None if voice_store_dir is None else Path(voice_store_dir)
        self.voices = VoiceStore(model=resolved_model_name, root_dir=voice_root)

        hardware_getter = getattr(self.family, "get_hardware_profile", None)
        self.hardware_requirement = None if hardware_getter is None else hardware_getter()
        self.hardware_recommendation = None
        if self.hardware_requirement is not None:
            self.hardware_recommendation = assess_and_log_hardware(
                active_model_name=resolved_model_name,
                requirement=self.hardware_requirement,
            )

        required_backends = getattr(self.family, "required_backends", ("llama", "onnx"))
        self.execution_plan = build_execution_plan(
            device,
            families=required_backends,
            llama_backend=self.llama_backend,
            onnx_provider=self.onnx_provider,
            precision=self.precision,
        )

        if self.precision is PrecisionPolicy.APPLE_MIXED:
            from .backends.apple import require_metal

            require_metal()
        text_cfg_getter = getattr(self.family, "get_text_preprocess_config", None)
        text_preprocess_config = None if text_cfg_getter is None else text_cfg_getter()
        self.runtime = self.family.load_runtime(
            RuntimeRequest(
                model_dir=self.model_dir,
                execution_plan=self.execution_plan,
                n_ctx=self.n_ctx,
                verify_model_sha256=self.verify_model_sha256,
                fast_verify=self.fast_verify,
                text_preprocess_config=text_preprocess_config,
            )
        )
        try:
            warmup_hook = getattr(self.runtime, "warmup_for_init", None)
            if callable(warmup_hook):
                warmup_hook()
            self.sample_rate = int(self.runtime.sample_rate)
            self.runtime_info = self.runtime.runtime_info
            self._verify_requested_backends()
        except BaseException:
            if not self._closed:
                try:
                    self.shutdown()
                except Exception:
                    pass
            raise
        logger.info("✅ [StreamVox] Initialization successful (model=%s)", self.model_id)

    @property
    def actual_backends(self) -> dict[str, object]:
        """O(1) 返回初始化完成的静态后端事实快照，无对象图反射。

        Returns:
            列出实际使用的 llama、onnx、mlx 阶段与当前驻留的 ONNX 会话。
        """
        status = getattr(self.runtime, "backend_status", None)
        if isinstance(status, BackendStatus):
            return status.to_public_dict()
        return BackendStatus().to_public_dict()

    def _find_backend_fallback_error(self) -> str | None:
        """只读核验静态 ``BackendStatus`` 是否满足显式请求后端，不执行关停副作用。"""
        actual = self.actual_backends
        requested = {"llama": self.llama_backend, "onnx": self.onnx_provider}
        for family_name, backend in requested.items():
            if backend is None or family_name not in actual or actual[family_name] == backend:
                continue
            return f"{family_name} 后端发生回退：请求 {backend}，实际 {actual[family_name]}"
        return None

    def _verify_requested_backends(self) -> None:
        """按静态 ``BackendStatus`` 核验显式请求的后端，禁止静默回退到 CPU。

        Raises:
            RuntimeError: 任一显式请求的后端与运行时实际后端不一致时释放引擎并抛出含 ``回退`` 的异常。
        """
        error_msg = self._find_backend_fallback_error()
        if error_msg is None:
            return
        if not self._defer_fallback_shutdown:
            self.shutdown()
        raise RuntimeError(error_msg)

    def _verify_stream_backend(self) -> RuntimeError | None:
        """流内单次静态后端校验：命中回退时暂缓关停，待底层生成器关闭释放请求锁后再执行 shutdown。"""
        self._defer_fallback_shutdown = True
        try:
            self._verify_requested_backends()
            return None
        except RuntimeError as exc:
            if "回退" in str(exc):
                return exc
            raise
        finally:
            self._defer_fallback_shutdown = False

    def _close_stream_and_handle_fallback(self, chunks: object, fallback_error: RuntimeError | None) -> None:
        """先关闭底层音频生成器释放运行时请求锁，再在检测到回退时安全关闭引擎。"""
        close = getattr(chunks, "close", None)
        if callable(close):
            close()
        if fallback_error is None:
            return
        try:
            self.shutdown()
        except Exception as shutdown_error:
            fallback_error.add_note(f"检测到后端回退后关闭运行时失败：{shutdown_error}")

    def _log_telemetry(self, telemetry: StreamTelemetry) -> None:
        """在开启 ``track_performance`` 时输出结构化流式合成遥测日志。"""
        logger.info(
            "[StreamVox][Telemetry] model=%s prefill_ms=%.1f first_chunk_ms=%.1f "
            "total_ms=%.1f audio_s=%.2f rtf=%.3f chunks=%d prefix_hit=%s",
            self.model,
            telemetry.prefill_ms,
            telemetry.first_chunk_ms,
            telemetry.total_ms,
            telemetry.audio_seconds,
            telemetry.rtf,
            telemetry.chunks_emitted,
            telemetry.prefix_cache_hit,
        )

    def create_voice(
        self,
        voice_id: str,
        *,
        audio_path: str | list[str] | None = None,
        audio_data: np.ndarray | list[np.ndarray] | None = None,
        sample_rate: int | list[int] | None = None,
        prompt_text: str | list[str] | None = None,
        speaker_mode: str | None = None,
        persist: bool = True,
        overwrite: bool = False,
    ) -> VoiceProfile:
        """从单条或多条参考音频提取 L1 克隆音色资产，并可选持久化为 VoiceBundle v2。

        Args:
            voice_id: 音色唯一标识。
            audio_path: 单条或多条参考音频路径，与 ``audio_data`` 互斥。
            audio_data: 单条或多条内存参考音频数组，与 ``audio_path`` 互斥。
            sample_rate: 内存音频采样率（Hz）；传入多条波形时可给单值或等长列表。
            prompt_text: 与参考音频对应的转写文本或列表。
            speaker_mode: 仅 ZONOS3。选 reference 把原声参考码与声纹一并保存，默认仅提取声纹。
            persist: 是否写入本地 ``VoiceStore`` 持久化仓库。
            overwrite: 同名音色已存在时是否允许覆盖。

        Returns:
            可直接用于 ``stream(..., voice=...)`` 的 ``VoiceProfile`` 实例。

        Raises:
            RuntimeError: 引擎已关闭或后端发生回退。
            FileExistsError: ``persist=True`` 且同名音色已存在且未开启 ``overwrite``。
            TypeError: 输入参数类型不合法。
            ValueError: 音频来源缺失、互斥冲突或列表长度不一致。
        """
        self._ensure_open()
        cleaned_id = validate_voice_id(voice_id)
        if not isinstance(persist, bool):
            raise TypeError("persist must be a boolean")
        if not isinstance(overwrite, bool):
            raise TypeError("overwrite must be a boolean")
        # 持久化前先查重，避免耗时的参考音频编码与声码器预热做无用功。
        if persist and not overwrite and self.voices.exists(cleaned_id):
            raise FileExistsError(f"音色 {cleaned_id!r} 已存在于模型 {self.model!r} 中")

        self._validate_voice_audio_inputs(
            audio_path=audio_path,
            audio_data=audio_data,
            sample_rate=sample_rate,
            prompt_text=prompt_text,
        )
        effective_sr = self.sample_rate if sample_rate is None else sample_rate
        if speaker_mode is not None and not getattr(self.family, "supports_reference_codes", False):
            raise ValueError("创建音色时的 speaker_mode 仅适用于 ZONOS3")
        profile = self.family.create_voice(
            self.runtime,
            voice_id=cleaned_id,
            sample_rate=effective_sr,
            audio_path=audio_path,
            audio_data=audio_data,
            prompt_text=prompt_text,
            **({"speaker_mode": speaker_mode} if speaker_mode is not None else {}),
        )
        self._verify_requested_backends()
        if persist:
            saved_dir = self.voices.save_profile(profile, overwrite=overwrite)
            profile.bundle_dir = saved_dir
        return profile

    def register_voice(
        self,
        bundle_dir: str | Path,
        *,
        voice_id: str | None = None,
        verify_sha256: bool = True,
        copy_to_store: bool = False,
        overwrite: bool = False,
        preload_adapters: bool = False,
    ) -> VoiceProfile:
        """校验并注册本地 L1 / L2 LoRA / Hybrid 音色包（VoiceBundle v2）。

        Args:
            bundle_dir: 本地音色包根目录路径。
            voice_id: 可选覆盖注册标识；省略时沿用清单内的 ``voice_id``。
            verify_sha256: 是否校验包内权重与热特征文件 SHA256。
            copy_to_store: 为 True 时复制到受管目录；为 False 时仅记录原位引用索引。
            overwrite: 同名音色已存在时是否覆盖。
            preload_adapters: 注册成功后是否立即预加载 LoRA 权重到适配器池。

        Returns:
            加载完成的热态 ``VoiceProfile`` 实例。

        Raises:
            RuntimeError: 引擎已关闭。
            ValueError: 音色包声明了当前模型家族不支持的适配器阶段。
        """
        self._ensure_open()
        expected_fp = getattr(self.runtime_info, "compat_fingerprint", "") or None
        # 落盘注册前先零哈希预检阶段合法性，避免非法 stage_id 污染受管目录或外部注册索引。
        preview = load_voice_bundle(
            bundle_dir,
            expected_model=self.model,
            expected_compat_fingerprint=expected_fp,
            verify_sha256=False,
            include_references=False,
        )
        self._validate_adapter_stages(preview.adapters)
        profile = self.voices.register_bundle(
            bundle_dir,
            voice_id=voice_id,
            expected_compat_fingerprint=expected_fp,
            verify_sha256=verify_sha256,
            copy_to_store=copy_to_store,
            overwrite=overwrite,
        )
        if preload_adapters and profile.adapters:
            self.preload_voice(profile)
        return profile

    def preload_voice(self, voice: str | VoiceProfile) -> None:
        """预加载音色 LoRA，Apple Silicon 上也可预填充支持的参考前缀。

        Args:
            voice: 已注册的音色标识或 ``VoiceProfile`` 对象。

        Raises:
            RuntimeError: 引擎已关闭。
            TypeError: ``voice`` 既不是字符串也不是 ``VoiceProfile``。
            ValueError: 音色不存在、模型不匹配或适配器阶段非法。
        """
        self._ensure_open()
        profile = self._resolve_existing_voice(voice)
        self._validate_adapter_stages(profile.adapters)
        if self.precision is PrecisionPolicy.APPLE_MIXED:
            prepare = getattr(self.runtime, "prepare_reference", None)
            if callable(prepare):
                prepare(profile)
        if not profile.adapters:
            return
        preload = getattr(self.runtime, "preload_adapters", None)
        if callable(preload):
            preload(profile.adapters)

    def evict_voice_adapters(self, voice_id: str) -> None:
        """从运行时适配器池驱逐指定音色关联的 LoRA 句柄，不删除磁盘音色包。

        Args:
            voice_id: 待驱逐的音色标识。
        """
        self._ensure_open()
        cleaned_id = validate_voice_id(voice_id)
        evict = getattr(self.runtime, "evict_adapter", None)
        if callable(evict):
            evict(cleaned_id)

    def list_voices(self) -> list[str]:
        """按字典序返回当前模型下全部已持久化或已注册的音色标识。

        Returns:
            排序后的音色标识列表。
        """
        return self.voices.list_ids()

    def get_voice(self, voice_id: str, *, include_references: bool = True) -> VoiceProfile | None:
        """查询指定音色的完整资产对象。

        Args:
            voice_id: 音色标识。
            include_references: 是否按需读取冷参考音频波形（查询详情默认 True）。

        Returns:
            命中时返回 ``VoiceProfile``，不存在时返回 ``None``。
        """
        cleaned_id = validate_voice_id(voice_id)
        return self.voices.get(cleaned_id, include_references=include_references)

    def delete_voices(self, voice_ids: str | list[str]) -> list[str]:
        """先驱逐运行时残留适配器缓存，再删除受管音色或解除外部音色索引。

        Args:
            voice_ids: 单个音色标识或标识列表。

        Returns:
            实际删除或解除注册的音色标识列表。
        """
        if isinstance(voice_ids, str):
            normalized = [validate_voice_id(voice_ids)]
        elif isinstance(voice_ids, list):
            normalized = [validate_voice_id(item) for item in voice_ids]
        else:
            raise TypeError("voice_ids 必须是字符串或字符串列表")

        evict = getattr(self.runtime, "evict_adapter", None)
        if callable(evict) and not self._closed:
            # 先驱逐运行时适配器句柄再删磁盘，避免活动流持锁拒驱逐时误删磁盘资产。
            for vid in normalized:
                if self.voices.exists(vid):
                    evict(vid)
        return self.voices.delete(normalized)

    def stream(
        self,
        text: str,
        *,
        voice: str | VoiceProfile | None = None,
        adapters: Sequence[AdapterMount] | None = None,
        prompt_audio_path: str | list[str] | None = None,
        prompt_audio_data: np.ndarray | list[np.ndarray] | None = None,
        prompt_audio_sample_rate: int | list[int] | None = None,
        prompt_text: str | list[str] | None = None,
        track_performance: bool = False,
        max_length: int | None = None,
        min_length: int | None = None,
        remove_meaningless_chars: bool = True,
        **model_kwargs: object,
    ) -> Iterator[np.ndarray]:
        """流式合成单声道 ``float32`` PCM 音频块（惰性生成器）。

        调用方未开始消费时不会启动底层模型会话；进入首块输出前执行一次 O(1) 静态后端校验，
        提前 ``close()`` 或发生异常时确保关闭底层生成器并排空资源。

        Args:
            text: 待合成的目标文本。
            voice: 音色标识、``VoiceProfile`` 实例或 ``None``。
            adapters: 可选额外叠加的多 LoRA 挂载指令序列（如音色 LoRA + 风格 LoRA）。
            prompt_audio_path: 临时参考音频路径或路径列表，与 ``prompt_audio_data`` 互斥。
            prompt_audio_data: 临时内存参考音频波形或列表，与 ``prompt_audio_path`` 互斥。
            prompt_audio_sample_rate: 临时内存参考音频采样率或列表。
            prompt_text: 临时参考音频转写文本或列表。
            track_performance: 为 True 时在流结束时输出结构化性能日志，同时始终写入 ``last_telemetry``。
            max_length: 长文本分段单段长度上限。
            min_length: 长文本分段合并短句下限。
            remove_meaningless_chars: 是否清除模型允许字符集之外的无语义字符。
            **model_kwargs: 透传给具体模型家族的私有合成参数。

        Yields:
            单声道 ``float32`` PCM 音频数组，保留底层分块形状与顺序。

        Raises:
            RuntimeError: 引擎已关闭或显式请求的后端发生回退。
            TypeError: ``voice`` 或 ``adapters`` 类型非法。
            ValueError: 音色缺失、模型不匹配或合成参数非法。
        """
        self._ensure_open()
        extra_mounts = self._resolve_adapter_mounts(adapters)
        resolved_voice = self._resolve_stream_voice(
            voice=voice,
            extra_mounts=extra_mounts,
            prompt_audio_path=prompt_audio_path,
            prompt_audio_data=prompt_audio_data,
            prompt_audio_sample_rate=prompt_audio_sample_rate,
            prompt_text=prompt_text,
        )
        self._validate_adapter_stages(resolved_voice.adapters)

        # 仅在调用方未指定分块时使用运行时建议。显式分块参数仍遵循模型的原有约定。
        options = getattr(self.runtime, "default_chunk_options", None)
        if isinstance(options, dict) and not model_kwargs.keys() & options.keys():
            model_kwargs.update(options)
        if (
            prompt_text is not None and prompt_audio_path is None and prompt_audio_data is None
            and getattr(self.family, "supports_continuation", False)
        ):
            if "transcript" in model_kwargs:
                raise ValueError("请只指定一次 prompt_text")
            model_kwargs["transcript"] = "".join(prompt_text) if isinstance(prompt_text,list) else prompt_text
        normalized_kwargs = self.family.normalize_synthesize_kwargs(
            max_length=max_length,
            min_length=min_length,
            remove_meaningless_chars=remove_meaningless_chars,
            **model_kwargs,
        )
        telemetry = StreamTelemetry()
        self.last_telemetry = telemetry

        chunks = self.family.synthesize(
            self.runtime,
            text=text,
            voice=resolved_voice,
            adapters=extra_mounts,
            telemetry=telemetry,
            **normalized_kwargs,
        )
        # 仅在首个音频块产出前（或空流结束前）执行一次 O(1) 静态后端核验：
        # 命中回退时先在 finally 中关闭底层生成器释放非重入请求锁，再执行 self.shutdown() 并上抛回退异常。
        fallback_error: RuntimeError | None = None
        verified = False
        try:
            for chunk in chunks:
                if not verified:
                    verified = True
                    fallback_error = self._verify_stream_backend()
                    if fallback_error is not None:
                        break
                yield np.asarray(chunk, dtype=np.float32)
            if not verified:
                fallback_error = self._verify_stream_backend()
        finally:
            self._close_stream_and_handle_fallback(chunks, fallback_error)
            if track_performance:
                self._log_telemetry(telemetry)
        if fallback_error is not None:
            raise fallback_error

    def shutdown(self) -> None:
        """幂等关闭底层模型运行时并释放音色热缓存。

        仅在底层 ``runtime.shutdown()`` 成功释放后才标记引擎为已关闭，
        避免活动流持锁拒关后导致重试 ``shutdown()`` 被提前短路而泄漏显存与原生句柄。
        """
        if self._closed:
            return
        self.runtime.shutdown()
        self._closed = True
        self.voices.clear_memory_cache()

    def __enter__(self) -> "TTSEngine":
        """支持上下文管理器入口。"""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """退出上下文管理器时自动释放全部运行时资源。"""
        del exc_info
        self.shutdown()

    def _ensure_open(self) -> None:
        """拦截已关闭引擎上的推理与音色提取调用。"""
        if self._closed:
            raise RuntimeError("TTSEngine 已关闭，不能继续执行操作。")

    @staticmethod
    def _validate_n_ctx(n_ctx: int | None) -> int | None:
        """校验可选上下文容量覆盖值，显式拒绝布尔值。"""
        if n_ctx is None:
            return None
        if isinstance(n_ctx, bool) or not isinstance(n_ctx, int):
            raise TypeError("n_ctx must be an integer or None")
        return n_ctx

    def _resolve_model_init(self, *, model: str | Path | None, variant: str = "auto") -> tuple[str, Path]:
        """解析单参数 ``model`` 为 ``(安装 ID, 本地 bundle 绝对目录)``。"""
        if model is None:
            raise ValueError("model is required")
        if isinstance(model, Path):
            model_str = str(model)
        elif isinstance(model, str):
            model_str = model if model in self.registry else canonical_model_id(model)
        else:
            raise TypeError("model must be a string or Path")
        if not model_str.strip():
            raise ValueError("model is required")

        # A bare registered name remains a selector even when the process is started
        # inside the model store. Explicit paths must always match their own manifest.
        requested_id = None
        if isinstance(model, str) and family_id(model_str) in self.registry:
            requested_id = model_str = select_id(model_str, variant)
        if self._looks_like_model_dir(model_str):
            resolved_dir = Path(model_str).expanduser().resolve()
            manifest_model = self._resolve_model_name_from_manifest(resolved_dir)
            if requested_id is not None and manifest_model != requested_id:
                raise ValueError("模型目录与指定的安装 ID 不一致")
            if select_id(manifest_model, variant) != manifest_model:
                raise ValueError("指定版本与本地模型目录不一致")
            self._ensure_supported_model(manifest_model)
            return manifest_model, resolved_dir

        model_str = select_id(model_str, variant)
        self._ensure_supported_model(model_str)
        resolved_dir = self._ensure_downloaded_model(model_str)
        return model_str, resolved_dir

    @staticmethod
    def _looks_like_model_dir(model: str) -> bool:
        """判断 ``model`` 参数更像本地目录路径还是注册模型名。"""
        if Path(model).expanduser().exists():
            return True
        return "/" in model or "\\" in model or model.startswith(".")

    @staticmethod
    def _resolve_model_name_from_manifest(model_dir: Path) -> str:
        """从本地 bundle 的 ``manifest.json`` 提取并校验模型名称。"""
        try:
            manifest = load_local_manifest(model_dir)
        except ModelBundleError as exc:
            raise ValueError(
                f"model_dir {model_dir} does not contain a valid {manifest_path_for(model_dir).name}"
            ) from exc

        if "apple" in manifest:
            from .assets.apple import validate_runtime

            validate_runtime(manifest["apple"])
        model_name = manifest.get("model")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(f"local manifest in {model_dir} is missing a valid model field")
        return manifest_id(manifest)

    def _ensure_supported_model(self, model_name: str) -> None:
        """在入口校验模型名是否已在当前注册表中登记。"""
        base = family_id(model_name)
        if base not in self.registry:
            raise ValueError(f"unsupported model: {model_name}")
        check_backend = getattr(self.registry.get(base), "validate_execution_options", None)
        if check_backend is not None:
            check_backend(self.device, self.precision, self.llama_backend, self.onnx_provider)
        if base != model_name and self.precision is not PrecisionPolicy.APPLE_MIXED:
            raise ValueError("实时版需要 Apple Silicon、Metal 和 apple_mixed 精度")

    def _ensure_downloaded_model(self, model_name: str) -> Path:
        """优先复用默认目录下的已下载模型；缺失时按需触发 ModelScope 下载。"""
        default_model_root = get_default_model_root()
        candidate_dir = default_model_root / model_name
        if manifest_path_for(candidate_dir).exists():
            manifest_model = self._resolve_model_name_from_manifest(candidate_dir)
            if manifest_model != model_name:
                raise ValueError(
                    f"default model directory {candidate_dir} belongs to {manifest_model!r}, expected {model_name!r}"
                )
            return candidate_dir

        # 延迟导入下载模块，避免 `python -m streamvox.assets.download` 触发 runpy 重复加载告警。
        from .assets.download import download_model

        result = download_model(
            model=model_name,
            source="modelscope",
            target=str(default_model_root),
            variant="auto" if self.precision is PrecisionPolicy.APPLE_MIXED else "universal",
        )
        return result.target_dir.resolve()

    def _resolve_existing_voice(self, voice: str | VoiceProfile) -> VoiceProfile:
        """将已注册音色名或内存 ``VoiceProfile`` 校验并解析为热态音色资产。"""
        if isinstance(voice, VoiceProfile):
            if voice.model != self.model:
                raise ValueError(f"音色模型不匹配：期望 {self.model!r}，实际 {voice.model!r}")
            return voice
        if not isinstance(voice, str):
            raise TypeError("voice must be a string or VoiceProfile")
        profile = self.voices.get(voice, include_references=False)
        if profile is None:
            raise ValueError(f"模型 {self.model!r} 中不存在音色 {voice!r}")
        return profile

    def _resolve_adapter_mounts(self, adapters: Sequence[AdapterMount] | None) -> tuple[MountedAdapter, ...]:
        """将请求级 ``AdapterMount`` 序列解析为带缩放系数和阶段过滤的 ``MountedAdapter`` 元组。"""
        if not adapters:
            return ()
        expected_fp = getattr(self.runtime_info, "compat_fingerprint", "") or None
        resolved: list[MountedAdapter] = []
        for mount in adapters:
            if not isinstance(mount, AdapterMount):
                raise TypeError("adapters 的每一项都必须是 AdapterMount 实例")
            if isinstance(mount.scale, bool) or not isinstance(mount.scale, (int, float)) or not math.isfinite(mount.scale):
                raise ValueError(f"AdapterMount.scale 必须是有限实数：{mount.scale!r}")

            source_profile = self._load_adapter_mount_profile(mount.voice_id, expected_fp=expected_fp)
            if not source_profile.adapters:
                raise ValueError(f"音色 {mount.voice_id!r} 不包含可挂载的 LoRA 适配器")

            stage_filter = None if mount.stages is None else set(mount.stages)
            for item in source_profile.adapters:
                if stage_filter is not None and item.stage_id not in stage_filter:
                    continue
                resolved.append(
                    MountedAdapter(
                        adapter_id=item.adapter_id,
                        stage_id=item.stage_id,
                        format=item.format,
                        path=item.path,
                        sha256=item.sha256,
                        scale=float(item.scale) * float(mount.scale),
                    )
                )
        self._validate_adapter_stages(resolved)
        return tuple(resolved)

    def _load_adapter_mount_profile(
        self,
        voice_ref: str | Path,
        *,
        expected_fp: str | None,
    ) -> VoiceProfile:
        """解析 ``AdapterMount.voice_id``（既支持本地 VoiceBundle 目录，也支持已注册音色名）。"""
        if isinstance(voice_ref, Path):
            return load_voice_bundle(
                voice_ref,
                expected_model=self.model,
                expected_compat_fingerprint=expected_fp,
                verify_sha256=False,
                include_references=False,
            )
        if not isinstance(voice_ref, str) or not voice_ref.strip():
            raise TypeError("AdapterMount.voice_id 必须是非空字符串或 Path")
        candidate_dir = Path(voice_ref).expanduser()
        if voice_manifest_path_for(candidate_dir).is_file():
            return load_voice_bundle(
                candidate_dir,
                expected_model=self.model,
                expected_compat_fingerprint=expected_fp,
                verify_sha256=False,
                include_references=False,
            )
        profile = self.voices.get(voice_ref, include_references=False)
        if profile is None:
            raise ValueError(f"模型 {self.model!r} 中未找到适配器音色 {voice_ref!r}")
        return profile

    def _validate_adapter_stages(self, mounts: Sequence[MountedAdapter]) -> None:
        """校验所有待挂载适配器阶段均属于当前模型家族声明的支持集合。"""
        if not mounts:
            return
        supported = getattr(self.family, "supported_adapter_stages", None)
        if not supported:
            return
        supported_set = set(supported)
        for mount in mounts:
            if mount.stage_id not in supported_set:
                raise ValueError(
                    f"模型 {self.model!r} 不支持适配器阶段 {mount.stage_id!r}，允许集合：{tuple(supported)}"
                )

    def _resolve_stream_voice(
        self,
        *,
        voice: str | VoiceProfile | None,
        extra_mounts: Sequence[MountedAdapter],
        prompt_audio_path: str | list[str] | None,
        prompt_audio_data: np.ndarray | list[np.ndarray] | None,
        prompt_audio_sample_rate: int | list[int] | None,
        prompt_text: str | list[str] | None,
    ) -> VoiceProfile:
        """按「内存对象 -> 热缓存音色 -> 临时参考构建 -> 默认音色/纯 LoRA」顺序解析本次请求音色。"""
        if isinstance(voice, VoiceProfile):
            if voice.model != self.model:
                raise ValueError(f"voice model mismatch: expected {self.model!r}, got {voice.model!r}")
            return voice
        if voice is not None and not isinstance(voice, str):
            raise TypeError("voice must be a string, VoiceProfile, or None")

        if isinstance(voice, str):
            cached = self.voices.get(voice, include_references=False)
            if cached is not None:
                return cached

        if prompt_audio_path is not None or prompt_audio_data is not None:
            transient_id = voice if isinstance(voice, str) else f"__transient__{uuid.uuid4().hex}"
            self._validate_voice_audio_inputs(
                audio_path=prompt_audio_path,
                audio_data=prompt_audio_data,
                sample_rate=prompt_audio_sample_rate,
                prompt_text=prompt_text,
            )
            effective_sr = self.sample_rate if prompt_audio_sample_rate is None else prompt_audio_sample_rate
            return self.family.create_voice(
                self.runtime,
                voice_id=transient_id,
                sample_rate=effective_sr,
                audio_path=prompt_audio_path,
                audio_data=prompt_audio_data,
                prompt_text=prompt_text,
            )

        if isinstance(voice, str):
            raise ValueError(
                f"voice {voice!r} does not exist for model {self.model}, and no prompt_audio was provided"
            )

        default_factory = getattr(self.family, "create_default_voice", None)
        default_voice = None if not callable(default_factory) else default_factory(self.runtime)
        if default_voice is not None:
            return default_voice
        if extra_mounts:
            return VoiceProfile(
                voice_id=f"__lora__{uuid.uuid4().hex}",
                model=self.model,
                kind="lora",
                sample_rate=self.sample_rate,
                base_compat_fingerprint=getattr(self.runtime_info, "compat_fingerprint", ""),
            )
        raise ValueError("voice, adapters, or prompt_audio input is required")

    def _validate_voice_audio_inputs(
        self,
        *,
        audio_path: str | list[str] | None,
        audio_data: np.ndarray | list[np.ndarray] | None,
        sample_rate: int | list[int] | None,
        prompt_text: str | list[str] | None,
    ) -> None:
        """校验单参考与多参考音频通用形态，将模型专属约束留给具体家族处理。"""
        if audio_path is not None and audio_data is not None:
            raise ValueError("provide either audio_path or audio_data, not both")
        if audio_path is None and audio_data is None:
            raise ValueError("audio_path or audio_data is required")

        is_list_mode = any(isinstance(val, list) for val in (audio_path, audio_data, sample_rate, prompt_text))
        if not is_list_mode:
            self._validate_single_audio_inputs(
                audio_path=audio_path,
                audio_data=audio_data,
                sample_rate=sample_rate,
                prompt_text=prompt_text,
            )
            return

        expected_count = self._validate_list_audio_source(audio_path=audio_path, audio_data=audio_data)
        if audio_data is not None and sample_rate is None:
            raise ValueError("sample_rate is required when audio_data is provided")
        self._validate_list_sample_rate(sample_rate=sample_rate, expected_count=expected_count)
        self._validate_list_prompt_text(prompt_text=prompt_text, expected_count=expected_count)

    @staticmethod
    def _validate_single_audio_inputs(
        *,
        audio_path: object,
        audio_data: object,
        sample_rate: object,
        prompt_text: object,
    ) -> None:
        """校验单参考音频输入的互斥、必填采样率与基础类型。"""
        if audio_path is None and sample_rate is None:
            raise ValueError("sample_rate is required when audio_data is provided")
        if audio_path is not None and not isinstance(audio_path, str):
            raise TypeError("audio_path must be a string or None")
        if audio_data is not None and not isinstance(audio_data, np.ndarray):
            raise TypeError("audio_data must be a numpy.ndarray or None")
        if sample_rate is not None and (isinstance(sample_rate, bool) or not isinstance(sample_rate, int)):
            raise TypeError("sample_rate must be an int or None")
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise TypeError("prompt_text must be a string or None")

    @staticmethod
    def _validate_list_audio_source(*, audio_path: object, audio_data: object) -> int | None:
        """校验列表模式下的音频来源项并返回预期音频条数。"""
        if isinstance(audio_path, list):
            if not audio_path:
                raise ValueError("audio_path list must not be empty")
            if any(not isinstance(item, str) or not item for item in audio_path):
                raise TypeError("each audio_path item must be a non-empty string")
            return len(audio_path)
        if audio_path is not None:
            if not isinstance(audio_path, str):
                raise TypeError("audio_path must be a string or list[str]")
            return None
        if isinstance(audio_data, list):
            if not audio_data:
                raise ValueError("audio_data list must not be empty")
            if any(not isinstance(item, np.ndarray) for item in audio_data):
                raise TypeError("each audio_data item must be a numpy.ndarray")
            return len(audio_data)
        if not isinstance(audio_data, np.ndarray):
            raise TypeError("audio_data must be a numpy.ndarray or list[numpy.ndarray]")
        return None

    @staticmethod
    def _validate_list_sample_rate(*, sample_rate: object, expected_count: int | None) -> None:
        """校验列表模式下的采样率列表长度与元素类型。"""
        if isinstance(sample_rate, list):
            if expected_count is not None and len(sample_rate) != expected_count:
                raise ValueError("sample_rate list length must match prompt audio list length")
            if any(isinstance(item, bool) or not isinstance(item, int) for item in sample_rate):
                raise TypeError("each sample_rate item must be an int")
            return
        if sample_rate is not None and (isinstance(sample_rate, bool) or not isinstance(sample_rate, int)):
            raise TypeError("sample_rate must be an int, list[int], or None")

    @staticmethod
    def _validate_list_prompt_text(*, prompt_text: object, expected_count: int | None) -> None:
        """校验列表模式下的转写文本列表长度与元素类型。"""
        if isinstance(prompt_text, list):
            if expected_count is not None and len(prompt_text) != expected_count:
                raise ValueError("prompt_text list length must match prompt audio list length")
            if any(not isinstance(item, str) for item in prompt_text):
                raise TypeError("each prompt_text item must be a string")
            return
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise TypeError("prompt_text must be a string, list[str], or None")


__all__ = ["TTSEngine"]
