"""声纹条件 TTS 的公共音色、生命周期和流式调度。模型计算各自独立。"""

from __future__ import annotations

import math
import sys
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from ..assets.model_bundle import ModelBundleError, validate_local_bundle
from ..assets.prompt_audio import (
    build_voice_reference,
    load_and_resample_audio,
    read_audio_file,
)
from ..assets.upstream import FILES
from ..assets.voice_bundle import VoiceProfile
from ..backends.device import BackendStatus, PrecisionPolicy, parse_device_spec
from ..pipeline.chunking import ChunkPolicy
from ..pipeline.scheduler import UnifiedStreamingPipeline
from ..pipeline.telemetry import StreamTelemetry
from .base import RuntimeInfo, RuntimeRequest
from .text_processing import TextPreprocessConfig, clean_text, segment_text

EMOTIONS = {
    "happy": "高兴",
    "sad": "悲伤",
    "angry": "愤怒",
    "neutral": "中性",
    "fearful": "恐惧",
    "disgusted": "厌恶",
    "surprised": "惊讶",
}


def integer(name, value, low=1, high=2**31 - 1):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} 必须是 [{low}, {high}] 范围内的整数")
    return value


def number(name, value, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{name} 必须是 [{low}, {high}] 范围内的有限数值")
    return float(value)


def emotion_code(value):
    if not isinstance(value, str):
        raise TypeError("emotion 必须为字符串")
    return next((k for k, v in EMOTIONS.items() if v == value), value.lower())


def _speaker(value) -> np.ndarray:
    embedding = np.asarray(value, dtype=np.float32)
    if (
        embedding.shape != (192,)
        or not np.isfinite(embedding).all()
        or not 0 < np.linalg.norm(embedding) < math.inf
    ):
        raise ValueError("speaker_embedding 必须是非零、有限的 192 维声纹")
    return embedding


def cuda_devices() -> int:
    """仅在装有 CUDA 依赖的主机探测驱动，CPU 和 Metal 路径不加载。"""
    if sys.platform not in ("win32", "linux"):
        return 0
    from ..backends.voice_cuda import device_count

    return device_count()


class EmbeddingRuntime:
    sample_rate = 44100

    def __init__(self, family, request: RuntimeRequest):
        self.model_name = family.model_name
        plan = request.execution_plan
        metal = plan.precision is PrecisionPolicy.APPLE_MIXED
        onnx = plan.get("onnx")
        cuda_id = family.validate_execution_options(
            plan.raw_device,
            plan.precision,
            None,
            onnx.backend_preference if onnx else None,
        )
        bundle = validate_local_bundle(
            request.model_dir,
            self.model_name,
            request.verify_model_sha256,
            fast_verify=request.fast_verify,
        )
        ckpt = request.model_dir / "ckpt"
        required = [ckpt / name for name in FILES[self.model_name] if name != "LICENSE"]
        for path in required:
            if path.resolve() not in bundle.asset_paths:
                raise ModelBundleError(f"模型清单缺少必要的运行文件 {path.name}")
        self.runtime_info = RuntimeInfo(
            self.model_name,
            type(family).__name__,
            True,
            len(bundle.asset_paths),
            bundle.compat_fingerprint or f"{self.model_name}:speaker-v1",
            metadata={"precision": plan.precision.value, "speaker_mode": "embedding"},
        )
        self._lock = threading.Lock()
        self._closed = False
        self._worker = None
        self._gpu = None
        if metal:
            from ..backends.apple.inference_thread import InferenceThread

            self._worker = InferenceThread(self.model_name)
        try:
            if cuda_id is not None:
                from ..backends.voice_cuda import VoiceDevice

                self._gpu = VoiceDevice(cuda_id, plan.precision)
                self.network = family.load_cuda_network(ckpt, self._gpu, request.n_ctx)
            else:
                self.network = self.call(family.load_network, ckpt, metal, request.n_ctx)
            providers = self.network.providers
            self.backend_status = BackendStatus(
                mlx_stages=family.stages if metal else (),
                numpy_stages=family.host_stages if self._gpu else (() if metal else family.stages),
                cuda_stages=family.cuda_stages if self._gpu else (),
                cuda_device_id=cuda_id,
                onnx_backend="cpu" if providers else None,
                onnx_sessions={"speaker_encoder": providers} if providers else {},
            )
            self.pipeline = UnifiedStreamingPipeline(
                self.network.vocoder,
                thread_name_prefix=f"{self.model_name}-vocoder",
                frame_executor=self._worker.executor if self._worker else None,
                max_inflight_chunks=2 if self._gpu else 1,
            )
        except BaseException:
            if self._gpu:
                self._gpu.close()
            if self._worker:
                self._worker.close()
            raise

    @contextmanager
    def request(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("当前仍有活动的推理请求，请先关闭生成器")
        try:
            if self._closed:
                raise RuntimeError("模型已关闭")
            yield
        finally:
            self._lock.release()

    def call(self, fn, *args):
        return self._worker.call(fn, *args) if self._worker else fn(*args)

    def warmup_for_init(self):
        self.call(self.network.warmup)
        self.pipeline.warmup_vocoder()

    def mount_adapters(self, mounts):
        if mounts:
            raise ValueError(f"{self.model_name} 暂不支持 LoRA")

    preload_adapters = mount_adapters

    def evict_adapter(self, voice_id):
        """声纹只存在于 VoiceProfile，运行时没有额外适配器句柄。"""
        return

    def shutdown(self):
        if self._closed:
            return
        with self.request():
            self._closed = True
            try:
                self.pipeline.close()
            finally:
                self.pipeline = self.network = None
                if self._gpu:
                    self._gpu.close()
                if self._worker:
                    self._worker.close()


class EmbeddingFamily:
    """保存声纹作为可复用条件。只有显式续读时才向生成器提供参考语音。"""

    model_name: str
    stages: tuple[str, ...]
    host_stages = ()
    supported_adapter_stages = ()
    required_backends = ()
    wrappers = ()
    supports_continuation = False
    speaker_rate = 44100
    default_max_length = 128
    default_first_chunk = 2
    transition_count = 1

    def validate_execution_options(self, device, precision, llama_backend, onnx_provider):
        if llama_backend is not None:
            raise ValueError(f"{self.model_name} 不使用 llama.cpp，请移除 llama_backend")
        if onnx_provider is not None and ("onnx" not in self.required_backends or onnx_provider != "cpu"):
            raise ValueError(f"{self.model_name} 不支持 onnx_provider={onnx_provider!r}")
        if precision is PrecisionPolicy.NATIVE_BF16:
            raise ValueError(f"{self.model_name} 不支持 native_bf16")
        spec = parse_device_spec(device)
        if spec.mode == "cpu":
            return None
        if precision is PrecisionPolicy.APPLE_MIXED:
            if spec.device_index not in (None, 0):
                raise ValueError("Metal 仅支持设备 0")
            return None
        index = spec.device_index or 0
        if cuda_devices() > index:
            return index
        if spec.mode == "gpu":
            raise ValueError(f"CUDA 设备 {index} 不可用，请核对驱动并安装 streamvox[onnx-cuda]")
        return None

    def get_hardware_profile(self):
        return None

    def get_text_preprocess_config(self):
        return TextPreprocessConfig(special_token_wrappers=self.wrappers)

    def load_runtime(self, request):
        return EmbeddingRuntime(self, request)

    def load_network(self, root: Path, metal: bool, n_ctx: int | None):
        raise NotImplementedError

    def model_options(self, controls, **model_options):
        raise NotImplementedError

    def create_voice(
        self, runtime, *, voice_id, sample_rate, audio_path=None, audio_data=None, prompt_text=None
    ):
        if any(isinstance(x, list) for x in (sample_rate, audio_path, audio_data, prompt_text)):
            raise ValueError(f"{self.model_name} 每次仅接受一条参考音频")
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise TypeError("prompt_text 必须是字符串")
        prompt_text = (prompt_text or "").strip() or None
        with runtime.request():
            if audio_path is not None and audio_data is None:
                audio_data, sample_rate = read_audio_file(Path(audio_path))
                audio_path = None
            pcm = load_and_resample_audio(
                audio_path=audio_path,
                audio_data=audio_data,
                sample_rate=sample_rate,
                target_sample_rate=runtime.sample_rate,
            )
            if not np.isfinite(pcm).all() or not pcm.size or not np.any(pcm):
                raise ValueError("需要一条非静音、无非有限值的参考语音")
            speaker_pcm = pcm
            if self.speaker_rate != runtime.sample_rate:
                speaker_pcm = load_and_resample_audio(
                    audio_data=audio_data,
                    sample_rate=sample_rate,
                    target_sample_rate=self.speaker_rate,
                )
            arrays = {"speaker_embedding": _speaker(runtime.call(runtime.network.speaker, speaker_pcm))}
            if self.supports_continuation and prompt_text:
                arrays["prompt_latent"] = runtime.call(runtime.network.encode_prompt, pcm)
        return VoiceProfile(
            voice_id=voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays=arrays,
            prompt_meta={"prompt_text": prompt_text},
            references=(
                build_voice_reference(audio=pcm, sample_rate=runtime.sample_rate, prompt_text=prompt_text),
            ),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def create_default_voice(self, runtime):
        return VoiceProfile(
            "__design__",
            self.model_name,
            "prompt",
            runtime.sample_rate,
            prompt_meta={"design": True},
        )

    def initial_vocoder_state(self, options):
        return None

    def initial_frames(self, options):
        return self.default_first_chunk

    def normalize_synthesize_kwargs(
        self,
        *,
        max_length=None,
        min_length=None,
        remove_meaningless_chars=True,
        seed=None,
        stream=True,
        chunk_frames=None,
        first_chunk_frames=None,
        max_frames=512,
        mode="embedding",
        controls=None,
        **model_options,
    ) -> dict[str, Any]:
        for name, value in (("stream", stream), ("remove_meaningless_chars", remove_meaningless_chars)):
            if not isinstance(value, bool):
                raise TypeError(f"{name} 必须为布尔值")
        if mode != "embedding" and not (mode == "continuation" and self.supports_continuation):
            raise ValueError(f"{self.model_name} 不支持 mode={mode!r}")
        if controls is not None and not isinstance(controls, Mapping):
            raise TypeError("controls 必须是字典")
        limit = self.default_max_length if max_length is None else integer("max_length", max_length)
        settings = self.model_options(dict(controls or {}), **model_options)
        initial = self.initial_frames(settings) if chunk_frames is None else self.default_first_chunk
        return dict(
            max_length=limit,
            min_length=min(12, limit) if min_length is None else integer("min_length", min_length, 0, limit),
            remove_meaningless_chars=remove_meaningless_chars,
            stream=stream,
            mode=mode,
            chunk_policy=ChunkPolicy(
                steady_frames=4 if chunk_frames is None else integer("chunk_frames", chunk_frames, 1, 32),
                second_chunk_frames=2 if chunk_frames is None and first_chunk_frames is None else None,
                second_chunk_count=self.transition_count,
                first_chunk_frames=initial
                if first_chunk_frames is None
                else integer("first_chunk_frames", first_chunk_frames, 1, 32),
            ),
            max_frames=integer("max_frames", max_frames, 1, 2000),
            seed=None if seed is None else integer("seed", seed, 0, 2**32 - 1),
            **settings,
        )

    def synthesize(
        self,
        runtime,
        *,
        text,
        voice,
        adapters=(),
        telemetry=None,
        max_length,
        min_length,
        remove_meaningless_chars,
        stream,
        mode,
        chunk_policy,
        **options,
    ) -> Iterator[np.ndarray]:
        runtime.mount_adapters((*adapters, *voice.adapters))
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text 不能为空")
        if (
            voice.base_compat_fingerprint
            and voice.base_compat_fingerprint != runtime.runtime_info.compat_fingerprint
        ):
            raise ValueError("音色与当前模型不兼容")
        embedding = (
            None
            if voice.prompt_meta.get("design")
            else _speaker(voice.prompt_arrays.get("speaker_embedding"))
        )
        latent = transcript = None
        if mode == "continuation":
            latent = voice.prompt_arrays.get("prompt_latent")
            transcript = voice.prompt_meta.get("prompt_text")
            if (
                not isinstance(transcript, str)
                or not transcript.strip()
                or latent is None
                or latent.ndim != 2
                or latent.shape[1] != 64
                or not len(latent)
                or not np.isfinite(latent).all()
            ):
                raise ValueError("续读需要同时提供参考语音和准确的 prompt_text")
        if remove_meaningless_chars:
            text = clean_text(text, special_token_wrappers=self.wrappers)
        segments = segment_text(text, None, max_length, min_length, special_token_wrappers=self.wrappers)
        if not segments:
            raise ValueError("文本清理后为空")
        with runtime.request():
            started = time.perf_counter()
            buffered = []
            try:
                for idx, segment in enumerate(segments):
                    settings = options
                    if options["seed"] is not None:
                        settings = dict(options, seed=(options["seed"] + idx) % 2**32)
                    part = StreamTelemetry()
                    producer = partial(
                        runtime.network.generate,
                        segment,
                        embedding,
                        prompt_text=transcript,
                        prompt_latent=latent,
                        options=settings,
                        telemetry=part,
                    )
                    chunks = runtime.pipeline.run_stream(
                        frame_producer=producer,
                        chunk_policy=chunk_policy,
                        telemetry=part,
                        emit_empty_final_flush=True,
                        initial_vocoder_state=self.initial_vocoder_state(settings),
                    )
                    try:
                        for pcm in chunks:
                            if pcm.ndim != 1 or not np.isfinite(pcm).all():
                                raise RuntimeError("声码器输出无效")
                            if stream:
                                yield pcm
                            else:
                                buffered.append(pcm)
                    finally:
                        chunks.close()
                        if telemetry is not None:
                            if idx == 0:
                                telemetry.first_chunk_ms = part.first_chunk_ms
                            telemetry.prefill_ms += part.prefill_ms
                            telemetry.ar_ms += part.ar_ms
                            telemetry.vocoder_ms += part.vocoder_ms
                            telemetry.frames_generated += part.frames_generated
                            telemetry.chunks_emitted += part.chunks_emitted if stream else 0
                            telemetry.audio_seconds += part.audio_seconds
                    if not part.chunks_emitted:
                        raise RuntimeError("模型未生成有效音频，请调整控制参数或 seed")
                if not stream:
                    if telemetry is not None:
                        telemetry.chunks_emitted = 1
                        telemetry.first_chunk_ms = (time.perf_counter() - started) * 1000
                    yield np.concatenate(buffered)
            finally:
                if telemetry is not None:
                    telemetry.total_ms = (time.perf_counter() - started) * 1000
