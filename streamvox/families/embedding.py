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


def _embedding_key(names):
    if "emb" in names:
        return "emb"
    if len(names) == 1:
        return names[0]
    raise ValueError("speaker_embedding 需要名为 emb 的数组或唯一的数组")


def load_array(value, *, name):
    """兼容上游 NumPy 特征文件，禁止反序列化 pickle。"""
    if not isinstance(value, (str, Path)):
        return np.asarray(value)
    result = np.load(Path(value), allow_pickle=False)
    if isinstance(result, np.lib.npyio.NpzFile):
        with result:
            if name != "speaker_embedding":
                raise ValueError(f"{name} 需要 NumPy .npy 文件")
            return result[_embedding_key(result.files)]
    return result


def speaker_vectors(value, *, multiple=False):
    data = load_array(value, name="speaker_embedding")
    if data.dtype.names:
        data = data[_embedding_key(data.dtype.names)]
    if data.dtype.kind not in "iuf":
        raise ValueError("speaker_embedding 应为实数数组")
    data = np.squeeze(data)
    if data.ndim == 2 and len(data):
        # ZONOS3 以多条参考的均值表征同一人。Ming 逐个插入独立的说话人位置。
        vectors = np.stack([_speaker(row) for row in data])
        return vectors if multiple else _speaker(vectors.mean(axis=0))
    return _speaker(data)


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
        self.ckpt = ckpt
        self.reference_cache = {}
        self.optional_assets = set()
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
            metadata={
                "precision": plan.precision.value,
                "speaker_mode": "embedding",
                "modes": family.modes,
            },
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
                self.reference_cache.clear()
                if self._gpu:
                    self._gpu.close()
                if self._worker:
                    self._worker.close()


class EmbeddingFamily:
    """声纹、原声前缀和续读共享同一套音色生命周期与分包策略。"""

    model_name: str
    stages: tuple[str, ...]
    host_stages = ()
    supported_adapter_stages = ()
    required_backends = ()
    wrappers = ()
    supports_continuation = False
    supports_multiple_references = False
    modes = ("embedding",)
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

    def resolve_mode(self, mode, settings):
        mode = "embedding" if mode is None else mode
        if mode not in self.modes:
            raise ValueError(f"{self.model_name} 不支持 mode={mode!r}")
        return mode

    def create_voice(
        self,
        runtime,
        *,
        voice_id,
        sample_rate,
        audio_path=None,
        audio_data=None,
        prompt_text=None,
        speaker_mode=None,
    ):
        if speaker_mode is not None and (
            not getattr(self, "supports_reference_codes", False) or speaker_mode not in self.modes
        ):
            raise ValueError("speaker_mode 需要 embedding 或 reference")
        count = (
            len(audio_path)
            if isinstance(audio_path, list)
            else (len(audio_data) if isinstance(audio_data, list) else 1)
        )
        if count > 1 and not self.supports_multiple_references:
            raise ValueError(f"{self.model_name} 每次仅接受一条参考音频")

        def entry(value, index):
            if not isinstance(value, list):
                return value
            if len(value) != count:
                raise ValueError("参考音频、采样率和转写的列表长度必须一致")
            return value[index]

        if isinstance(prompt_text, list):
            if not all(isinstance(item, str) and item.strip() for item in prompt_text):
                raise ValueError("prompt_text 列表需要每段的完整转写")
            transcript = "".join(prompt_text).strip()
        elif isinstance(prompt_text, str) or prompt_text is None:
            transcript = (prompt_text or "").strip() or None
        else:
            raise TypeError("prompt_text 必须是字符串或字符串列表")

        references, vectors = [], []
        with runtime.request():
            for index in range(count):
                data = entry(audio_data, index)
                rate = entry(sample_rate, index)
                if audio_path is not None:
                    data, rate = read_audio_file(Path(entry(audio_path, index)))
                pcm = load_and_resample_audio(
                    audio_data=data,
                    sample_rate=rate,
                    target_sample_rate=runtime.sample_rate,
                )
                if not np.any(pcm):
                    raise ValueError("需要一条非静音、无非有限值的参考语音")
                speaker_pcm = pcm
                if self.speaker_rate != runtime.sample_rate:
                    speaker_pcm = load_and_resample_audio(
                        audio_data=data,
                        sample_rate=rate,
                        target_sample_rate=self.speaker_rate,
                    )
                vectors.append(_speaker(runtime.call(runtime.network.speaker, speaker_pcm)))
                own = (
                    entry(prompt_text, index)
                    if isinstance(prompt_text, list)
                    else transcript
                    if count == 1
                    else None
                )
                references.append(
                    build_voice_reference(
                        audio=pcm, sample_rate=runtime.sample_rate, index=index, prompt_text=own
                    )
                )
            arrays = {"speaker_embedding": vectors[0] if count == 1 else np.stack(vectors)}
            meta = {"prompt_text": transcript}
            if speaker_mode == "reference":
                arrays["speaker_reference_codes"] = self.reference_codes(runtime, references[0].audio)
                meta["speaker_mode"] = "reference"
            if self.supports_continuation and transcript:
                arrays["prompt_latent"] = runtime.call(
                    runtime.network.encode_prompt, np.concatenate([r.audio for r in references])
                )
        return VoiceProfile(
            voice_id=voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays=arrays,
            prompt_meta=meta,
            references=tuple(references),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def stored_audio(self, voice):
        """仅在补做参考编码时读取冷资产，不让常规声纹合成访问 WAV 文件。"""
        if not voice.references and voice.bundle_dir:
            from ..assets.voice_bundle import load_voice_bundle

            voice = load_voice_bundle(
                voice.bundle_dir,
                expected_model=voice.model,
                include_references=True,
                expected_compat_fingerprint=voice.base_compat_fingerprint or None,
            )
        if not voice.references or voice.sample_rate != 44100:
            raise ValueError("音色中没有保留参考录音，请重新提供参考音频")
        return np.concatenate([ref.audio for ref in voice.references])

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
        mode=None,
        controls=None,
        speaker_embedding=None,
        **model_options,
    ) -> dict[str, Any]:
        for name, value in (("stream", stream), ("remove_meaningless_chars", remove_meaningless_chars)):
            if not isinstance(value, bool):
                raise TypeError(f"{name} 必须为布尔值")
        if controls is not None and not isinstance(controls, Mapping):
            raise TypeError("controls 必须是字典")
        limit = self.default_max_length if max_length is None else integer("max_length", max_length)
        settings = self.model_options(dict(controls or {}), **model_options)
        mode = self.resolve_mode(mode, settings)
        if speaker_embedding is not None:
            settings["speaker_embedding"] = speaker_vectors(
                speaker_embedding, multiple=self.supports_multiple_references
            )
        initial = self.initial_frames(settings) if chunk_frames is None else self.default_first_chunk
        return dict(
            max_length=limit,
            min_length=min(12, limit)
            if min_length is None
            else integer("min_length", min_length, 0, limit),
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

    def voice_inputs(self, runtime, voice, mode, options):
        del runtime, mode
        supplied = options.pop("speaker_embedding", None)
        if voice.prompt_meta.get("design"):
            return supplied, None, None
        if supplied is not None:
            raise ValueError("speaker_embedding 与 voice / prompt_audio 不能同时使用")
        value = voice.prompt_arrays.get("speaker_embedding")
        return speaker_vectors(value, multiple=self.supports_multiple_references), None, None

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
        if options.get("raw_text"):
            segments = [text]
        else:
            if remove_meaningless_chars:
                text = clean_text(text, special_token_wrappers=self.wrappers)
            separate = options.get("split_sentences")
            if separate is None:
                separate = mode == "reference" or (
                    mode == "auto" and voice.prompt_meta.get("speaker_mode") == "reference"
                )
            segments = segment_text(
                text,
                None,
                max_length,
                min_length,
                special_token_wrappers=self.wrappers,
                separate_sentences=separate,
            )
        if not segments:
            raise ValueError("文本清理后为空")
        with runtime.request():
            started = time.perf_counter()
            embedding, latent, transcript = self.voice_inputs(runtime, voice, mode, options)
            buffered = []
            try:
                for idx, segment in enumerate(segments):
                    # Ming 的声音设计长文用第一段固定后续音色，只在需要时保留第一段。
                    anchor = [] if idx == 0 and len(segments) > 1 and options.get("anchor_first") else None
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
                            if anchor is not None:
                                anchor.append(pcm.copy())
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
                    if anchor:
                        embedding, latent = self.encode_anchor(runtime, np.concatenate(anchor))
                        transcript = segment
                        options["speaker_slots"] = 1
                if not stream:
                    if telemetry is not None:
                        telemetry.chunks_emitted = 1
                        telemetry.first_chunk_ms = (time.perf_counter() - started) * 1000
                    yield np.concatenate(buffered)
            finally:
                if telemetry is not None:
                    telemetry.total_ms = (time.perf_counter() - started) * 1000
