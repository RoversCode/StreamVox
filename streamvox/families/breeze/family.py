"""实现 Breeze TTS 2 薄模型家族声明，衔接引擎、音色资产与高性能混合运行时。"""

from __future__ import annotations

import math
from numbers import Integral, Real
from pathlib import Path
from typing import Iterator, Literal, Sequence

import numpy as np

from ...assets.prompt_audio import build_voice_reference, load_and_resample_audio
from ...assets.voice_bundle import VoiceProfile
from ...hardware import ModelFootprintProfile
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ..base import RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .runtime import BreezeRuntime
from .spec import BREEZE_TTS_2_GGUF_SPEC, BreezeTTS2GGUFModelSpec
from .templates import normalize_speaker_slot


class BreezeTTS2GGUFFamily:
    """实现 ``BaseModelFamily`` 协议的 Breeze TTS 2 模型家族入口。

    Args:
        text_encoder_backend: 文本编码器主干执行后端（``auto`` / ``cpu`` / ``cuda``）。
        audio_encoder_backend: 参考音频编码器执行后端（``auto`` / ``cpu`` / ``cuda``）。
    """

    spec: BreezeTTS2GGUFModelSpec = BREEZE_TTS_2_GGUF_SPEC
    model_name: str = BREEZE_TTS_2_GGUF_SPEC.model_name
    required_backends = BREEZE_TTS_2_GGUF_SPEC.required_backends
    supported_adapter_stages = BREEZE_TTS_2_GGUF_SPEC.supported_adapter_stages

    def __init__(
        self,
        *,
        text_encoder_backend: Literal["auto", "cpu", "cuda"] = "auto",
        audio_encoder_backend: Literal["auto", "cpu", "cuda"] = "auto",
    ) -> None:
        if text_encoder_backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("text_encoder_backend 必须为 auto、cpu 或 cuda。")
        if audio_encoder_backend not in {"auto", "cpu", "cuda"}:
            raise ValueError("audio_encoder_backend 必须为 auto、cpu 或 cuda。")
        self.text_encoder_backend = text_encoder_backend
        self.audio_encoder_backend = audio_encoder_backend

    def get_hardware_profile(self) -> ModelFootprintProfile:
        """返回面向硬件体检的资源档位建议。"""
        extra = (
            " 使用 CUDA FP32 文本主干时另需约 2.61GiB 显存（开启 NATIVE_BF16 变体可减半）。"
            if self.text_encoder_backend != "cpu"
            else ""
        )
        return ModelFootprintProfile(
            profile_id=self.spec.hardware_profile_id,
            parameter_billion=self.spec.parameter_billion,
            quantization="gguf-q8_0/bf16/f32+onnx-f32/bf16",
            min_vram_gb=self.spec.min_vram_gb,
            recommended_vram_gb=self.spec.recommended_vram_gb,
            min_ram_gb=self.spec.min_ram_gb,
            recommended_ram_gb=self.spec.recommended_ram_gb,
            notes=self.spec.notes + extra,
        )

    def get_text_preprocess_config(self) -> TextPreprocessConfig | None:
        """保留 Breeze 原生事件与语气标记（如 ``[笑]``、``(laugh)``），不做通用清理。"""
        return None

    def load_runtime(self, request: RuntimeRequest) -> BreezeRuntime:
        """按统一 ``RuntimeRequest`` 加载并初始化 ``BreezeRuntime``。

        Args:
            request: 引擎传入的模型目录、执行计划、上下文与校验配置。

        Returns:
            已完成初始化的 ``BreezeRuntime`` 实例。
        """
        return BreezeRuntime(
            model_dir=Path(request.model_dir),
            execution_plan=request.execution_plan,
            verify_model_sha256=request.verify_model_sha256,
            fast_verify=request.fast_verify,
            n_ctx=request.n_ctx,
            text_encoder_backend=self.text_encoder_backend,
            audio_encoder_backend=self.audio_encoder_backend,
        )

    def create_voice(
        self,
        runtime: BreezeRuntime,
        *,
        voice_id: str,
        sample_rate: int | list[int],
        audio_path: str | list[str] | None = None,
        audio_data: np.ndarray | list[np.ndarray] | None = None,
        prompt_text: str | list[str] | None = None,
    ) -> VoiceProfile:
        """从单条参考音频与完整转录构建 L1 音色资产并预热主干参考前缀。

        Args:
            runtime: 已加载的 ``BreezeRuntime``。
            voice_id: 唯一音色标识。
            sample_rate: 内存音频采样率；文件输入由音频文件头读取真实采样率。
            audio_path: 单条参考音频文件路径（与 ``audio_data`` 互斥）。
            audio_data: 单条参考音频波形数组（与 ``audio_path`` 互斥）。
            prompt_text: 与整段参考音频完全对应的非空转录文本。

        Returns:
            包含 16 码本编码热特征与冷参考资料的 ``VoiceProfile``。
        """
        self._validate_create_voice_args(
            voice_id=voice_id,
            sample_rate=sample_rate,
            audio_path=audio_path,
            audio_data=audio_data,
            prompt_text=prompt_text,
        )
        assert isinstance(prompt_text, str)
        assert not isinstance(sample_rate, list)
        assert not isinstance(audio_path, list)
        assert not isinstance(audio_data, list)

        audio = load_and_resample_audio(
            audio_path=audio_path,
            audio_data=audio_data,
            sample_rate=None if audio_path is not None else int(sample_rate),
            target_sample_rate=self.spec.sample_rate,
        )
        audio_codes = runtime.encode_reference(audio)
        if audio_codes.shape[0] == 0:
            raise ValueError("参考音频编码器未输出任何有效音频帧。")

        profile = VoiceProfile(
            voice_id=voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=self.spec.sample_rate,
            prompt_arrays={"audio_codes": audio_codes},
            prompt_meta={"prompt_text": prompt_text},
            trigger_slot=self.spec.default_speaker_slot,
            references=(
                build_voice_reference(
                    audio=audio,
                    sample_rate=self.spec.sample_rate,
                    index=0,
                    prompt_text=prompt_text,
                ),
            ),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )
        self._validate_voice_profile(profile)
        runtime.prepare_reference(profile)
        return profile

    def create_default_voice(self, runtime: BreezeRuntime) -> VoiceProfile:
        """创建无参考纯文本、声音设计与纯 LoRA 音色共用的默认 ``VoiceProfile``。"""
        return VoiceProfile(
            voice_id="__default__",
            model=self.model_name,
            kind="prompt",
            sample_rate=self.spec.sample_rate,
            prompt_arrays={"audio_codes": np.empty((0, self.spec.num_codebooks), dtype=np.int64)},
            prompt_meta={"prompt_text": None},
            trigger_slot=self.spec.default_speaker_slot,
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def normalize_synthesize_kwargs(
        self,
        *,
        max_length: object = None,
        min_length: object = None,
        remove_meaningless_chars: object = True,
        **model_kwargs: object,
    ) -> dict[str, object]:
        """严格校验并归一化 Breeze TTS 2 的两级采样、指令、分块与说话人槽位参数。

        Args:
            max_length: 引擎通用分段字段，本模型不使用。
            min_length: 引擎通用分段字段，本模型不使用。
            remove_meaningless_chars: 引擎通用清理字段，本模型保留原始事件标记。
            model_kwargs: 指令、CFG、主干/深度独立采样参数、随机种子、分块帧数与槽位。

        Returns:
            类型与范围均通过校验的完整运行时参数字典。
        """
        del max_length, min_length, remove_meaningless_chars
        defaults: dict[str, object] = {
            "instruction": "",
            "cfg_scale": 1.0,
            "temperature": 0.9,
            "top_k": 50,
            "top_p": 1.0,
            "depth_temperature": 0.9,
            "depth_top_k": 50,
            "depth_top_p": 1.0,
            "repetition_penalty": 1.1,
            "max_new_tokens": self.spec.max_new_tokens,
            "seed": None,
            "do_sample": True,
            "chunk_frames": self.spec.default_chunk_frames,
            "first_chunk_frames": None,
            "speaker_slot": None,
            "stream": True,
        }
        unknown = model_kwargs.keys() - defaults.keys()
        if unknown:
            raise ValueError(f"unsupported breeze-tts-2-gguf synthesize parameters: {', '.join(sorted(unknown))}")
        normalized = {**defaults, **model_kwargs}

        if not isinstance(normalized["instruction"], str):
            raise TypeError("instruction must be a string")
        if not isinstance(normalized["do_sample"], bool):
            raise TypeError("do_sample must be a boolean")
        if not isinstance(normalized["stream"], bool):
            raise TypeError("stream must be a boolean")

        if normalized["speaker_slot"] is not None:
            normalized["speaker_slot"] = normalize_speaker_slot(normalized["speaker_slot"])  # type: ignore[arg-type]

        for name in ("cfg_scale", "temperature", "top_p", "depth_temperature", "depth_top_p", "repetition_penalty"):
            normalized[name] = self._validate_real_param(name, normalized[name])

        for name in ("top_k", "depth_top_k", "max_new_tokens", "chunk_frames", "first_chunk_frames", "seed"):
            normalized[name] = self._validate_int_param(name, normalized[name])

        return normalized

    def synthesize(
        self,
        runtime: BreezeRuntime,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        **normalized_kwargs: object,
    ) -> Iterator[np.ndarray]:
        """校验音色与参数后驱动 ``BreezeRuntime`` 流式产出单声道 ``float32`` PCM 音频。

        Args:
            runtime: 已加载的 ``BreezeRuntime``。
            text: 目标合成文本。
            voice: 音色资产对象。
            adapters: 可选请求级叠加适配器。
            telemetry: 可选结构化埋点对象。
            normalized_kwargs: 合成控制参数（支持直接透传或未归一化参数）。

        Yields:
            单声道 ``float32`` 连续音频块。
        """
        self._validate_voice_profile(voice)
        params = self.normalize_synthesize_kwargs(**normalized_kwargs)
        yield from runtime.synthesize(
            text=text,
            voice=voice,
            adapters=adapters,
            telemetry=telemetry,
            **params,  # type: ignore[arg-type]
        )

    def _validate_create_voice_args(
        self,
        *,
        voice_id: str,
        sample_rate: int | list[int],
        audio_path: str | list[str] | None,
        audio_data: np.ndarray | list[np.ndarray] | None,
        prompt_text: str | list[str] | None,
    ) -> None:
        """在读取音频与调用编码器前校验单参考音频与完整转录契约。"""
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise TypeError("voice_id must be a non-empty string")
        if any(isinstance(val, list) for val in (audio_path, audio_data, sample_rate, prompt_text)):
            raise ValueError("breeze-tts-2-gguf requires exactly one reference audio and one complete transcript")
        if (audio_path is None) == (audio_data is None):
            raise ValueError("provide either audio_path or audio_data, not both")
        if not isinstance(prompt_text, str):
            raise TypeError("prompt_text must be a non-empty complete transcript string")
        if not prompt_text.strip():
            raise ValueError("prompt_text must be a non-empty complete transcript")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise TypeError("sample_rate must be a positive integer")
        if audio_path is not None:
            if not isinstance(audio_path, str) or not audio_path.strip():
                raise TypeError("audio_path must be a non-empty string")
            return
        if not isinstance(audio_data, np.ndarray):
            raise TypeError("audio_data must be a numpy.ndarray when audio_path is absent")
        if audio_data.ndim not in {1, 2} or audio_data.size == 0:
            raise ValueError("audio_data must be a non-empty mono or stereo waveform")
        if not np.issubdtype(audio_data.dtype, np.number) or np.iscomplexobj(audio_data):
            raise TypeError("audio_data must contain real numeric samples")
        if not np.isfinite(audio_data).all():
            raise ValueError("audio_data must contain only finite samples")

    def _validate_voice_profile(self, voice: VoiceProfile) -> None:
        """统一校验合成与音色创建边界的 ``VoiceProfile`` 约束。"""
        if not isinstance(voice, VoiceProfile):
            raise TypeError("breeze-tts-2-gguf requires a VoiceProfile")
        if voice.model != self.model_name:
            raise ValueError(f"voice model must be {self.model_name}, got {voice.model!r}")
        if voice.sample_rate != self.spec.sample_rate:
            raise ValueError(f"voice sample_rate must be {self.spec.sample_rate}")
        if voice.trigger_slot is not None:
            normalize_speaker_slot(voice.trigger_slot)

        if "audio_codes" not in voice.prompt_arrays:
            return
        codes = voice.prompt_arrays["audio_codes"]
        if not isinstance(codes, np.ndarray) or codes.dtype != np.int64:
            raise TypeError("audio_codes must be an int64 numpy.ndarray")
        if codes.ndim != 2 or codes.shape[1] != self.spec.num_codebooks:
            raise ValueError(f"audio_codes must have shape (frames, {self.spec.num_codebooks})")
        if codes.size and (np.any(codes < 0) or np.any(codes >= self.spec.codebook_size)):
            raise ValueError(f"audio_codes must be in [0, {self.spec.codebook_size})")

        prompt_text = voice.prompt_meta.get("prompt_text")
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise TypeError("prompt_text must be a string or None")
        if codes.shape[0] > 0 and (prompt_text is None or not prompt_text.strip()):
            raise ValueError("reference audio_codes require a non-empty complete prompt_text")

    @staticmethod
    def _validate_real_param(name: str, value: object) -> float:
        """校验有限浮点采样参数边界。"""
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite")
        if name == "cfg_scale" and number < 0.0:
            raise ValueError("cfg_scale must be non-negative")
        if name != "cfg_scale" and number <= 0.0:
            raise ValueError(f"{name} must be positive")
        if name in {"top_p", "depth_top_p"} and number > 1.0:
            raise ValueError(f"{name} must not exceed 1")
        return number

    def _validate_int_param(self, name: str, value: object) -> int | None:
        """校验整型采样与分块参数边界。"""
        if name in {"seed", "first_chunk_frames"} and value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(f"{name} must be an integer")
        number = int(value)
        minimum = 1 if name in {"max_new_tokens", "chunk_frames", "first_chunk_frames"} else 0
        if number < minimum:
            raise ValueError(f"{name} must be at least {minimum}")
        maximum_map = {
            "max_new_tokens": self.spec.max_new_tokens,
            "chunk_frames": self.spec.max_chunk_frames,
            "first_chunk_frames": self.spec.max_chunk_frames,
        }
        maximum = maximum_map.get(name)
        if maximum is not None and number > maximum:
            raise ValueError(f"{name} must not exceed {maximum}")
        return number


__all__ = ["BreezeTTS2GGUFFamily"]
