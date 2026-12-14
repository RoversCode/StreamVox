"""定义 Qwen3-TTS 模型家族薄声明（0.6B / 1.7B），实现 Layer 4 ``BaseModelFamily`` 协议。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterator, Literal, Sequence

import numpy as np

from ...assets.prompt_audio import build_voice_reference, load_and_resample_audio
from ...assets.voice_bundle import VoiceProfile, validate_voice_id
from ...hardware import ModelFootprintProfile
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ..base import ModelRuntime, RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .runtime import Qwen3Runtime
from .spec import (
    LANGUAGE_MAP,
    QWEN3_CLONE_06B_SPEC,
    QWEN3_CLONE_17B_SPEC,
    QWEN3_TEXT_PREPROCESS_CONFIG,
    Qwen3CloneModelSpec,
)
from .vocoder import pack_vocoder_state_into_prompt_arrays

_ALLOWED_SYNTHESIZE_KEYS: frozenset[str] = frozenset({
    "icl",
    "stream",
    "language",
    "max_length",
    "min_length",
    "remove_meaningless_chars",
    "first_chunk_frames",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "penalty_last_n",
    "seed",
    "sub_temperature",
    "sub_top_p",
    "sub_top_k",
    "sub_seed",
    "max_new_tokens",
})

# 显式允许传入 None 以表示取消默认种子或关闭首块单独切分的可空合成参数键。
_NULLABLE_SYNTHESIZE_KEYS: frozenset[str] = frozenset({
    "first_chunk_frames",
    "seed",
    "sub_seed",
})


def _validate_positive_int(name: str, value: object) -> int:
    """校验参数为正整数（排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} 必须是正整数，实际为 {value!r}。")
    return int(value)


def _validate_non_negative_int(name: str, value: object) -> int:
    """校验参数为非负整数（排除布尔值）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} 必须是非负整数，实际为 {value!r}。")
    return int(value)


def _validate_finite_float(name: str, value: object) -> float:
    """校验参数为有限实数（排除布尔值与 NaN/Inf）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} 必须是有限实数，实际为 {value!r}。")
    return float(value)


def _validate_sampling_overrides(normalized: dict[str, object]) -> None:
    """校验可选 Talker / Code Predictor 采样覆盖参数的合法范围。"""
    for key in ("temperature", "sub_temperature"):
        if key in normalized and normalized[key] is not None:
            val = _validate_finite_float(key, normalized[key])
            if val < 0.0:
                raise ValueError(f"{key} 不能为负数。")
            normalized[key] = val

    for key in ("top_p", "sub_top_p"):
        if key in normalized and normalized[key] is not None:
            val = _validate_finite_float(key, normalized[key])
            if not (0.0 < val <= 1.0):
                raise ValueError(f"{key} 必须位于 (0.0, 1.0] 区间。")
            normalized[key] = val

    if "min_p" in normalized and normalized["min_p"] is not None:
        val = _validate_finite_float("min_p", normalized["min_p"])
        if not (0.0 <= val < 1.0):
            raise ValueError("min_p 必须位于 [0.0, 1.0) 区间。")
        normalized["min_p"] = val

    if "repeat_penalty" in normalized and normalized["repeat_penalty"] is not None:
        val = _validate_finite_float("repeat_penalty", normalized["repeat_penalty"])
        if val <= 0.0:
            raise ValueError("repeat_penalty 必须大于 0。")
        normalized["repeat_penalty"] = val

    for key in ("top_k", "sub_top_k", "penalty_last_n"):
        if key in normalized and normalized[key] is not None:
            normalized[key] = _validate_non_negative_int(key, normalized[key])

    for key in ("seed", "sub_seed"):
        if key in normalized and normalized[key] is not None:
            normalized[key] = _validate_non_negative_int(key, normalized[key])

    if "max_new_tokens" in normalized and normalized["max_new_tokens"] is not None:
        normalized["max_new_tokens"] = _validate_positive_int("max_new_tokens", normalized["max_new_tokens"])


class Qwen3TTSCloneFamily:
    """Qwen3-TTS 声音克隆与自定义 LoRA 模型家族实现。

    声明：
    - 依赖后端：``("llama", "onnx")``；
    - 支持动态 LoRA 阶段：``("talker", "predictor")``；
    - 0.6B 与 1.7B 共享同一份零分支编排逻辑，仅通过类属性 ``spec`` 区分规格与资源档位。
    """

    spec: Qwen3CloneModelSpec = QWEN3_CLONE_17B_SPEC
    required_backends: tuple[Literal["llama", "onnx"], ...] = ("llama", "onnx")
    supported_adapter_stages: tuple[str, ...] = ("talker", "predictor")

    @property
    def model_name(self) -> str:
        """返回该家族规格对应的注册模型名称。"""
        return self.spec.model_name

    def get_hardware_profile(self) -> ModelFootprintProfile:
        """返回当前 Qwen3 规格的最低与推荐显存/内存档位。"""
        return ModelFootprintProfile(
            profile_id=self.spec.hardware_profile_id,
            parameter_billion=self.spec.parameter_billion,
            quantization="mixed(q5/q8/fp16)",
            min_vram_gb=self.spec.min_vram_gb,
            recommended_vram_gb=self.spec.recommended_vram_gb,
            min_ram_gb=self.spec.min_ram_gb,
            recommended_ram_gb=self.spec.recommended_ram_gb,
            notes=self.spec.notes,
        )

    def get_text_preprocess_config(self) -> TextPreprocessConfig:
        """返回 Qwen3 需要原样保护的特殊控制 token 规则。"""
        return QWEN3_TEXT_PREPROCESS_CONFIG

    def load_runtime(self, request: RuntimeRequest) -> Qwen3Runtime:
        """按 ``RuntimeRequest`` 校验模型目录并初始化 ``Qwen3Runtime``。

        Args:
            request: 包含模型目录、执行计划、上下文容量与快速校验开关的初始化请求。

        Returns:
            就绪的 ``Qwen3Runtime`` 实例。
        """
        return Qwen3Runtime(
            model_dir=Path(request.model_dir),
            model_spec=self.spec,
            execution_plan=request.execution_plan,
            n_ctx=request.n_ctx,
            verify_model_sha256=request.verify_model_sha256,
            fast_verify=request.fast_verify,
            text_preprocess_config=request.text_preprocess_config,
        )

    def create_voice(
        self,
        runtime: ModelRuntime,
        *,
        voice_id: str,
        sample_rate: int | list[int],
        audio_path: str | list[str] | None = None,
        audio_data: np.ndarray | list[np.ndarray] | None = None,
        prompt_text: str | list[str] | None = None,
    ) -> VoiceProfile:
        """从单条参考音频提取 Qwen3 L1 声音克隆 ``VoiceProfile``（含声码器热态快照）。

        Args:
            runtime: 已加载的 ``Qwen3Runtime`` 实例。
            voice_id: 音色唯一标识。
            sample_rate: 传入 ``audio_data`` 时的采样率（Hz）；不支持列表输入。
            audio_path: 单条参考音频路径，与 ``audio_data`` 互斥。
            audio_data: 单条内存参考音频波形，与 ``audio_path`` 互斥。
            prompt_text: 可选参考音频转写文本（启用 ``icl=True`` 时使用）。

        Returns:
            可直接落盘 VoiceBundle v2 与热路径推理的 ``VoiceProfile``。

        Raises:
            TypeError: ``runtime`` 类型不匹配、``sample_rate`` 非整数或 ``prompt_text`` 非字符串。
            ValueError: 传入多音频列表或参考音频非法。
            RuntimeError: 当前模型目录未加载 Codec/Speaker 编码器。
        """
        if not isinstance(runtime, Qwen3Runtime):
            raise TypeError("Qwen3TTSCloneFamily.create_voice 需要 Qwen3Runtime 实例。")
        cleaned_voice_id = validate_voice_id(voice_id)

        if any(isinstance(val, list) for val in (sample_rate, audio_path, audio_data, prompt_text)):
            raise ValueError("Qwen3-TTS 仅支持单条参考音频，不支持列表输入。")
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise TypeError("prompt_text 必须为字符串或 None。")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise TypeError("sample_rate 必须为整数。")

        wav = load_and_resample_audio(
            audio_path=audio_path,
            audio_data=audio_data,
            sample_rate=sample_rate if audio_data is not None else None,
            target_sample_rate=runtime.sample_rate,
        )
        # 在运行时非阻塞独占锁内原子执行双编码器与声码器预热，彻底避免与活动流或 shutdown() 竞态。
        prompt_codes, speaker_embedding, decoder_state = runtime.extract_voice_features(wav)

        prompt_arrays: dict[str, np.ndarray] = {
            "speaker_embedding": np.ascontiguousarray(speaker_embedding, dtype=np.float32),
            "prompt_codes": np.ascontiguousarray(prompt_codes, dtype=np.int64),
        }
        prompt_arrays.update(pack_vocoder_state_into_prompt_arrays(decoder_state))

        reference = build_voice_reference(
            audio=wav,
            sample_rate=runtime.sample_rate,
            index=0,
            prompt_text=prompt_text,
        )
        return VoiceProfile(
            voice_id=cleaned_voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays=prompt_arrays,
            prompt_meta={"prompt_text": prompt_text},
            references=(reference,),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def create_default_voice(self, runtime: ModelRuntime) -> VoiceProfile | None:
        """Qwen3 Clone 不提供内置零样本默认音色，需提供克隆参考或纯 LoRA ``VoiceProfile``。"""
        _ = runtime
        return None

    def normalize_synthesize_kwargs(self, **model_kwargs: object) -> dict[str, object]:
        """严格校验并归一化 Qwen3 合成与采样覆盖参数。

        Args:
            **model_kwargs: 上层透传的参数关键字映射。

        Returns:
            过滤并校验通过的归一化参数字典。

        Raises:
            ValueError: 任一参数类型、取值或上下界关系非法时抛出。
        """
        # 过滤未知参数；除显式可空键外忽略值为 None 的项，避免上层默认占位覆盖运行时配置。
        normalized: dict[str, object] = {
            key: value
            for key, value in model_kwargs.items()
            if key in _ALLOWED_SYNTHESIZE_KEYS and (value is not None or key in _NULLABLE_SYNTHESIZE_KEYS)
        }

        if normalized.get("language") is not None:
            raw_lang = normalized["language"]
            if not isinstance(raw_lang, str):
                raise ValueError("language 必须是字符串。")
            lang_key = raw_lang.strip().lower()
            if lang_key != "auto" and lang_key not in LANGUAGE_MAP:
                raise ValueError(f"不支持的 Qwen3 语言参数：{raw_lang!r}")
            normalized["language"] = lang_key

        for bool_key in ("icl", "stream", "remove_meaningless_chars"):
            if normalized.get(bool_key) is not None and not isinstance(normalized[bool_key], bool):
                raise ValueError(f"{bool_key} 必须是布尔值。")

        if normalized.get("max_length") is not None:
            normalized["max_length"] = _validate_positive_int("max_length", normalized["max_length"])
        if normalized.get("min_length") is not None:
            normalized["min_length"] = _validate_non_negative_int("min_length", normalized["min_length"])
        if (
            normalized.get("max_length") is not None
            and normalized.get("min_length") is not None
            and int(normalized["min_length"]) > int(normalized["max_length"])  # type: ignore[arg-type]
        ):
            raise ValueError("min_length 不能大于 max_length。")

        if normalized.get("first_chunk_frames") is not None:
            normalized["first_chunk_frames"] = _validate_positive_int(
                "first_chunk_frames", normalized["first_chunk_frames"]
            )

        _validate_sampling_overrides(normalized)
        return normalized

    def synthesize(
        self,
        runtime: ModelRuntime,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        **normalized_kwargs: object,
    ) -> Iterator[np.ndarray]:
        """编排 Qwen3 流式合成并逐块产出单声道 ``float32`` PCM 音频。

        Args:
            runtime: 已加载的 ``Qwen3Runtime`` 实例。
            text: 待合成文本。
            voice: L1 克隆、L2 纯 LoRA 或混合音色资产。
            adapters: 可选请求级动态适配器覆盖序列。
            telemetry: 可选性能埋点容器。
            **normalized_kwargs: 经 ``normalize_synthesize_kwargs`` 归一化的参数。

        Yields:
            连续 1D ``float32`` PCM 音频块。
        """
        if not isinstance(runtime, Qwen3Runtime):
            raise TypeError("Qwen3TTSCloneFamily.synthesize 需要 Qwen3Runtime 实例。")
        if not isinstance(voice, VoiceProfile):
            raise TypeError("Qwen3TTSCloneFamily.synthesize 需要 VoiceProfile 实例。")

        options = self.normalize_synthesize_kwargs(**normalized_kwargs)
        yield from runtime.synthesize_stream(
            text=text,
            voice=voice,
            adapters=adapters,
            telemetry=telemetry,
            options=options,
        )


class Qwen3TTSClone06BFamily(Qwen3TTSCloneFamily):
    """Qwen3-TTS Clone 0.6B GGUF 模型家族声明。"""

    spec = QWEN3_CLONE_06B_SPEC


class Qwen3TTSClone17BFamily(Qwen3TTSCloneFamily):
    """Qwen3-TTS Clone 1.7B GGUF 模型家族声明。"""

    spec = QWEN3_CLONE_17B_SPEC


__all__ = [
    "Qwen3TTSClone06BFamily",
    "Qwen3TTSClone17BFamily",
    "Qwen3TTSCloneFamily",
]
