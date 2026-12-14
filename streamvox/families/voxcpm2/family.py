"""VoxCPM2-GGUF 薄模型家族声明：规格、参数归一化、音色特征提取与多阶段编排。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Literal, Sequence

import numpy as np

from ...assets.prompt_audio import build_voice_reference, load_and_resample_audio
from ...assets.voice_bundle import MountedAdapter, VoiceProfile
from ...hardware import ModelFootprintProfile
from ...pipeline.telemetry import StreamTelemetry
from ...utils.log import logger
from ..base import ModelRuntime, RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .runtime import SUPPORTED_ADAPTER_STAGES, VoxCPM2GGUFRuntime
from .spec import VOXCPM2_GGUF_SPEC, VOXCPM2_TEXT_PREPROCESS_CONFIG, VoxCPM2GGUFModelSpec


SUPPORTED_MODES: frozenset[str] = frozenset({"text", "ref", "continuation", "ref_continuation"})
CONTROL_TEXT_MODES: frozenset[str] = frozenset({"text", "ref"})
MODE_CODE_TO_NAME: dict[int, str] = {
    0: "text",
    1: "ref",
    2: "continuation",
    3: "ref_continuation",
}
_VALID_SYNTH_KWARGS: frozenset[str] = frozenset({
    "mode",
    "control_text",
    "prompt_text",
    "min_length",
    "max_length",
    "remove_meaningless_chars",
    "seed",
    "inference_timesteps",
    "cfg_value",
    "track_performance",
})


class VoxCPM2Family:
    """实现 ``BaseModelFamily`` 协议的 VoxCPM2-GGUF 薄模型家族。

    Args:
        spec: 模型规格配置，默认使用 ``VOXCPM2_GGUF_SPEC``。
    """

    required_backends: tuple[Literal["llama", "onnx"], ...] = ("llama", "onnx")
    supported_adapter_stages: tuple[str, ...] = SUPPORTED_ADAPTER_STAGES

    def __init__(self, spec: VoxCPM2GGUFModelSpec = VOXCPM2_GGUF_SPEC) -> None:
        self.spec = spec
        self.model_name: str = spec.model_name

    def get_hardware_profile(self) -> ModelFootprintProfile:
        """返回 VoxCPM2-GGUF 硬件资源建议档位。"""
        return ModelFootprintProfile(
            profile_id=self.spec.hardware_profile_id,
            parameter_billion=self.spec.parameter_billion,
            quantization="gguf(q8_0)+onnx(mixed: locenc/locdit fp32 or cuda_bf16, audiovae fp16)",
            min_vram_gb=self.spec.min_vram_gb,
            recommended_vram_gb=self.spec.recommended_vram_gb,
            min_ram_gb=self.spec.min_ram_gb,
            recommended_ram_gb=self.spec.recommended_ram_gb,
            notes=self.spec.notes,
        )

    def get_text_preprocess_config(self) -> TextPreprocessConfig:
        """返回 VoxCPM2-GGUF 文本预处理配置声明。"""
        return VOXCPM2_TEXT_PREPROCESS_CONFIG

    def load_runtime(self, request: RuntimeRequest) -> VoxCPM2GGUFRuntime:
        """依据 ``RuntimeRequest`` 校验并初始化 ``VoxCPM2GGUFRuntime``。

        Args:
            request: 引擎传入的初始化请求（含模型目录、执行计划与校验策略）。

        Returns:
            初始化完成的 ``VoxCPM2GGUFRuntime`` 实例。
        """
        logger.info("[StreamVox] 正在加载 voxcpm2-gguf 统一运行时")
        return VoxCPM2GGUFRuntime(
            model_dir=Path(request.model_dir),
            model_spec=self.spec,
            n_ctx=request.n_ctx,
            verify_model_sha256=request.verify_model_sha256,
            fast_verify=request.fast_verify,
            execution_plan=request.execution_plan,
            text_preprocess_config=request.text_preprocess_config,
        )

    def create_default_voice(self, runtime: ModelRuntime) -> VoiceProfile:
        """构造无参考音频的默认音色对象，支持纯文本声音设计与纯 LoRA ``mode='text'`` 合成。

        Args:
            runtime: 当前已加载的 VoxCPM2 运行时。

        Returns:
            不含参考音频特征的默认 ``VoiceProfile``。
        """
        return VoiceProfile(
            voice_id="__voxcpm2_text__",
            model=self.model_name,
            kind="prompt",
            sample_rate=int(runtime.sample_rate),
            prompt_meta={"mode": "text"},
            metadata={"mode": "text"},
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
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
        """从单条参考音频预编码 ``left/right`` 双补零特征与冷参考波形，构造 L1 ``VoiceProfile``。

        Args:
            runtime: 已加载的 ``VoxCPM2GGUFRuntime`` 实例。
            voice_id: 音色唯一标识。
            sample_rate: 传入 ``audio_data`` 时的原始采样率（整数）。
            audio_path: 单个本地参考音频路径（与 ``audio_data`` 互斥）。
            audio_data: 单个内存波形数组（与 ``audio_path`` 互斥）。
            prompt_text: 可选续写参考转写文本。

        Returns:
            可直接持久化到 ``VoiceStore`` 或用于流式合成的 ``VoiceProfile``。

        Raises:
            TypeError: 参数类型不合法。
            ValueError: 传入多条音频、来源冲突或音频为空时抛出。
        """
        if not isinstance(runtime, VoxCPM2GGUFRuntime):
            raise TypeError("VoxCPM2Family.create_voice 需要 VoxCPM2GGUFRuntime 实例。")
        if isinstance(audio_path, list) or isinstance(audio_data, list) or isinstance(prompt_text, list):
            raise ValueError("voxcpm2-gguf create_voice 仅支持单个说话人与单条参考音频。")
        if (audio_path is None) == (audio_data is None):
            raise ValueError("voxcpm2-gguf create_voice 必须且只能提供 audio_path 或 audio_data 之一。")
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise TypeError("prompt_text must be a string or None")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise TypeError("sample_rate must be an int")

        assert runtime.input_builder is not None
        encode_sr = int(runtime.assets.audio_encode_sample_rate)
        output_sr = int(runtime.sample_rate)

        # 编码特征严格对齐 AudioVAE encoder 的 16kHz；冷参考波形对齐输出采样率 48kHz 便于无损归档。
        encode_audio = load_and_resample_audio(
            audio_path=audio_path,
            audio_data=audio_data,
            sample_rate=None if audio_path is not None else sample_rate,
            target_sample_rate=encode_sr,
        )
        reference_audio = load_and_resample_audio(
            audio_path=audio_path,
            audio_data=audio_data,
            sample_rate=None if audio_path is not None else sample_rate,
            target_sample_rate=output_sr,
        )

        # 同时按 left（续写）与 right（音色参考）预编码，stream 热路径直接零编码消费。
        prompt_audio_feat, prompt_locenc_hidden = runtime.input_builder.prepare_prompt_source_features(
            wav_path=None,
            audio=encode_audio,
            padding_mode="left",
        )
        reference_audio_feat, reference_locenc_hidden = runtime.input_builder.prepare_prompt_source_features(
            wav_path=None,
            audio=encode_audio,
            padding_mode="right",
        )

        return VoiceProfile(
            voice_id=voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=output_sr,
            prompt_arrays={
                "prompt_audio_feat": prompt_audio_feat,
                "prompt_locenc_hidden": prompt_locenc_hidden,
                "reference_audio_feat": reference_audio_feat,
                "reference_locenc_hidden": reference_locenc_hidden,
            },
            prompt_meta={"prompt_text": prompt_text},
            references=(
                build_voice_reference(
                    audio=reference_audio,
                    sample_rate=output_sr,
                    index=0,
                    prompt_text=prompt_text,
                ),
            ),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def normalize_synthesize_kwargs(self, **model_kwargs: object) -> dict[str, object]:
        """校验并归一化 VoxCPM2-GGUF 合成参数。

        Args:
            **model_kwargs: 引擎或调用方透传的通用分段字段与 VoxCPM2 私有参数。

        Returns:
            归一化后的合法参数字典。

        Raises:
            TypeError: 参数类型非法时抛出。
            ValueError: 模式名、数字编号或数值边界越界时抛出。
        """
        normalized = {
            key: value for key, value in model_kwargs.items() if key in _VALID_SYNTH_KWARGS and value is not None
        }
        if "mode" in normalized:
            normalized["mode"] = self._normalize_mode_value(normalized["mode"])
        for str_key in ("control_text", "prompt_text"):
            if str_key in normalized and not isinstance(normalized[str_key], str):
                raise TypeError(f"{str_key} must be a string")
        for int_key in ("min_length", "max_length", "seed", "inference_timesteps"):
            if int_key in normalized and (isinstance(normalized[int_key], bool) or not isinstance(normalized[int_key], int)):
                raise TypeError(f"{int_key} must be an integer")
        for bool_key in ("remove_meaningless_chars", "track_performance"):
            if bool_key in normalized and not isinstance(normalized[bool_key], bool):
                raise TypeError(f"{bool_key} must be a boolean")
        if "cfg_value" in normalized:
            raw_cfg = normalized["cfg_value"]
            if isinstance(raw_cfg, bool) or not isinstance(raw_cfg, (int, float)):
                raise TypeError("cfg_value must be a number")
            if float(raw_cfg) <= 0.0:
                raise ValueError("cfg_value must be greater than 0")
            normalized["cfg_value"] = float(raw_cfg)

        self._validate_length_bounds(normalized)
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
        """挂载混合 LoRA 适配器、解析合成模式并启动流式音频生成。

        支持三类音色形态：
        - ``kind="prompt"``（L1 参考克隆或无参考纯文本）；
        - ``kind="lora"``（纯 LoRA 音色，免参考音频自动直走 ``mode="text"``）；
        - ``kind="hybrid"``（LoRA + 参考音频协同）。

        Args:
            runtime: 已加载的 ``VoxCPM2GGUFRuntime`` 实例。
            text: 待合成文本。
            voice: 目标音色资产。
            adapters: 本次请求额外或已合并的动态 LoRA 挂载序列。
            telemetry: 可选结构化性能埋点对象。
            **normalized_kwargs: 经 ``normalize_synthesize_kwargs`` 归一化的合成参数。

        Yields:
            连续的单声道 48kHz ``float32`` PCM 音频块。
        """
        if not isinstance(runtime, VoxCPM2GGUFRuntime):
            raise TypeError("VoxCPM2Family.synthesize 需要 VoxCPM2GGUFRuntime 实例。")
        if not isinstance(voice, VoiceProfile):
            raise TypeError("VoxCPM2Family.synthesize 需要 VoiceProfile 实例。")

        unknown = sorted(set(normalized_kwargs) - _VALID_SYNTH_KWARGS)
        if unknown:
            raise ValueError(f"unsupported voxcpm2-gguf synthesize parameters: {', '.join(unknown)}")

        raw_mode = normalized_kwargs.get("mode")
        prompt_text = normalized_kwargs.get("prompt_text")
        control_text = normalized_kwargs.get("control_text")
        prompt_text_str = prompt_text if isinstance(prompt_text, str) else None
        control_text_str = control_text if isinstance(control_text, str) else None

        effective_mode = self._resolve_effective_mode(
            runtime=runtime,
            voice=voice,
            mode=raw_mode,
            prompt_text=prompt_text_str,
        )
        effective_control = self._normalize_control_text_for_mode(
            mode=effective_mode,
            control_text=control_text_str,
        )
        self._validate_mode_voice(mode=effective_mode, voice=voice, prompt_text=prompt_text_str)

        # LoRA 由运行时在取得请求互斥锁后再挂载，防止被拒绝的并发请求改写在途请求的音色。
        effective_adapters = self._merge_adapters(voice.adapters, adapters)

        yield from runtime.synthesize_stream(
            text=text,
            voice=voice,
            mode=effective_mode,
            control_text=effective_control,
            prompt_text=prompt_text_str,
            min_length=normalized_kwargs.get("min_length"),  # type: ignore[arg-type]
            max_length=normalized_kwargs.get("max_length"),  # type: ignore[arg-type]
            remove_meaningless_chars=bool(normalized_kwargs.get("remove_meaningless_chars", True)),
            seed=normalized_kwargs.get("seed"),  # type: ignore[arg-type]
            inference_timesteps=normalized_kwargs.get("inference_timesteps"),  # type: ignore[arg-type]
            cfg_value=normalized_kwargs.get("cfg_value"),  # type: ignore[arg-type]
            telemetry=telemetry,
            adapters=effective_adapters,
        )

    @staticmethod
    def _validate_length_bounds(normalized: dict[str, object]) -> None:
        """校验分段长度与扩散步数的合法数值边界。"""
        if "min_length" in normalized and int(normalized["min_length"]) < 0:  # type: ignore[arg-type]
            raise ValueError("min_length must be greater than or equal to 0")
        if "max_length" in normalized and int(normalized["max_length"]) <= 0:  # type: ignore[arg-type]
            raise ValueError("max_length must be greater than 0")
        if "inference_timesteps" in normalized and int(normalized["inference_timesteps"]) <= 0:  # type: ignore[arg-type]
            raise ValueError("inference_timesteps must be greater than 0")
        if (
            "min_length" in normalized
            and "max_length" in normalized
            and int(normalized["min_length"]) > int(normalized["max_length"])  # type: ignore[arg-type]
        ):
            raise ValueError("min_length must be less than or equal to max_length")

    @staticmethod
    def _normalize_mode_value(raw_mode: object) -> str:
        """将模式名字符串或零基整数编码归一化为内部模式名。"""
        if isinstance(raw_mode, bool):
            raise TypeError("mode must be a string or integer code")
        if isinstance(raw_mode, int):
            mapped = MODE_CODE_TO_NAME.get(raw_mode)
            if mapped is None:
                raise ValueError("mode integer must be one of: 0, 1, 2, 3")
            return mapped
        if not isinstance(raw_mode, str):
            raise TypeError("mode must be a string or integer code")

        cleaned = raw_mode.strip().lower()
        if not cleaned:
            raise ValueError("mode must be a non-empty string or integer code")
        if cleaned.isdigit():
            mapped = MODE_CODE_TO_NAME.get(int(cleaned))
            if mapped is None:
                raise ValueError("mode integer must be one of: 0, 1, 2, 3")
            return mapped
        if cleaned not in SUPPORTED_MODES:
            raise ValueError("mode must be one of: text, ref, continuation, ref_continuation")
        return cleaned

    @staticmethod
    def _has_prompt_audio(voice: VoiceProfile) -> bool:
        """判断音色是否包含 continuation 路径预编码特征。"""
        arrays = voice.prompt_arrays
        return arrays.get("prompt_audio_feat") is not None or arrays.get("prompt_locenc_hidden") is not None

    @staticmethod
    def _has_reference_audio(voice: VoiceProfile) -> bool:
        """判断音色是否包含 reference 路径预编码特征。"""
        arrays = voice.prompt_arrays
        return arrays.get("reference_audio_feat") is not None or arrays.get("reference_locenc_hidden") is not None

    def _resolve_effective_mode(
        self,
        *,
        runtime: VoxCPM2GGUFRuntime,
        voice: VoiceProfile,
        mode: object | None,
        prompt_text: str | None,
    ) -> str:
        """综合显式 mode、音色特征（含纯 LoRA 音色）与默认配置确定最终合成模式。"""
        effective_prompt_text = prompt_text if prompt_text not in (None, "") else voice.prompt_meta.get("prompt_text")
        has_prompt_text = isinstance(effective_prompt_text, str) and effective_prompt_text != ""

        if mode is not None:
            normalized = self._normalize_mode_value(mode)
            if normalized in {"continuation", "ref_continuation"} and not has_prompt_text and self._has_reference_audio(voice):
                logger.warning(
                    "voxcpm2-gguf voice has audio but no prompt_text; requested mode=%s will fall back to mode=ref",
                    normalized,
                )
                return "ref"
            return normalized

        # 无参考/续写特征（含纯文本与纯 LoRA 音色）直接走 text 模式。
        if not self._has_prompt_audio(voice) and not self._has_reference_audio(voice):
            return "text"
        if has_prompt_text:
            return "continuation"

        default_mode = self._normalize_mode_value(runtime.config.default_mode)
        if default_mode in {"continuation", "ref_continuation"} and self._has_reference_audio(voice):
            logger.warning(
                "voxcpm2-gguf voice has audio but no prompt_text; default mode=%s will fall back to mode=ref",
                default_mode,
            )
            return "ref"
        return default_mode

    @staticmethod
    def _normalize_control_text_for_mode(*, mode: str, control_text: str | None) -> str | None:
        """保留 ``text/ref`` 模式的控制文本，其余模式记录告警后忽略。"""
        if control_text in (None, "") or mode in CONTROL_TEXT_MODES:
            return control_text
        logger.warning(
            "voxcpm2-gguf ignores control_text when mode=%s; control_text is only effective in mode=text/ref",
            mode,
        )
        return None

    def _validate_mode_voice(self, *, mode: str, voice: VoiceProfile, prompt_text: str | None) -> None:
        """校验最终模式所需的参考/续写特征与提示文本是否齐备。"""
        effective_prompt_text = prompt_text if prompt_text not in (None, "") else voice.prompt_meta.get("prompt_text")
        has_prompt_text = isinstance(effective_prompt_text, str) and effective_prompt_text != ""

        if mode == "text":
            return
        if mode == "ref":
            if not self._has_reference_audio(voice):
                raise ValueError("mode=ref requires prompt/reference audio")
            return
        if mode == "continuation":
            if not self._has_prompt_audio(voice):
                raise ValueError("mode=continuation requires prompt audio")
            if not has_prompt_text:
                raise ValueError("mode=continuation requires prompt_text")
            return
        if mode == "ref_continuation":
            if not self._has_reference_audio(voice) or not self._has_prompt_audio(voice):
                raise ValueError("mode=ref_continuation requires reference and prompt audio")
            if not has_prompt_text:
                raise ValueError("mode=ref_continuation requires prompt_text")
            return
        raise ValueError("mode must be one of: text, ref, continuation, ref_continuation")

    @staticmethod
    def _merge_adapters(
        voice_adapters: Sequence[MountedAdapter],
        extra_adapters: Sequence[MountedAdapter],
    ) -> tuple[MountedAdapter, ...]:
        """合并音色内置 LoRA 与请求级叠加 LoRA，并防止引擎预合并后发生重复挂载。"""
        voice_tuple = tuple(voice_adapters)
        extra_tuple = tuple(extra_adapters)
        if not voice_tuple:
            return extra_tuple
        if not extra_tuple:
            return voice_tuple
        if extra_tuple[: len(voice_tuple)] == voice_tuple:
            return extra_tuple
        return voice_tuple + extra_tuple


__all__ = [
    "CONTROL_TEXT_MODES",
    "MODE_CODE_TO_NAME",
    "SUPPORTED_MODES",
    "VoxCPM2Family",
]
