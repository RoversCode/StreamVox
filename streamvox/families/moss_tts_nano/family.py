"""实现 MOSS-TTS-Nano 薄模型家族声明协议：规格、参数归一化、音色提取与流式编排。"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Literal, Sequence

import numpy as np

from ...assets.prompt_audio import build_voice_reference
from ...assets.voice_bundle import VoiceProfile
from ...hardware import ModelFootprintProfile
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ..base import ModelRuntime, RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .common import resample_and_match_channels
from .gguf_runner import MossGenerationOptions
from .runtime import MossTTSNanoRuntime
from .spec import (
    MOSS_REQUIRED_BACKENDS,
    MOSS_SUPPORTED_ADAPTER_STAGES,
    MOSS_TTS_NANO_ONNX_SPEC,
    MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG,
    MossTTSNanoModelSpec,
)

SUPPORTED_MODES: frozenset[str] = frozenset({"voice_clone", "continuation"})
MODE_CODE_TO_NAME: dict[int, str] = {
    0: "voice_clone",
    1: "continuation",
}


def _normalize_mode_value(raw_mode: object) -> str:
    """将字符串或整数模式编号归一化为 ``voice_clone`` 或 ``continuation``。"""
    if isinstance(raw_mode, bool):
        raise TypeError("mode 必须为字符串或整数编号（0/1），不能为布尔值。")
    if isinstance(raw_mode, int):
        resolved = MODE_CODE_TO_NAME.get(int(raw_mode))
        if resolved is None:
            raise ValueError("整数 mode 仅支持 0（voice_clone）或 1（continuation）。")
        return resolved
    if not isinstance(raw_mode, str):
        raise TypeError("mode 必须为字符串或整数编号（0/1）。")

    cleaned = raw_mode.strip().lower()
    if cleaned.isdigit():
        resolved = MODE_CODE_TO_NAME.get(int(cleaned))
        if resolved is None:
            raise ValueError("数字字符串 mode 仅支持 '0' 或 '1'。")
        return resolved
    if cleaned not in SUPPORTED_MODES:
        raise ValueError("mode 仅支持 voice_clone、continuation、0 或 1。")
    return cleaned


def _validate_positive_int(name: str, value: object) -> int:
    """校验严格正整数参数，显式拒绝布尔值。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须为整数。")
    if value <= 0:
        raise ValueError(f"{name} 必须大于 0。")
    return int(value)


def _validate_non_negative_int(name: str, value: object) -> int:
    """校验非负整数参数，显式拒绝布尔值。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须为整数。")
    if value < 0:
        raise ValueError(f"{name} 必须大于等于 0。")
    return int(value)


class MossTTSNanoFamily:
    """MOSS-TTS-Nano 薄模型家族实现（符合 ``BaseModelFamily`` 契约）。

    Args:
        spec: 模型规格配置，默认为 ``MOSS_TTS_NANO_ONNX_SPEC``。
        gguf_dir: 可选显式指定的 ``starcoder2`` GGUF 资产目录；为空时自动探测模型目录。
        force_onnx: 为 True 时强制跳过 GGUF 路径，使用存量 ONNX 优化执行器。
        llama_bin_dir: 可选显式 ``llama.cpp`` 动态库目录。
    """

    required_backends: tuple[Literal["llama", "onnx"], ...] = MOSS_REQUIRED_BACKENDS
    supported_adapter_stages: tuple[str, ...] = MOSS_SUPPORTED_ADAPTER_STAGES

    def __init__(
        self,
        *,
        spec: MossTTSNanoModelSpec = MOSS_TTS_NANO_ONNX_SPEC,
        gguf_dir: Path | None = None,
        force_onnx: bool = False,
        llama_bin_dir: Path | None = None,
    ) -> None:
        self.spec = spec
        self.model_name = spec.model_name
        self._gguf_dir = None if gguf_dir is None else Path(gguf_dir)
        self._force_onnx = bool(force_onnx)
        self._llama_bin_dir = None if llama_bin_dir is None else Path(llama_bin_dir)

    def get_hardware_profile(self) -> ModelFootprintProfile:
        """返回 MOSS-TTS-Nano 硬件资源建议档位。"""
        return ModelFootprintProfile(
            profile_id=self.spec.hardware_profile_id,
            parameter_billion=self.spec.parameter_billion,
            quantization="starcoder2-gguf(f16/q8_0) / onnx(fp32)",
            min_vram_gb=self.spec.min_vram_gb,
            recommended_vram_gb=self.spec.recommended_vram_gb,
            min_ram_gb=self.spec.min_ram_gb,
            recommended_ram_gb=self.spec.recommended_ram_gb,
            notes=self.spec.notes,
        )

    def get_text_preprocess_config(self) -> TextPreprocessConfig:
        """返回 MOSS-TTS-Nano 轻量分段配置。"""
        return MOSS_TTS_NANO_TEXT_PREPROCESS_CONFIG

    def load_runtime(self, request: RuntimeRequest) -> MossTTSNanoRuntime:
        """按统一 ``RuntimeRequest`` 校验资产并加载 MOSS 双路径运行时。

        Args:
            request: 引擎构造的统一初始化请求。

        Returns:
            已完成初始化的 ``MossTTSNanoRuntime``。
        """
        return MossTTSNanoRuntime(
            model_dir=Path(request.model_dir),
            execution_plan=request.execution_plan,
            model_spec=self.spec,
            n_ctx=request.n_ctx,
            verify_model_sha256=request.verify_model_sha256,
            fast_verify=request.fast_verify,
            text_preprocess_config=request.text_preprocess_config,
            gguf_dir=self._gguf_dir,
            force_onnx=self._force_onnx,
            llama_bin_dir=self._llama_bin_dir,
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
        """从单条参考音频编码 MOSS L1 音色资产（``VoiceProfile``）。

        Args:
            runtime: 已加载的 ``MossTTSNanoRuntime``。
            voice_id: 音色唯一标识。
            sample_rate: 传入内存波形时的原始采样率（Hz）。
            audio_path: 单条参考音频文件路径。
            audio_data: 单条参考音频内存数组。
            prompt_text: 可选参考转写文本（供 ``continuation`` 模式使用）。

        Returns:
            携带 ``prompt_audio_codes`` 与冷参考音频记录的 ``VoiceProfile``。

        Raises:
            TypeError: 运行时类型或音频参数类型非法时抛出。
            ValueError: 传入多条参考音频、来源缺失/冲突或音频为空时抛出。
        """
        if not isinstance(runtime, MossTTSNanoRuntime):
            raise TypeError("MossTTSNanoFamily.create_voice 需要 MossTTSNanoRuntime 实例。")
        if isinstance(audio_path, list) or isinstance(audio_data, list) or isinstance(sample_rate, list):
            raise ValueError("MOSS-TTS-Nano 仅支持单条参考音频。")
        if isinstance(prompt_text, list):
            raise ValueError("MOSS-TTS-Nano 最多支持一条 prompt_text。")
        if (audio_path is None) == (audio_data is None):
            raise ValueError("audio_path 与 audio_data 必须且只能提供其一。")
        assert runtime.prompt_builder is not None

        encoder = runtime.prompt_builder.encoder
        if audio_path is not None:
            codes, resampled_wave = encoder.encode_reference_audio_path(audio_path)
        else:
            if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
                raise TypeError("传入 audio_data 时必须提供正整数 sample_rate。")
            if not isinstance(audio_data, np.ndarray):
                raise TypeError("audio_data 必须为 numpy.ndarray。")
            codes = encoder.encode_reference_audio_array(audio_data, sample_rate)
            resampled_wave = resample_and_match_channels(
                audio_data, int(sample_rate), encoder.sample_rate, encoder.channels
            )[0]

        clean_prompt_text = prompt_text.strip() if isinstance(prompt_text, str) and prompt_text.strip() else None
        reference = build_voice_reference(
            audio=resampled_wave,
            sample_rate=runtime.sample_rate,
            index=0,
            prompt_text=clean_prompt_text,
        )
        return VoiceProfile(
            voice_id=voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays={"prompt_audio_codes": np.ascontiguousarray(codes, dtype=np.int32)},
            prompt_meta={
                "prompt_text": clean_prompt_text,
                "default_mode": "voice_clone",
            },
            references=(reference,),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def create_default_voice(self, runtime: ModelRuntime) -> VoiceProfile:
        """构造无参考纯文本 ``continuation`` 默认音色对象。

        Args:
            runtime: 已加载的 ``MossTTSNanoRuntime``。

        Returns:
            不含参考音频码本的默认 ``VoiceProfile``。
        """
        if not isinstance(runtime, MossTTSNanoRuntime):
            raise TypeError("MossTTSNanoFamily.create_default_voice 需要 MossTTSNanoRuntime 实例。")
        assert runtime.prompt_builder is not None
        n_vq = runtime.prompt_builder.n_vq
        return VoiceProfile(
            voice_id="__default__",
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays={"prompt_audio_codes": np.zeros((0, n_vq), dtype=np.int32)},
            prompt_meta={
                "prompt_text": None,
                "default_mode": "continuation",
            },
            metadata={"source": "default_continuation"},
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def normalize_synthesize_kwargs(self, **model_kwargs: object) -> dict[str, object]:
        """严格校验并归一化 MOSS 合成参数与通用分段覆盖字段。

        Args:
            **model_kwargs: 上层引擎透传的模型私有及通用分段参数。

        Returns:
            仅包含合法非空 MOSS 合成参数的归一化字典。

        Raises:
            TypeError: 参数类型非法（含布尔值伪装整数）时抛出。
            ValueError: 模式名、长度预算或分块帧数越界时抛出。
        """
        allowed_keys = {
            "mode",
            "seed",
            "remove_meaningless_chars",
            "phrase_mode",
            "end_guard",
            "max_length",
            "min_length",
            "max_new_frames",
            "do_sample",
            "text_temperature", "audio_temperature", "audio_repetition_penalty", "audio_top_p", "audio_top_k",
            "first_chunk_frames",
            "steady_chunk_frames",
            "track_performance",
        }
        normalized: dict[str, object] = {}
        for key, value in model_kwargs.items():
            if key not in allowed_keys or value is None:
                continue
            normalized[key] = value

        if "phrase_mode" in normalized and normalized["phrase_mode"] not in ("original","balanced","spoken"):
            raise ValueError("phrase_mode 必须为 original、balanced 或 spoken")
        if "mode" in normalized:
            normalized["mode"] = _normalize_mode_value(normalized["mode"])
        if "seed" in normalized:
            raw_seed = normalized["seed"]
            if isinstance(raw_seed, bool) or not isinstance(raw_seed, int):
                raise TypeError("seed 必须为整数。")
            normalized["seed"] = int(raw_seed)

        for bool_key in ("remove_meaningless_chars", "do_sample", "track_performance", "end_guard"):
            if bool_key in normalized and not isinstance(normalized[bool_key], bool):
                raise TypeError(f"{bool_key} 必须为布尔值。")

        if normalized.get("end_guard") and normalized.get("do_sample") is False:
            raise ValueError("end_guard 仅适用于采样模式")

        # 控制位温度只影响是否结束，不应同时改变音频 token 的采样分布。
        for key in ("text_temperature", "audio_temperature", "audio_repetition_penalty", "audio_top_p"):
            if key not in normalized:
                continue
            value = normalized[key]
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise TypeError(f"{key} 必须为数值。")
            if not np.isfinite(value) or value <= 0 or (key == "audio_top_p" and value > 1):
                raise ValueError(f"{key} 数值无效。")
            normalized[key] = float(value)
        if "audio_top_k" in normalized:
            normalized["audio_top_k"] = _validate_non_negative_int("audio_top_k", normalized["audio_top_k"])

        for pos_key in ("max_length", "max_new_frames", "first_chunk_frames", "steady_chunk_frames"):
            if pos_key in normalized:
                normalized[pos_key] = _validate_positive_int(pos_key, normalized[pos_key])
        if "min_length" in normalized:
            normalized["min_length"] = _validate_non_negative_int("min_length", normalized["min_length"])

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
        """挂载音色与外部 LoRA 适配器并执行 MOSS 双流异步语音合成。

        Args:
            runtime: 已加载的 ``MossTTSNanoRuntime``。
            text: 待合成文本。
            voice: 音色资产（支持 L1 参考音色、L2 纯 LoRA 音色与混合音色）。
            adapters: 额外叠加的动态 LoRA 挂载序列。
            telemetry: 可选结构化埋点对象。
            **normalized_kwargs: 经 ``normalize_synthesize_kwargs`` 归一化的合成参数。

        Yields:
            连续一维 ``float32`` 48kHz 单声道 PCM 音频块。

        Raises:
            TypeError: ``runtime`` 或 ``voice`` 类型非法时抛出。
            ValueError: 音色模型不匹配、适配器阶段不受支持或模式与参考资产冲突时抛出。
        """
        if not isinstance(runtime, MossTTSNanoRuntime):
            raise TypeError("MossTTSNanoFamily.synthesize 需要 MossTTSNanoRuntime 实例。")
        if not isinstance(voice, VoiceProfile):
            raise TypeError("voice 必须为 VoiceProfile 实例。")
        if voice.model != runtime.model_name:
            raise ValueError(f"音色模型不匹配：期望 {runtime.model_name!r}，实际 {voice.model!r}。")

        combined_adapters = tuple((*voice.adapters, *adapters))
        for mount in combined_adapters:
            if mount.stage_id not in self.supported_adapter_stages:
                raise ValueError(
                    f"MOSS-TTS-Nano 不支持适配器阶段 {mount.stage_id!r}，仅支持 {self.supported_adapter_stages}。"
                )

        raw_codes = voice.prompt_arrays.get("prompt_audio_codes")
        prompt_codes = None if raw_codes is None else np.asarray(raw_codes, dtype=np.int32)
        has_codes = prompt_codes is not None and prompt_codes.size > 0
        prompt_text = voice.prompt_meta.get("prompt_text")
        if prompt_text is not None and not isinstance(prompt_text, str):
            prompt_text = str(prompt_text)

        explicit_mode = normalized_kwargs.get("mode")
        if explicit_mode is not None:
            resolved_mode = str(explicit_mode)
        elif has_codes:
            resolved_mode = str(voice.prompt_meta.get("default_mode") or "voice_clone")
        else:
            # 纯 LoRA 音色（kind='lora'）无参考音频时直接走 continuation，跳过 ~82 帧参考前缀大幅压降 TTFB。
            resolved_mode = "continuation"

        if resolved_mode == "voice_clone" and not has_codes:
            raise ValueError("voice_clone 模式必须提供包含参考音频码本的音色。")

        sample_cfg = runtime.config.sample
        phrase_mode = str(normalized_kwargs.get("phrase_mode", "original"))
        if phrase_mode=="spoken":
            from .phrases import spoken_zh

            text = spoken_zh(text)
        do_sample = bool(normalized_kwargs.get("do_sample", sample_cfg.do_sample))
        end_guard = bool(normalized_kwargs.get("end_guard", False))
        if end_guard and (runtime.execution_mode != "mlx" or not do_sample or resolved_mode != "voice_clone"):
            raise ValueError("end_guard 需要 MLX、音色克隆及采样模式")
        options = MossGenerationOptions(
            end_guard=end_guard,
            max_new_frames=int(normalized_kwargs.get("max_new_frames", runtime.config.max_new_frames)),
            do_sample=do_sample,
            text_temperature=float(normalized_kwargs.get("text_temperature", sample_cfg.text_temperature)),
            audio_temperature=float(normalized_kwargs.get("audio_temperature", sample_cfg.audio_temperature)),
            audio_top_p=float(normalized_kwargs.get("audio_top_p", sample_cfg.audio_top_p)),
            audio_top_k=int(normalized_kwargs.get("audio_top_k", sample_cfg.audio_top_k)),
            audio_repetition_penalty=float(
                normalized_kwargs.get("audio_repetition_penalty", sample_cfg.audio_repetition_penalty)
            ),
            seed=normalized_kwargs.get("seed"),  # type: ignore[arg-type]
        )

        yield from runtime.synthesize_stream(
            text=text,
            mode=resolved_mode,
            balanced_phrases=phrase_mode in ("balanced","spoken"),
            prompt_audio_codes=prompt_codes,
            prompt_text=prompt_text,
            adapters=combined_adapters,
            options=options,
            max_length=int(normalized_kwargs.get("max_length", runtime.config.max_length)),
            min_length=int(normalized_kwargs.get("min_length", runtime.config.min_length)),
            remove_meaningless_chars=bool(normalized_kwargs.get("remove_meaningless_chars", False)),
            first_chunk_frames=normalized_kwargs.get("first_chunk_frames"),  # type: ignore[arg-type]
            steady_chunk_frames=normalized_kwargs.get("steady_chunk_frames"),  # type: ignore[arg-type]
            telemetry=telemetry,
        )


__all__ = [
    "MODE_CODE_TO_NAME",
    "MossTTSNanoFamily",
    "SUPPORTED_MODES",
]
