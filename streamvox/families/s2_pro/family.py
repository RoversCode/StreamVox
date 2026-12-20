"""S2-Pro (4B) Layer 4 薄模型家族声明，实现 ``BaseModelFamily`` 协议。"""

from __future__ import annotations

import math
from typing import Iterator, Literal, Sequence

import numpy as np

from ...assets.prompt_audio import build_voice_reference, load_and_resample_audio
from ...assets.voice_bundle import VoiceProfile, VoiceReference
from ...hardware import ModelFootprintProfile
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ...utils.log import logger
from ..base import ModelRuntime, RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .prompt_builder import S2_PRO_TEXT_PREPROCESS_CONFIG, build_role_prefix_prompt
from .runtime import (
    DECODER_STATE_ARRAY_PREFIX,
    SUPPORTED_ADAPTER_STAGES,
    S2ProRuntime,
    compute_prompt_fingerprint,
)
from .spec import S2ProModelSpec, S2_PRO_4B_GGUF_SPEC, S2_PRO_CONTEXT_RESET_MARGIN


class S2Pro4BGGUFFamily:
    """S2-Pro 4B GGUF 模型家族声明：负责规格、参数归一化、L1 音色编码与流式合成编排。"""

    spec: S2ProModelSpec = S2_PRO_4B_GGUF_SPEC
    model_name: str = S2_PRO_4B_GGUF_SPEC.model_name
    required_backends: tuple[Literal["llama", "onnx"], ...] = ("llama", "onnx")
    supported_adapter_stages: tuple[str, ...] = SUPPORTED_ADAPTER_STAGES

    def get_hardware_profile(self) -> ModelFootprintProfile:
        """返回 S2-Pro 4B 的硬件显存与内存建议档位。"""
        return ModelFootprintProfile(
            profile_id=self.spec.hardware_profile_id,
            parameter_billion=self.spec.parameter_billion,
            quantization=self.spec.quantization,
            min_vram_gb=self.spec.min_vram_gb,
            recommended_vram_gb=self.spec.recommended_vram_gb,
            min_ram_gb=self.spec.min_ram_gb,
            recommended_ram_gb=self.spec.recommended_ram_gb,
            notes=self.spec.notes,
        )

    def get_text_preprocess_config(self) -> TextPreprocessConfig:
        """返回 S2-Pro 特殊包裹符（``[...]`` 与 ``<|...|>``）及多语标点分段配置。"""
        return S2_PRO_TEXT_PREPROCESS_CONFIG

    def load_runtime(self, request: RuntimeRequest) -> S2ProRuntime:
        """按统一 ``RuntimeRequest`` 加载 S2-Pro 运行时。

        Args:
            request: 包含模型目录、执行计划与精度策略的初始化请求。

        Returns:
            初始化完成的 ``S2ProRuntime`` 实例。
        """
        logger.info("[StreamVox] 正在加载 S2-Pro (4B) 统一运行时...")
        return S2ProRuntime(request, model_spec=self.spec)

    def create_default_voice(self, runtime: ModelRuntime) -> VoiceProfile | None:
        """无参考且无 LoRA 时不支持纯文本零音色合成，固定返回 ``None``。

        纯 LoRA 免参考音色请通过注册 ``kind="lora"`` 的 ``VoiceBundle`` 或传入 ``adapters`` 使用。
        """
        _ = runtime
        return None

    def normalize_synthesize_kwargs(self, **model_kwargs: object) -> dict[str, object]:
        """校验并归一化透传给 S2-Pro 的通用分段参数与私有采样参数。

        Args:
            **model_kwargs: 引擎透传的键值对。

        Returns:
            通过类型与取值范围校验的参数字典。

        Raises:
            ValueError: 任一参数类型错误、包含 NaN/Inf 或超出合法区间时抛出。
        """
        allowed_keys = {
            "max_length",
            "min_length",
            "remove_meaningless_chars",
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "ras_win_size",
            "ras_tau_r",
        }
        normalized = {key: value for key, value in model_kwargs.items() if key in allowed_keys}

        for int_key in ("max_length", "min_length", "top_k", "seed", "ras_win_size"):
            val = normalized.get(int_key)
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, int):
                raise ValueError(f"{int_key} 必须为整数。")
            if int_key == "max_length" and val <= 0:
                raise ValueError("max_length 必须为正整数。")
            if int_key in {"min_length", "top_k", "ras_win_size"} and val < 0:
                raise ValueError(f"{int_key} 不能为负数。")

        remove_flag = normalized.get("remove_meaningless_chars")
        if remove_flag is not None and not isinstance(remove_flag, bool):
            raise ValueError("remove_meaningless_chars 必须为布尔值。")

        for float_key in ("temperature", "top_p", "ras_tau_r"):
            val = normalized.get(float_key)
            if val is None:
                continue
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{float_key} 必须为有限实数。")
            num = float(val)
            if float_key == "top_p" and not (0.0 < num <= 1.0):
                raise ValueError("top_p 必须落在 (0, 1] 区间内。")
            if float_key == "ras_tau_r" and not (0.0 <= num <= 1.0):
                raise ValueError("ras_tau_r 必须落在 [0, 1] 区间内。")
            normalized[float_key] = num

        return normalized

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
        """从单条或多条参考音频提取与 LoRA 解耦的 L1 音色资产 ``VoiceProfile``。

        Args:
            runtime: 已加载的 ``S2ProRuntime``。
            voice_id: 音色唯一标识。
            sample_rate: 单个采样率或与 ``audio_data`` 等长的采样率列表。
            audio_path: 单条或多条参考音频路径（与 ``audio_data`` 互斥）。
            audio_data: 单条或多条内存参考音频数组（与 ``audio_path`` 互斥）。
            prompt_text: 单条或多条参考转写文本（S2-Pro 必填，用于与参考 VQ 码本对齐）。

        Returns:
            包含 L1 码本、单参考声码器预热状态、尾帧与冷参考音频的 ``VoiceProfile``。

        Raises:
            TypeError: ``runtime`` 不是 ``S2ProRuntime`` 或参数类型不匹配时抛出。
            ValueError: 缺少参考文本/音频、列表长度不一致或参考序列超过上下文容量时抛出。
        """
        if not isinstance(runtime, S2ProRuntime):
            raise TypeError("S2Pro4BGGUFFamily.create_voice 需要 S2ProRuntime 实例。")
        if prompt_text is None:
            raise ValueError("S2-Pro create_voice 必须提供 prompt_text 以对齐参考语音码本。")

        waveforms = self._load_reference_waveforms(
            target_sample_rate=runtime.sample_rate,
            sample_rate=sample_rate,
            audio_path=audio_path,
            audio_data=audio_data,
        )
        prompt_texts, ref_texts = self._normalize_reference_texts(prompt_text, len(waveforms))

        encoded_refs: list[np.ndarray] = []
        references: list[VoiceReference] = []
        for idx, (waveform, ref_text) in enumerate(zip(waveforms, ref_texts, strict=True)):
            encoded_refs.append(runtime.encode_reference_audio(waveform))
            references.append(
                build_voice_reference(
                    audio=waveform,
                    sample_rate=runtime.sample_rate,
                    index=idx,
                    prompt_text=ref_text,
                )
            )

        prompt_codes = np.ascontiguousarray(np.concatenate(encoded_refs, axis=1), dtype=np.int64)

        # 在提取阶段提前验证参考前缀不超上下文上限，避免落盘后在流式请求时才报错。
        prefix_prompt = build_role_prefix_prompt(
            runtime.tokenizer,
            runtime.num_codebooks,
            prompt_texts,
            [prompt_codes],
        )
        if int(prefix_prompt.values.shape[1]) + S2_PRO_CONTEXT_RESET_MARGIN >= runtime.config.n_ctx:
            raise ValueError("S2-Pro 参考音频与参考文本过长，超出当前配置的 n_ctx 限制。")

        # 单参考预热声码器初态并切出不足 21 帧的尾帧；多参考视作多说话人对话，不偏向单一说话人声码器初态。
        if len(encoded_refs) == 1:
            decoder_state, decoder_tail_codes = runtime.prewarm_vocoder_for_reference(prompt_codes)
        else:
            decoder_state = {}
            decoder_tail_codes = np.zeros((runtime.num_codebooks, 0), dtype=np.int64)

        # L1 资产严格只保存 LoRA 无关特征（prompt_codes / decoder_state / decoder_tail_codes），
        # Slow KV 前缀由 L2 PrefixKVCache 按 adapter_fingerprint 动态构建与隔离。
        prompt_arrays: dict[str, np.ndarray] = {
            "prompt_codes": prompt_codes,
            "decoder_tail_codes": np.ascontiguousarray(decoder_tail_codes, dtype=np.int64),
        }
        for name, state_arr in decoder_state.items():
            prompt_arrays[f"{DECODER_STATE_ARRAY_PREFIX}{name}"] = np.asarray(state_arr).copy()

        prompt_meta = {
            "prompt_text": prompt_texts,
            "decoder_state_names": sorted(decoder_state),
            "prompt_fingerprint": compute_prompt_fingerprint(prompt_texts, prompt_codes),
        }
        profile = VoiceProfile(
            voice_id=voice_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays=prompt_arrays,
            prompt_meta=prompt_meta,
            references=tuple(references),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )
        runtime.prepare_reference(profile)
        return profile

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
        """校验音色归属并启动 S2-Pro 双流异步流式语音合成。

        Args:
            runtime: 已加载的 ``S2ProRuntime``。
            text: 待合成目标文本。
            voice: 音色资产对象（支持 L1 / L2 LoRA / 混合音色）。
            adapters: 本次请求额外叠加的动态适配器。
            telemetry: 可选性能埋点容器。
            **normalized_kwargs: 经 ``normalize_synthesize_kwargs`` 归一化的参数。

        Yields:
            逐块产出的单声道 ``float32`` PCM 音频数组。
        """
        if not isinstance(runtime, S2ProRuntime):
            raise TypeError("S2Pro4BGGUFFamily.synthesize 需要 S2ProRuntime 实例。")
        if voice.model != self.model_name:
            raise ValueError(f"音色模型不匹配：期望 {self.model_name!r}，实际 {voice.model!r}。")

        return runtime.stream_synthesis(
            text=text,
            voice=voice,
            adapters=adapters,
            telemetry=telemetry,
            max_length=normalized_kwargs.get("max_length"),  # type: ignore[arg-type]
            min_length=normalized_kwargs.get("min_length"),  # type: ignore[arg-type]
            remove_meaningless_chars=bool(normalized_kwargs.get("remove_meaningless_chars", False)),
            temperature=normalized_kwargs.get("temperature"),  # type: ignore[arg-type]
            top_p=normalized_kwargs.get("top_p"),  # type: ignore[arg-type]
            top_k=normalized_kwargs.get("top_k"),  # type: ignore[arg-type]
            seed=normalized_kwargs.get("seed", 42),  # type: ignore[arg-type]
            ras_win_size=normalized_kwargs.get("ras_win_size"),  # type: ignore[arg-type]
            ras_tau_r=normalized_kwargs.get("ras_tau_r"),  # type: ignore[arg-type]
        )

    @staticmethod
    def _load_reference_waveforms(
        *,
        target_sample_rate: int,
        sample_rate: int | list[int],
        audio_path: str | list[str] | None,
        audio_data: np.ndarray | list[np.ndarray] | None,
    ) -> list[np.ndarray]:
        """统一读取并重采样单条或多条参考音频到目标采样率。"""
        if audio_path is not None and audio_data is not None:
            raise ValueError("audio_path 与 audio_data 互斥，只能提供其一。")
        if audio_path is None and audio_data is None:
            raise ValueError("构建 S2-Pro 参考音色必须提供 audio_path 或 audio_data。")

        if audio_path is not None:
            paths = audio_path if isinstance(audio_path, list) else [audio_path]
            if not paths:
                raise ValueError("audio_path 列表不能为空。")
            waveforms: list[np.ndarray] = []
            for path in paths:
                if not isinstance(path, str) or not path.strip():
                    raise TypeError("audio_path 每项必须为非空字符串。")
                waveforms.append(
                    load_and_resample_audio(audio_path=path, target_sample_rate=target_sample_rate)
                )
            return waveforms

        assert audio_data is not None
        audios = audio_data if isinstance(audio_data, list) else [audio_data]
        if not audios:
            raise ValueError("audio_data 列表不能为空。")
        if isinstance(sample_rate, list):
            if len(sample_rate) != len(audios):
                raise ValueError("sample_rate 列表长度必须与 audio_data 列表长度一致。")
            rates = sample_rate
        else:
            rates = [sample_rate] * len(audios)

        waveforms = []
        for arr, rate in zip(audios, rates, strict=True):
            if not isinstance(arr, np.ndarray):
                raise TypeError("audio_data 每项必须为 numpy.ndarray。")
            if isinstance(rate, bool) or not isinstance(rate, int):
                raise TypeError("sample_rate 每项必须为整数。")
            waveforms.append(
                load_and_resample_audio(
                    audio_data=arr,
                    sample_rate=rate,
                    target_sample_rate=target_sample_rate,
                )
            )
        return waveforms

    @staticmethod
    def _normalize_reference_texts(
        prompt_text: str | list[str],
        audio_count: int,
    ) -> tuple[list[str], list[str | None]]:
        """校验参考文本列表与参考音频数量对齐，同时产出冷参考记录文本列表。"""
        if isinstance(prompt_text, list):
            if len(prompt_text) != audio_count:
                raise ValueError("prompt_text 列表长度必须与参考音频数量一致。")
            if not prompt_text or any(not isinstance(item, str) or not item.strip() for item in prompt_text):
                raise ValueError("S2-Pro prompt_text 列表每项必须为非空字符串。")
            return list(prompt_text), list(prompt_text)

        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise ValueError("S2-Pro create_voice 需要非空的 prompt_text。")
        ref_texts: list[str | None] = [prompt_text] + [None for _ in range(audio_count - 1)]
        return [prompt_text], ref_texts


__all__ = ["S2Pro4BGGUFFamily"]
