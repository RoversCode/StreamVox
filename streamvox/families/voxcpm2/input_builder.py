"""组装 VoxCPM2 四模式标准输入并生成双 LM KV 前缀指纹。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import threading
from typing import Any, Callable

import numpy as np

from ...assets.prompt_audio import load_and_resample_audio


def compute_ref_prefix_fingerprint(
    *,
    ref_audio_feat: np.ndarray,
    reference_locenc_hidden: np.ndarray,
    ref_audio_start_token: int,
    ref_audio_end_token: int,
) -> str:
    """计算参考音频前缀内容的确定性哈希，供双 LM ``PrefixKVCache`` 原子复用。

    Args:
        ref_audio_feat: 参考音频编码特征 ``[L_ref, P, D]``。
        reference_locenc_hidden: 参考音频对应的 ``locenc`` 隐状态 ``[L_ref, H]``。
        ref_audio_start_token: 参考音频起始特殊 token ID。
        ref_audio_end_token: 参考音频结束特殊 token ID。

    Returns:
        64 位十六进制 SHA256 摘要。
    """
    feat = np.ascontiguousarray(ref_audio_feat, dtype=np.float32)
    hidden = np.ascontiguousarray(reference_locenc_hidden, dtype=np.float32)
    digest = hashlib.sha256()
    digest.update(f"voxcpm2-ref:{int(ref_audio_start_token)}:{int(ref_audio_end_token)}:".encode("ascii"))
    digest.update(str(feat.shape).encode("ascii"))
    digest.update(feat.tobytes(order="C"))
    digest.update(str(hidden.shape).encode("ascii"))
    digest.update(hidden.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class HybridPromptCache:
    """承载单次合成请求所用的预编码参考与续写音频特征。"""

    mode: str
    prompt_text: str | None
    audio_feat: np.ndarray | None
    prompt_locenc_hidden: np.ndarray | None
    ref_audio_feat: np.ndarray | None
    reference_locenc_hidden: np.ndarray | None
    ref_prefix_fingerprint: str | None = None


@dataclass(frozen=True, slots=True)
class HybridPreparedInputs:
    """描述单段待合成文本的 patch-major 标准输入与参考前缀边界。"""

    mode: str
    text_token: np.ndarray
    text_mask: np.ndarray
    audio_feat: np.ndarray
    feat_mask: np.ndarray
    locenc_hidden: np.ndarray | None
    text_length: int
    context_len: int
    ref_prefix_len: int = 0
    ref_prefix_fingerprint: str | None = None


def _run_graph_single_output(runner: Any, input_name: str, tensor: np.ndarray) -> np.ndarray:
    """统一调用 ``OrtGraphRunner``、自定义单步运行器或裸 callable 并提取首输出数组。"""
    contiguous = np.ascontiguousarray(tensor, dtype=np.float32)
    if hasattr(runner, "run"):
        outputs = runner.run({input_name: contiguous})
        first = next(iter(outputs.values()))
        return np.asarray(first, dtype=np.float32)
    if callable(runner):
        return np.asarray(runner(contiguous), dtype=np.float32)
    raise TypeError(f"unsupported ONNX runner type: {type(runner)!r}")


class HybridInputBuilder:
    """负责 VoxCPM2 音频特征编码与四模式（text/ref/continuation/ref_continuation）输入组装。

    Args:
        audio_encoder_runner: ``AudioVAE encoder`` 图执行器或可调用对象。
        locenc_runner: ``LocEnc`` 图执行器或可调用对象。
        tokenizer: 负责中文拆字的 VoxCPM2 分词器。
        audio_start_token: ``<|audio_start|>`` token ID。
        ref_audio_start_token: ``<|ref_audio_start|>`` token ID。
        ref_audio_end_token: ``<|ref_audio_end|>`` token ID。
        patch_size: 单个 patch 包含的潜变量帧数（默认 4）。
        latent_dim: 潜变量通道维（默认 64）。
        chunk_size: 编码器每帧波形步长（默认 640）。
        sample_rate: AudioVAE 编码器输入采样率（默认 16000 Hz）。
        compute_lock: 可选与运行时共享的 ONNX 计算锁，串行化对 CUDA Graph 会话的并发调用。
    """

    def __init__(
        self,
        *,
        audio_encoder_runner: Any,
        locenc_runner: Any,
        tokenizer: Callable[[str], list[int]],
        audio_start_token: int,
        ref_audio_start_token: int,
        ref_audio_end_token: int,
        patch_size: int,
        latent_dim: int,
        chunk_size: int,
        sample_rate: int,
        compute_lock: Any | None = None,
    ) -> None:
        self.audio_encoder_runner = audio_encoder_runner
        self._compute_lock = compute_lock if compute_lock is not None else threading.RLock()
        self.locenc_runner = locenc_runner
        self.tokenizer = tokenizer
        self.audio_start_token = int(audio_start_token)
        self.ref_audio_start_token = int(ref_audio_start_token)
        self.ref_audio_end_token = int(ref_audio_end_token)
        self.patch_size = int(patch_size)
        self.latent_dim = int(latent_dim)
        self.chunk_size = int(chunk_size)
        self.sample_rate = int(sample_rate)
        # 缓存全零 patch 对应的 locenc 隐藏向量，避免每次构建文本/边界填充时重复跑 ONNX。
        self._zero_patch_locenc_hidden: np.ndarray | None = None

    def build_prompt_cache(
        self,
        *,
        prompt_text: str | None = None,
        prompt_audio_feat: np.ndarray | None = None,
        prompt_locenc_hidden: np.ndarray | None = None,
        reference_audio_feat: np.ndarray | None = None,
        reference_locenc_hidden: np.ndarray | None = None,
    ) -> HybridPromptCache | None:
        """组装语义对齐的 ``HybridPromptCache``，纯文本模式返回 ``None``。

        Args:
            prompt_text: 续写模式所需的提示转写文本。
            prompt_audio_feat: 续写音频预编码特征（left padding）。
            prompt_locenc_hidden: 续写音频预编码 ``locenc`` 隐状态。
            reference_audio_feat: 参考音频预编码特征（right padding）。
            reference_locenc_hidden: 参考音频预编码 ``locenc`` 隐状态。

        Returns:
            构建完成的 ``HybridPromptCache``；无任何参考/续写特征时返回 ``None``。

        Raises:
            ValueError: 续写音频与 ``prompt_text`` 未成对提供，或缺少对应特征数组时抛出。
        """
        has_prompt_audio = prompt_audio_feat is not None or prompt_locenc_hidden is not None
        has_reference_audio = reference_audio_feat is not None or reference_locenc_hidden is not None
        if has_prompt_audio != (prompt_text is not None):
            raise ValueError("prompt audio and prompt_text must both be provided or both be None")
        if not has_prompt_audio and not has_reference_audio:
            return None

        audio_feat, resolved_prompt_locenc = self._resolve_feature_pair(
            audio_feat=prompt_audio_feat,
            locenc_hidden=prompt_locenc_hidden,
            enabled=has_prompt_audio,
            field_name="prompt_audio_feat",
        )
        ref_audio_feat, resolved_ref_locenc = self._resolve_feature_pair(
            audio_feat=reference_audio_feat,
            locenc_hidden=reference_locenc_hidden,
            enabled=has_reference_audio,
            field_name="reference_audio_feat",
        )

        ref_fp: str | None = None
        if ref_audio_feat is not None and resolved_ref_locenc is not None:
            ref_fp = compute_ref_prefix_fingerprint(
                ref_audio_feat=ref_audio_feat,
                reference_locenc_hidden=resolved_ref_locenc,
                ref_audio_start_token=self.ref_audio_start_token,
                ref_audio_end_token=self.ref_audio_end_token,
            )

        mode = self._resolve_cache_mode(audio_feat=audio_feat, ref_audio_feat=ref_audio_feat)
        return HybridPromptCache(
            mode=mode,
            prompt_text=prompt_text,
            audio_feat=audio_feat,
            prompt_locenc_hidden=resolved_prompt_locenc,
            ref_audio_feat=ref_audio_feat,
            reference_locenc_hidden=resolved_ref_locenc,
            ref_prefix_fingerprint=ref_fp,
        )

    def build_standard_inputs(
        self,
        *,
        target_text: str,
        prompt_cache: HybridPromptCache | None,
        control_text: str | None = None,
        streaming_prefix_len: int = 4,
    ) -> HybridPreparedInputs:
        """按 VoxCPM2 官方四模式布局构造文本 token、掩码、音频特征与前缀切分长度。

        Args:
            target_text: 当前待合成文本段。
            prompt_cache: ``build_prompt_cache`` 生成的预编码提示缓存；纯文本模式为 ``None``。
            control_text: 可选控制文本（仅 ``text/ref`` 模式生效，原样拼接为 ``(control_text)target_text``）。
            streaming_prefix_len: 流式上下文 patch 窗口长度。

        Returns:
            包含完整时间轴张量与 ``ref_prefix_len`` 的 ``HybridPreparedInputs``。
        """
        # control_text 首尾空格可能承载控制语义，因此严禁 strip，直接按官方括号前缀格式拼接。
        normalized_control = "" if control_text is None else str(control_text)
        effective_target = f"({normalized_control}){target_text}" if normalized_control != "" else target_text

        mode = "zero_shot" if prompt_cache is None else prompt_cache.mode
        full_text = (
            (prompt_cache.prompt_text or "") + effective_target
            if prompt_cache is not None and mode in ("continuation", "ref_continuation")
            else effective_target
        )

        text_ids = np.asarray(self.tokenizer(full_text), dtype=np.int64)
        base_text_token = np.concatenate([text_ids, np.asarray([self.audio_start_token], dtype=np.int64)], axis=0)
        text_length = int(base_text_token.shape[0])

        text_token, audio_feat, text_mask, feat_mask, ref_prefix_len = self._assemble_mode_tensors(
            mode=mode,
            base_text_token=base_text_token,
            prompt_cache=prompt_cache,
        )

        context_len = 0
        if feat_mask.size > 0 and int(feat_mask[-1]) == 1:
            audio_indices = np.nonzero(feat_mask)[0]
            context_len = int(min(max(0, streaming_prefix_len - 1), len(audio_indices)))

        locenc_hidden = self._build_locenc_hidden(
            mode=mode,
            text_length=text_length,
            prompt_cache=prompt_cache,
        )
        ref_fp = None if prompt_cache is None or ref_prefix_len == 0 else prompt_cache.ref_prefix_fingerprint

        return HybridPreparedInputs(
            mode=mode,
            text_token=text_token,
            text_mask=text_mask,
            audio_feat=np.ascontiguousarray(audio_feat, dtype=np.float32),
            feat_mask=feat_mask,
            locenc_hidden=locenc_hidden,
            text_length=text_length,
            context_len=context_len,
            ref_prefix_len=ref_prefix_len,
            ref_prefix_fingerprint=ref_fp,
        )

    def encode_wav(self, wav_path: str, *, padding_mode: str) -> np.ndarray:
        """读取本地音频文件、重采样至编码采样率并编码为 patch-major ``audio_feat``。

        Args:
            wav_path: 音频文件路径。
            padding_mode: 对齐补零方向（``left`` 用于续写，``right`` 用于音色参考）。

        Returns:
            形状为 ``[patch_count, patch_size, latent_dim]`` 的 ``float32`` 数组。
        """
        audio = load_and_resample_audio(audio_path=wav_path, target_sample_rate=self.sample_rate)
        return self.encode_audio(audio, padding_mode=padding_mode)

    def encode_audio(self, audio: np.ndarray, *, padding_mode: str) -> np.ndarray:
        """将已对齐采样率的单声道波形编码为 patch-major ``audio_feat``。

        Args:
            audio: 采样率等于 ``self.sample_rate``（16kHz）的单声道波形。
            padding_mode: 对齐补零方向（``left`` 或 ``right``）。

        Returns:
            形状为 ``[patch_count, patch_size, latent_dim]`` 的 ``float32`` 数组。

        Raises:
            ValueError: 输入音频为空或补零方向非法时抛出。
        """
        if padding_mode not in {"left", "right"}:
            raise ValueError(f"padding_mode must be 'left' or 'right', got {padding_mode!r}")
        waveform_1d = np.asarray(audio, dtype=np.float32).reshape(-1)
        if waveform_1d.size == 0:
            raise ValueError("audio must not be empty")

        patch_len = int(self.patch_size * self.chunk_size)
        padding_size = int(math.ceil(max(1, len(waveform_1d)) / patch_len) * patch_len - len(waveform_1d))
        if padding_size > 0:
            pad_width = (padding_size, 0) if padding_mode == "left" else (0, padding_size)
            waveform_1d = np.pad(waveform_1d, pad_width=pad_width, mode="constant")

        waveform = np.ascontiguousarray(waveform_1d[None, None, :], dtype=np.float32)
        with self._compute_lock:
            audio_feat = _run_graph_single_output(self.audio_encoder_runner, "waveform", waveform)
        return np.ascontiguousarray(audio_feat.squeeze(0), dtype=np.float32)

    def encode_audio_feat(self, audio_feat: np.ndarray) -> np.ndarray:
        """使用 ``LocEnc`` 将 patch 序列编码为 LM 预填充可复用的隐状态。

        Args:
            audio_feat: 形状为 ``[patch_count, patch_size, latent_dim]`` 的音频特征。

        Returns:
            形状为 ``[patch_count, hidden_dim]`` 的 ``float32`` 隐状态数组。

        Raises:
            ValueError: 形状不是 3D 或 ``patch_count == 0`` 时抛出。
        """
        feat = np.asarray(audio_feat, dtype=np.float32)
        if feat.ndim != 3 or feat.shape[0] == 0:
            raise ValueError("audio_feat must have shape [patch_count, patch_size, latent_dim] with patch_count > 0")
        with self._compute_lock:
            hidden = _run_graph_single_output(self.locenc_runner, "patches", feat[None, ...]).squeeze(0)
        return np.ascontiguousarray(hidden, dtype=np.float32)

    def prepare_prompt_source_features(
        self,
        wav_path: str | None,
        audio: np.ndarray | None,
        *,
        padding_mode: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """一次性编码参考/续写音频的 ``(audio_feat, locenc_hidden)`` 对。

        Args:
            wav_path: 可选本地音频路径（与 ``audio`` 二选一）。
            audio: 可选已对齐至 ``self.sample_rate`` 的内存波形。
            padding_mode: 补零方向（``left`` 或 ``right``）。

        Returns:
            ``(audio_feat, locenc_hidden)`` 二元组。

        Raises:
            ValueError: 两种输入来源均为空时抛出。
        """
        if wav_path is not None:
            audio_feat = self.encode_wav(wav_path, padding_mode=padding_mode)
        elif audio is not None:
            audio_feat = self.encode_audio(audio, padding_mode=padding_mode)
        else:
            raise ValueError("wav_path or audio is required to build prompt cache")
        return audio_feat, self.encode_audio_feat(audio_feat)

    def _resolve_feature_pair(
        self,
        *,
        audio_feat: np.ndarray | None,
        locenc_hidden: np.ndarray | None,
        enabled: bool,
        field_name: str,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """校验并补齐单路（prompt 或 reference）的特征与 locenc 隐状态对。"""
        if not enabled:
            return None, None
        if audio_feat is None:
            raise ValueError(f"{field_name} is required when locenc_hidden is provided")
        feat = np.ascontiguousarray(audio_feat, dtype=np.float32)
        hidden = (
            np.ascontiguousarray(locenc_hidden, dtype=np.float32)
            if locenc_hidden is not None
            else self.encode_audio_feat(feat)
        )
        return feat, hidden

    @staticmethod
    def _resolve_cache_mode(
        *,
        audio_feat: np.ndarray | None,
        ref_audio_feat: np.ndarray | None,
    ) -> str:
        """依据提示与参考特征的组合确定内部模式名。"""
        if audio_feat is not None and ref_audio_feat is not None:
            return "ref_continuation"
        if ref_audio_feat is not None:
            return "reference"
        return "continuation"

    def _assemble_mode_tensors(
        self,
        *,
        mode: str,
        base_text_token: np.ndarray,
        prompt_cache: HybridPromptCache | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
        """按四种模式拼接 ``(text_token, audio_feat, text_mask, feat_mask, ref_prefix_len)``。"""
        text_length = int(base_text_token.shape[0])
        text_pad_feat = np.zeros((text_length, self.patch_size, self.latent_dim), dtype=np.float32)

        if mode in ("zero_shot", "continuation"):
            prompt_feat = (
                prompt_cache.audio_feat
                if prompt_cache is not None and prompt_cache.audio_feat is not None
                else np.empty((0, self.patch_size, self.latent_dim), dtype=np.float32)
            )
            audio_length = int(prompt_feat.shape[0])
            text_token = np.concatenate([base_text_token, np.zeros((audio_length,), dtype=np.int64)], axis=0)
            audio_feat = np.concatenate([text_pad_feat, prompt_feat], axis=0)
            text_mask = np.concatenate(
                [np.ones((text_length,), dtype=np.int32), np.zeros((audio_length,), dtype=np.int32)],
                axis=0,
            )
            feat_mask = np.concatenate(
                [np.zeros((text_length,), dtype=np.int32), np.ones((audio_length,), dtype=np.int32)],
                axis=0,
            )
            return text_token, audio_feat, text_mask, feat_mask, 0

        assert prompt_cache is not None and prompt_cache.ref_audio_feat is not None
        ref_tokens, ref_feats, ref_t_mask, ref_a_mask = self._make_ref_prefix(prompt_cache.ref_audio_feat)
        ref_prefix_len = int(ref_tokens.shape[0])

        if mode == "reference":
            text_token = np.concatenate([ref_tokens, base_text_token], axis=0)
            audio_feat = np.concatenate([ref_feats, text_pad_feat], axis=0)
            text_mask = np.concatenate([ref_t_mask, np.ones((text_length,), dtype=np.int32)], axis=0)
            feat_mask = np.concatenate([ref_a_mask, np.zeros((text_length,), dtype=np.int32)], axis=0)
            return text_token, audio_feat, text_mask, feat_mask, ref_prefix_len

        assert prompt_cache.audio_feat is not None
        prompt_audio_len = int(prompt_cache.audio_feat.shape[0])
        text_token = np.concatenate(
            [ref_tokens, base_text_token, np.zeros((prompt_audio_len,), dtype=np.int64)],
            axis=0,
        )
        audio_feat = np.concatenate([ref_feats, text_pad_feat, prompt_cache.audio_feat], axis=0)
        text_mask = np.concatenate(
            [
                ref_t_mask,
                np.ones((text_length,), dtype=np.int32),
                np.zeros((prompt_audio_len,), dtype=np.int32),
            ],
            axis=0,
        )
        feat_mask = np.concatenate(
            [
                ref_a_mask,
                np.zeros((text_length,), dtype=np.int32),
                np.ones((prompt_audio_len,), dtype=np.int32),
            ],
            axis=0,
        )
        return text_token, audio_feat, text_mask, feat_mask, ref_prefix_len

    def _build_locenc_hidden(
        self,
        *,
        mode: str,
        text_length: int,
        prompt_cache: HybridPromptCache | None,
    ) -> np.ndarray:
        """拼接与 ``audio_feat`` 首维严格对齐的整段 ``locenc_hidden``。"""
        zero_patch_locenc = self._get_zero_patch_locenc_hidden()
        text_locenc = np.repeat(zero_patch_locenc[None, :], int(text_length), axis=0)

        if mode == "zero_shot":
            return np.ascontiguousarray(text_locenc, dtype=np.float32)
        if mode == "continuation":
            assert prompt_cache is not None and prompt_cache.prompt_locenc_hidden is not None
            return np.ascontiguousarray(
                np.concatenate([text_locenc, prompt_cache.prompt_locenc_hidden], axis=0),
                dtype=np.float32,
            )

        assert prompt_cache is not None and prompt_cache.reference_locenc_hidden is not None
        ref_prefix = np.concatenate(
            [zero_patch_locenc[None, :], prompt_cache.reference_locenc_hidden, zero_patch_locenc[None, :]],
            axis=0,
        )
        if mode == "reference":
            return np.ascontiguousarray(np.concatenate([ref_prefix, text_locenc], axis=0), dtype=np.float32)

        assert prompt_cache.prompt_locenc_hidden is not None
        return np.ascontiguousarray(
            np.concatenate([ref_prefix, text_locenc, prompt_cache.prompt_locenc_hidden], axis=0),
            dtype=np.float32,
        )

    def _get_zero_patch_locenc_hidden(self) -> np.ndarray:
        """惰性计算并缓存全零 patch 对应的单步 ``locenc`` 隐藏向量。"""
        if self._zero_patch_locenc_hidden is None:
            zero_patch = np.zeros((1, self.patch_size, self.latent_dim), dtype=np.float32)
            self._zero_patch_locenc_hidden = self.encode_audio_feat(zero_patch)[0]
        return np.asarray(self._zero_patch_locenc_hidden, dtype=np.float32)

    def _make_ref_prefix(self, ref_feat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """构造 ``[ref_audio_start, ref_audio, ref_audio_end]`` 参考隔离前缀。"""
        ref_len = int(ref_feat.shape[0])
        zero_patch = np.zeros((1, self.patch_size, self.latent_dim), dtype=np.float32)
        tokens = np.concatenate(
            [
                np.asarray([self.ref_audio_start_token], dtype=np.int64),
                np.zeros((ref_len,), dtype=np.int64),
                np.asarray([self.ref_audio_end_token], dtype=np.int64),
            ],
            axis=0,
        )
        feats = np.concatenate([zero_patch, np.asarray(ref_feat, dtype=np.float32), zero_patch], axis=0)
        text_mask = np.concatenate(
            [
                np.asarray([1], dtype=np.int32),
                np.zeros((ref_len,), dtype=np.int32),
                np.asarray([1], dtype=np.int32),
            ],
            axis=0,
        )
        feat_mask = np.concatenate(
            [
                np.asarray([0], dtype=np.int32),
                np.ones((ref_len,), dtype=np.int32),
                np.asarray([0], dtype=np.int32),
            ],
            axis=0,
        )
        return tokens, feats, text_mask, feat_mask


__all__ = [
    "HybridInputBuilder",
    "HybridPreparedInputs",
    "HybridPromptCache",
    "compute_ref_prefix_fingerprint",
]
