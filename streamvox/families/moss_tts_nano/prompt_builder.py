"""封装 MOSS-TTS-Nano SentencePiece 分词、参考音频编码与可复用前缀 Prompt 构造。"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
import hashlib
from pathlib import Path
import threading
from typing import Any

import numpy as np
import sentencepiece as spm

from ...assets.prompt_audio import read_audio_file
from ...backends.ort.graph_runner import OrtGraphRunner
from .common import MossOnnxBundle, resample_and_match_channels


@dataclass(frozen=True, slots=True)
class MossPromptRequest:
    """拆分固定前缀与文本后缀的 MOSS 推理输入矩阵。

    业务意图：
    - ``voice_clone`` 模式下，``[user_prefix, audio_start, ref_codes, audio_end, after_ref]``
      （约 152 token）在同一音色下对每段文本完全不变；
    - ``continuation`` 模式下，``[user_prefix, "None", after_ref]``（69 token）同样完全不变；
    - 拆分为 ``prefix_rows`` 与 ``suffix_rows`` 后，GGUF 路径可通过 ``PrefixKVCache``
      直接跳过全部前缀重算，同时 ``full_rows`` 保持与存量 ONNX 路径逐位一致。

    Args:
        mode: 规范化后的模式名（``voice_clone`` 或 ``continuation``）。
        prefix_rows: 不变前缀矩阵，形状 ``[P, n_vq + 1]``，``int32``。
        suffix_rows: 随目标文本变化的后缀矩阵，形状 ``[S, n_vq + 1]``，``int32``。
        full_rows: 拼接后的完整预填充矩阵，形状 ``[P + S, n_vq + 1]``，``int32``。
        prefix_fingerprint: 绑定模式与前缀字节的确定性 SHA256，用于 ``PrefixCacheKey``。
    """

    mode: str
    prefix_rows: np.ndarray
    suffix_rows: np.ndarray
    full_rows: np.ndarray
    prefix_fingerprint: str


class MossAudioEncoder:
    """MOSS SentencePiece 分词器与 48kHz 参考音频 Codec 编码器。

    Args:
        bundle: 已加载的 MOSS 元数据与路径包。
        codec_encode_runner: 承载 ``moss_audio_tokenizer_encode.onnx`` 的 ``OrtGraphRunner``。
        codec_encode_factory: 在提取参考音色时按需创建临时会话。
        sp_model: 可选外部注入的分词器实例，便于单元测试隔离。
    """

    def __init__(
        self,
        *,
        bundle: MossOnnxBundle,
        codec_encode_runner: OrtGraphRunner | None,
        codec_encode_factory: Callable[[], OrtGraphRunner] | None = None,
        sp_model: Any | None = None,
    ) -> None:
        self.bundle = bundle
        self.codec_meta = bundle.codec_meta
        self._runner = codec_encode_runner
        self._codec_factory = codec_encode_factory
        self.sp_model = (
            spm.SentencePieceProcessor(model_file=str(bundle.tokenizer_path)) if sp_model is None else sp_model
        )
        self._sample_rate = int(self.codec_meta["codec_config"]["sample_rate"])
        self._channels = int(self.codec_meta["codec_config"]["channels"])
        self._num_quantizers = int(self.codec_meta["codec_config"]["num_quantizers"])
        self._lock = threading.Lock()
        self._closed = False

    @property
    def sample_rate(self) -> int:
        """返回 Codec 编码器目标采样率（Hz）。"""
        return self._sample_rate

    @property
    def channels(self) -> int:
        """返回 Codec 编码器目标声道数。"""
        return self._channels

    @property
    def num_quantizers(self) -> int:
        """返回音频码本通道数（MOSS-TTS-Nano 为 16）。"""
        return self._num_quantizers

    @property
    def providers(self) -> tuple[str, ...]:
        """返回底层 Codec 编码会话实际激活的 ORT Provider 元组。"""
        if self._runner is None:
            return ()
        return self._runner.providers

    def encode_text(self, text: str) -> list[int]:
        """使用 SentencePiece 将文本编码为整型 token ID 列表。

        Args:
            text: 待编码文本。

        Returns:
            整型 token ID 列表。
        """
        return [int(token_id) for token_id in self.sp_model.encode(str(text or ""), out_type=int)]

    def encode_reference_audio_array(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """将内存参考音频数组编码为形状 ``[T, num_quantizers]`` 的 ``int32`` 音频码本。

        Args:
            audio: 输入波形数组（1D 或 2D）。
            sample_rate: 输入波形采样率（Hz）。

        Returns:
            形状为 ``(T, num_quantizers)`` 的连续 ``int32`` 码本数组。

        Raises:
            RuntimeError: 编码器未初始化或已关闭时抛出。
        """
        waveform = resample_and_match_channels(audio, int(sample_rate), self._sample_rate, self._channels)
        waveform_length = int(waveform.shape[-1])
        with self._lock:
            if self._closed:
                raise RuntimeError("MOSS 参考音频编码器不可用或已关闭。")
            feeds = {"waveform": waveform, "input_lengths": np.asarray([waveform_length], dtype=np.int32)}
            if self._runner is not None:
                outputs = self._runner.run(feeds, keep_outputs_on_device=False)
            elif self._codec_factory is not None:
                with closing(self._codec_factory()) as encoder:
                    outputs = {k: v.copy() for k, v in encoder.run(feeds, keep_outputs_on_device=False).items()}
            else:
                raise RuntimeError("MOSS 参考音频编码器不可用或已关闭。")
        audio_codes = np.asarray(outputs["audio_codes"], dtype=np.int32)
        code_length = int(np.asarray(outputs["audio_code_lengths"], dtype=np.int32).reshape(-1)[0])
        if code_length <= 0:
            return np.zeros((0, self._num_quantizers), dtype=np.int32)
        return np.ascontiguousarray(audio_codes[0, :code_length, : self._num_quantizers], dtype=np.int32)

    def encode_reference_audio_path(self, audio_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """从本地音频文件读取并编码参考音频，同时返回规整后的目标采样率波形。

        Args:
            audio_path: 本地音频文件路径。

        Returns:
            ``(prompt_audio_codes, resampled_waveform)`` 二元组；其中
            ``prompt_audio_codes`` 形状为 ``(T, num_quantizers)``，
            ``resampled_waveform`` 形状为 ``(channels, samples)``。
        """
        resolved = Path(audio_path).expanduser().resolve()
        loaded, input_rate = read_audio_file(resolved)
        raw_audio = np.asarray(loaded, dtype=np.float32)
        waveform = resample_and_match_channels(raw_audio, int(input_rate), self._sample_rate, self._channels)
        codes = self.encode_reference_audio_array(waveform[0], self._sample_rate)
        return codes, waveform[0]

    def close(self) -> None:
        """幂等释放 Codec 编码器持有的 ORT 会话（与编码调用互斥）。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._runner is not None:
                self._runner.close()
                self._runner = None


def _compute_prefix_fingerprint(mode: str, prefix_rows: np.ndarray) -> str:
    """计算前缀矩阵的稳定 SHA256 指纹，供 ``PrefixKVCache`` 精确匹配。"""
    digest = hashlib.sha256()
    digest.update(mode.encode("ascii"))
    digest.update(b":")
    digest.update(str(tuple(prefix_rows.shape)).encode("ascii"))
    digest.update(b":")
    digest.update(np.ascontiguousarray(prefix_rows, dtype=np.int32).tobytes(order="C"))
    return digest.hexdigest()


class MossPromptBuilder:
    """向量化构造 MOSS ``voice_clone`` 与 ``continuation`` 预填充矩阵。

    彻底消除旧实现中 ``build_text_rows`` + ``flatten3d_int32`` 的多层 Python 循环与列表拷贝。

    Args:
        bundle: 已加载的 MOSS 清单与元数据包。
        encoder: 持有 SentencePiece 分词器与参考音频编码器的 ``MossAudioEncoder``。
    """

    def __init__(self, *, bundle: MossOnnxBundle, encoder: MossAudioEncoder) -> None:
        self.bundle = bundle
        self.encoder = encoder
        tts_cfg = bundle.manifest["tts_config"]
        templates = bundle.manifest["prompt_templates"]

        self.n_vq = int(tts_cfg["n_vq"])
        self.row_width = self.n_vq + 1
        self.audio_pad_token_id = int(tts_cfg["audio_pad_token_id"])
        self.audio_start_token_id = int(tts_cfg["audio_start_token_id"])
        self.audio_end_token_id = int(tts_cfg["audio_end_token_id"])
        self.audio_user_slot_token_id = int(tts_cfg["audio_user_slot_token_id"])
        self.audio_assistant_slot_token_id = int(tts_cfg["audio_assistant_slot_token_id"])

        self._user_prefix_ids = [int(t) for t in templates["user_prompt_prefix_token_ids"]]
        self._after_ref_ids = [int(t) for t in templates["user_prompt_after_reference_token_ids"]]
        self._assistant_prefix_ids = [int(t) for t in templates["assistant_prompt_prefix_token_ids"]]

        # 预先构造纯文本 continuation 不变前缀，避免每次请求重复分词 "None" 与分配行矩阵。
        none_ids = self.encoder.encode_text("None")
        self._continuation_template_rows = self.build_text_rows(
            [*self._user_prefix_ids, *none_ids, *self._after_ref_ids]
        )
        self._continuation_template_fp = _compute_prefix_fingerprint(
            "continuation", self._continuation_template_rows
        )
        self._vc_head_rows = self.build_text_rows([*self._user_prefix_ids, self.audio_start_token_id])
        self._vc_after_audio_rows = self.build_text_rows([self.audio_end_token_id, *self._after_ref_ids])

    @property
    def sp_model(self) -> Any:
        """透出底层 SentencePiece 分词器供文本分段器计算 token 预算。"""
        return self.encoder.sp_model

    def build_text_rows(self, token_ids: list[int] | np.ndarray) -> np.ndarray:
        """构造纯文本/控制 token 行矩阵 ``[L, n_vq + 1]``，音频列全部填充 ``audio_pad_token_id``。

        Args:
            token_ids: 文本或控制 token 序列。

        Returns:
            连续 ``int32`` 二维矩阵。
        """
        ids = np.asarray(token_ids, dtype=np.int32).reshape(-1)
        rows = np.full((ids.size, self.row_width), self.audio_pad_token_id, dtype=np.int32)
        if ids.size > 0:
            rows[:, 0] = ids
        return rows

    def build_audio_rows(
        self,
        prompt_audio_codes: np.ndarray,
        *,
        slot_token_id: int | None = None,
    ) -> np.ndarray:
        """构造音频帧行矩阵 ``[T, n_vq + 1]``，第 0 列写入对应音频槽位 token。

        Args:
            prompt_audio_codes: 形状为 ``[T, C]`` 的整型码本数组（超出 ``n_vq`` 的列截断）。
            slot_token_id: 第 0 列槽位 token；为空时默认使用 ``audio_user_slot_token_id``。

        Returns:
            连续 ``int32`` 二维矩阵。

        Raises:
            ValueError: 输入不是二维数组时抛出。
        """
        codes = np.asarray(prompt_audio_codes, dtype=np.int32)
        if codes.size == 0:
            return np.zeros((0, self.row_width), dtype=np.int32)
        if codes.ndim != 2:
            raise ValueError(f"prompt_audio_codes 必须为二维数组，实际形状为 {codes.shape}。")

        frame_count = int(codes.shape[0])
        cols = min(int(codes.shape[1]), self.n_vq)
        resolved_slot = self.audio_user_slot_token_id if slot_token_id is None else int(slot_token_id)

        rows = np.full((frame_count, self.row_width), self.audio_pad_token_id, dtype=np.int32)
        rows[:, 0] = resolved_slot
        if cols > 0:
            rows[:, 1 : 1 + cols] = codes[:, :cols]
        return rows

    def build_request(
        self,
        *,
        text: str,
        mode: str,
        prompt_text: str | None = None,
        prompt_audio_codes: np.ndarray | None = None,
    ) -> MossPromptRequest:
        """按 ``voice_clone`` 或 ``continuation`` 语义构造带前缀切分的推理请求矩阵。

        Args:
            text: 当前待合成文本分段。
            mode: ``voice_clone`` 或 ``continuation``。
            prompt_text: ``continuation`` 模式可选参考转写文本。
            prompt_audio_codes: 可选参考音频码本数组 ``[T, n_vq]``。

        Returns:
            包含 ``prefix_rows``、``suffix_rows``、``full_rows`` 与 ``prefix_fingerprint`` 的请求对象。

        Raises:
            ValueError: 模式非法、``voice_clone`` 缺参考音频或 ``continuation`` 参考文本/音频不成对时抛出。
        """
        resolved_mode = str(mode or "continuation").strip().lower() or "continuation"
        if resolved_mode not in {"voice_clone", "continuation"}:
            raise ValueError(f"不支持的 MOSS 合成模式：{mode!r}，仅支持 voice_clone 或 continuation。")

        codes_arr = (
            np.zeros((0, self.n_vq), dtype=np.int32)
            if prompt_audio_codes is None
            else np.asarray(prompt_audio_codes, dtype=np.int32)
        )
        has_prompt_audio = codes_arr.size > 0
        has_prompt_text = bool(str(prompt_text or "").strip())

        if resolved_mode == "voice_clone":
            if not has_prompt_audio:
                raise ValueError("voice_clone 模式必须提供参考音频码本。")
            audio_rows = self.build_audio_rows(codes_arr, slot_token_id=self.audio_user_slot_token_id)
            prefix_rows = np.ascontiguousarray(
                np.concatenate((self._vc_head_rows, audio_rows, self._vc_after_audio_rows), axis=0),
                dtype=np.int32,
            )
            text_ids = self.encoder.encode_text(text)
            suffix_rows = self.build_text_rows(
                [*text_ids, *self._assistant_prefix_ids, self.audio_start_token_id]
            )
            full_rows = np.ascontiguousarray(np.concatenate((prefix_rows, suffix_rows), axis=0), dtype=np.int32)
            return MossPromptRequest(
                mode="voice_clone",
                prefix_rows=prefix_rows,
                suffix_rows=suffix_rows,
                full_rows=full_rows,
                prefix_fingerprint=_compute_prefix_fingerprint("voice_clone", prefix_rows),
            )

        if has_prompt_text != has_prompt_audio:
            raise ValueError("continuation 模式只接受纯目标文本，或同时提供 prompt_text 与参考音频。")

        effective_text = f"{prompt_text or ''}{text or ''}"
        text_ids = self.encoder.encode_text(effective_text)
        suffix_parts = [
            self.build_text_rows([*text_ids, *self._assistant_prefix_ids, self.audio_start_token_id])
        ]
        if has_prompt_audio:
            suffix_parts.append(
                self.build_audio_rows(codes_arr, slot_token_id=self.audio_assistant_slot_token_id)
            )
        suffix_rows = (
            suffix_parts[0]
            if len(suffix_parts) == 1
            else np.ascontiguousarray(np.concatenate(suffix_parts, axis=0), dtype=np.int32)
        )
        prefix_rows = self._continuation_template_rows
        full_rows = np.ascontiguousarray(np.concatenate((prefix_rows, suffix_rows), axis=0), dtype=np.int32)
        return MossPromptRequest(
            mode="continuation",
            prefix_rows=prefix_rows,
            suffix_rows=suffix_rows,
            full_rows=full_rows,
            prefix_fingerprint=self._continuation_template_fp,
        )

    def close(self) -> None:
        """幂等释放内部编码器资源。"""
        self.encoder.close()


__all__ = [
    "MossAudioEncoder",
    "MossPromptBuilder",
    "MossPromptRequest",
]
