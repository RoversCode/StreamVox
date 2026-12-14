"""按 Breeze 官方分段边界组装说话人槽位、指令、目标文本与缓存化的参考前缀。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from typing import Callable, Sequence

import numpy as np

from .spec import BREEZE_TTS_2_GGUF_SPEC

# 限制参考前缀 LRU 缓存内存占用，避免大量音色切换导致主机内存无界增长。
REFERENCE_PREFIX_CACHE_LIMIT_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CachedReferencePrefix:
    """保存已组装好的参考前缀嵌入及其紧凑内容指纹，消除每请求重算音频查表与 1MB SHA256。"""

    embeddings: np.ndarray        # 形状 [L_ref, hidden_size]，float32 连续布局
    length: int
    prompt_fingerprint: str       # 用于 PrefixKVCache 主键的紧凑 64 位 SHA256


def normalize_speaker_slot(slot: str | None) -> str:
    """校验并规范化 Breeze 内置说话人槽位（``[S0]``..``[S9]``）。

    Args:
        slot: 用户或 ``VoiceProfile.trigger_slot`` 提供的槽位名；为空时回退 ``[S0]``。

    Returns:
        合法的说话人槽位字符串。

    Raises:
        TypeError: ``slot`` 既不是 ``None`` 也不是字符串。
        ValueError: ``slot`` 不在 ``[S0]``..``[S9]`` 允许集合内。
    """
    if slot is None:
        return BREEZE_TTS_2_GGUF_SPEC.default_speaker_slot
    if not isinstance(slot, str):
        raise TypeError("speaker_slot 必须为字符串或 None。")
    cleaned = slot.strip()
    if not cleaned:
        return BREEZE_TTS_2_GGUF_SPEC.default_speaker_slot
    if cleaned not in BREEZE_TTS_2_GGUF_SPEC.valid_speaker_slots:
        valid = ", ".join(BREEZE_TTS_2_GGUF_SPEC.valid_speaker_slots)
        raise ValueError(f"不支持的 Breeze 说话人槽位 {slot!r}，允许范围：{valid}。")
    return cleaned


def tokenize_segment(tokenizer: object, text: str) -> list[int]:
    """按 Breeze 官方特殊符号边界执行解码再重编码，保持空格与控制符对齐。

    Args:
        tokenizer: 原检查点的 ``tokenizers.Tokenizer`` 实例。
        text: 已拼接说话人槽位及可选指令标记的文本段。

    Returns:
        保留官方边界的整数词元编号列表。
    """
    encoded_ids = tokenizer.encode(text, add_special_tokens=True).ids  # type: ignore[attr-defined]
    rendered = tokenizer.decode(encoded_ids, skip_special_tokens=False)  # type: ignore[attr-defined]
    return list(tokenizer.encode(rendered, add_special_tokens=False).ids)  # type: ignore[attr-defined]


def compute_audio_codes_fingerprint(audio_codes: np.ndarray) -> str:
    """对紧凑的 ``int64`` 音频码本计算内容摘要（较 FP32 嵌入体积缩小 88 倍）。

    Args:
        audio_codes: 形状为 ``[T_ref, 16]`` 的参考音频整数编码。

    Returns:
        64 位十六进制 SHA256 字符串。
    """
    arr = np.ascontiguousarray(audio_codes, dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(arr.tobytes(order="C"))
    return digest.hexdigest()


class ReferencePrefixCache:
    """有界 LRU 参考前缀嵌入缓存，避免同一音色重复执行文本编码、音频查表与浮点哈希。

    Args:
        max_bytes: 缓存允许持有的最大嵌入字节数。
    """

    def __init__(self, *, max_bytes: int = REFERENCE_PREFIX_CACHE_LIMIT_BYTES) -> None:
        if max_bytes < 0:
            raise ValueError("max_bytes 不能为负数。")
        self._max_bytes = int(max_bytes)
        self._entries: OrderedDict[tuple[str, str, str, str], CachedReferencePrefix] = OrderedDict()
        self._total_bytes = 0

    def get(
        self,
        *,
        speaker_slot: str,
        prompt_text: str,
        codes_fingerprint: str,
        conditioning_fingerprint: str,
    ) -> CachedReferencePrefix | None:
        """按复合语义键查询已组装的参考前缀并刷新 LRU 顺序。"""
        key = (speaker_slot, prompt_text, codes_fingerprint, conditioning_fingerprint)
        entry = self._entries.get(key)
        if entry is None:
            return None
        self._entries.move_to_end(key)
        return entry

    def put(
        self,
        *,
        speaker_slot: str,
        prompt_text: str,
        codes_fingerprint: str,
        conditioning_fingerprint: str,
        entry: CachedReferencePrefix,
    ) -> None:
        """按内存预算写入参考前缀缓存，超限时按 LRU 淘汰最久未用条目。"""
        size = int(entry.embeddings.nbytes)
        if self._max_bytes <= 0 or size > self._max_bytes:
            return
        key = (speaker_slot, prompt_text, codes_fingerprint, conditioning_fingerprint)
        previous = self._entries.pop(key, None)
        if previous is not None:
            self._total_bytes -= int(previous.embeddings.nbytes)
        while self._entries and self._total_bytes + size > self._max_bytes:
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= int(evicted.embeddings.nbytes)
        self._entries[key] = entry
        self._total_bytes += size

    def clear(self) -> None:
        """清空全部缓存条目并归零字节统计。"""
        self._entries.clear()
        self._total_bytes = 0


def build_reference_prefix(
    *,
    tokenizer: object,
    text_encoder: object,
    audio_embed_fn: Callable[[np.ndarray], np.ndarray],
    prompt_text: str | None,
    audio_codes: np.ndarray,
    hidden_size: int,
    eos_code: int,
    num_codebooks: int,
    speaker_slot: str = "[S0]",
    prefix_cache: ReferencePrefixCache | None = None,
    soft_prefix: np.ndarray | None = None,
    conditioning_fingerprint: str = "base",
) -> CachedReferencePrefix | None:
    """构建或命中缓存的完整参考前缀嵌入（可选软前缀 + 参考文本 + 含结束帧参考音频）。

    Args:
        tokenizer: 原检查点分词器。
        text_encoder: 混合或 CPU 文本编码器，提供 ``run(feeds)`` 方法。
        audio_embed_fn: 将 ``[T, num_codebooks]`` 音频码本映射为 ``[T, hidden_size]`` 浮点嵌入的函数。
        prompt_text: 参考音频完整转录；无参考音频时可为空。
        audio_codes: 形状为 ``[T_ref, num_codebooks]`` 的整数编码，空数组表示无参考模式。
        hidden_size: 主干模型隐藏维度（2048）。
        eos_code: 参考音频结束帧填充码本编号。
        num_codebooks: 每帧码本数（16）。
        speaker_slot: 说话人槽位，支持 ``[S0]``..``[S9]``。
        prefix_cache: 可选有界参考前缀缓存。
        soft_prefix: 可选挂载于主干输入最前端的软嵌入 ``[K, hidden_size]``。
        conditioning_fingerprint: 软嵌入或文本覆写锚点指纹，防止跨音色误命中缓存。

    Returns:
        包含二维 ``[L_ref, hidden_size]`` 连续嵌入与稳定主键摘要的 ``CachedReferencePrefix``；
        无参考音频且无软前缀时返回 ``None``。
    """
    slot = normalize_speaker_slot(speaker_slot)
    has_audio = bool(audio_codes.size > 0)
    has_soft_prefix = soft_prefix is not None and soft_prefix.size > 0
    if not has_audio and not has_soft_prefix:
        return None

    soft_arr: np.ndarray | None = None
    if has_soft_prefix:
        assert soft_prefix is not None
        soft_arr = np.ascontiguousarray(soft_prefix, dtype=np.float32)
        if soft_arr.ndim == 1:
            soft_arr = soft_arr.reshape(1, -1)
        if soft_arr.ndim != 2 or soft_arr.shape[1] != hidden_size:
            raise ValueError(f"backbone 软前缀形状必须为 [K, {hidden_size}]，实际为 {soft_arr.shape}。")

    if not has_audio:
        assert soft_arr is not None
        fp = hashlib.sha256(f"soft:{conditioning_fingerprint}:{soft_arr.shape}".encode("ascii")).hexdigest()
        return CachedReferencePrefix(embeddings=soft_arr, length=int(soft_arr.shape[0]), prompt_fingerprint=fp)

    if not isinstance(prompt_text, str) or not prompt_text.strip():
        raise ValueError("参考音频编码必须配备非空的完整 prompt_text 转录。")

    codes_fp = compute_audio_codes_fingerprint(audio_codes)
    if prefix_cache is not None:
        cached = prefix_cache.get(
            speaker_slot=slot,
            prompt_text=prompt_text,
            codes_fingerprint=codes_fp,
            conditioning_fingerprint=conditioning_fingerprint,
        )
        if cached is not None:
            return cached

    ref_ids = np.asarray([tokenize_segment(tokenizer, f"{slot}{prompt_text}")], dtype=np.int64)
    text_out = text_encoder.run({"input_ids": ref_ids, "attention_mask": np.ones_like(ref_ids)})  # type: ignore[attr-defined]
    ref_text_emb = np.asarray(text_out["embeddings"], dtype=np.float32)
    if ref_text_emb.ndim != 3 or ref_text_emb.shape[0] != 1 or ref_text_emb.shape[2] != hidden_size:
        raise ValueError("Breeze 参考文本嵌入维度与主干不匹配。")

    eos_row = np.full((1, num_codebooks), int(eos_code), dtype=np.int64)
    codes_with_eos = np.concatenate((np.asarray(audio_codes, dtype=np.int64), eos_row), axis=0)
    audio_emb = np.asarray(audio_embed_fn(codes_with_eos), dtype=np.float32)
    if audio_emb.ndim == 3 and audio_emb.shape[0] == 1:
        audio_emb = audio_emb[0]
    if audio_emb.ndim != 2 or audio_emb.shape[1] != hidden_size:
        raise ValueError("Breeze 参考音频嵌入维度与主干不匹配。")

    parts = [ref_text_emb[0], audio_emb]
    if soft_arr is not None:
        parts.insert(0, soft_arr)
    combined = np.ascontiguousarray(np.concatenate(parts, axis=0), dtype=np.float32)

    fp_hasher = hashlib.sha256()
    fp_hasher.update(slot.encode("utf-8"))
    fp_hasher.update(b"\x00")
    fp_hasher.update(prompt_text.encode("utf-8"))
    fp_hasher.update(b"\x00")
    fp_hasher.update(codes_fp.encode("ascii"))
    fp_hasher.update(b"\x00")
    fp_hasher.update(conditioning_fingerprint.encode("ascii"))
    entry = CachedReferencePrefix(
        embeddings=combined,
        length=int(combined.shape[0]),
        prompt_fingerprint=fp_hasher.hexdigest(),
    )

    if prefix_cache is not None:
        prefix_cache.put(
            speaker_slot=slot,
            prompt_text=prompt_text,
            codes_fingerprint=codes_fp,
            conditioning_fingerprint=conditioning_fingerprint,
            entry=entry,
        )
    return entry


def build_target_embeddings(
    *,
    tokenizer: object,
    text_encoder: object,
    text: str,
    instructions: Sequence[str],
    hidden_size: int,
    speaker_slot: str = "[S0]",
) -> list[np.ndarray]:
    """将单分支或 CFG 正负分支的目标文本打包为单批次并行编码，并按各自真实长度切分。

    Args:
        tokenizer: 原检查点分词器。
        text_encoder: 文本编码器实例。
        text: 保留语气和事件标记的目标文本。
        instructions: 按分支排列的自然语言指令序列，空字符串表示无指令。
        hidden_size: 主干模型隐藏维度（2048）。
        speaker_slot: 说话人槽位（``[S0]``..``[S9]``）。

    Returns:
        与 ``instructions`` 等长的二维 ``[L_i, hidden_size]`` 连续浮点嵌入列表。
    """
    if not instructions:
        raise ValueError("Breeze 目标文本编码需要至少一个分支。")
    slot = normalize_speaker_slot(speaker_slot)

    target_ids: list[list[int]] = []
    for instruction in instructions:
        formatted = f"{slot}<ins_bos>{instruction}<ins_eos>{text}" if instruction else f"{slot}{text}"
        target_ids.append(tokenize_segment(tokenizer, formatted))

    lengths = [len(ids) for ids in target_ids]
    max_len = max(lengths)
    input_ids = np.zeros((len(target_ids), max_len), dtype=np.int64)
    attention_mask = np.zeros_like(input_ids)
    # 各分支独立从位置 0 开始，右侧零填充仅在 attention_mask 屏蔽无效键，杜绝双向注意力跨分支串扰。
    for idx, ids in enumerate(target_ids):
        input_ids[idx, : lengths[idx]] = ids
        attention_mask[idx, : lengths[idx]] = 1

    result = text_encoder.run({"input_ids": input_ids, "attention_mask": attention_mask})  # type: ignore[attr-defined]
    encoded = np.asarray(result["embeddings"], dtype=np.float32)
    if encoded.ndim != 3 or encoded.shape[0] != len(lengths) or encoded.shape[2] != hidden_size:
        raise ValueError("Breeze 目标文本编码输出形状与主干隐藏维度不匹配。")

    return [
        np.ascontiguousarray(encoded[idx, :length], dtype=np.float32)
        for idx, length in enumerate(lengths)
    ]


__all__ = [
    "CachedReferencePrefix",
    "REFERENCE_PREFIX_CACHE_LIMIT_BYTES",
    "ReferencePrefixCache",
    "build_reference_prefix",
    "build_target_embeddings",
    "compute_audio_codes_fingerprint",
    "normalize_speaker_slot",
    "tokenize_segment",
]
