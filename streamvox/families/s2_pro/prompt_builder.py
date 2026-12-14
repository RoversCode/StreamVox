"""提供 S2-Pro 多说话人文本清洗分段、对话模板与 Slow 输入矩阵构建。"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np

from ...utils.log import logger
from ..text_processing import (
    TextPreprocessConfig,
    TextProcessResult,
    clean_text_by_allowed_pattern,
    remove_escape_chars,
    segment_text as segment_common_text,
)
from .tokenizer import InferenceTokenizer

EOS_TOKEN = "<|endoftext|>"
IM_START_TOKEN = "<|im_start|>"
IM_END_TOKEN = "<|im_end|>"
MODALITY_VOICE_TOKEN = "<|voice|>"

# 只识别官方形态 <|speaker:数字|>，避免把其他控制标签误判为说话人标记。
SPEAKER_TAG_RE = re.compile(r"<\|speaker:(\d+)\|>")

# S2-Pro 官方单次对话 batch 最多包含 5 个不同说话人。
S2_PRO_MAX_SPEAKERS_PER_BATCH = 5

# 多语句级与子句级停顿符（覆盖中日韩、西文、阿拉伯文与印地语常见停顿）。
DEFAULT_SENTENCE_DELIMITERS: tuple[str, ...] = ("。", "！", "？", ".", "!", "?", "؟", "।", "\n")
DEFAULT_CLAUSE_DELIMITERS: tuple[str, ...] = ("，", "、", "；", "：", ",", ";", ":", "؛", "،")

# 保护方括号内联风格描述（如 [laugh]）与 <|...|> 对话控制标记。
DEFAULT_SPECIAL_TOKEN_WRAPPERS: tuple[tuple[str, str], ...] = (("[", "]"), ("<|", "|>"))

# 启用无语义字符清理时的允许字符白名单：保留全部可见非 ASCII 文字及有朗读意义的 ASCII 标点。
S2_PRO_ALLOWED_TEXT_PATTERN = (
    r"(?:"
    r"[^\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202f\u2060\ufeff!-/:-@\[-`{-~]"
    r"|[A-Za-z0-9\s.,!?;:'\"\\\-…]"
    r")"
)

S2_PRO_TEXT_PREPROCESS_CONFIG = TextPreprocessConfig(
    special_token_wrappers=DEFAULT_SPECIAL_TOKEN_WRAPPERS,
    sentence_delimiters=DEFAULT_SENTENCE_DELIMITERS,
    clause_delimiters=DEFAULT_CLAUSE_DELIMITERS,
)


@dataclass(slots=True)
class PromptSegment:
    """记录单个 S2-Pro Prompt 片段（纯文本或声学码本块）。"""

    kind: str
    text: str | None = None
    codes: np.ndarray | None = None


@dataclass(slots=True)
class BuiltPrompt:
    """封装构建完成的 ``(num_codebooks + 1, T)`` Slow 输入矩阵与组成片段。"""

    values: np.ndarray
    segments: list[PromptSegment] = field(default_factory=list)


def _resolve_special_token_wrappers(config: TextPreprocessConfig) -> tuple[tuple[str, str], ...]:
    """合并外部配置与 S2-Pro 必需的特殊包裹符并保持去重顺序。"""
    wrappers: list[tuple[str, str]] = []
    for open_tok, close_tok in (*config.special_token_wrappers, *DEFAULT_SPECIAL_TOKEN_WRAPPERS):
        if not open_tok or not close_tok:
            continue
        pair = (open_tok, close_tok)
        if pair not in wrappers:
            wrappers.append(pair)
    return tuple(wrappers)


def _encoded_length(text: str, tokenizer: Any) -> int:
    """计算文本在当前 S2-Pro 分词器下的真实 token 数。"""
    if tokenizer is None:
        raise ValueError("S2-Pro 文本分段需要有效的 tokenizer 实例。")
    return len(tokenizer.encode(text))


def _resolve_byte_aware_max_length(text: str, max_length: int) -> int:
    """按文本平均 UTF-8 字节密度折算 token 级预算，保守贴合官方 300 bytes/batch 约束。"""
    if not text:
        return max(1, max_length)
    avg_bytes = max(1.0, len(text.encode("utf-8")) / max(1, len(text)))
    return min(300, max(1, int(max_length / avg_bytes)))


def _split_text_into_speaker_turns(text: str) -> list[tuple[str, str]]:
    """将含 ``<|speaker:X|>`` 的文本解析为有序 ``(标签, 正文)`` 列表。"""
    matches = list(SPEAKER_TAG_RE.finditer(text))
    turns: list[tuple[str, str]] = []

    prefix = text[: matches[0].start()].strip() if matches else text.strip()
    if prefix:
        logger.warning("S2-Pro 多说话人文本存在未标注 speaker 的前置文本，已按 <|speaker:0|> 处理")
        turns.append(("<|speaker:0|>", prefix))

    for idx, match in enumerate(matches):
        speaker_tag = match.group(0)
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if not body:
            continue
        turns.append((speaker_tag, body))
    return turns


def _segment_speaker_body(
    body_text: str,
    *,
    speaker_tag: str,
    max_length: int,
    min_length: int,
    tokenizer: Any,
    config: TextPreprocessConfig,
) -> list[str]:
    """在扣减 speaker 标签 token 预算后，仅对超长正文调用通用分段器切分。"""
    body_max = max(1, max_length - _encoded_length(speaker_tag, tokenizer))
    if _encoded_length(body_text, tokenizer) <= body_max:
        return [body_text]
    return segment_common_text(
        text=body_text,
        tokenizer=tokenizer,
        max_length=body_max,
        min_length=min(min_length, body_max),
        sentence_delimiters=config.sentence_delimiters or DEFAULT_SENTENCE_DELIMITERS,
        clause_delimiters=config.clause_delimiters or DEFAULT_CLAUSE_DELIMITERS,
        special_tokens=config.special_tokens,
        special_token_wrappers=_resolve_special_token_wrappers(config),
    )


def _merge_tagged_segments_into_batches(
    tagged_segments: list[tuple[str, str]],
    *,
    max_length: int,
    tokenizer: Any,
) -> list[str]:
    """按单批 token 上限与最多 5 说话人约束合并多说话人片段。"""
    batches: list[str] = []
    current_parts: list[str] = []
    current_len = 0
    current_speakers: set[str] = set()
    last_speaker: str | None = None

    for speaker_tag, body_text in tagged_segments:
        # 同一 batch 内连续同说话人省略重复标签，避免干扰韵律衔接。
        part = body_text if last_speaker == speaker_tag else f"{speaker_tag}{body_text}"
        part_len = _encoded_length(part, tokenizer)
        next_speakers = current_speakers | {speaker_tag}

        if current_parts and (
            current_len + part_len > max_length or len(next_speakers) > S2_PRO_MAX_SPEAKERS_PER_BATCH
        ):
            batches.append("\n".join(current_parts))
            current_parts = []
            current_len = 0
            current_speakers = set()
            last_speaker = None
            next_speakers = {speaker_tag}
            # 新 batch 首段必须显式补齐说话人标签，避免跨 batch 身份丢失。
            part = f"{speaker_tag}{body_text}"
            part_len = _encoded_length(part, tokenizer)

        current_parts.append(part)
        current_len += part_len
        current_speakers = next_speakers
        last_speaker = speaker_tag

    if current_parts:
        batches.append("\n".join(current_parts))
    return batches


def preprocess_text(
    text: str,
    tokenizer: Any,
    *,
    language: str | None = None,
    max_length: int = 400,
    min_length: int = 40,
    config: TextPreprocessConfig | None = None,
    remove_meaningless_chars: bool = False,
) -> TextProcessResult:
    """执行 S2-Pro 专用文本清洗、说话人标签解析与 batch 切分。

    Args:
        text: 用户输入的原始合成文本。
        tokenizer: S2-Pro 分词器实例，用于精确计算 token 预算。
        language: 可选语言标识（仅透传记录，不做语言检测）。
        max_length: 单批字节预算上限，必须为正整数。
        min_length: 过短片段合并阈值，必须为非负整数。
        config: 可选覆盖的文本预处理规则；为空时使用 S2-Pro 默认配置。
        remove_meaningless_chars: 是否按允许字符白名单清理噪声符号（保留 ``[...]`` 与 ``<|...|>``）。

    Returns:
        ``TextProcessResult``，其 ``segments`` 即送入 Slow AR 的最终对话 batch 列表。

    Raises:
        ValueError: ``max_length <= 0`` 或 ``min_length < 0`` 时抛出。
    """
    if max_length <= 0:
        raise ValueError("max_length 必须大于 0。")
    if min_length < 0:
        raise ValueError("min_length 不能为负数。")

    active_config = config or S2_PRO_TEXT_PREPROCESS_CONFIG
    resolved_lang = language or "auto"
    if not text or not text.strip():
        logger.warning("S2-Pro 输入文本为空")
        return TextProcessResult(segments=[], language=resolved_lang, original_text=text or "", cleaned_text="")

    original_text = text
    stripped = remove_escape_chars(text)
    if remove_meaningless_chars:
        cleaned = clean_text_by_allowed_pattern(
            text=stripped,
            allowed_pattern=S2_PRO_ALLOWED_TEXT_PATTERN,
            special_tokens=active_config.special_tokens,
            special_token_wrappers=_resolve_special_token_wrappers(active_config),
        )
    else:
        cleaned = stripped.strip()

    if not cleaned:
        logger.error("S2-Pro 清洗后有效文本为空")
        return TextProcessResult(segments=[], language=resolved_lang, original_text=original_text, cleaned_text="")

    budget = _resolve_byte_aware_max_length(cleaned, max_length)
    bounded_min = min(min_length, budget)

    if SPEAKER_TAG_RE.search(cleaned) is None:
        speaker_tag = "<|speaker:0|>"
        body_parts = _segment_speaker_body(
            cleaned,
            speaker_tag=speaker_tag,
            max_length=budget,
            min_length=bounded_min,
            tokenizer=tokenizer,
            config=active_config,
        )
        segments = [f"{speaker_tag}{part}" for part in body_parts]
    else:
        turns = _split_text_into_speaker_turns(cleaned)
        tagged: list[tuple[str, str]] = []
        for speaker_tag, body in turns:
            if not body.strip():
                continue
            body_parts = _segment_speaker_body(
                body,
                speaker_tag=speaker_tag,
                max_length=budget,
                min_length=bounded_min,
                tokenizer=tokenizer,
                config=active_config,
            )
            tagged.extend((speaker_tag, part) for part in body_parts)
        segments = _merge_tagged_segments_into_batches(tagged, max_length=budget, tokenizer=tokenizer)

    logger.info("S2-Pro 文本预处理完成：batch 数=%d", len(segments))
    return TextProcessResult(
        segments=segments,
        language=resolved_lang,
        original_text=original_text,
        cleaned_text=cleaned,
    )


def normalize_prompt_inputs(
    prompt_text: list[str] | None,
    prompt_tokens: list[np.ndarray] | None,
) -> tuple[list[str] | None, list[np.ndarray] | None]:
    """为缺少 ``<|speaker:i|>`` 标签的参考文本自动补齐说话人编号。

    Args:
        prompt_text: 参考文本列表。
        prompt_tokens: 对应的参考音频码本矩阵列表。

    Returns:
        规范化后的 ``(prompt_text, prompt_tokens)`` 二元组；任一为空时返回 ``(None, None)``。
    """
    if not prompt_text or not prompt_tokens:
        return None, None
    tagged: list[str] = []
    for index, text in enumerate(prompt_text):
        if SPEAKER_TAG_RE.search(text):
            tagged.append(text)
        else:
            tagged.append(f"<|speaker:{index}|>{text}")
    return tagged, prompt_tokens


def _assemble_segments_to_values(
    tokenizer: InferenceTokenizer,
    num_codebooks: int,
    segments: list[PromptSegment],
) -> BuiltPrompt:
    """将文本与声学码本片段统一拼接为 ``(num_codebooks + 1, T)`` 矩阵。"""
    row0: list[int] = []
    codebooks: list[np.ndarray] = []

    for segment in segments:
        if segment.text is not None:
            tokens = np.asarray(tokenizer.encode(segment.text), dtype=np.int64)
            row0.extend(tokens.tolist())
            codebooks.append(np.zeros((num_codebooks, int(tokens.size)), dtype=np.int64))
            continue
        if segment.codes is None:
            continue
        codes = np.asarray(segment.codes, dtype=np.int64)
        if codes.ndim != 2 or codes.shape[0] != num_codebooks:
            raise ValueError(f"期望码本矩阵形状为 ({num_codebooks}, T)，实际为 {codes.shape}。")
        # 第 0 行主 token 流使用语义 token 偏移，第 1..num_codebooks 行保留原始离散码本。
        semantic_tokens = codes[0] + int(tokenizer.semantic_begin_id)
        row0.extend(semantic_tokens.tolist())
        codebooks.append(codes)

    values = np.zeros((num_codebooks + 1, len(row0)), dtype=np.int64)
    if row0:
        values[0] = np.asarray(row0, dtype=np.int64)
    if codebooks:
        values[1:] = np.concatenate(codebooks, axis=1)
    return BuiltPrompt(values=values, segments=segments)


def build_text_values(
    tokenizer: InferenceTokenizer,
    num_codebooks: int,
    text: str,
) -> np.ndarray:
    """将纯文本控制段编码为 ``(num_codebooks + 1, T)`` 矩阵（码本行全 0）。

    Args:
        tokenizer: S2-Pro 分词器。
        num_codebooks: 声学码本层数。
        text: 需要写入 Slow KV 的纯文本片段（如 ``<|im_end|>\\n``）。

    Returns:
        形状为 ``(num_codebooks + 1, T)`` 的 ``int64`` 矩阵。
    """
    tokens = np.asarray(tokenizer.encode(text), dtype=np.int64)
    values = np.zeros((num_codebooks + 1, int(tokens.size)), dtype=np.int64)
    values[0] = tokens
    return values


def build_role_prefix_prompt(
    tokenizer: InferenceTokenizer,
    num_codebooks: int,
    prompt_text: list[str],
    prompt_tokens: list[np.ndarray],
) -> BuiltPrompt:
    """构建带参考音频与参考转写的 S2-Pro ``system`` 前缀 Prompt。

    Args:
        tokenizer: S2-Pro 分词器。
        num_codebooks: 声学码本层数。
        prompt_text: 单条或多条参考转写文本。
        prompt_tokens: 对应的声学码本矩阵列表，每项形状 ``(num_codebooks, T_i)``。

    Returns:
        构建完成的 ``BuiltPrompt``。

    Raises:
        ValueError: 参考文本或参考码本为空时抛出。
    """
    normalized_text, normalized_tokens = normalize_prompt_inputs(prompt_text, prompt_tokens)
    if not normalized_text or not normalized_tokens:
        raise ValueError("构建参考音色前缀时 prompt_text 与 prompt_tokens 均不能为空。")

    segments = [
        PromptSegment(kind="system_prefix", text=f"{IM_START_TOKEN}system\n"),
        PromptSegment(
            kind="system_text_intro",
            text="convert the provided text to speech reference to the following:\n\nText:\n",
        ),
        PromptSegment(kind="system_reference_text", text="\n".join(normalized_text)),
        PromptSegment(kind="system_speech_intro", text="\n\nSpeech:\n"),
        PromptSegment(kind="system_vq", codes=np.concatenate(normalized_tokens, axis=1)),
        PromptSegment(kind="system_end", text=f"{IM_END_TOKEN}\n"),
    ]
    return _assemble_segments_to_values(tokenizer, num_codebooks, segments)


def build_system_prefix_prompt(
    tokenizer: InferenceTokenizer,
    num_codebooks: int,
) -> BuiltPrompt:
    """构建免参考音频的纯 LoRA 音色 ``system`` 前缀 Prompt。

    业务意图：
    挂载自定义音色 LoRA 后无需注入 140–200 个参考 VQ token，既降低首包 prefill 耗时
    又为长文本对话释放更多 ``n_ctx`` 上下文容量。

    Args:
        tokenizer: S2-Pro 分词器。
        num_codebooks: 声学码本层数。

    Returns:
        不含参考 VQ 的最小合法 ``system`` 前缀 ``BuiltPrompt``。
    """
    segments = [
        PromptSegment(
            kind="system_text",
            text=f"{IM_START_TOKEN}system\nconvert the provided text to speech{IM_END_TOKEN}\n",
        )
    ]
    return _assemble_segments_to_values(tokenizer, num_codebooks, segments)


def build_turn_prompt(
    tokenizer: InferenceTokenizer,
    num_codebooks: int,
    batch_text: str,
) -> BuiltPrompt:
    """构建单轮目标合成文本的 ``user`` 与 ``assistant`` 语音启动前缀。

    Args:
        tokenizer: S2-Pro 分词器。
        num_codebooks: 声学码本层数。
        batch_text: 预处理后的单个合成 batch 文本（含 ``<|speaker:X|>`` 标签）。

    Returns:
        当前轮次的 ``BuiltPrompt``。
    """
    segments = [
        PromptSegment(kind="user_text", text=f"{IM_START_TOKEN}user\n{batch_text}{IM_END_TOKEN}\n"),
        PromptSegment(kind="assistant_prefix", text=f"{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}"),
    ]
    return _assemble_segments_to_values(tokenizer, num_codebooks, segments)


__all__ = [
    "BuiltPrompt",
    "DEFAULT_CLAUSE_DELIMITERS",
    "DEFAULT_SENTENCE_DELIMITERS",
    "DEFAULT_SPECIAL_TOKEN_WRAPPERS",
    "EOS_TOKEN",
    "IM_END_TOKEN",
    "IM_START_TOKEN",
    "MODALITY_VOICE_TOKEN",
    "PromptSegment",
    "S2_PRO_ALLOWED_TEXT_PATTERN",
    "S2_PRO_MAX_SPEAKERS_PER_BATCH",
    "S2_PRO_TEXT_PREPROCESS_CONFIG",
    "SPEAKER_TAG_RE",
    "build_role_prefix_prompt",
    "build_system_prefix_prompt",
    "build_text_values",
    "build_turn_prompt",
    "normalize_prompt_inputs",
    "preprocess_text",
]
