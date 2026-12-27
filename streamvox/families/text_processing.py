"""提供预编译缓存加速的通用 TTS 文本清理与句级/子句级分段工具。"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
import re
from typing import Any, Callable, Iterable
import unicodedata

# 通用句级分隔符：覆盖 StreamVox 当前模型共用的常见句末停顿，模型可以在自己的配置中覆盖。
DEFAULT_SENTENCE_DELIMITERS: tuple[str, ...] = ("。", "！", "？", ".", "!", "?", "\n")

# 通用子句级分隔符：当句子超过长度上限时使用这些停顿符继续拆分。
DEFAULT_CLAUSE_DELIMITERS: tuple[str, ...] = ("，", "、", "；", "：", ",", ";", ":")

# 通用重复标点压缩集合：只处理明确表达同一停顿或语气的连续重复符号。
REPEATED_PUNCTUATION_PATTERN = r"([。.！!？?，,；;：:、…؟؛،।])\1+"

# NFKC 会把这些中文/全角朗读标点改写为半角符号；TTS 文本清理必须保留用户原始停顿形态。
PRESERVED_NFKC_FULLWIDTH_PUNCTUATION: frozenset[str] = frozenset("，：！？；")

# 通用转义字符别名表：同时支持调用方传入实际字符 "\n"，也支持传入字面量 "\\n"。
ESCAPE_CHAR_ALIASES: dict[str, str] = {
    "\\0": "\0",
    "\\a": "\a",
    "\\b": "\b",
    "\\f": "\f",
    "\\n": "\n",
    "\\r": "\r",
    "\\t": "\t",
    "\\v": "\v",
}

# 默认移除的控制字符范围：覆盖常见转义字符和 ASCII DEL，保留策略由 remove_escape_chars 的参数决定。
DEFAULT_REMOVABLE_ESCAPE_CHARS: frozenset[str] = frozenset(
    chr(codepoint) for codepoint in (*range(0x00, 0x20), 0x7F)
)

# 强制切分回溯自然断点字符集合。
_FORCE_SPLIT_BREAK_CHARS: frozenset[str] = frozenset(" .,;:，。；：、!?！？؟؛،।\n")

# 全部固定正则在模块加载期一次性编译，消除每次请求的重复 re.compile 开销。
_RE_HORIZONTAL_WS = re.compile(r"[ \t]+")
_RE_EXCESS_NEWLINES = re.compile(r"\n{3,}")
_RE_REPEATED_PUNCTUATION = re.compile(REPEATED_PUNCTUATION_PATTERN)
_RE_ASCII_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RE_INVISIBLE_CHARS = re.compile(r"[\u200b-\u200f\u2028-\u202f\u2060\ufeff]")
_RE_PRESERVED_PUNCT = re.compile(
    "(" + "|".join(re.escape(ch) for ch in sorted(PRESERVED_NFKC_FULLWIDTH_PUNCTUATION)) + "+)"
)
_RE_NEVER_MATCH = re.compile(r"($^)")


@dataclass(frozen=True, slots=True)
class TextPreprocessConfig:
    """文本预处理配置容器（不表达语言判断，仅承载规则参数）。"""

    special_tokens: tuple[str, ...] = ()
    special_token_wrappers: tuple[tuple[str, str], ...] = ()
    sentence_delimiters: tuple[str, ...] | None = None
    clause_delimiters: tuple[str, ...] | None = None


@dataclass(slots=True)
class TextProcessResult:
    """文本预处理输出容器。"""

    segments: list[str] = field(default_factory=list)
    language: str = "auto"
    original_text: str = ""
    cleaned_text: str = ""


@lru_cache(maxsize=64)
def _escape_translation_table(keep_chars: frozenset[str]) -> dict[int, None]:
    """构建缓存的控制字符删除映射表，供 C 级 ``str.translate`` 单趟清理。"""
    return {ord(ch): None for ch in DEFAULT_REMOVABLE_ESCAPE_CHARS if ch not in keep_chars}


@lru_cache(maxsize=128)
def _compile_special_token_pattern(
    special_tokens: tuple[str, ...],
    special_token_wrappers: tuple[tuple[str, str], ...],
) -> re.Pattern[str] | None:
    """缓存特殊 token 与包裹型 token 的联合匹配正则。"""
    patterns: list[str] = []
    # 按长度倒序匹配，避免短 token 抢先命中长 token 的前缀。
    unique_tokens = sorted({token for token in special_tokens if token}, key=len, reverse=True)
    patterns.extend(re.escape(token) for token in unique_tokens)

    for open_token, close_token in special_token_wrappers:
        if not open_token or not close_token:
            continue
        # 非贪婪且不跨换行匹配包裹标签（如 [laugh]、<cry>），防止单个开符号吞掉整段文本。
        patterns.append(f"{re.escape(open_token)}[^\\n]*?{re.escape(close_token)}")

    if not patterns:
        return None
    return re.compile("|".join(patterns))


@lru_cache(maxsize=128)
def _compile_delimiter_pattern(delimiters: tuple[str, ...]) -> re.Pattern[str]:
    """缓存保留分隔符的切分正则。"""
    escaped = sorted((re.escape(item) for item in delimiters if item), key=len, reverse=True)
    if not escaped:
        return _RE_NEVER_MATCH
    return re.compile(f"({'|'.join(escaped)})")


@lru_cache(maxsize=64)
def _compile_allowed_pattern(pattern: str) -> re.Pattern[str]:
    """缓存模型允许字符正则，避免热路径反复编译。"""
    return re.compile(pattern)


def remove_escape_chars(
    text: str,
    keep_escape_chars: Iterable[str] | None = None,
) -> str:
    """清除文本中的通用转义与控制字符，并允许保留指定字符。

    Args:
        text: 需要清理的原始文本。
        keep_escape_chars: 允许保留的转义字符序列；支持实际字符（如 ``"\\n"``）或字面量（如 ``"\\\\n"``）。

    Returns:
        移除未保留控制字符后的字符串。

    Raises:
        TypeError: ``text`` 不是字符串或 ``keep_escape_chars`` 含非字符串元素时抛出。
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    keep_chars = _normalize_escape_keep_chars(keep_escape_chars)
    table = _escape_translation_table(keep_chars)
    if not table:
        return text
    return text.translate(table)


def _normalize_escape_keep_chars(keep_escape_chars: Iterable[str] | None) -> frozenset[str]:
    """将保留列表规范化为不可变字符集合，便于缓存翻译表。"""
    if keep_escape_chars is None:
        return frozenset()
    normalized: set[str] = set()
    for item in keep_escape_chars:
        if not isinstance(item, str):
            raise TypeError("keep_escape_chars must contain only strings")
        if item in ESCAPE_CHAR_ALIASES:
            normalized.add(ESCAPE_CHAR_ALIASES[item])
            continue
        normalized.update(item)
    return frozenset(normalized)


def _normalize_text_preserving_fullwidth_punctuation(text: str) -> str:
    """以块级 C 实现执行 Unicode NFKC 规范化，同时原样保留中文全角朗读标点。"""
    # 纯 ASCII 文本已处于 NFKC 范式且不含全角标点，O(n) 快速返回零分配。
    if not text or text.isascii():
        return text
    if not _RE_PRESERVED_PUNCT.search(text):
        return unicodedata.normalize("NFKC", text)
    parts = _RE_PRESERVED_PUNCT.split(text)
    # 偶数索引为普通正文，奇数索引为保留的全角停顿标点。
    for index in range(0, len(parts), 2):
        chunk = parts[index]
        if chunk and not chunk.isascii():
            parts[index] = unicodedata.normalize("NFKC", chunk)
    return "".join(parts)


def clean_text(
    text: str,
    special_tokens: tuple[str, ...] = (),
    special_token_wrappers: tuple[tuple[str, str], ...] = (),
) -> str:
    """清理模型无关噪声字符，同时原样保护模型声明的特殊 token。

    Args:
        text: 原始输入文本。
        special_tokens: 需要原样保护的固定控制 token。
        special_token_wrappers: 需要原样保护的包裹型 token 边界对。

    Returns:
        清理并压缩多余空白与重复标点后的文本。
    """
    protected_parts = _split_with_special_tokens(text, special_tokens, special_token_wrappers)
    cleaned_parts = [part if is_special else _clean_regular_text(part) for part, is_special in protected_parts]
    cleaned = "".join(cleaned_parts)
    cleaned = _RE_HORIZONTAL_WS.sub(" ", cleaned)
    cleaned = _RE_EXCESS_NEWLINES.sub("\n\n", cleaned)
    cleaned = _RE_REPEATED_PUNCTUATION.sub(r"\1", cleaned)
    return cleaned.strip()


def clean_text_by_allowed_pattern(
    text: str,
    allowed_pattern: str | re.Pattern[str],
    special_tokens: tuple[str, ...] = (),
    special_token_wrappers: tuple[tuple[str, str], ...] = (),
    normalize_unicode: bool = True,
    collapse_whitespace: bool = True,
    collapse_repeated_punctuation: bool = True,
) -> str:
    """按模型允许字符正则清理文本，同时原样保护特殊 token。

    Args:
        text: 原始输入文本。
        allowed_pattern: 单个允许字符的正则字符串或已编译正则对象。
        special_tokens: 需要保护的固定 token。
        special_token_wrappers: 需要保护的包裹型 token。
        normalize_unicode: 是否对普通正文做保留全角标点的 NFKC 规范化。
        collapse_whitespace: 是否压缩多余横向空白与空行。
        collapse_repeated_punctuation: 是否压缩连续重复标点。

    Returns:
        按白名单过滤后的清理文本。
    """
    allowed_re = _compile_allowed_pattern(allowed_pattern) if isinstance(allowed_pattern, str) else allowed_pattern
    protected_parts = _split_with_special_tokens(text, special_tokens, special_token_wrappers)
    cleaned_parts: list[str] = []

    for part, is_special in protected_parts:
        if is_special:
            cleaned_parts.append(part)
            continue
        regular_text = _normalize_text_preserving_fullwidth_punctuation(part) if normalize_unicode else part
        regular_text = regular_text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
        # 仅对去重后的字符集执行正则校验，再用 C 级 str.translate 一次性剔除非法字符，
        # 与逐字符 fullmatch 严格等价且消除高频重复匹配。
        disallowed = {ord(ch): None for ch in set(regular_text) if not allowed_re.fullmatch(ch)}
        cleaned_parts.append(regular_text.translate(disallowed) if disallowed else regular_text)

    cleaned = "".join(cleaned_parts)
    if collapse_whitespace:
        cleaned = _RE_HORIZONTAL_WS.sub(" ", cleaned)
        cleaned = _RE_EXCESS_NEWLINES.sub("\n\n", cleaned)
    if collapse_repeated_punctuation:
        cleaned = _RE_REPEATED_PUNCTUATION.sub(r"\1", cleaned)
    return cleaned.strip()


def segment_text(
    text: str,
    tokenizer: Any,
    max_length: int = 300,
    min_length: int = 20,
    sentence_delimiters: tuple[str, ...] | None = None,
    clause_delimiters: tuple[str, ...] | None = None,
    special_tokens: tuple[str, ...] = (),
    special_token_wrappers: tuple[tuple[str, str], ...] = (),
    *,
    separate_sentences: bool = False,
) -> list[str]:
    """按句级优先、子句级次之、必要时强制截断的策略切分长文本，并合并过短片段。

    Args:
        text: 已清理文本。
        tokenizer: 分词器对象；非空时按 token 数度量，否则按字符数度量。
        max_length: 单段最大长度上限。
        min_length: 过短片段合并下限。
        sentence_delimiters: 可选句级切分符覆盖。
        clause_delimiters: 可选子句级切分符覆盖。
        special_tokens: 不允许在内部切开的固定 token。
        special_token_wrappers: 不允许在内部切开的包裹型 token。
        separate_sentences: 优先逐句合成，过短的句子仍按 min_length 合并。

    Returns:
        非空文本分段列表。
    """
    measure = _make_measure(tokenizer)
    sentence_pattern, clause_pattern = _resolve_segmentation_patterns(
        sentence_delimiters=sentence_delimiters,
        clause_delimiters=clause_delimiters,
    )
    special_pattern = _compile_special_token_pattern(special_tokens, special_token_wrappers)
    protected_ranges = _find_ranges_with_pattern(text, special_pattern)
    sentences = _split_by_pattern(text, sentence_pattern, protected_ranges=protected_ranges)

    segments: list[str] = []
    current = ""

    for sentence in sentences:
        if measure(sentence) > max_length:
            if current:
                segments.append(current)
                current = ""
            segments.extend(
                _split_long_sentence(
                    sentence,
                    max_length=max_length,
                    measure=measure,
                    tokenizer=tokenizer,
                    clause_pattern=clause_pattern,
                    special_pattern=special_pattern,
                )
            )
            continue

        if current and (separate_sentences or measure(current + sentence) > max_length):
            segments.append(current)
            current = sentence
        else:
            current += sentence

    if current:
        segments.append(current)

    merged_segments = _merge_short_segments(segments, min_length, max_length, measure)
    return [segment.strip() for segment in merged_segments if segment.strip()]


def _split_long_sentence(
    sentence: str,
    *,
    max_length: int,
    measure: Callable[[str], int],
    tokenizer: Any | None,
    clause_pattern: re.Pattern[str],
    special_pattern: re.Pattern[str] | None,
) -> list[str]:
    """将超过长度上限的单句按子句优先、必要时强制截断为若干片段。"""
    sentence_ranges = _find_ranges_with_pattern(sentence, special_pattern)
    clauses = _split_by_pattern(sentence, clause_pattern, protected_ranges=sentence_ranges)
    parts: list[str] = []
    clause_buffer = ""

    for clause in clauses:
        if measure(clause) > max_length:
            if clause_buffer:
                parts.append(clause_buffer)
                clause_buffer = ""
            parts.extend(_force_split(clause, max_length, measure, tokenizer, special_pattern=special_pattern))
            continue
        if clause_buffer and measure(clause_buffer + clause) > max_length:
            parts.append(clause_buffer)
            clause_buffer = clause
            continue
        clause_buffer += clause

    if clause_buffer:
        parts.append(clause_buffer)
    return parts


def _clean_regular_text(text: str) -> str:
    """清理普通正文片段中的控制字符与零宽不可见噪声。"""
    normalized = _normalize_text_preserving_fullwidth_punctuation(text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
    normalized = _RE_ASCII_CONTROL.sub("", normalized)
    normalized = _RE_INVISIBLE_CHARS.sub("", normalized)
    return normalized


def _split_with_special_tokens(
    text: str,
    special_tokens: tuple[str, ...],
    special_token_wrappers: tuple[tuple[str, str], ...],
) -> list[tuple[str, bool]]:
    """按特殊 token 将文本拆分为 ``(片段, 是否受保护)`` 序列。"""
    pattern = _compile_special_token_pattern(special_tokens, special_token_wrappers)
    if pattern is None:
        return [(text, False)]

    parts: list[tuple[str, bool]] = []
    cursor = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        if start > cursor:
            parts.append((text[cursor:start], False))
        parts.append((match.group(0), True))
        cursor = end
    if cursor < len(text):
        parts.append((text[cursor:], False))
    return parts


def _find_ranges_with_pattern(text: str, pattern: re.Pattern[str] | None) -> list[tuple[int, int]]:
    """用已缓存的正则找出文本中全部受保护的半开字符区间。"""
    if pattern is None:
        return []
    return [match.span() for match in pattern.finditer(text)]


def _position_inside_ranges(
    position: int,
    ranges: list[tuple[int, int]],
    range_starts: list[int],
) -> bool:
    """用二分定位判断字符位置是否处于任一有序不重叠保护区间内部。"""
    if not ranges:
        return False
    idx = bisect_right(range_starts, position) - 1
    if idx < 0:
        return False
    start, end = ranges[idx]
    return start <= position < end


def _adjust_split_pos_for_ranges(
    text: str,
    split_pos: int,
    protected_ranges: list[tuple[int, int]],
) -> int:
    """调整强制切分点，确保不把受保护的特殊 token 从中间切开。"""
    for start, end in protected_ranges:
        if not (start < split_pos < end):
            continue
        if start > 0 and text[:start].strip():
            return start
        return end
    return split_pos


def _resolve_segmentation_patterns(
    sentence_delimiters: tuple[str, ...] | None,
    clause_delimiters: tuple[str, ...] | None,
) -> tuple[re.Pattern[str], re.Pattern[str]]:
    """解析并获取缓存的句级与子句级分段正则。"""
    s_delims = DEFAULT_SENTENCE_DELIMITERS if sentence_delimiters is None else sentence_delimiters
    c_delims = DEFAULT_CLAUSE_DELIMITERS if clause_delimiters is None else clause_delimiters
    return _compile_delimiter_pattern(s_delims), _compile_delimiter_pattern(c_delims)


def _split_by_pattern(
    text: str,
    pattern: re.Pattern[str],
    protected_ranges: list[tuple[int, int]] | None = None,
) -> list[str]:
    """保留分隔符地切分文本，跳过落在保护区间内部的匹配点。"""
    ranges = protected_ranges or []
    range_starts = [start for start, _end in ranges] if ranges else []
    segments: list[str] = []
    cursor = 0

    for match in pattern.finditer(text):
        if _position_inside_ranges(match.start(), ranges, range_starts):
            continue
        end = match.end()
        if text[cursor:end].strip():
            segments.append(text[cursor:end])
        cursor = end

    if text[cursor:].strip():
        segments.append(text[cursor:])
    return [segment for segment in segments if segment.strip()]


def _make_measure(tokenizer: Any = None) -> Callable[[str], int]:
    """构造长度度量函数：存在 tokenizer 时按 token 计数，否则按字符数计数。"""
    if tokenizer is None:
        return len

    def _measure(text: str) -> int:
        encoded = tokenizer.encode(text)
        return len(encoded.ids if hasattr(encoded, "ids") else encoded)

    return _measure


def _find_token_split_pos(text: str, max_tokens: int, tokenizer: Any) -> int:
    """依据 tokenizer offsets 定位超过 ``max_tokens`` 时的字符切分位置。"""
    encoding = tokenizer.encode(text)
    ids = encoding.ids if hasattr(encoding, "ids") else encoding
    if len(ids) <= max_tokens:
        return len(text)
    offsets = getattr(encoding, "offsets", None)
    if not offsets or max_tokens >= len(offsets):
        return len(text)
    return max(1, offsets[max_tokens][0])


def _force_split(
    text: str,
    max_length: int,
    measure: Callable[[str], int],
    tokenizer: Any = None,
    *,
    special_pattern: re.Pattern[str] | None = None,
) -> list[str]:
    """超长无标点子句兜底切分：尽量回退 30 字符内自然断点，并避开特殊 token。"""
    chunks: list[str] = []
    remaining = text.strip()

    while remaining and measure(remaining) > max_length:
        split_pos = _find_token_split_pos(remaining, max_length, tokenizer) if tokenizer is not None else max_length
        # 每轮只扫描一次特殊 token 区间，避免内层回溯循环重复扫描。
        protected_ranges = _find_ranges_with_pattern(remaining, special_pattern)
        best = _adjust_split_pos_for_ranges(remaining, min(split_pos, len(remaining)), protected_ranges)
        for index in range(best, max(0, best - 30), -1):
            if index < len(remaining) and remaining[index] in _FORCE_SPLIT_BREAK_CHARS:
                best = _adjust_split_pos_for_ranges(remaining, index + 1, protected_ranges)
                break

        chunk = remaining[:best].strip()
        if not chunk:
            chunk = remaining[:split_pos].strip()
            best = max(1, split_pos)
        chunks.append(chunk)
        remaining = remaining[best:].strip()

    if remaining:
        chunks.append(remaining)
    return chunks


def _merge_short_segments(
    segments: list[str],
    min_length: int,
    max_length: int,
    measure: Callable[[str], int],
) -> list[str]:
    """将短于 ``min_length`` 的碎片优先向后合并，合并超限时再尝试向前合并。"""
    if not segments:
        return segments

    result = list(segments)
    changed = True
    while changed:
        changed = False
        merged: list[str] = []
        index = 0
        while index < len(result):
            current = result[index]
            if measure(current) < min_length:
                if index + 1 < len(result) and measure(current + result[index + 1]) <= max_length:
                    merged.append(current + result[index + 1])
                    index += 2
                    changed = True
                    continue
                if merged and measure(merged[-1] + current) <= max_length:
                    merged[-1] = merged[-1] + current
                    index += 1
                    changed = True
                    continue
            merged.append(current)
            index += 1
        result = merged

    return result
