"""MOSS voice-clone preparation. Only verbalize unambiguous Chinese numeric contexts."""

from __future__ import annotations

from datetime import date
import re

_DIGITS = "零一二三四五六七八九"
_HAN = re.compile(r"[\u3400-\u9fff]")
_DATE = re.compile(r"(?<![0-9])([0-9]{4})[ \t]*年[ \t]*([0-9]{1,2})[ \t]*月[ \t]*([0-9]{1,2})[ \t]*(日|号)")
_CLOCK = re.compile(r"(?<![A-Za-z0-9.:/])([01]?[0-9]|2[0-3])[:：]([0-5][0-9])(?![0-9:：])")
_MONEY = re.compile(r"(?<![A-Za-z0-9.])([0-9]{1,2})\.([0-9]{1,2})[ \t]*(?=元|块钱)")
_CODE = re.compile(
    r"((?:订单编号|订单号|取件码|快递单号|航班号)(?:是|为|[：:])?[ \t]*)([A-Z]{1,3})-([0-9]{2,10})(?![A-Za-z0-9_-])"
)
_BREAK = re.compile(r"([。！？!?；;，,、\n]|(?<![0-9])\.(?![A-Za-z])|(?<!\d)[:：](?!\d))[”’」』）\"']*")
_WORD = re.compile(r"[A-Za-z0-9]+(?:[.'/-][A-Za-z0-9]+)*|[\u3400-\u9fff]")


def _digits(x):
    return "".join(_DIGITS[int(d)] for d in x)


def _two(x):
    tens, ones = divmod(int(x), 10)
    if not tens:
        return _DIGITS[ones]
    return ("" if tens == 1 else _DIGITS[tens]) + "十" + (_DIGITS[ones] if ones else "")


def spoken_zh(text):
    """仅按明确中文语境展开日期、时刻、价格和指定编号。"""
    if not _HAN.search(text):
        return text

    def calendar(m):
        """日期合法时才按年、月、日展开。"""
        y, month, d, suffix = m.groups()
        try:
            date(int(y), int(month), int(d))
        except ValueError:
            return m[0]
        return f"{_digits(y)}年{_two(month)}月{_two(d)}{suffix}"

    def clock(m):
        """需要时刻语境，避免把比分、坐标当作时间。"""
        context = m.string[max(0, m.start() - 12) : m.end() + 10]
        if not re.search(
            r"时[间刻]|上午|下午|早上|凌晨|晚上|中午|早晨|今天|明天|后天|每天|周[一二三四五六日天]|[日号]|开[始会]|提醒|出发|到站|点钟|到达|开车|起飞|发车|截止|下班|上班",
            context,
        ) or re.search(r"比分|比例|比值|章节|经纬度|坐标", context):
            return m[0]
        h, minutes = m.groups()
        part = (
            "整" if minutes == "00" else (_digits(minutes) if minutes.startswith("0") else _two(minutes)) + "分"
        )
        return _two(h) + "点" + part

    text = _DATE.sub(calendar, text)
    text = _CLOCK.sub(clock, text)
    text = _MONEY.sub(lambda m: _two(m[1]) + "点" + _digits(m[2]), text)
    return _CODE.sub(lambda m: m[1] + m[2] + " 杠" + _digits(m[3]), text)


def balanced(text, tokenizer, limit):
    """Keep complete clauses where possible. Estimate spoken length separately from BPE length."""
    limit = min(limit, 50)
    if limit < 1:
        raise ValueError("Invalid segment budget")

    def cost(s):
        """统计分词器实际生成的标记数。"""
        encoded = tokenizer.encode(s)
        return len(encoded.ids if hasattr(encoded, "ids") else encoded)

    def short(s):
        """同时检查说话长度和分词预算。"""
        tokens = _WORD.findall(s)
        return len(tokens) <= 32 and sum(1 if _HAN.match(t) else 2 for t in tokens) <= 34 and cost(s) <= limit

    def cut(s):
        """按语义优先的断点取得第一段。"""
        if short(s):
            return [s]
        # Prefer sentence ends over clauses. Only use whitespace/characters if a
        # single clause exceeds the budget. Never drop the unresolved remainder.
        candidates = [(m.end(), m[1] in "。！？.!?\n") for m in _BREAK.finditer(s) if m.end() < len(s)]
        for points in [candidates, [(m.start(), False) for m in re.finditer(r"\s+", s)]]:
            points = [(j, strong) for j, strong in points if j > 0 and j < min(len(s), 324)]
            chosen = None
            for j, strong in points:
                if not short(s[:j]):
                    continue
                if chosen is None or strong or not chosen[1] or chosen[0] < 10:
                    chosen = j, strong
            if chosen:
                point = chosen[0]
                if point < 10 and len(s) > 20 and any(x[0] > point for x in candidates):
                    continue
                return [s[:point].strip(), s[point:].strip()]
        if cost(s) <= limit and re.fullmatch(r"[\w'./:@%+-]+", s, re.ASCII):
            return [s]
        stop = min(len(s) - 1, 32)
        while stop > 1 and not short(s[:stop]):
            stop -= 1
        return [s[: max(stop, 1)].strip(), s[max(stop, 1) :].strip()]

    out = []
    text = text.strip()
    while text:
        # Bound work even on very long input. The original string, including its
        # unexamined suffix, is used to derive the next position.
        head = text[:512]
        parts = cut(head)
        piece = parts[0]
        if not piece:
            raise ValueError("Empty MOSS phrase")
        out.append(piece)
        text = text[len(piece) :].lstrip()
    return out
