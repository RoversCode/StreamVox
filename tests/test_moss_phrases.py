"""MOSS preparation keeps identifiers intact and respects explicit caller limits."""


def test_spoken_dates_times_and_prices_keep_semantics():
    from streamvox.families.moss_tts_nano.phrases import spoken_zh

    assert (
        spoken_zh("会议是2026 年 12 月 25 日 09:45 开始。")
        == "会议是二零二六年十二月二十五日 九点四十五分 开始。"
    )
    assert spoken_zh("到站时间是07:04，发车时间是08:00。") == "到站时间是七点零四分，发车时间是八点整。"
    assert spoken_zh("实付28.50元，已结清。") == "实付二十八点五零元，已结清。"
    assert spoken_zh("订单编号是 A-105，已签收。") == "订单编号是 A 杠一零五，已签收。"
    for text in (
        "At 10:30, call me.",
        "保留 v3.1.0 和 A-105。",
        "访问 https://localhost:8080/path",
        "时间 24:80 无效",
        "IPv4 地址是 192.168.1.99",
        "比例 12:00:17，坐标原样保留。",
    ):
        assert spoken_zh(text) == text


def test_stable_short_input_and_preserves_words_and_digits():
    from streamvox.families.moss_tts_nano.phrases import balanced

    class T:
        def encode(self, s):
            return list(s)

    for s in ["等一下，我想起来了。", "Don't break it.", "会议时间是 07:15，请准时到。", "出门前检查 3.14。"]:
        assert balanced(s, T(), 80) == [s]
    s = "前半句总有一些足够长的内容，注意停顿和语气。下一句还要保留 3.14 的完整性。第三句话要独立，也必须保留问号？"
    parts = balanced(s, T(), 80)
    assert len(parts) >= 2 and "".join(parts) == s and any("3.14" in v for v in parts)
    for part in parts[:-1]:
        assert part[-1] in "。！？；，"
    s = "We arrived at the station, checked the timetable, and boarded the first train heading west."
    group = balanced(s, T(), 40)
    assert " ".join(group) == s and max(map(len, group)) <= 40
    for n in (8, 23, 40):
        s = "这是无标点的连续中文试验" * 9
        chunks = balanced(s, T(), n)
        assert "".join(chunks) == s and max(map(len, chunks)) <= n


def test_spoken_cer_is_extra_not_a_replacement_for_literal_cer():
    from tools.apple_eval.metrics import score_transcript

    score = score_transcript("会议时间是09:45。", "会议时间是九点四十五分。")
    assert score["cer"] > 0 and score["spoken_cer"] == 0
    assert score_transcript("会议时间是09:45。", "会议时间是九点十五分。")["spoken_cer"] > 0
