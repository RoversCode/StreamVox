import pytest


def test_independent_reader_uses_only_zh_en_language_and_pcm_bound_cache():
    from tools.apple_eval.cross_asr import language, key

    assert language("Let’s meet at 8:30.") == "en"
    assert language("会议 8:30 开始。") == "zh"
    assert language("使用 USB。") == "zh"
    assert language("１２") == "zh"
    assert key("ab" * 32, "zh") != key("ab" * 32, "en")
    assert key("ab" * 32, "zh") != key("bc" * 32, "zh")
    with pytest.raises(ValueError):
        key("../foo", "zh")


def test_disagreement_is_not_a_post_hoc_best_of_two_score():
    from tools.apple_eval.cross_asr import inspect

    items = [
        ("北京", "北京", "白金"),
        ("今天去公园", "今天公园", "今天公园"),
        ("Hello world", "Hello world", "hello world"),
    ]
    rows = [inspect(*args) for args in items]
    assert rows[0]["primary"] == 0 and rows[0]["secondary"] == 2 and rows[0]["apart"] == 2
    assert rows[1]["primary"] == 1 and rows[1]["secondary"] == 1 and rows[1]["apart"] == 0
    assert rows[2]["words"] == 2 and rows[2]["secondary_words"] == 0
    assert "words" not in rows[1]
