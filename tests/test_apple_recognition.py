import pytest


def test_asr_stats_use_total_units_and_cluster_by_speaker():
    from tools.apple_eval.recognition import error_rates

    rows = [
        dict(speaker="private-person", truth="abc def", before="abc", after="abc def"),
        dict(
            speaker="unknown-person",
            truth="longer text with four",
            before="longer text with four",
            after="longer text with for",
        ),
    ]
    result = error_rates(rows, words=True)
    assert result["units"] == 6
    assert result["reference"]["delete"] == 1
    assert result["candidate"]["replace"] == 1
    assert result["candidate"]["error_rate"] == pytest.approx(1 / 6)
    assert result["better"] == 1 and result["worse"] == 1
    assert result["speakers"] == 2 and "private-person" not in str(result)
    assert result["delta_ci95"][0] < 0 < result["delta_ci95"][1]
    with pytest.raises(ValueError):
        error_rates([dict(rows[0], truth="")], words=True)
