import numpy as np
import pytest


def test_exponential_race_normalization_and_zeros():
    from tools.apple_eval.breeze_draws import choose

    p = np.array([0.1, 0, 0.29, 0.5, 0.11], dtype="f")
    q = np.array([2, 1e-8, 0.1, 0.5, 3], dtype="f")
    assert choose(p, q) == choose(p * 3, q) == 2
    for invalid in (q[:-1], q * 0, q * np.nan, -q):
        with pytest.raises(ValueError):
            choose(p, invalid)


def test_mps_schedule_includes_first_score_and_all_depth_dictionaries():
    from tools.apple_eval.breeze_draws import schedule

    assert schedule([2052] + [2051] * 15 + [2052]) == (2052, 2051)
    for lengths in ([], [2052] * 2, [2052] + [2051] * 14 + [2052], [2052] + [2051] * 15 + [2051]):
        with pytest.raises(ValueError):
            schedule(lengths)
