"""Paired hidden-state and pre-sampling token distribution probes."""

import numpy as np
import pytest

from tools.apple_eval.probe import differences, distributions


def test_kl_identical_shift_and_direction():
    a = np.array([[10000, 10000], [-2000, -2000]])
    x = distributions(a, a + 121)
    assert np.allclose(x["kl"], 0) and not np.any(x["argmax_flip"])
    other = distributions(np.log([[0.75, 0.25]]), np.log([[0.25, 0.75]]))
    assert np.isclose(other["kl"][0], 0.5 * np.log(3))
    assert np.isclose(other["tv"][0], 0.5)
    assert other["argmax_flip"][0] == 1


def test_hidden_and_nonfinite_or_misaligned_tokens():
    x = differences([[1, 0], [0, 2]], [[0, 1], [0, 2]])
    assert np.allclose(x["cosine"], [0, 1]) and np.allclose(x["relative_l2"], [np.sqrt(2), 0])
    with pytest.raises(ValueError):
        distributions([[1, 2]], [[1, float("inf")]])
    with pytest.raises(ValueError):
        differences([[1, 2]], [[1, 2, 3]])


def test_mixed_bit_schedule_uses_only_the_calibration_partition():
    from tools.apple_eval.probe import choose_projections
    import numpy as np

    values = np.array([[0.005, 0.004, 0.0004, 0.0045], [0.006, 0.005, 0.0002, 0.003]])
    assert choose_projections(values, 0.0045) == [0, 8, 8, 8]
    import pytest

    with pytest.raises(ValueError):
        choose_projections(values * np.nan, 0.0045)


def test_calibrated_candidates_can_only_fall_back_to_higher_precision():
    from tools.apple_eval.probe import choose_projections

    errors = np.array([[0.01, 0.019, 0.08, 0.001], [0.008, 0.013, 0.03, 0.01]])
    assert choose_projections(errors, 0.014, bits=6, fallback=[8, 8, 0, 8]) == [6, 8, 0, 6]
    assert choose_projections(errors, 0.072, bits=4, fallback=[6, 6, 8, 6]) == [4, 4, 4, 4]
    with pytest.raises(ValueError):
        choose_projections(errors, 0.1, bits=6, fallback=[4, 4, 4, 4])


def test_sensitivity_refuses_unverified_or_cross_model_candidates():
    from tools.apple_eval.probe import candidate_config

    upstream = {"repo": "parent", "revision": "fixed"}
    m = dict(
        model="s2-pro-4b-gguf",
        apple={
            "sources": {"upstream": upstream},
            "mode": "q8",
            "precision": {"s2_slow": {"projections": [[8, 0, 8, 8]]}},
        },
    )
    assert candidate_config(m, m["model"], upstream, "s2_slow", 1) == {"0": [8, 0, 8, 8]}
    for model, source, stage, depth in [
        ("breeze", upstream, "s2_slow", 1),
        (m["model"], dict(upstream, revision="wrong"), "s2_slow", 1),
        (m["model"], upstream, "s2_fast", 1),
        (m["model"], upstream, "s2_slow", 2),
    ]:
        with pytest.raises(ValueError):
            candidate_config(m, model, source, stage, depth)
