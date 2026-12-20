"""Stress-test a changed voice reference against separate recordings of the same speaker."""

import numpy as np
import pytest

from tools.apple_eval.anchors import add_noise, reference_centroid


def test_anchor_skips_enrollment_and_keeps_speakers_separate():
    database = {"a": np.array([1.0, 0]), "b": np.array([0, 1.0]), "c": np.array([1.0, 0])}
    vector = reference_centroid(["a", "b", "c"], {"b"}, database)
    assert vector.tolist() == [1.0, 0.0]
    with pytest.raises(ValueError):
        reference_centroid(["a", "b"], {"a", "b"}, database)


def test_snr_stress_changes_no_timing():
    x = 0.45 * np.sin(np.arange(44100) * 0.03)
    result = add_noise(x, 20)
    assert np.array_equal(result, add_noise(x, 20))
    assert abs(20 * np.log10(np.linalg.norm(x) / np.linalg.norm(result - x)) - 20) < 0.01
