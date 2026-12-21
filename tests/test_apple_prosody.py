"""Synthetic dynamics, path, and pitch checks independent of model weights."""

import numpy as np
import pytest


def test_dtw_does_not_move_identical_or_silent_frames():
    from tools.apple_eval.prosody import align

    for x in [np.zeros((3, 20)), np.eye(36, 20), np.ones((75, 20))]:
        a, b = align(x, x.copy())
        np.testing.assert_array_equal(a, np.arange(len(x)))
        np.testing.assert_array_equal(b, a)


def test_dtw_preserves_monotone_endpoints_and_both_timelines():
    from tools.apple_eval.prosody import align

    x = np.eye(48)
    y = np.repeat(x, 2, axis=0)
    i, j = align(x, y)
    assert (i[0], j[0], i[-1], j[-1]) == (0, 0, 47, 95)
    assert all(np.isin(np.diff(v), [0, 1]).all() for v in (i, j))
    np.testing.assert_array_equal(x[i], y[j])
    for bad in (x[:0], x[:1] * np.nan, x[0], x[:, :-1]):
        with pytest.raises(ValueError):
            align(x, bad)


def test_pitch_uses_both_voiced_masks_and_treats_octave_as_error():
    from tools.apple_eval.prosody import compare

    mfcc = np.eye(64)
    pitch = np.r_[np.linspace(140, 178, 60), np.zeros(4)]
    level = np.linspace(-30, -2, len(pitch))
    x = (mfcc, pitch, level)
    row = compare(x, x)
    assert row["pitch_mae_st"] == 0 and row["f0_frame_error"] == 0 and row["energy_r"] == pytest.approx(1.0)
    other = pitch.copy() * 2
    other[:8] = 0
    row = compare(x, (mfcc, other, level - 6))
    assert row["pitch_mae_st"] == pytest.approx(12)
    assert row["gross_pitch_error"] == 1 and row["f0_frame_error"] == pytest.approx(60 / 64)
    assert row["voicing_disagreement"] == pytest.approx(8 / 64)
    assert row["rms_change_db"] == pytest.approx(-6.0)
    row = compare(x, (mfcc, np.zeros_like(pitch), level))
    assert "pitch_mae_st" not in row
    assert row["f0_frame_error"] == pytest.approx(60 / 64)
