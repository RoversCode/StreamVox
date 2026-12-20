"""S2's streaming convolution must add each learned bias exactly once."""

import pytest
import numpy as np

mx = pytest.importorskip("mlx.core")


def test_s2_stream_overlap_add_is_chunk_invariant():
    from streamvox.backends.apple.s2_codec import causal_transpose

    rng = np.random.default_rng(84)
    for step in (8, 4, 2):
        signal = mx.array(rng.integers(-4, 5, size=(1, 12, 8)).astype("f") / 16)
        matrix = mx.array(rng.integers(-8, 9, size=(8, 2 * step * 16)).astype("f") / 16)
        bias = mx.array(rng.integers(1, 9, 16).astype("f") / 16)
        init = mx.zeros((1, 16, step))
        y, final = causal_transpose(signal, matrix, bias, step, init)
        pieces = []
        state = init
        for lo, hi in ((0, 1), (1, 5), (5, 10), (10, 12)):
            a, state = causal_transpose(signal[:, lo:hi], matrix, bias, step, state)
            pieces.append(a)
        np.testing.assert_array_equal(np.array(y), np.asarray(mx.concatenate(pieces, 1)))
        np.testing.assert_array_equal(np.array(state), np.array(final))
        # Direct convolution on the complete utterance, using one bias term.
        expected = np.zeros((1, 13 * step, 16), "f")
        full = np.asarray(signal) @ np.asarray(matrix)
        for i in range(12):
            expected[:, i * step : (i + 2) * step] += full[:, i].reshape(1, 2 * step, 16)
        np.testing.assert_array_equal(np.asarray(y), expected[:, :-step] + np.asarray(bias))


def test_encoder_error_counts_separate_first_mismatch_from_residual_cascade():
    from tools.apple_eval.s2_reconstruction import code_comparison

    initial = np.zeros((10, 5), dtype=np.int64)
    observed = initial.copy()
    observed[2:, 2] = 1
    observed[0, 4] = 1
    r = code_comparison(initial, observed)
    assert r["ids"] == 50 and r["different"] == 9
    assert r["frames_changed"] == 2 and r["first_changed"] == [1, 0, 1] + [0] * 7
    with pytest.raises(ValueError):
        code_comparison(initial, observed[:9])
