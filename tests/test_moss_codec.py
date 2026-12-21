"""MOSS stereo interleaving, residual quantization and absolute streaming positions."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_whole_channel_patch_order_matches_reference():
    from streamvox.backends.apple.moss_codec import patch, unpatch

    for factor in (2, 4, 240):
        x = np.arange(3 * factor * 8, dtype="f").reshape(1, -1, 8)
        y = patch(mx.array(x), factor)
        expected = (
            x.transpose(0, 2, 1)
            .reshape(1, 8, 3, factor)
            .transpose(0, 1, 3, 2)
            .reshape(1, -1, 3)
            .transpose(0, 2, 1)
        )
        np.testing.assert_array_equal(np.asarray(y), expected)
        np.testing.assert_array_equal(np.asarray(unpatch(y, factor)), x)


def test_valid_context_masks_cannot_leak_unfilled_or_future_frames():
    from streamvox.backends.apple.moss_codec import attention_mask

    for context, n in ((500, 4), (800, 16), (1200, 32), (1600, 128)):
        for start in (0, n, context - 1, context * 3 + 4):
            mask = np.asarray(attention_mask(n, context, mx.array(start)))
            positions = np.arange(start - context, start + n)[None, :]
            queries = np.arange(start, start + n)[:, None]
            expected = (positions >= 0) & (positions <= queries) & (queries - positions < context)
            np.testing.assert_array_equal(mask, expected)


def test_stream_requires_all_sixteen_codebooks():
    from streamvox.backends.apple.moss_codec import validate_codes

    assert validate_codes(np.ones((1, 16), dtype="i")).shape == (1, 16)
    for q in (
        np.ones((16, 1), "i"),
        np.zeros((3, 12), "i"),
        np.full((2, 16), 1024, "i"),
        np.full((3, 16), -1, "i"),
        np.full((2, 16), 2**44, dtype="int64"),
    ):
        with pytest.raises(ValueError):
            validate_codes(q)
