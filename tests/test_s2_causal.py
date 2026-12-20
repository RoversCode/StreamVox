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


def test_float32_decoder_does_not_drop_mantissa_bits_on_large_transposes():
    from streamvox.backends.apple.s2_codec import causal_transpose

    rng = np.random.default_rng(509)
    x = rng.standard_normal((1, 33, 1024), dtype="f")
    matrix = rng.standard_normal((1024, 1024), dtype="f")
    bias = mx.zeros(64)
    result, state = causal_transpose(mx.array(x), mx.array(matrix), bias, 8, mx.zeros((1, 64, 8)))
    z = x.astype("d") @ matrix.astype("d")
    a, b = np.split(z, 2, axis=-1)
    expected = a + np.pad(b[:, :-1], ((0, 0), (1, 0), (0, 0)))
    assert (
        np.linalg.norm(np.asarray(result).reshape(expected.shape) - expected) / np.linalg.norm(expected) < 2e-6
    )
    tail = np.asarray(state).transpose(0, 2, 1).reshape(1, 1, -1)
    assert np.linalg.norm(tail - b[:, -1:]) / np.linalg.norm(b[:, -1:]) < 2e-6


def test_waveform_projection_preserves_fp16_and_uses_fp32_for_full_qwen():
    from streamvox.backends.apple.precise import projection
    from streamvox.backends.apple.qwen_codec import QwenCodec

    rng = np.random.default_rng(552)
    x = mx.array(rng.standard_normal((1, 96, 256), dtype="f"))
    weight = mx.array(rng.standard_normal((512, 1, 256), dtype="f"))
    cortex = QwenCodec.__new__(QwenCodec)
    cortex.w = {"wave.weight": weight, "wave.bias": mx.zeros(512)}
    y = cortex._dense(x, "wave")
    reference = np.asarray(x).astype("d") @ np.asarray(weight[:, 0]).astype("d").T
    assert np.linalg.norm(np.asarray(y) - reference) / np.linalg.norm(reference) < 2e-6
    a = x.astype(mx.float16)
    b = weight[:, 0].T.astype(mx.float16)
    np.testing.assert_array_equal(np.asarray(projection(a, b)), np.asarray(a @ b))


@pytest.mark.parametrize("kind", ["float16", "float32"])
def test_breeze_decoder_follows_declared_projection_storage(monkeypatch, kind):
    from streamvox.backends.apple import breeze_codec as dc

    dt = getattr(mx, kind)
    monkeypatch.setattr(
        dc,
        "load_component",
        lambda *args: dict(books=(), project=[], snakes=[], w={}, mats=[mx.ones((1, 1), dtype=dt)] * 62),
    )
    decoder = dc.BreezeCodec("breeze_decoder.mlx.json")
    assert decoder.dtype == dt
    decoder.close()
