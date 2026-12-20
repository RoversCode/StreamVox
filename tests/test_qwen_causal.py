"""A causal Qwen3 decoder must keep complete history and emit each frame exactly once."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_sliding_window_is_independent_of_chunk_size():
    from streamvox.backends.apple.qwen_codec import sliding_mask

    for prior in [0, 30, 65, 71, 72]:
        for n in [1, 3, 4, 7, 12, 72]:
            i = np.arange(prior, prior + n)[:, None]
            j = np.arange(0, prior + n)[None, :]
            np.testing.assert_array_equal(np.asarray(sliding_mask(prior, n)), (j <= i) & (j > i - 72))


def test_causal_residual_and_transpose_history_do_not_restart():
    from streamvox.backends.apple.qwen_codec import QwenCodec

    codec = object.__new__(QwenCodec)
    rng = np.random.default_rng(588)

    def arr(*shape):
        return mx.array(rng.integers(-4, 5, shape).astype("f") / 32)

    codec.w = {"a.weight": arr(4, 7, 4), "a.bias": arr(4), "b.weight": arr(4, 24), "b.bias": arr(4)}
    x = arr(1, 65, 4)
    ref = codec._upsample(codec._causal(x, "a", dilation=9), "b", 3)
    state = {}
    parts = []
    for start, end in [(0, 1), (1, 3), (3, 6), (6, 63), (63, 65)]:
        updates = {}
        h = codec._causal(x[:, start:end], "a", dilation=9, context=(state, updates))
        parts.append(codec._upsample(h, "b", 3, context=(state, updates)))
        state = updates
    assert state["a"].shape == (1, 54, 4)
    assert state["b"].shape == (1, 1, 12)
    np.testing.assert_allclose(np.asarray(mx.concatenate(parts, 1)), np.asarray(ref), atol=0.00004)


def test_native_stream_emits_no_duplicate_final_tail(monkeypatch):
    from streamvox.families.qwen3.vocoder import Qwen3Vocoder

    decoder = object.__new__(Qwen3Vocoder)
    decoder._closed = decoder._failed = False
    decoder.backend = "mlx"
    decoder._runner = object()
    decoder.causal = True
    decoder._state_values = {"latent_buffer": mx.zeros((1, 1024, 4))}
    decoder._skip_samples = 0
    monkeypatch.setattr(decoder, "_decode_atomic", lambda *a, **k: pytest.fail("causal stream already drained"))
    assert decoder.decode_chunk(np.empty((0, 16), dtype=np.int64), frame_offset=8, is_final=True).size == 0
