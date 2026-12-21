"""VoxCPM2 uses 16 query heads, two KV heads and either five or eleven positions."""

import numpy as np
import pytest


@pytest.mark.parametrize("batch,length", [(1, 5), (25, 5), (2, 11)])
def test_one_pass_attention_matches_unfused_fp32_and_preserves_group_layout(batch, length):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Requires Metal")
    from streamvox.backends.apple.voxcpm_attention import local_attention, reference_attention

    rng = np.random.default_rng(batch * 11 + length)
    theta = rng.uniform(-np.pi, np.pi, size=(length, 128)).astype(np.float32)
    cos, sin = mx.array(np.cos(theta)), mx.array(np.sin(theta))
    ref, candidate = mx.compile(reference_attention), mx.compile(local_attention)
    for scale in (0, 0.1, 1, 3):
        inputs = mx.array(rng.standard_normal((batch, length, 2560), dtype="f") * scale)
        expected = ref(inputs, cos, sin)
        observed = candidate(inputs, cos, sin)
        mx.eval(expected, observed)
        assert observed.shape == (batch, length, 2048)
        assert observed.dtype == mx.float32
        np.testing.assert_array_equal(np.asarray(observed), np.asarray(expected))


def test_attention_validates_head_layout_and_can_replay_other_lengths():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Requires Metal")
    from streamvox.backends.apple.voxcpm_attention import local_attention, reference_attention

    x = mx.ones((2, 9, 2560))
    c = mx.ones((9, 128))
    s = mx.zeros_like(c)
    assert mx.array_equal(local_attention(x, c, s), reference_attention(x, c, s)).item()
    for args in [(x[..., :-1], c, s), (x, c[:-1], s), (x.astype(mx.float16), c, s), (x, c, s[:, :-1])]:
        with pytest.raises(ValueError):
            local_attention(*args)
