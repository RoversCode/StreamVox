"""Compare reading the universal Q8_0 block directly vs a translated affine matrix."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")


def blocks(rng, n, k):
    data = rng.integers(0, 256, (n, k // 32, 34), dtype="u1")
    scale = (rng.uniform(-0.003, 0.003, size=(n, k // 32, 1))).astype("<f2")
    data[:, :, :2] = scale.view("u1")
    return data


@pytest.mark.parametrize("m", [1, 2, 5, 9, 30, 65, 186])
def test_gguf_signed_block_without_materializing_a_translated_weight(m):
    from streamvox.backends.apple.voice_transformer import _matrices, _linear
    from tools.apple_eval.gguf_projection import direct

    rng = np.random.default_rng(101)
    w = [blocks(rng, n, 1024) for n in (512, 256, 256)]
    x = mx.array(rng.normal(size=(1, m, 1024)).astype("f2"))
    raw = tuple(mx.array(a) for a in w)
    y = direct(x, raw)
    old = _linear(x, _matrices(w, 8, 32))
    assert y.dtype == mx.float16 and y.shape == old.shape
    if m <= 2:
        np.testing.assert_array_equal(np.asarray(y), np.asarray(old))
    else:
        expected = np.concatenate(
            [
                (b[:, :, :2].copy().view("<f2").astype("f") * b[:, :, 2:].view("i1")).reshape(len(b), 1024)
                for b in w
            ]
        )
        ref = np.asarray(x).astype("f") @ expected.T
        assert np.linalg.norm(np.asarray(y) - ref) / np.linalg.norm(ref) < 0.001


def test_direct_gguf_rejects_malformed_groups():
    from tools.apple_eval.gguf_projection import direct

    x = mx.ones((1, 2, 1024), mx.float16)
    for shape in ((512, 31, 34), (512, 32, 33), (0, 32, 34), (23, 32, 34)):
        with pytest.raises(ValueError):
            direct(x, (mx.zeros(shape, mx.uint8),))
