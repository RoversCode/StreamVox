"""Match the old untiled FP32 path and reject invalid prepacked layouts before dispatch."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="Metal required")


@pytest.mark.parametrize("rows,k", [(1, 1024), (13, 2048), (64, 4096), (65, 2048), (215, 1024)])
def test_vox_reference_reads_packed_tiles_without_expanding_weights(monkeypatch, rows, k):
    from streamvox.backends.apple import voxcpm_linear as vox

    rng = np.random.default_rng(rows)
    x = mx.array(rng.normal(size=(1, rows, k)).astype("f"))
    w = mx.array(rng.normal(size=(k, 48)).astype("f")).astype(mx.bfloat16)
    packed = vox.pack(w)
    expected = vox.product(x, w)

    def expand(*args):
        pytest.fail("A full matrix was expanded during prefill")

    monkeypatch.setattr(vox, "product", expand)
    actual = vox.linear(x, packed)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize("rows", [1, 5, 11, 22, 95])
def test_bf16_portable_path_keeps_all_bits_and_reduction_order(rows):
    from streamvox.backends.apple import moss_native as moss
    from streamvox.backends.apple import voxcpm_linear as vox

    rng = np.random.default_rng(rows)
    x = mx.array(rng.standard_normal((1, rows, 2048), dtype="f"))
    w = mx.array(rng.standard_normal((2048, 96), dtype="f")).astype(mx.bfloat16)
    b = mx.array(rng.standard_normal((96,), dtype="f"))
    packed = vox.pack(w)
    wt = mx.contiguous(w.T)
    if vox.packed_mode() != "native":
        pytest.skip("Two implementations required for comparison")
    for op, data in ((vox._project, packed), (moss._project, (wt, b))):
        expected = op(x, data, "native")
        actual = op(x, data, "bits")
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_packed_projection_rejects_malformed_weights():
    from streamvox.backends.apple.voxcpm_linear import linear

    for n, k in [(15, 1024), (32, 1120)]:
        with pytest.raises(ValueError):
            linear(mx.ones((1, k)), mx.ones((k, n), dtype=mx.bfloat16))


@pytest.mark.parametrize("count", [1, 2, 7, 25, 26, 32, 33, 65, 513])
def test_vox_reference_caps_activation_size_without_reclassifying_trailing_patch(count):
    from streamvox.backends.apple.voxcpm import LocalEncoder

    seen = []

    def fake(x):
        seen.append(tuple(x.shape))
        return x.reshape(1, -1, 256)

    model = LocalEncoder.__new__(LocalEncoder)
    model._run = fake
    patches = np.arange(count * 256, dtype="f").reshape(1, count, 4, 64)
    actual = model._apply(patches)
    np.testing.assert_array_equal(actual, patches.reshape(1, count, -1))
    assert all(n == 1 if count == 1 else 2 <= n <= 25 for _, n, _, _ in seen)
