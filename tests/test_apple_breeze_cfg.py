import numpy as np
import pytest


def test_same_slot_rejects_misaligned_guidance():
    from tools.apple_eval.breeze_pair import streams

    with pytest.raises(ValueError):
        list(streams([], 12))
    with pytest.raises(ValueError):
        list(streams([(np.zeros((7, 32)), 3), (np.zeros((7, 64)), 4)], 4))


def test_replay_preserves_distinct_prefix_lengths_and_shared_token_history():
    from tools.apple_eval.breeze_pair import streams

    a = np.arange(7 * 8, dtype="f").reshape(7, 8)
    b = -a
    x, y, steps = next(streams([(a, 2), (b, 4)], 4))
    np.testing.assert_array_equal(x, a[:2])
    np.testing.assert_array_equal(y, b[:4])
    np.testing.assert_array_equal(steps, a[2:6])


@pytest.mark.parametrize("k,n", [(2048, 2048), (2048, 4096), (6144, 2048), (2048, 12288)])
def test_conditioned_weight_read_matches_both_dense_gemv(k, n):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from streamvox.backends.apple.breeze_cfg import paired_matvec

    rng = np.random.default_rng(103)
    x = mx.array(rng.normal(size=(2, 1, k)).astype("f")).astype(mx.bfloat16)
    w = mx.array(rng.normal(size=(n, k)).astype("f")).astype(mx.bfloat16)
    y = paired_matvec(x, w)
    ref = mx.stack([x[i] @ w.T for i in (0, 1)])
    assert y.dtype == ref.dtype == mx.bfloat16
    assert mx.array_equal(y, ref).item()
    for bad in [x[:1], x.astype(mx.float32), x[:, :, :-1]]:
        with pytest.raises(ValueError):
            paired_matvec(bad, w)
    with pytest.raises(ValueError):
        paired_matvec(x, w[:3])


def test_guided_decoding_is_reserved_for_dense_bf16_backbone():
    from types import SimpleNamespace

    mx = pytest.importorskip("mlx.core")
    from streamvox.backends.apple.breeze_cfg import can_pair

    dense = (None,)
    layer = [None, dense, None, None, dense, None, dense, dense]
    model = SimpleNamespace(backbone=True, dtype=mx.bfloat16, layers=[layer])
    assert can_pair(model)
    layer[7] = (None, None, None)
    assert not can_pair(model)
    layer[7] = dense
    model.dtype = mx.float16
    assert not can_pair(model)
    model.dtype, model.backbone = mx.bfloat16, False
    assert not can_pair(model)


def test_reject_invalid_parallel_positions_before_writing_either_cache():
    pytest.importorskip("mlx.core")
    from streamvox.backends.apple.breeze_backbone import BreezeBackbone

    net = object.__new__(BreezeBackbone)
    net.n_ctx, net._positions = 256, [49, 18]
    net._cache = [[object()], [object()]]
    for positions in ([48, 18], [49, 19], [18, 49], [49]):
        with pytest.raises(ValueError):
            net._decode_two(None, positions, True, True)
    assert net._positions == [49, 18]
