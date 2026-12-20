"""Metal draft acceptance, KV rollback and row-equivalence checks."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_independent_substreams_preserve_main_rng_and_seed_order():
    from tools.apple_eval.verified_depth import draws

    for depth in (9, 15):
        a, b = [np.random.default_rng(293) for _ in range(2)]
        x = draws(a, depth)
        np.testing.assert_array_equal(x[:, 0], b.random(depth).astype("f"))
        assert x.shape == (depth, 3) and np.all((x >= 0) & (x < 1))
        assert np.unique(x).size == depth * 3
        assert b.random() == a.random()
        np.testing.assert_array_equal(draws(np.random.default_rng(293), depth), x)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_proposal_verifier_uses_the_single_row_reduction(width):
    from tools.apple_eval.verified_depth import project
    from streamvox.backends.apple.voice_transformer import _linear

    rng = np.random.default_rng(44)
    w = mx.array(rng.standard_normal((256, 1024)), dtype=mx.float16)
    q = mx.quantize(w, group_size=32, bits=8)
    x = mx.array(rng.standard_normal((1, width, 1024)), dtype=mx.float16)
    for weights in (q, (w,)):
        expected = mx.concatenate([_linear(x[:, i : i + 1], weights) for i in range(width)], axis=1)
        actual = project(x, weights)
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
    with pytest.raises(ValueError):
        project(x, mx.quantize(w, group_size=64, bits=4))


def test_probability_filter_and_draw_preserve_original_order():
    from tools.apple_eval.verified_depth import distribution
    from streamvox.families.s2_pro.apple import _sample
    from tools.apple_eval.speculative import policy

    rng = np.random.default_rng(139)
    for model in ("s2", "breeze"):
        shape = 4096 if model == "s2" else 2048
        for _ in range(8):
            raw = rng.normal(size=shape).astype("f")
            x = mx.array(raw)
            u = mx.array(float(rng.random()))
            probs, z = distribution(x, u, model == "s2")
            np.testing.assert_allclose(np.asarray(probs), policy(model, raw[None])[0], atol=1.0e-6)
            if model == "s2":
                assert z.item() == _sample(x, u, 0.9, 0.8, 30).item()
            else:
                cumulative = np.cumsum(np.asarray(probs))
                assert z.item() == (cumulative <= u.item() * cumulative[-1]).sum()


def test_rejection_uses_residual_support_and_rolls_back_kv():
    from tools.apple_eval.verified_depth import correct, retained

    q = mx.array([0.5, 0.25, 0.25, 0.0])
    p = mx.array([0.125, 0.25, 0.0, 0.625])
    for proposal, uniform, selected, keep in (
        (0, 0.1, 0, True),
        (0, 0.9, 3, False),
        (1, 0.6, 1, True),
        (2, 0.3, 3, False),
    ):
        code, accepted = correct(p, q, mx.array(proposal), mx.array(uniform), mx.array(0.5))
        assert code.item() == selected and accepted.item() == keep
    # At the first rejection keep all verified *inputs*, including the
    # previous token, but discard the rejected proposal's embedding.
    past = [mx.arange(13)[None, None, :, None]] * 4
    for pos in (0, 1, 2):
        after = retained(past, 5, pos)
        assert len(after) == 4
        assert all(row.shape == (1, 1, 7 + pos, 1) for row in after)


@pytest.mark.parametrize("rows", [1, 2, 3, 4])
def test_shared_proposal_reconstructs_target_in_the_original_single_row_order(rows):
    from tools.apple_eval.planes import decompose, restore, high
    from tools.apple_eval.verified_depth import project
    from streamvox.backends.apple.voice_transformer import _linear

    rng = np.random.default_rng(947)
    w = mx.array(rng.normal(0, 0.028, (1024, 1024)).astype("f2"))
    original = mx.quantize(w, bits=8, group_size=32)
    shared = decompose(original)
    assert len(shared) == 4
    assert sum(t.nbytes for t in shared) == sum(t.nbytes for t in original)
    np.testing.assert_array_equal(original[0], restore(*shared[:2]))
    x = mx.array(rng.standard_normal((1, rows, 1024)).astype("f2"))
    serial = mx.concatenate([_linear(x[:, idx : idx + 1], original) for idx in range(rows)], axis=1)
    np.testing.assert_array_equal(np.asarray(project(x, shared)), np.asarray(serial))
    # Changing the low plane cannot change the cheap proposal.
    y = high(x[:, 0:1], shared)
    alt = (shared[0], mx.zeros_like(shared[1]), *shared[2:])
    np.testing.assert_array_equal(np.asarray(y), np.asarray(high(x[:, 0:1], alt)))
    assert np.isfinite(np.asarray(y)).all()
    assert not np.array_equal(np.asarray(project(x, alt)), np.asarray(serial))
    with pytest.raises(ValueError):
        project(x, (shared[0], shared[1][:-1], *shared[2:]))


@pytest.mark.parametrize("k,n", [(1024, 1024), (1536, 2048), (4096, 1536)])
def test_shared_first_pair_matches_batched_backend_before_serial_steps(k, n):
    from tools.apple_eval.planes import decompose, prefix
    from streamvox.backends.apple.voice_transformer import _linear

    rng = np.random.default_rng(1612)
    w = mx.array(rng.normal(0, 0.028, (n, k)).astype("f2"))
    original = mx.quantize(w, bits=8, group_size=32)
    shared = decompose(original)
    x = mx.array(rng.normal(size=(1, 2, k)).astype("f2"))
    np.testing.assert_array_equal(np.asarray(prefix(x, shared)), np.asarray(_linear(x, original)))
    np.testing.assert_array_equal(np.asarray(prefix(x, (w,))), np.asarray(_linear(x, (w,))))
