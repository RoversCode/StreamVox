"""Monte-Carlo-free conservation and workload checks for the optional draft feasibility probe."""

import numpy as np
import pytest

from tools.apple_eval.speculative import verify, policy


def test_probability_mass_conserved_with_sparse_or_disjoint_proposals():
    target = np.array([[0.12, 0.25, 0.0, 0.63], [0.3, 0.4, 0.2, 0.1], [0.0, 0.0, 0.8, 0.2]])
    draft = np.array([[0.22, 0.25, 0.53, 0.0], [0.3, 0.4, 0.2, 0.1], [0.7, 0.3, 0.0, 0.0]])
    accepted, replacement = verify(target, draft)
    accept = np.sum(draft * accepted, axis=-1)
    result = draft * accepted + (1 - accept)[:, None] * replacement
    np.testing.assert_allclose(accept, [0.37, 1.0, 0.0])
    np.testing.assert_allclose(result, target, atol=1e-15)
    with pytest.raises(ValueError):
        verify(target, -draft)


def test_truncation_uses_the_correct_order_and_ties():
    # S2 filters before temperature, Breeze includes the entire Kth-score tie.
    x = np.zeros((2, 4096), dtype=np.float32)
    p = policy("breeze", x)
    assert np.all(p > 0)
    p = policy("s2", x)
    assert np.all((p > 0).sum(axis=-1) == 25)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)


@pytest.mark.parametrize("bits", [2, 3, 4, 6])
def test_draft_scale_fit_does_not_change_codes_or_worsen_weighted_error(bits):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from tools.apple_checkpoints.voice import calibrated, pack

    rng = np.random.default_rng(441)
    w = mx.array(rng.normal(0, 0.03, (72, 256)).astype("f2"))
    moments = mx.array(rng.uniform(0.001, 2, 256).astype("f4"))
    initial = pack(w, bits)
    adjusted = calibrated(w, bits, moments)
    np.testing.assert_array_equal(np.asarray(initial[0]), np.asarray(adjusted[0]))

    def loss(vals):
        t = mx.dequantize(
            vals[0], vals[1].astype(mx.float32), vals[2].astype(mx.float32), bits=bits, group_size=32
        )
        return np.asarray((mx.square(w.astype(mx.float32) - t) * moments).reshape(-1, 32).sum(axis=-1))

    assert np.all(loss(adjusted) <= loss(initial) + 1e-7)
