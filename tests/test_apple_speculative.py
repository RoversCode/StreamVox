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
