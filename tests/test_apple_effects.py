"""Finite-grid decomposition never apportions a difference to just one cause."""

import numpy as np
import pytest

from tools.apple_eval.effects import partition, grid


def test_condition_interactions_are_separated_from_stable_offsets_and_role_identity():
    role, b, t, s = np.ogrid[:4, :2, :5, :3]
    x = 100 * role + 3 * (b - 0.5) + 4 * (t - 2) + 2 * (s - 1) * (b - 0.5)
    row = partition(x[..., None])
    assert row["condition"] == pytest.approx(2.25)
    assert row["text"] == pytest.approx(32.0)
    assert row["condition_seed"] == pytest.approx(2 / 3.0)
    assert row["seed"] == pytest.approx(0.0)
    assert row["condition_text_seed"] == pytest.approx(0.0)
    assert row["total"] == pytest.approx(2.25 + 32.0 + 2 / 3.0)
    vec = partition(np.stack([x, -2 * x], -1))
    assert vec["total"] == pytest.approx(row["total"] * 5)
    with pytest.raises(ValueError):
        partition(x)
    with pytest.raises(ValueError):
        partition(x[..., None] * np.nan)


def test_partial_intersection_requires_balanced_cells_and_matching_prompts():
    rows = [
        dict(role=name, ix=i, cycle=0, text=str(i), seed=seed)
        for name in ("a", "b")
        for i in range(5)
        for seed in [42, 1387]
    ]
    shared = grid(rows, [r for r in rows if r["ix"] < 4])
    assert shared.shape == (2, 2, 4, 2)
    assert shared[1, 0, 2, 1]["role"] == "b"
    with pytest.raises(ValueError):
        grid(rows, rows[1:])
    with pytest.raises(ValueError):
        grid(rows, [dict(r, text="wrong") for r in rows])
    with pytest.raises(ValueError):
        grid(rows, rows + rows)
