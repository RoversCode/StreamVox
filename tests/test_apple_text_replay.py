import numpy as np
import pytest
from tools.apple_eval.breeze_text import score


def test_text_replay_compares_equal_ids_and_selected_mixed_positions():
    ids = np.arange(6)
    groups = np.repeat([0, 1], 3)
    x = np.ones((6, 4))
    y = x.copy()
    y[5] *= 2
    result = score([ids, ids.copy()], [x, y], groups)
    assert result["all"]["relative_l2"]["n"] == 6
    assert result["mixed"]["relative_l2"]["n"] == 3
    assert result["mixed"]["relative_l2"]["max"] == 1
    with pytest.raises(ValueError, match="token"):
        score([ids, ids[::-1]], [x, y], groups)
    with pytest.raises(ValueError, match="aligned"):
        score([ids, ids.copy()], [x, y[:-1]], groups)
