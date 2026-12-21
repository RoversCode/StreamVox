"""Verify that every measured Talker output uses the prefix and only its past frames."""

import numpy as np
import pytest

from tools.apple_eval.qwen_probe import talker_batch, select_frames


def test_positions_keep_all_prompt_tokens_and_prior_frames():
    def pack(prefix, frames):
        return {
            "initial": np.arange(prefix * 4).reshape(prefix, 4),
            "inputs": np.ones((frames - 1, 4)),
            "codes": np.zeros((frames, 16), dtype="i"),
        }

    rows, positions = talker_batch([pack(3, 4), pack(6, 2)])
    assert rows.shape == (2, 7, 4)
    assert positions.tolist() == [2, 3, 4, 5, 12, 13]
    assert not np.any(rows[0, 6])
    with pytest.raises(ValueError):
        talker_batch([dict(pack(3, 4), inputs=np.zeros((4, 4)))])


def test_selection_contains_first_last_and_never_repeats():
    assert select_frames(7, 4).tolist() == [0, 2, 4, 6]
    assert select_frames(2, 5).tolist() == [0, 1]
