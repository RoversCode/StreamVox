"""Use the true packet boundaries, including a final incomplete packet."""

import numpy as np
import pytest


def test_terminal_energy_and_packet_jump_are_separate_flags():
    from tools.apple_eval.endpoints import edges

    level = np.full(1600, 0.1)
    level[:777] = 0
    cut = edges(level, 16000, [777, 823])
    assert cut["last_5ms_dbfs"] == pytest.approx(-20)
    assert cut["active_end"] and cut["terminal_jump"]
    assert cut["outlier_joins"] == 1 and cut["joins"] == 1
    # The step is now *inside* a chunk.
    smooth = edges(level, 16000, [1200, 400])
    assert smooth["outlier_joins"] == 0 and smooth["active_end"]
    level[-1] = 0
    zero_crossing = edges(level, 16000, [1600])
    assert zero_crossing["active_end"] and not zero_crossing["terminal_jump"]
    silent = edges(np.zeros(1600), 16000, [1600])
    assert silent["last_5ms_dbfs"] <= -100 and silent["outlier_joins"] == 0
    assert not silent["active_end"] and not silent["terminal_jump"]


@pytest.mark.parametrize("counts", [[1601], [1600, 0], [123, 1499, -22], [], [1, 1599.1]])
def test_inconsistent_packet_history_is_not_scored(counts):
    from tools.apple_eval.endpoints import edges

    with pytest.raises(ValueError):
        edges(np.zeros(1600), 16000, counts)
