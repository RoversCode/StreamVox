"""The interrupted request must never be considered a control for a complete utterance."""

from tools.apple_eval.stability import repeatability


def test_interrupted_request_cannot_pollute_a_completed_control():
    rows = [
        dict(case="a", stopped=True, pcm="cut"),
        dict(case="a", stopped=False, pcm="full"),
        dict(case="b", stopped=False, pcm="different"),
        dict(case="a", stopped=False, pcm="full"),
        dict(case="b", stopped=False, pcm="drift"),
    ]
    assert repeatability(rows) == {"complete": 4, "controls": 2, "matched": 1, "changed": [4], "cancelled": 1}
