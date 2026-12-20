import pytest


def test_uses_the_same_upstream_text_encoder_once_per_segment():
    from tools.apple_eval.breeze_reference import independent_segments

    seen = []

    def encode(values, output_hidden_states=False):
        seen.append(values)
        return [values[0] * 2], None

    assert independent_segments(encode, [5, 7, 9]) == ([10, 14, 18], None)
    assert seen == [[5], [7], [9]]
    with pytest.raises(ValueError):
        independent_segments(encode, [1], output_hidden_states=True)


def test_offline_control_rejects_wrong_source_and_unsupported_audio(tmp_path):
    from tools.apple_eval.breeze_reference import inspect_checkout, Audio

    with pytest.raises(ValueError):
        inspect_checkout(tmp_path)
    a = Audio(None)
    with pytest.raises(ValueError):
        a.encode(None, sr=44100)


def test_mps_panel_uses_fixed_declared_grid_and_fails_on_incomplete_output():
    from tools.apple_eval.breeze_comparison import select

    rows = [dict(role="voice", ix=i, seed=s, cycle=0) for i in (0, 1, 2) for s in (17, 2026)]
    assert select(rows, ["voice"], (0, 2), (17, 2026)) == rows[:2] + rows[-2:]
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], error="bad")] + rows[1:]):
        with pytest.raises(ValueError):
            select(bad, ["voice"], (0, 2), (17, 2026))


def test_compare_all_sixteen_reference_codebooks_with_original_mps():
    from tools.apple_eval.breeze_comparison import code_differences
    import numpy as np

    x = np.zeros((1, 10, 16), dtype=np.int32)
    y = x[0].copy()
    assert code_differences(x, y) == [0] * 16
    y[0, 1] = 30
    assert code_differences(x, y) == [0, 1] + [0] * 14
    for bad in (y[:-1], y.T, y.astype("f"), y - 1, y + 2048):
        with pytest.raises(ValueError):
            code_differences(x, bad)


def test_shared_draws_identify_first_code_break_and_length_changes():
    import numpy as np
    from tools.apple_eval.breeze_comparison import prefix

    a = np.zeros((7, 16), dtype="i")
    b = a.copy()
    assert prefix(a, b) == (112, True)
    assert prefix(a, b[:-1]) == (96, False)
    b[3, 7] = 12
    assert prefix(a, b) == (55, False)
    with pytest.raises(ValueError):
        prefix(a, b[:, :15])
