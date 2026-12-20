import pytest
import numpy as np
from pathlib import Path


def test_challenge_set_includes_outliers_for_each_decoder_and_boundaries():
    from tools.apple_eval.codec_listen import challenges

    inputs = [
        {"a": (2, 6), "b": (5, 5), "c": (6, 3), "d": (5, 5), "e": (7, 8)},
        {"a": (2, 7), "b": (9, 1), "c": (6, 8), "d": (7, 5), "e": (7, 8)},
    ]
    assert challenges(inputs) == {"a", "b", "c"}
    with pytest.raises(ValueError):
        challenges([inputs[0], {"a": (2, 7)}])
    with pytest.raises(ValueError):
        challenges([{"a": (2, float("nan"))}])


def test_reassemble_uses_the_actual_encoder_input_and_no_last_clip_padding(tmp_path: Path):
    pytest.importorskip("scipy")
    sf = pytest.importorskip("soundfile")
    from tools.apple_eval.codec_listen import source
    from tools.apple_eval.generate import digest

    records = {}
    for i in (1, 2):
        path = tmp_path / f"{i}.wav"
        sf.write(path, np.full(5, i / 4), 24000, subtype="PCM_16")
        records[digest(path)] = path
    x = source(records, list(records), 8)
    np.testing.assert_array_equal(x, np.array([0.25] * 5 + [0.50] * 3))
    with pytest.raises(ValueError):
        source(records, list(records), 11)
    with pytest.raises(ValueError):
        source(records, ["invalid"], 2)
