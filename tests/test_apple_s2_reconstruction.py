"""Edge-case evaluation for S2-Pro codec payloads."""

import numpy as np
import pytest


def test_pair_retains_duration_sample_rate_and_float_level(tmp_path):
    sf = pytest.importorskip("soundfile")
    from tools.apple_eval.s2_reconstruction import store_pair

    a = np.sin(np.arange(2048) / 20).astype("f4") * 0.035
    b = a.copy()
    b[35] *= 1.1
    info = store_pair(tmp_path, "a" * 64, a, b)
    assert set(info) == {"original", "mlx"}
    for label, samples in (("original", a), ("mlx", b)):
        data, sr = sf.read(tmp_path / label / ("a" * 64 + ".wav"), dtype="float32")
        assert sr == 44100
        np.testing.assert_allclose(data, samples, atol=3.1e-5)
    for bad in (b[:-1], np.full_like(b, np.nan)):
        with pytest.raises(ValueError):
            store_pair(tmp_path, "b" * 64, a, bad)
    with pytest.raises(ValueError):
        store_pair(tmp_path, "../outside", a, b)
