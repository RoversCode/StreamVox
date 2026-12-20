"""Signal processing controls. No model download or synthesis."""

import numpy as np
import pytest

from tools.apple_eval.moss_frontend import resample


def test_sinc_reference_channel_length_gain_and_resampling_edges():
    x = np.stack([np.ones(4001), np.zeros(4001)]).astype("f")
    for sr in (16000, 22050, 44100, 48000, 96000, 44117):
        y = resample(x, sr)
        assert y.dtype == np.float32 and y.shape == (2, (4001 * 48000 + sr - 1) // sr)
        np.testing.assert_allclose(y[0, 64:-64], 1.0, atol=0.001)
        np.testing.assert_array_equal(y[1], 0.0)
    np.testing.assert_array_equal(resample(x, 48000), x)
    for invalid in (x[0], x[:, :0], x * np.nan):
        with pytest.raises(ValueError):
            resample(invalid, 44100)
