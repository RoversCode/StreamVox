"""ECAPA-TDNN reflect/dilation and attention pooling on Apple Silicon."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


@pytest.mark.parametrize("k,stride", [(1, 1), (3, 2), (3, 3), (3, 4), (5, 1)])
def test_dilated_window_order_and_borders(k, stride):
    from streamvox.backends.apple.speaker import context

    x = np.arange(11 * 7, dtype="f").reshape(11, 7)
    pad = k // 2 * stride
    reflected = np.pad(x, ((pad, pad), (0, 0)), "reflect")
    expected = np.concatenate([reflected[i * stride : i * stride + len(x)] for i in range(k)], axis=-1)
    np.testing.assert_array_equal(np.asarray(context(mx.array(x), k, stride)), expected)


def test_attentive_pool_preserves_channel_weights_and_epsilon():
    from streamvox.backends.apple.speaker import statistics

    x = np.array([[1.0, 3.0, 4.0], [1.0, 2.0, 5.0], [1.0, 4.0, 7.0]], "f")
    w = np.array([[0.5, 0.1, 0.25], [0.2, 0.6, 0.25], [0.3, 0.3, 0.5]], "f")
    mu = (x * w).sum(0)
    sigma = np.sqrt(np.maximum((w * (x - mu) ** 2).sum(0), 1.0e-12))
    m, s = statistics(mx.array(x), mx.array(w))
    np.testing.assert_allclose(np.asarray(m), mu[None], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(s), sigma[None], rtol=1e-6)


def test_invalid_speaker_waveform_fails_before_opening_weights(tmp_path):
    from streamvox.backends.apple.speaker import embed

    for x in (np.empty(0), np.zeros(640), np.full(2400, np.nan), np.empty((2, 2400))):
        with pytest.raises(ValueError):
            embed(tmp_path / "no-weights", x)
