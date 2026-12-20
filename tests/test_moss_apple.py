"""MOSS GPU kernels, prompt isolation and distribution checks."""

import platform
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64", reason="needs Apple Silicon"
)


@pytest.mark.parametrize("length", [1, 5, 17, 32])
def test_projection_reads_bf16_without_downcasting_input(length):
    import mlx.core as mx
    from streamvox.backends.apple.moss_native import linear

    rng = np.random.default_rng(6)
    x = rng.normal(size=(1, length, 768)).astype("f")
    w = mx.array(rng.normal(size=(512, 768)).astype("f"), dtype=mx.bfloat16)
    b = rng.normal(size=512).astype("f")
    expected = x.astype("d") @ np.array(w.astype(mx.float32)).astype("d").T + b
    value = linear(mx.array(x), (w, mx.array(b)))
    assert value.dtype == mx.float32
    np.testing.assert_allclose(np.array(value), expected, atol=4e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "k,p,t,penalty", [(25, 0.95, 0.8, 1.2), (0, 0.9, 0.7, 1.15), (35, 1.0, 1.0, 1.0), (2, 1.0, 0.0, 1.0)]
)
def test_nucleus_reproduces_seeded_sampler(k, p, t, penalty):
    import mlx.core as mx
    from streamvox.backends.apple.moss_native import sample
    from streamvox.stages.sampler import SamplingParams, UnifiedSampler

    sampler = UnifiedSampler(31415)
    uniforms = np.random.default_rng(31415)
    params = SamplingParams(do_sample=True, temperature=t, top_k=k, top_p=p, repetition_penalty=penalty)
    rng = np.random.default_rng(123)
    previous = np.arange(1024) % 4 == 3
    for _ in range(100):
        logits = rng.standard_normal(1024, dtype="f")
        expected = sampler.sample(logits.copy(), params, history_set=set(np.flatnonzero(previous)))
        actual = sample(mx.array(logits), mx.array(uniforms.random()), k, p, t, penalty, mx.array(previous))
        assert actual.item() == expected


def test_attention_kv_has_causal_prefix_and_incremental_equivalence():
    import mlx.core as mx
    from streamvox.backends.apple.moss_native import block

    rng = np.random.default_rng(4)

    def normal(shape):
        return mx.array(rng.normal(0, 0.02, shape).astype("f"))

    def dense(a, b):
        return normal((b, a)).astype(mx.bfloat16), normal((b,))

    norm = (mx.ones(768), mx.zeros(768))
    layer = (norm, dense(768, 2304), dense(768, 768), norm, dense(768, 3072), dense(3072, 768))
    x = normal((1, 9, 768))
    full, _, _ = block(x, layer, 0)
    _, keys, values = block(x[:, :8], layer, 0)
    saved = np.array(keys)
    last, _, _ = block(x[:, 8:], layer, 8, (keys, values))
    np.testing.assert_allclose(np.array(full[:, -1:]), np.array(last), rtol=4e-4, atol=8e-5)
    np.testing.assert_array_equal(np.array(keys), saved)
