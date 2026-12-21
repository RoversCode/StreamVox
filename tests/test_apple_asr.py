"""Qwen-ASR encoder and exact crop boundaries."""

import platform
import sys

import pytest

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64", reason="needs Apple Silicon"
)


def test_chunk_boundaries_match_three_stride_two_convolutions():
    from streamvox.backends.apple.qwen_asr import valid_frames

    for n in range(1, 2000):
        left = n % 100
        for _ in range(3):
            left = (left + 1) // 2
        assert valid_frames(n) == n // 100 * 13 + left


def test_native_pair_cannot_mix_an_onnx_with_a_native_component(tmp_path):
    from streamvox.backends.apple.qwen_asr import AppleQwenEncoder

    with pytest.raises(ValueError, match="混用"):
        AppleQwenEncoder(str(tmp_path / "asr_front.mlx.json"), str(tmp_path / "backend.onnx"))


def test_partial_or_changed_mel_never_reuses_stale_chunks():
    import mlx.core as mx
    import numpy as np
    from streamvox.backends.apple.qwen_asr import AppleQwenEncoder

    calls = []
    e = object.__new__(AppleQwenEncoder)
    e.clear_prefix()

    def probe(mel):
        calls.append(len(mel))
        return mx.broadcast_to(mel[:, 0, :1, None], (len(mel), 13, 896))

    e._front = probe
    e._back = lambda v: v
    source = np.arange(401, dtype="f")
    x = np.broadcast_to(source, (128, 401)).copy()
    a = e.encode(x[:, :230])
    b = e.encode(x[:, :310])
    assert calls == [3, 2] and b.shape == (41, 896)
    np.testing.assert_array_equal(a, b[: len(a)])
    x[0, 150] += 1
    e.encode(x[:, :350])
    assert calls[-1] == 3
    # First block changed. No activations from previous audio may carry over.
    x[0, 40] += 1
    e.encode(x[:, :351])
    assert calls[-1] == 4
    assert e.cached_chunks == 3
    e.clear_prefix()
    assert e.cached_chunks == 0
    e.encode(x[:, :10])
    assert calls[-1] == 1 and e.cached_chunks == 0


def test_exact_full_mel_prefix_avoids_redundant_convolution():
    import mlx.core as mx
    import numpy as np
    from streamvox.backends.apple.qwen_asr import AppleQwenEncoder

    e = object.__new__(AppleQwenEncoder)
    e.clear_prefix()
    e._front = lambda a: mx.ones((len(a), 13, 896))
    e._back = lambda v: v
    m = np.zeros((128, 800), dtype="f2")
    result = e.encode(m)
    e._front = lambda _: pytest.fail("unnecessary computation")
    np.testing.assert_array_equal(e.encode(m), result)
    assert e.reused_chunks == 8


def test_short_feature_batch_keeps_original_width_and_mixed_seconds_stay_padded():
    import numpy as np
    from streamvox.backends.apple.qwen_asr import mel_chunks

    for n in (1, 18, 47, 66, 85, 99, 100, 101, 129, 200, 1201):
        source = np.arange(128 * n, dtype="f").reshape(128, n)
        chunks = mel_chunks(source)
        assert chunks.shape == ((n + 99) // 100, 128, min(100, n))
        x = chunks.transpose(1, 0, 2).reshape(128, -1)
        np.testing.assert_array_equal(x[:, :n], source)
        assert np.all(x[:, n:] == 0)
        if n < 100 or n % 100 == 0:
            assert np.shares_memory(chunks, source)


def test_short_feature_batch_rejects_invalid_mel():
    import numpy as np
    from streamvox.backends.apple.qwen_asr import mel_chunks

    for shape in ((128, 0), (127, 18), (1, 128, 100)):
        with pytest.raises(ValueError):
            mel_chunks(np.zeros(shape, dtype="f"))


def test_asr_shares_cache_budget_across_lifetimes_and_honors_host_changes(monkeypatch):
    from streamvox.backends.apple import inference_thread as owner
    from streamvox.backends.apple import qwen_asr

    class Allocator:
        def __init__(self, initial):
            self.limit = initial

        def set_cache_limit(self, limit):
            old, self.limit = self.limit, limit
            return old

    fake = Allocator(512 << 20)
    monkeypatch.setattr(owner, "require_metal", lambda: fake)
    monkeypatch.setattr(owner.MetalCache, "_active", 0)
    monkeypatch.setattr(owner.MetalCache, "_original", 0)
    monkeypatch.setattr(qwen_asr.mx.metal, "is_available", lambda: True)
    monkeypatch.setattr(qwen_asr.mx, "compile", lambda fn: fn)

    def load(*args):
        if args[1] == "asr_front":
            return dict(conv=[1, 2, 3], projection=None, position=None)
        return dict(weights={}, matrices=[0] * 74)

    monkeypatch.setattr(qwen_asr, "load_component", load)

    def engine():
        return qwen_asr.AppleQwenEncoder("asr_front.mlx.json", "asr_back.mlx.json")

    first, second = engine(), engine()
    assert owner.MetalCache._active == 2 and fake.limit == 64 << 20
    first.close()
    first.close()
    assert owner.MetalCache._active == 1 and fake.limit == 64 << 20
    second.close()
    assert owner.MetalCache._active == 0 and fake.limit == 512 << 20
    fake.limit = 32 << 20
    first = engine()
    assert fake.limit == 32 << 20
    fake.limit = 128 << 20
    first.close()
    assert fake.limit == 128 << 20


def test_dropping_unclosed_encoder_releases_compiled_state(monkeypatch):
    import gc
    import weakref

    from streamvox.backends.apple import qwen_asr
    from streamvox.backends.apple.inference_thread import MetalCache

    def load(path, tag, fields):
        if tag == "asr_front":
            return dict(conv=[1, 2, 3], projection=None, position=None)
        return dict(weights={}, matrices=[0] * 74)

    monkeypatch.setattr(qwen_asr, "load_component", load)
    gc.collect()
    count = MetalCache._active
    engine = qwen_asr.AppleQwenEncoder("asr_front.mlx.json", "asr_back.mlx.json")
    ref = weakref.ref(engine)
    assert MetalCache._active == count + 1
    del engine
    gc.collect()
    assert ref() is None
    assert MetalCache._active == count


def test_repeated_asr_prefix_survives_a_change_of_worker_threads():
    """A final request can reuse a partial result after its event loop has shut down."""
    from concurrent.futures import ThreadPoolExecutor

    import mlx.core as mx
    import numpy as np

    from streamvox.backends.apple.qwen_asr import AppleQwenEncoder, valid_frames

    encoder = object.__new__(AppleQwenEncoder)
    encoder.clear_prefix()
    blocks = []

    def predict(mel):
        blocks.append(len(mel))
        return mx.broadcast_to(mel[:, 0, :1, None], (len(mel), 13, 896)) + 2

    encoder._front = predict
    encoder._back = lambda x: x * 3
    samples = np.broadcast_to(np.arange(620, dtype="f"), (128, 620)).copy()
    for n in (301, 301, 414, 500, 500, 499, 88):
        with ThreadPoolExecutor(1) as pool:
            got = pool.submit(encoder.encode, samples[:, :n]).result()
        expected = np.repeat((samples[0, :n:100] + 2) * 3, 13)[: valid_frames(n)]
        np.testing.assert_array_equal(got[:, 0], expected)
    assert blocks == [4, 1, 2, 1, 1, 1] and encoder.cached_chunks == 0
