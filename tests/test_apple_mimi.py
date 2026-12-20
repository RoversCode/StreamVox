"""Shared Mimi encoder. Match the reference even for irregular lengths."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")


def test_encoder_stride_windows_bound_workspace_without_losing_samples():
    from streamvox.backends.apple.mimi import windows

    for length in (1, 959, 960, 961, 1920, 1921, 122879, 122880, 122881, 400000):
        groups = list(windows(length))
        assert groups[0][0] == 0 and groups[-1][1] == length
        indices = []
        for start, end, left in groups:
            assert start % 960 == 0 and end - start <= 132 * 960
            if start > 0:
                assert left * 960 >= 3320
            indices.extend(range(start // 960 + left, (end + 959) // 960))
        assert indices == list(range((length + 959) // 960))


def test_reference_subsampling_uses_replicated_edges():
    from streamvox.backends.apple.mimi import downsample

    w = mx.array([[[1.0], [2.0], [3.0], [4.0]]])
    for n in (1, 2, 3, 5, 42, 219):
        x = np.arange(n, dtype="f") + 1
        padded = np.pad(x, (2, n % 2), mode="edge")
        expected = [padded[k : k + 4] @ np.arange(1, 5) for k in range(0, n, 2)]
        y = downsample(mx.array(x.reshape(1, n, 1)), w)
        assert y.shape == (1, (n + 1) // 2, 1)
        np.testing.assert_array_equal(np.asarray(y).ravel(), expected)


def test_encoder_rejects_invalid_waveforms_before_opening_files(tmp_path):
    from streamvox.backends.apple.mimi import encode_reference

    for bad in (np.empty(0), np.array([0.0, np.nan]), np.zeros((2, 5))):
        with pytest.raises(ValueError):
            encode_reference(tmp_path / "mimi.mlx.json", bad)


def test_breeze_native_prompt_encoder_uses_existing_metal_worker(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace
    from streamvox.backends.apple import mimi
    from streamvox.families.breeze.runtime import BreezeRuntime

    model = object.__new__(BreezeRuntime)
    model._exclusive_guard = lambda *_: nullcontext()
    model._ensure_open = lambda: None
    model._audio_encoder_runner = None
    model._native = {"mimi_encoder": tmp_path / "mimi_encoder.mlx.json"}
    calls = []

    def call(fn, path, wav):
        calls.append(path)
        return fn(path, wav)

    model._apple_worker = SimpleNamespace(call=call)
    monkeypatch.setattr(
        mimi, "encode_reference", lambda path, x: np.zeros((len(x) // 1920, 16), dtype=np.int64)
    )
    assert model.encode_reference(np.zeros(3840, dtype="f")).shape == (2, 16)
    assert calls == [model._native["mimi_encoder"]] and model._audio_encoder_runner is None


def test_mimi_pack_does_not_silently_consume_another_topology():
    from tools.apple_checkpoints.mimi import packed

    with pytest.raises(ValueError):
        packed({})
