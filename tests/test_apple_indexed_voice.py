"""Reversible storage must survive rare high-entropy S2-Pro matrices."""

import numpy as np
import pytest


def test_subdivide_overfull_dictionaries_without_altering_a_single_bfloat():
    from tools.apple_checkpoints.dictionary import decode, encode, subdivide

    raw = np.tile(np.arange(8192, dtype="u2").repeat(32), 2).reshape(512, 1024)
    # Each half fits by itself. The first full block has twice the capacity.
    with pytest.raises(ValueError, match="4096"):
        encode(raw)
    low, high, book = subdivide(raw)
    assert book.shape == (4, 4096)
    np.testing.assert_array_equal(decode(low, high, book, block=1 << 17), raw)
    with pytest.raises(ValueError):
        decode(low, high, book, block=1 << 18)
    raw[0, 0] = 0x7FC0
    with pytest.raises(ValueError):
        subdivide(raw)


@pytest.mark.parametrize("rows", [1, 2, 4, 6, 9, 17, 31, 120])
def test_bfloat_metal_matches_original_matrices_with_short_and_long_prefills(rows):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from streamvox.backends.apple.voice_transformer import _linear
    from tools.apple_checkpoints.dictionary import subdivide

    rng = np.random.default_rng(902)
    words = rng.integers(0x3590, 0x3C90, (1024, 1024), dtype=np.uint16)
    words ^= rng.integers(0, 2, words.shape, dtype=np.uint16) << 15
    weights = tuple(mx.array(t) for t in subdivide(words))
    raw = mx.array(words).view(mx.bfloat16)
    x = mx.array(rng.normal(size=(1, rows, 1024)).astype("f")).astype(mx.bfloat16)
    expected = (x @ raw.T).astype(mx.float32)
    actual = _linear(x, weights)
    assert actual.dtype == mx.bfloat16
    a, b = np.asarray(expected), np.asarray(actual.astype(mx.float32))
    np.testing.assert_allclose(a, b, atol=0.0001, rtol=0.008)
    assert np.linalg.norm(a - b) / np.linalg.norm(a) < 0.0005
    # An invalid descriptor must not enter a raw Metal kernel.
    with pytest.raises(ValueError):
        _linear(x, (weights[0], weights[1][:-1], weights[2]))


def test_all_projection_slots_are_reversible_and_reject_requantization():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from tools.apple_checkpoints.voice import indexed_layer
    from tools.apple_checkpoints.dictionary import decode

    w = mx.random.normal((256, 1024)).astype(mx.bfloat16)
    layer = (mx.ones(4), (w,), None, None, (w,), mx.ones(3), (w,), (w,))
    encoded = indexed_layer(layer)
    for i in (1, 4, 6, 7):
        a, b, c = (np.asarray(v) for v in encoded[i])
        np.testing.assert_array_equal(decode(a, b, c, block=w.size // len(c)), np.asarray(w.view(mx.uint16)))
    for i in (0, 2, 3, 5):
        assert encoded[i] is layer[i]
    with pytest.raises(ValueError):
        indexed_layer(encoded)


def test_offline_audit_preserves_the_sign_of_bfloat_zero():
    from tools.apple_checkpoints.dictionary import subdivide
    from tools.apple_eval.indexed_voice import words

    data = np.full((256, 1024), 0x8000, np.uint16)
    data[1::2] = 0
    low, high, table = subdivide(data)
    np.testing.assert_array_equal(words((low, high, table)), data)
    with pytest.raises(ValueError):
        words((low, high, table.view("f2")))


@pytest.mark.parametrize("rows", [1, 2, 3, 25])
def test_indexed_f32_supports_small_dictionaries_and_input_projection(rows):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from tools.apple_checkpoints.dictionary import encode
    from streamvox.backends.apple.voice_transformer import _linear

    rng = np.random.default_rng(17)
    data = rng.normal(size=(1152, 1024)).astype("f4")
    raw = (data.view(np.uint32) >> 16).astype("u2")
    weights = tuple(mx.array(x) for x in encode(raw, block=1 << 17))
    x = mx.array(rng.normal(size=(1, rows, 1024)).astype("f4"))
    y = _linear(x, weights)
    # Do not test FP32 against a potentially reduced-precision GPU matmul.
    dense = (raw.astype("u4") << 16).view("f4")
    expected = np.asarray(x).astype("d") @ dense.astype("d").T
    assert y.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(y), np.asarray(expected), atol=0.00025, rtol=0.0002)


def test_text_projections_choose_the_largest_aligned_span():
    from tools.apple_checkpoints.dictionary import subdivide, decode

    for nk, block in [((1152, 1024), 1 << 17), ((1152, 6912), 1 << 15), ((1536, 1152), 1 << 16)]:
        a = np.full(nk, 0xBA2E, np.uint16)
        packed = subdivide(a)
        assert len(packed[2]) == a.size // block
        np.testing.assert_array_equal(decode(*packed, block=block), a)


@pytest.mark.parametrize("primary,depth", [("breeze_backbone", "breeze_depth"), ("s2_slow", "s2_fast")])
def test_depth_only_storage_keeps_variable_length_prompt_projections_dense(primary, depth):
    pytest.importorskip("mlx.core")
    from tools.apple_checkpoints.voice import index_stage

    assert not index_stage("bf16", primary)
    assert not index_stage("bf16", depth)
    assert index_stage("bf16-indexed", primary)
    assert index_stage("bf16-indexed-fp32", primary)
    assert not index_stage("bf16-indexed-depth", primary)
    assert index_stage("bf16-indexed-depth", depth)


def test_timed_depth_replay_omits_calibration_rows_and_rejects_invalid_ids(tmp_path):
    from tools.apple_eval.depth_replay import frames

    codes = np.tile(np.arange(16, dtype="i"), (12, 1))
    conditions = np.zeros((12, 1024), dtype="f")
    for label in ("exclude", "unseen"):
        np.savez(tmp_path / (label + "-001.npz"), condition=conditions, codes=codes)
    values = list(frames(tmp_path, 4, {"exclude"}))
    assert len(values) == 4 and np.array_equal(values[0][1], codes[0])
    codes[0, 7] = 2048
    np.savez(tmp_path / "unseen-001.npz", condition=conditions, codes=codes)
    with pytest.raises(ValueError):
        list(frames(tmp_path, 4, {"exclude"}))


def test_fp32_control_must_be_an_exact_promotion_of_dictionary_values():
    from tools.apple_checkpoints.dictionary import subdivide
    from tools.apple_eval.indexed_voice import verify_projection

    bits = np.tile(np.arange(0x3C00, 0x4000, dtype=np.uint16), (256, 1))
    stored = subdivide(bits)
    data = (bits.astype(np.uint32) << 16).view(np.float32)
    assert verify_projection(stored, bits) == bits.size
    assert verify_projection(stored, data) == bits.size
    data[0, 0] += np.float32(1e-7)
    with pytest.raises(ValueError):
        verify_projection(stored, data)
    bits[0, 1] ^= 1
    with pytest.raises(ValueError):
        verify_projection(stored, bits)
