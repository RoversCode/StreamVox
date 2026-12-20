"""Bitwise checks for the lossless Metal code predictor and its GGUF adapter bridge."""

from pathlib import Path

import numpy as np
import pytest


def _sample(n=256, k=1024):
    rng = np.random.default_rng(901724)
    # Include signed zero, FP16 subnormals and extreme finite values.
    raw = rng.choice(np.arange(1, 31744, dtype="u2"), 4090, replace=False)
    palette = np.concatenate((raw, np.array([0, 32768, 1, 2, 0xFBFF, 0x7BFF], "u2")))
    a = rng.choice(palette, n * k)
    a[:4096] = palette
    return a.reshape(n, k).view("f2")


def test_lossless_dictionary_preserves_arbitrary_valid_half_patterns():
    from tools.apple_checkpoints.qwen_indexed import encode, decode

    x = np.vstack((_sample(), -_sample()))
    values = encode(x)
    assert [a.dtype for a in values] == [np.uint32, np.uint16, np.float16]
    assert sum(a.nbytes for a in values) == x.nbytes * 49 // 64
    np.testing.assert_array_equal(decode(*values).view("u2"), x.view("u2"))
    for a, b in zip(encode(x), values, strict=True):
        assert a.tobytes() == b.tobytes()


def test_packer_rejects_unrepresentable_input_instead_of_approximating_it():
    from tools.apple_checkpoints.qwen_indexed import encode

    x = _sample()
    with pytest.raises(ValueError):
        encode(x[:-1])
    with pytest.raises(ValueError):
        encode(x.astype("f"))
    x[0, 7] = np.inf
    with pytest.raises(ValueError):
        encode(x)
    x.fill(0)
    x.ravel()[:4097] = np.arange(4097, dtype="u2").view("f2")
    with pytest.raises(ValueError, match="4096"):
        encode(x)


@pytest.mark.parametrize("tokens", [1, 2])
def test_fused_lookup_matches_original_half_reduction(tokens):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from tools.apple_checkpoints.qwen_indexed import encode
    from streamvox.backends.apple.qwen_indexed import project
    from streamvox.backends.apple.precise import project_half

    w = np.vstack((_sample(), -_sample()))
    inputs = np.random.default_rng(38).normal(size=(1, tokens, 1024)).astype("f")
    inputs[0, 0, 102] = 93613
    values = [mx.array(t) for t in encode(w)]
    x = mx.array(inputs)
    expected = project_half(x, mx.array(w))
    actual = project(x, values)
    np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))
    for i in range(3):
        bad = list(values)
        bad[i] = bad[i][:-1]
        with pytest.raises(ValueError):
            project(x, bad)


def _adapter(path: Path, field="blk.0.attn_q.weight", alpha=8.0, complete=True):
    import hashlib

    gguf = pytest.importorskip("gguf")
    from streamvox.assets.voice_bundle import MountedAdapter

    writer = gguf.GGUFWriter(path, "qwen3")
    writer.add_type("adapter")
    writer.add_string("adapter.type", "lora")
    writer.add_float32("adapter.lora.alpha", alpha)
    a = np.zeros((4, 1024), "f")
    a[:, :4] = np.eye(4)
    b = np.zeros((2048, 4), "f")
    b[:4] = np.eye(4)
    writer.add_tensor(field + ".lora_a", a)
    if complete:
        writer.add_tensor(field + ".lora_b", b.astype("f2"))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return MountedAdapter(
        "test:predictor", "predictor", "gguf_lora", path, hashlib.sha256(path.read_bytes()).hexdigest(), 0.25
    )


def test_native_adapter_rank_scale_and_replacement_without_stale_values(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from dataclasses import replace
    from streamvox.backends.apple.qwen_lora import QwenAdapters
    from streamvox.backends.llama.lora import AdapterKey

    mounts = QwenAdapters(1)
    first = _adapter(tmp_path / "first.gguf")
    index = AdapterKey("predictor", first.adapter_id, first.sha256)
    mounts.mount([first])
    assert mounts.fingerprint != "base"
    x = mx.ones((1, 2, 1024))
    y = mx.zeros((1, 2, 2048))

    def actual():
        return np.asarray(mounts.apply("blk.0.attn_q", x, y))[0, 0, :6].tolist()

    assert actual() == [0.5] * 4 + [0, 0]
    assert mounts.apply("blk.1.attn_q", x, y) is y
    other = _adapter(tmp_path / "other.gguf", alpha=0.0)
    mounts.mount([first, other])
    assert actual() == [0.75] * 4 + [0, 0]
    assert not mounts.evict(index)
    with pytest.raises(ValueError):
        mounts.mount([replace(first, sha256="0" * 64)])
    assert actual() == [0.75] * 4 + [0, 0]
    mounts.mount([replace(other, scale=0)])
    assert mounts.fingerprint == "base" and actual() == [0] * 6
    mounts.clear()
    assert not mounts.total_bytes


def test_native_predictor_lora_rejects_incomplete_and_wrong_weight_shapes(tmp_path):
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from streamvox.backends.apple.qwen_lora import QwenAdapters

    mounts = QwenAdapters(2048)
    with pytest.raises(ValueError):
        mounts.mount([_adapter(tmp_path / "incomplete.gguf", complete=False)])
    with pytest.raises(ValueError):
        mounts.mount([_adapter(tmp_path / "bad.gguf", field="blk.4.ffn_gate.weight")])
    assert mounts.fingerprint == "base"


def _bfloat_block():
    rng = np.random.default_rng(232)
    table = rng.uniform(-0.05, 0.05, 3900).astype("<f4").view("<u4")
    bits = rng.choice((table >> 16).astype("u2"), (1024, 1024))
    # Values that lose information when narrowed to FP16.
    bits[:, :3] = np.array([0x31C0, 0x381F, 0x8000], "u2")
    return bits


def test_dictionary_roundtrips_original_bfloat_without_half_cast():
    from tools.apple_checkpoints.qwen_indexed import encode, decode

    raw = _bfloat_block()
    packed = encode(raw)
    assert packed[2].dtype == np.uint16
    np.testing.assert_array_equal(raw, decode(*packed))
    raw[0, 0] = 0x7F81
    with pytest.raises(ValueError):
        encode(raw)


def test_metal_bfloat_gemv_and_tiled_prefill_do_not_change_weights():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("requires Metal")
    from tools.apple_checkpoints.qwen_indexed import encode
    from streamvox.backends.apple.qwen_indexed import project
    from streamvox.backends.apple.precise import project_half

    bits = _bfloat_block()
    dense = (bits.astype("u4") << 16).view("f")
    weights = tuple(mx.array(t) for t in encode(bits))
    rng = np.random.default_rng(292)
    for n in (1, 2, 3, 8, 9, 15, 17, 31, 35, 65, 129):
        source = rng.normal(size=(1, n, 1024)).astype("f")
        x = mx.array(source)
        y = project(x, weights)
        if n < 3:
            oracle = project_half(x, mx.array(bits).view(mx.bfloat16))
            np.testing.assert_array_equal(np.asarray(y), np.asarray(oracle))
        else:
            np.testing.assert_allclose(np.asarray(y), source @ dense.T, rtol=0.0001, atol=0.000006)
