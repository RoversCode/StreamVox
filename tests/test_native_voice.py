"""Voice tables must remain sparse and every variant must explicitly define its projection."""

import platform
import sys

import numpy as np
import pytest

mac = pytest.mark.skipif(sys.platform != "darwin" or platform.machine() != "arm64", reason="Metal")


def test_mmap_table_expands_only_requested_rows_bit_exactly(tmp_path):
    from streamvox.assets.bfloat import open_table

    rows = np.arange(1024, dtype="<u2").reshape(8, 128)
    rows[-1] += 0x8000
    path = tmp_path / "table.npy"
    np.save(path, rows)
    table = open_table(path)
    assert len(table) == 8 and table.shape == (8, 128)
    ids = np.array([7, 4, 4, 0])
    selected = table[ids]
    assert selected.dtype == np.float32
    np.testing.assert_array_equal(selected.view(np.uint32), rows[ids].astype("u4") << 16)
    assert selected.nbytes == 4 * 128 * 4
    np.save(tmp_path / "bad.npy", np.zeros(8, dtype="i2"))
    with pytest.raises(ValueError):
        open_table(tmp_path / "bad.npy")


@mac
@pytest.mark.parametrize("bits", [0, 4, 6, 8, "mxfp8"])
def test_native_projection_shapes_and_scale_convention(bits):
    import mlx.core as mx
    from tools.apple_checkpoints.voice import pack
    from streamvox.backends.apple.voice_transformer import _linear

    w = mx.array(np.random.default_rng(32).normal(size=(128, 256)), dtype=mx.float16)
    weights = pack(w, bits)
    x = mx.array(np.random.default_rng(42).normal(size=(2, 1, 256)), dtype=mx.float16)
    actual = _linear(x, weights)
    assert actual.shape == (2, 1, 128)
    if bits == 0:
        assert mx.array_equal(actual, x @ w.T).item()
    else:
        dtype = "mxfp8" if bits == "mxfp8" else "affine"
        assert mx.array_equal(
            actual,
            mx.quantized_matmul(x, *weights, group_size=32, bits=8 if dtype == "mxfp8" else bits, mode=dtype),
        ).item()


@mac
def test_gguf_fallback_keeps_all_q8_codes(monkeypatch):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer

    def block(n, d):
        x = np.full((n, d // 32, 34), 135, dtype=np.uint8)
        x[:, :, :2] = np.float16(0.002).tobytes()[0], np.float16(0.002).tobytes()[1]
        return x

    model = object.__new__(VoiceTransformer)
    model.backbone = model.is_depth = model.traditional = False
    w = {
        k: block(128, 128)
        for k in ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down")
    }
    w.update(attn_norm=np.ones(128, "f"), ffn_norm=np.ones(128, "f"))
    state = model._layer(w)
    assert state[1][0].shape == (384, 32)
    for ix in (1, 4, 6, 7):
        assert state[ix][1].shape[1] == 4
        assert (state[ix][0].view(mx.uint8) == 7).all().item()


def test_vox_bf16_table_matches_mup_scaled_fp32(tmp_path):
    from streamvox.families.voxcpm2.assets import EmbeddingResourceMetadata, MMapEmbeddingTable

    original = np.array([[1, 2, -1], [0.03125, -0.25, 0]], dtype=np.float32)
    path = tmp_path / "table.npy"
    np.save(path, original.view("<u2")[:, 1::2])
    meta = EmbeddingResourceMetadata("embed", str(path), "bfloat16", 2, 3, True, 1.5)
    table = MMapEmbeddingTable(meta)
    ids = np.array([[0, 1, 1], [1, 1, 0]])
    np.testing.assert_array_equal(table.lookup(ids), original[ids] * np.float32(1.5))


@mac
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_activation_fitted_projection_never_increases_weighted_error(bits):
    import mlx.core as mx
    from tools.apple_checkpoints.voice import calibrated, pack

    rng = np.random.default_rng(314)
    w = mx.array(rng.normal(0, 0.007, (128, 512)).astype("f2"))
    p = mx.array(rng.lognormal(0, 1, 512).astype("f"))
    base = pack(w, bits)
    adjusted = calibrated(w, bits, p)
    assert mx.array_equal(base[0], adjusted[0]).item()

    def loss(params):
        y = mx.dequantize(
            params[0], params[1].astype(mx.float32), params[2].astype(mx.float32), bits=bits, group_size=32
        )
        return mx.sum(mx.square(y - w) * p).item()

    assert loss(adjusted) < loss(base)
