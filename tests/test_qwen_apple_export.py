"""The reference exporter always regenerates projections from official weights."""

import numpy as np
import pytest


def test_talker_tensor_mapping_never_falls_back_to_a_quantized_source():
    from tools.apple_checkpoints.qwen import source_name

    assert source_name("blk.11.attn_output.weight", False) == "talker.model.layers.11.self_attn.o_proj.weight"
    assert (
        source_name("blk.3.attn_q_norm.weight", True)
        == "talker.code_predictor.model.layers.3.self_attn.q_norm.weight"
    )
    assert source_name("output.weight", False) == "talker.codec_head.weight"
    with pytest.raises(ValueError):
        source_name("blk.1.unknown.weight", True)


def test_preprojected_codec_uses_no_runtime_reprojection(tmp_path, monkeypatch):
    from streamvox.families.qwen3.assets import Qwen3Assets
    from streamvox.families.qwen3.spec import SPECIAL_TOKENS

    for i, token in enumerate(("TTS_EOS", "TTS_BOS", "TTS_PAD")):
        monkeypatch.setitem(SPECIAL_TOKENS, token, i)
    root = tmp_path / "embeddings"
    root.mkdir()
    np.save(
        root / "text_embedding_projected.npy",
        np.zeros(
            (max(SPECIAL_TOKENS["TTS_EOS"], SPECIAL_TOKENS["TTS_PAD"], SPECIAL_TOKENS["TTS_BOS"]) + 2, 2048),
            dtype="f2",
        ),
    )
    np.save(root / "proj_weight_t.npy", np.ones((2048, 1024), dtype="f"))
    np.save(root / "proj_bias.npy", np.zeros(1024, dtype="f"))
    for i in range(16):
        y = np.full((4, 2048), i, dtype="f")
        np.save(root / f"codec_embedding_{i}.npy", y.view("u2")[:, 1::2])
        np.save(root / f"predictor_embedding_{i}.npy", np.full((4, 1024), 3 * i, dtype="f"))
    monkeypatch.setattr(np, "matmul", lambda *args: pytest.fail("runtime table recomputation"))
    obj = Qwen3Assets(tmp_path, precomputed=True)
    assert obj.has_projection and obj.predictor_dim == 1024
    np.testing.assert_array_equal(obj.get_codec_embedding(1, 3), np.ones(2048))
    np.testing.assert_array_equal(obj.get_codec_embedding_1024(2, 1), np.full(1024, 6))
    obj.close()


def test_reference_text_table_retains_fp32_projection_before_any_rounding(tmp_path):
    from tools.apple_checkpoints.qwen import _tables

    class Source:
        names = ()

        def raw(self, name):
            return np.zeros((3, 4), np.uint16)

        def numpy(self, name, segment=None):
            if "weight" in name and "linear_fc" in name:
                return np.eye(4, dtype=np.float32)
            if "bias" in name:
                return np.zeros(4, np.float32)
            return np.ones((3, 4), np.float32)

    reference = tmp_path / "control"
    candidate = tmp_path / "packed"
    _tables(Source(), reference, full_text=True)
    _tables(Source(), candidate)
    path = "embeddings/text_embedding_projected.npy"
    base, packed = np.load(reference / path), np.load(candidate / path)
    assert base.dtype == np.float32 and packed.dtype == np.float16
    np.testing.assert_allclose(base, 1 / (1 + np.exp(-1)), atol=1e-7)
    np.testing.assert_array_equal(packed, base.astype("f2"))
    assert np.all(packed != base)
