"""Original VoxCPM2 BF16 control. Never treat the structural Q8 template as a source of learned tensors."""

import numpy as np
import pytest


def test_permute_qk_preserves_bf16_bits_and_separate_heads():
    from tools.apple_checkpoints.vox import interleaved_rope

    data = np.arange(2 * 128 * 3, dtype=np.uint16).reshape(256, 3)
    output = interleaved_rope(data)
    assert np.array_equal(output[:4], data[[0, 64, 1, 65]])
    assert np.array_equal(output[128:132], data[[128, 192, 129, 193]])
    with pytest.raises(ValueError):
        interleaved_rope(data[:-1])


def test_vox_higher_precision_requires_both_verified_graphs(tmp_path):
    from streamvox.families.voxcpm2.assets import language_model_files

    a = tmp_path / "base_lm.bf16.gguf"
    b = tmp_path / "residual_lm.bf16.gguf"
    assert language_model_files(tmp_path, [a, b]) == (a, b)
    assert language_model_files(tmp_path, [tmp_path / "base_lm_q8_0.gguf"])[0].name == "base_lm_q8_0.gguf"
    with pytest.raises(ValueError):
        language_model_files(tmp_path, [a])
    with pytest.raises(ValueError):
        language_model_files(tmp_path, [a, b, tmp_path / "residual_lm_q8_0.gguf"])
