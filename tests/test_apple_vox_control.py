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


def test_vox_probe_retains_teacher_prefix_rng_and_reference_horizon():
    from tools.apple_eval.vox_probe import Trajectory
    from tools.apple_eval.probe import Observations

    def window(i):
        return dict(
            prefix_patch=np.ones((4, 64), "f") * i,
            lm_hidden=np.array([1.0, 2.0, 3.0]),
            residual_hidden=np.array([2.0, 3.0, 4.0]),
            inference_timesteps=10,
            cfg_value=2.0,
        )

    first = Trajectory()
    for i in range(2):
        first.append(window(i), np.ones((4, 64), "f") * (i + 1), np.array([1 - i, i]))
    baseline = first.arrays()
    replay = Trajectory(baseline)
    for i in range(2):
        patch, stop = replay.append(window(i), np.ones((4, 64), "f") * 33, np.array([0.0, 1.0]))
        assert stop.argmax() == i and np.all(patch == i + 1)
    results = Observations()
    replay.score(results)
    report = results.export()
    assert report["stop"]["argmax_flip"]["mean"] == 0.5
    assert report["latent"]["relative_l2"]["mean"] > 1
    assert report["residual_hidden"]["relative_l2"]["mean"] == 0
    with pytest.raises(ValueError):
        Trajectory(baseline).append(window(1), patch, stop)
    with pytest.raises(ValueError):
        Trajectory(baseline).append(dict(window(0), inference_timesteps=4), patch, stop)
    with pytest.raises(ValueError):
        Trajectory(baseline).score(results)
