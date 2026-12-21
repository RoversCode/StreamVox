import numpy as np
import pytest


def sample():
    return dict(
        inputs=np.zeros((10, 2048), "f"),
        positions=np.arange(7, 10, dtype="i"),
        codes=np.zeros((3, 16), dtype="i"),
        condition=np.zeros((3, 1024), "f"),
    )


def test_trajectory_samples_keep_all_frames_and_exact_split_between_prefill_and_decode(tmp_path):
    from tools.apple_eval.breeze_trajectory import inputs

    np.savez(tmp_path / "a.npz", **sample())
    with pytest.raises(ValueError, match="two"):
        inputs(tmp_path)
    np.savez(tmp_path / "b.npz", **sample())
    with pytest.raises(ValueError, match="uplicate"):
        inputs(tmp_path)
    other = sample()
    other["codes"][2, 15] = 2047
    np.savez(tmp_path / "b.npz", **other)
    data, proof = inputs(tmp_path)
    assert len(proof) == len(data) == 2 and all(len(x) == 64 for x in proof)
    assert data[1]["codes"][2, 15] == 2047


@pytest.mark.parametrize("key", ["positions", "inputs", "codes", "condition"])
def test_trajectory_samples_reject_missing_codes_holes_and_nonfinite(tmp_path, key):
    from tools.apple_eval.breeze_trajectory import inputs

    np.savez(tmp_path / "a.npz", **sample())
    x = sample()
    if key == "positions":
        x[key][0] = 6
    elif key == "codes":
        x[key][1, 0] = 2048
    else:
        x[key][0, 0] = np.nan
    np.savez(tmp_path / "b.npz", **x)
    with pytest.raises(ValueError, match="trace"):
        inputs(tmp_path)


def test_trajectory_measurement_reports_changes_and_distributions_per_frame():
    from tools.apple_eval.breeze_trajectory import compare

    x = np.arange(5 * 4, dtype="f").reshape(5, 4)
    logits = np.tile([[1.0, 3.0, 5.0]], (5, 1))
    changed = logits.copy()
    changed[-1, -1] = -5
    result = compare(x, x, logits, changed)
    assert result["positions"] == 5 and result["different"] == 1
    assert result["hidden"]["relative_l2"]["max"] == 0
    assert result["distribution"]["argmax_flip"]["mean"] == pytest.approx(0.2)
    assert result["distribution"]["kl"]["mean"] > 0
    with pytest.raises(ValueError):
        compare(x, x, logits[1:], changed[1:])
