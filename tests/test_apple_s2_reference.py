import numpy as np
import pytest

from tools.apple_eval import s2_reference as comparison


def save(path, n=3, positions=(1, 2), bad_code=0):
    ids = np.tile(np.arange(10), (2, 1))
    ids[0, 0] = bad_code
    np.savez(
        path,
        inputs=np.ones((n, 4), dtype=np.float32),
        positions=positions,
        condition=np.full((2, 4), -1, dtype=np.float32),
        codes=ids,
    )


def test_upstream_replay_does_not_score_padding_or_calibration_speakers(tmp_path):
    save(tmp_path / "SSB0784-003.npz", bad_code=-5)
    save(tmp_path / "voiceA-000.npz")
    save(tmp_path / "voiceB-000.npz", 5, (2, 4))
    files = comparison.held_out(tmp_path)
    assert len(files) == 2
    x, targets = comparison.batch(files)
    assert x.shape == (2, 5, 4)
    assert (x[0, 3:] == 0).all()
    assert targets.tolist() == [1, 2, 7, 9]


def test_fast_replay_scores_the_nine_residual_codebooks_in_order(tmp_path):
    save(tmp_path / "actor-003.npz")
    embeddings = np.arange(40, dtype=np.float32).reshape(10, 4)
    x, targets = comparison.batch(comparison.held_out(tmp_path), embeddings)
    assert x.shape == (2, 10, 4)
    assert np.all(x[:, 0] == -1)
    np.testing.assert_array_equal(x[0, 1:], embeddings[:-1])
    assert targets.tolist() == [*range(1, 10), *range(11, 20)]


def test_replay_rejects_empty_leaked_or_out_of_range_traces(tmp_path):
    save(tmp_path / "SSB1055-002.npz")
    with pytest.raises(ValueError, match="held-out"):
        comparison.held_out(tmp_path)
    save(tmp_path / "actor-001.npz", positions=(0, 3), bad_code=-1)
    with pytest.raises(ValueError, match="position"):
        comparison.batch(comparison.held_out(tmp_path))
    save(tmp_path / "actor-001.npz", bad_code=-1)
    with pytest.raises(ValueError, match="code"):
        comparison.batch(comparison.held_out(tmp_path), np.zeros((10, 4), dtype="f"))


def test_probe_reports_the_worst_and_the_count_at_risk():
    target = np.array([[1.0, 0.0], [0.0, 2.0]])
    report = comparison.compare(target, target[::-1], scores=True)
    assert report["kl"]["n"] == 2
    assert report["kl"]["max"] > report["kl"]["mean"] > 0
    assert report["argmax_flip"]["mean"] == 1.0
    assert comparison.compare(target, target, scores=True)["kl"]["max"] == 0


def test_permuting_batch_order_never_changes_the_position_being_compared():
    x = np.arange(4 * 5 * 3).reshape(4, 5, 3)
    idx = np.asarray([1, 4, 11, 18])
    before = x.reshape(-1, 3)[idx]
    assert comparison.place(x, idx, 0)[0] is x
    for shift in [-3, 1, 2, 4, 7]:
        data, indices = comparison.place(x, idx, shift)
        np.testing.assert_array_equal(data.reshape(-1, 3)[indices], before)
        np.testing.assert_array_equal(data[shift % len(x)], x[0])


def test_rotation_check_requires_the_same_reference_and_distinct_positions(tmp_path):
    import json

    def snapshot(name, shift, amount):
        root = tmp_path / name
        root.mkdir()
        stages = {}
        for stage in comparison.STAGES:
            path = root / (stage + ".npz")
            inputs = np.arange(8, dtype=float).reshape(2, 2, 2)
            positions = np.array([1, 3])
            x = inputs.reshape(-1, 2)[positions].copy()
            x[0, 0] += amount
            np.savez(path, inputs=inputs, positions=positions, layer_0=x, normalized=x, logits=x)
            stages[stage] = dict(
                blocks=1,
                positions=2,
                shape=list(inputs.shape),
                logits=list(x.shape),
                sha256=comparison.digest(path),
            )
        data = dict(
            torch="2.7.0",
            backend="mps",
            precision="bfloat16",
            module_sha256=comparison.MODULE_SHA,
            commit=comparison.COMMIT,
            traces_sha256="x",
            weights={},
            trace_count=2,
            batch_shift=shift,
            stages=stages,
        )
        (root / "teacher.json").write_text(json.dumps(data))
        return root

    original = snapshot("original", 0, 0)
    moved = snapshot("moved", 1, 2)
    result = comparison.order_effect(original, moved)
    metrics = result["stages"]["s2_fast"]
    assert metrics["logits"]["above_tenth"] == 1
    assert metrics["layer_0"]["relative_l2"]["n"] == 2
    assert metrics["normalized"]["exact"] == 1
    assert metrics["logits"]["kl"]["mean"] > 0
    with pytest.raises(ValueError, match="shift"):
        comparison.order_effect(original, snapshot("unchanged", 2, 0))
    padded = snapshot("padded", 0, 0)
    file = padded / "teacher.json"
    meta = json.loads(file.read_bytes())
    meta["row_alignment"] = 128
    for layer in meta["stages"].values():
        layer["execution_shape"] = [2, 64, 2]
    file.write_text(json.dumps(meta))
    padding = comparison.padding_effect(original, padded)
    assert padding["alignments"] == [1, 128]
    assert padding["stages"]["s2_slow"]["logits"]["exact"] == 2
    with pytest.raises(ValueError, match="alignment"):
        comparison.order_effect(original, padded)
    with pytest.raises(ValueError, match="shift"):
        comparison.padding_effect(moved, padded)
    meta["stages"]["s2_fast"]["execution_shape"] = [2, 66, 2]
    file.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="execution"):
        comparison.padding_effect(original, padded)
    with pytest.raises(ValueError, match="cache"):
        (moved / "s2_fast.npz").write_bytes(b"incomplete")
        comparison.order_effect(original, moved)


@pytest.mark.parametrize("size,width,expected", [(24, 275, 288), (144, 10, 16), (16, 24, 24), (1, 5, 128)])
def test_right_zero_padding_preserves_original_ids_and_causal_order(size, width, expected):
    x = np.arange(size * width * 2).reshape(size, width, 2)
    pos = np.array([0, width - 1, x.shape[0] * width - 1], dtype=np.int32)
    padded, ids = comparison.align_tokens(x, pos, 128)
    assert padded.shape == (size, expected, 2)
    assert (padded[:, width:] == 0).all()
    np.testing.assert_array_equal(padded[:, :width], x)
    ordered, selected = comparison.place(padded, ids, 11)
    np.testing.assert_array_equal(ordered.reshape(-1, 2)[selected], x.reshape(-1, 2)[pos])
    assert comparison.align_tokens(x, pos, 1)[0] is x
    with pytest.raises(ValueError):
        comparison.align_tokens(x, pos, 0)
