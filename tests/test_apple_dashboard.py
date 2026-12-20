"""Local data validation and privacy for the comparison dashboard."""

import json
import pytest


def info():
    private = {"private-role": ["b" * 64, "private transcription"]}
    return {
        "model": "moss-tts-nano-onnx",
        "config": {"corpus": "c" * 64, "references": private, "model_manifest": "a" * 64, "options": {}},
    }


def records():
    return [
        dict(
            role="private-role",
            case=f"private-role-{i:03d}-42-000",
            cycle=0,
            ix=i,
            category="英文",
            text=f"{i} </script> Hi.",
            seed=42,
            chars=3,
            substitutions=0,
            deletions=1,
            insertions=0,
            ordinal=i,
            sha256=f"{i:064x}",
            cer=1 / 3,
            first_ms=80.0,
            elapsed_s=1.2,
            audio_s=1.6,
        )
        for i in range(3)
    ]


def test_casebook_matches_conditions_and_drops_private_configuration(tmp_path):
    from tools.apple_eval.dashboard import build

    folder = tmp_path / "reports"
    folder.mkdir()
    for k in ("reference", "optimized"):
        (folder / (k + "-report.json")).write_text(json.dumps(info()))
        (folder / (k + "-records.json")).write_text(json.dumps(records()))
    spec = [dict(id="moss", title="MOSS", left="reference", right="optimized", names=["初始", "新的"])]
    out = tmp_path / "local"
    build(tmp_path, spec, out)
    page = (out / "index.html").read_text()
    assert "private transcription" not in page and str(tmp_path) not in page
    assert "private-role" not in page and "0 </script>" not in page
    assert len((out / "moss.csv").read_text().splitlines()) == 4
    conf = info()
    conf["config"]["references"] = {}
    (folder / "optimized-report.json").write_text(json.dumps(conf))
    with pytest.raises(ValueError):
        build(tmp_path, spec, out)


@pytest.mark.parametrize("key", ["../other", "https://example.com", r"\unsafe"])
def test_casebook_rejects_invalid_experiment_name(tmp_path, key):
    from tools.apple_eval.dashboard import build

    with pytest.raises(ValueError):
        build(
            tmp_path, [dict(id=key, title="demo", left="x", right="y", names=["a", "b"])], tmp_path / "output"
        )


def test_second_reader_bound_to_wave_and_not_written_into_csv(tmp_path):
    from tools.apple_eval.dashboard import read_session, build
    from tools.apple_eval.cross_asr import REV

    logs = tmp_path / "reports"
    logs.mkdir()
    checks = tmp_path / "alternative"
    checks.mkdir()
    trials = records()
    for item in trials:
        item["transcript"] = "first recognizer"
    (logs / "ref-report.json").write_text(json.dumps(info()))
    (logs / "ref-records.json").write_text(json.dumps(trials))
    extra = {
        item["case"]: dict(
            sha256=item["sha256"],
            chars=item["chars"],
            secondary=2,
            apart=2,
            independent="second recognizer </script>",
        )
        for item in trials
    }
    f = checks / "ref-records.json"
    f.write_text(json.dumps(dict(revision=REV, rows=extra)))
    _, rows, _ = read_session(tmp_path, "ref")
    assert rows[trials[0]["case"]]["second_cer"] == pytest.approx(2 / 3)
    out = tmp_path / "local"
    build(tmp_path, [dict(id="d", title="d", left="ref", right="ref", names=["A", "B"])], out)
    page = (out / "index.html").read_text()
    assert "first recognizer" in page and "second recognizer" in page
    assert "second recognizer </script>" not in page
    assert "recognizer" not in (out / "d.csv").read_text()
    extra[trials[0]["case"]]["sha256"] = "different"
    f.write_text(json.dumps(dict(revision=REV, rows=extra)))
    with pytest.raises(ValueError):
        read_session(tmp_path, "ref")
