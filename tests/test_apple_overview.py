"""Local report navigator exposes aggregate data only and cannot link outside its root."""

import json

import pytest


def fake(cache):
    from tools.apple_eval.report import session_digest

    def put(sub, name, data):
        metadata = {"voice-1-2-3.json": "0" * 64, "settings.json": "1" * 64}
        if sub == "playout":
            data["inputs"] = metadata
        else:
            data["input_sha256"] = session_digest(metadata)
        path = cache / sub / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data))

    put(
        "reports",
        "run-report.json",
        dict(
            model="m",
            config=dict(model_manifest="f" * 64, references={"personal": "private prompt"}),
            overall=dict(
                n=3,
                failed=0,
                speaker={"mean": 0.65},
                utmos={"mean": 3.2},
                micro_cer=0.01,
                spoken_micro_cer=0.01,
            ),
        ),
    )
    put(
        "resources",
        "run.json",
        dict(
            model="m",
            n=3,
            errors=0,
            load_s={"p50": 2},
            first_ms={"p50": 220},
            rtf_total=0.5,
            hot=dict(first_ms={"n": 2, "p50": 99, "p95": 112, "p99": 117}),
            peak={"mlx_peak_mib": 1200, "peak_mib": 1250},
            power=None,
        ),
    )
    put(
        "playout",
        "run.json",
        dict(model="m", n=3, summary={"start": [130, 180, 190, 200], "remaining_late_80": 1}),
    )
    return dict(
        device="M5",
        experiments=[dict(name="a</script>", note="local", run="run", listen="trial", report=None, model="m")],
    )


def test_only_validated_aggregates_and_known_pages_are_exported(tmp_path):
    from tools.apple_eval.overview import build

    spec = fake(tmp_path)
    out = tmp_path / "site"
    with pytest.raises(ValueError):
        build(tmp_path, spec, out)
    (out / "trial").mkdir(parents=True)
    (out / "trial" / "index.html").write_text("local")
    build(tmp_path, spec, out)
    page = (out / "index.html").read_text()
    assert "private prompt" not in page and "a</script>" not in page
    assert "personal" not in page and "trial/index.html" in page
    assert (out / "measurements.csv").is_file()
    for bad in [dict(listen="../unsafe"), dict(model="other"), dict(run="/abs")]:
        with pytest.raises(ValueError):
            build(tmp_path, dict(spec, experiments=[dict(spec["experiments"][0], **bad)]), out)
    assert (out / "index.html").read_text() == page


def test_inconsistent_model_or_counts_cannot_replace_a_valid_report(tmp_path):
    from tools.apple_eval.overview import build

    spec = fake(tmp_path)
    spec["experiments"][0].pop("listen")
    path = tmp_path / "playout" / "run.json"
    original = json.loads(path.read_bytes())
    for bad in [dict(n=4), dict(model="different"), dict(inputs={"changed.json": "2" * 64})]:
        path.write_text(json.dumps(dict(original, **bad)))
        with pytest.raises(ValueError):
            build(tmp_path, spec, tmp_path / "site")


def test_fingerprint_covers_record_timing_launch_and_settings(tmp_path):
    from tools.apple_eval.report import fingerprint

    original = fingerprint(tmp_path)
    for name in ("voice-0-1-0.json", "run-111.json", "settings.json"):
        path = tmp_path / name
        path.write_text("{}")
        updated = fingerprint(tmp_path)
        assert updated != original
        path.write_text('{"n":2}')
        assert fingerprint(tmp_path) != updated
        original = fingerprint(tmp_path)
    (tmp_path / "notes.json").write_text("no benchmark output")
    assert fingerprint(tmp_path) == original
