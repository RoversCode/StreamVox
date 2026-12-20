import json

import pytest

from tools.apple_eval.mandarin import compare, diagnostic


def panel(cache):
    for name, language in (("asr", "auto"), ("asr-zh", "Chinese")):
        d = cache / name
        d.mkdir()
        (d / "recognizer.json").write_text(json.dumps(dict(weights={"encoder": "abc"}, language=language)))
    d = cache / "reports"
    d.mkdir()
    for model, base in (("raw", True), ("other", False)):
        config = dict(
            options={"temperature": 1},
            references={"role": ["hash", "sample"]},
            model_manifest=model,
            corpus="same",
        )
        (d / f"{model}-report.json").write_text(json.dumps(dict(model="same", config=config)))
        rows = []
        for i, text in enumerate(("你好", "打开 GPU", "Read it", "23")):
            sha = str(i + (0 if base else 4)) * 64
            rows.append(dict(role="role", ix=i, cycle=0, seed=42, text=text, sha256=sha))
            if i >= 2:
                continue
            for folder in ("asr", "asr-zh"):
                answer = text if base or folder == "asr-zh" else "打开 CPU" if i else "听"
                (cache / folder / (sha + ".json")).write_text(json.dumps(dict(sha256=sha, text=answer)))
        (d / f"{model}-records.json").write_text(json.dumps(rows))


def test_mandarin_keeps_both_readers_and_separates_mixed_text(tmp_path):
    panel(tmp_path)
    data = compare(tmp_path, ("raw", "other"))
    all_rows = data["groups"]["all"]
    assert all_rows["n"] == 2
    assert all_rows["automatic"]["reference_edits"] == 0
    assert all_rows["automatic"]["candidate_edits"] == 3
    assert all_rows["chinese"]["candidate_edits"] == 0
    mixed = data["groups"]["mixed"]
    assert mixed["automatic"]["chars"] == 5
    assert mixed["auto_han"]["candidate_edits"] == 0
    assert mixed["auto_latin"]["candidate_edits"] == 1
    assert compare(tmp_path, ("raw", "other"), [1])["groups"]["all"]["n"] == 1
    assert "打开" not in json.dumps(data, ensure_ascii=False)


def test_mandarin_rejects_unmatched_or_wrong_cache(tmp_path):
    panel(tmp_path)
    with pytest.raises(ValueError, match="subset"):
        compare(tmp_path, ("raw", "other"), [2, 7])
    with pytest.raises(ValueError, match="digest"):
        diagnostic({"sha256": "../", "text": "变"}, tmp_path)
    p = tmp_path / "asr-zh" / ("5" * 64 + ".json")
    p.write_text(json.dumps(dict(sha256="7" * 64, text="句子")))
    with pytest.raises(ValueError, match="digest"):
        compare(tmp_path, ("raw", "other"))
    (p.parent / "recognizer.json").write_text(json.dumps(dict(weights={}, language="Chinese")))
    with pytest.raises(ValueError, match="recognizer"):
        compare(tmp_path, ("raw", "other"))
