"""A local recognition review must keep both readings and their matching source."""

import wave

import pytest

from tools.apple_eval.generate import digest, write
from tools.apple_eval.report import read


def corpus(tmp_path, short=False):
    folder = tmp_path / ("asr-short-zh" if short else "asr-librispeech")
    folder.mkdir()
    path = folder / "private.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(b"\xf0\x10" * 16000)
    sha = digest(path)
    truth = "等着" if short else "It's an answer"
    write(path.with_suffix(".json"), dict(text=truth, role="private", audio_s=1.0, sha256=sha))
    file = tmp_path / "run.json"
    old = dict(text="等" if short else "Its an answer", elapsed_ms=120)
    new = dict(text=truth, elapsed_ms=70)
    if short:
        row = dict(
            case="complete",
            corpus=folder.name,
            sha256=sha,
            truth=truth,
            samples=16_000,
            measurements=dict(fixed=old, runtime=new),
        )
        write(file, dict(language="Chinese", rows=[row, dict(case="zero", corpus="no-speech", sha256=None)]))
    else:
        row = dict(sha256=sha, speaker="private", seconds=1.0, original=old, native=new)
        write(file, dict(runtime=True, language=None, rows=[row]))
    return file, folder


@pytest.mark.parametrize("short", (True, False))
def test_review_binds_complete_readings_and_removes_source_identifiers(tmp_path, short):
    from tools.apple_eval.asr_review import build

    file, folder = corpus(tmp_path, short)
    out = tmp_path / "view"
    view = build([(file, folder)], out)
    assert len(view) == 1
    panel = view[0]
    assert panel["metric"] == ("CER" if short else "WER")
    assert panel["quality"]["units"] == (2 if short else 3)
    assert panel["quality"]["better"] == 1
    assert panel["rows"][0]["changes"] == ([[0, 1, 0], [0, 0, 0]] if short else [[1, 0, 0], [0, 0, 0]])
    assert panel["rows"][0]["delay"] == [120, 70]
    assert len(list(out.glob("audio/*.wav"))) == 1
    assert digest(next(out.glob("audio/*.wav"))) == digest(folder / "private.wav")
    assert "private" not in (out / "index.html").read_text()


@pytest.mark.parametrize("failure", ("wrong-speech", "duplicate", "unpaired", "timing", "prompt"))
def test_review_refuses_changed_or_incomplete_inputs(tmp_path, failure):
    from tools.apple_eval.asr_review import build

    file, folder = corpus(tmp_path)
    data = read(file)
    if failure == "wrong-speech":
        (folder / "private.wav").write_bytes(b"changed")
    if failure == "duplicate":
        data["rows"] *= 2
    if failure == "unpaired":
        data["rows"] = []
    if failure == "timing":
        data["rows"][0]["native"]["elapsed_ms"] = -1
    if failure == "prompt":
        data["language"] = "Chinese"
    write(file, data)
    with pytest.raises(ValueError):
        build([(file, folder)], tmp_path / "out")
    assert not (tmp_path / "out/index.html").exists()


def test_review_transcripts_cannot_close_the_json_element(tmp_path):
    from tools.apple_eval.asr_review import build

    file, folder = corpus(tmp_path)
    data = read(file)
    data["rows"][0]["native"]["text"] = "</script><img src=x onerror=alert()>"
    write(file, data)
    build([(file, folder)], tmp_path / "out")
    html = (tmp_path / "out/index.html").read_text()
    assert "</script><img" not in html
    assert "__READINGS__" not in html
