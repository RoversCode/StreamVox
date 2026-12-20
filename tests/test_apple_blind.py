import hashlib
import json
import wave

import pytest


def _fixture(tmp_path):
    ref = tmp_path / "role.wav"
    with wave.open(str(ref), "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", ""))
        writer.writeframes(bytes(1024))
    sha = hashlib.sha256(ref.read_bytes()).hexdigest()
    voices = [{"id": "p", "reference": str(ref), "prompt": "你好", "sha256": sha}]
    for name in ("original", "optimized"):
        root = tmp_path / name
        root.mkdir()
        (root / "settings.json").write_text(
            json.dumps({"references": {"p": [sha, "你好"]}, "corpus": "fake", "options": {}})
        )
        for ix in range(3):
            (root / f"p-{ix:03}-42-000.wav").write_bytes(ref.read_bytes())
            row = dict(
                role="p",
                ix=ix,
                seed=42,
                cycle=0,
                text="你好</script>👂",
                category="中文",
                sha256=sha,
                audio_s=2.5,
            )
            (root / f"p-{ix:03}-42-000.json").write_text(json.dumps(row))
    return voices, [
        dict(id="compare", title="测试", left="original", right="optimized", names=["全精度", "优化"])
    ]


def test_offline_blind_pairs_keep_identity_hidden_and_escape_text(tmp_path):
    from tools.apple_eval.blind import build

    voices, spec = _fixture(tmp_path)
    out = tmp_path / "out"
    result = build(tmp_path, voices, spec, out, seed=42)
    assert len(result["pairs"]) == 3
    page = (out / "index.html").read_text()
    assert "你好</script>" not in page
    assert str(tmp_path) not in page
    for pair in result["pairs"]:
        assert pair["x"] in (0, 1)
        for path in [*pair["files"], pair["ref"]]:
            assert (out / path).is_file()
            assert "optimized" not in path and "original" not in path


def test_blind_refuses_mismatched_reference(tmp_path):
    from tools.apple_eval.blind import build

    voices, spec = _fixture(tmp_path)
    voices[0]["sha256"] = "0" * 64
    with pytest.raises(ValueError):
        build(tmp_path, voices, spec, tmp_path / "out", seed=42)


def test_multi_turn_comparison_keeps_each_side_fixed_and_preserves_pcm(tmp_path):
    from tools.apple_eval.blind import build

    voices, spec = _fixture(tmp_path)
    out = tmp_path / "out"
    spec[0]["sequences"] = [[2, 0, 1]]
    for n, name in enumerate(("original", "optimized")):
        for i in range(3):
            p = tmp_path / name / f"p-{i:03}-42-000.wav"
            with wave.open(str(p), "wb") as f:
                f.setparams((1, 2, 16000, 0, "NONE", ""))
                f.writeframes(bytes([n * 10 + i + 1, 0]) * 13)
            info = json.loads(p.with_suffix(".json").read_bytes())
            info["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
            p.with_suffix(".json").write_text(json.dumps(info))
    result = build(tmp_path, voices, spec, out, seed=42)
    assert len(result["pairs"]) == 1
    row = result["pairs"][0]
    assert row["turns"] == 3
    for n in (0, 1):
        p = out / row["files"][n ^ row["swap"]]
        with wave.open(str(p), "rb") as f:
            pcm = f.readframes(f.getnframes())
            assert f.getframerate() == 16000
        assert pcm == bytes(5600 * 2).join(bytes([n * 10 + i + 1, 0]) * 13 for i in (2, 0, 1))


def test_sequence_never_silently_skips_missing_parts(tmp_path):
    from tools.apple_eval.blind import build

    voices, spec = _fixture(tmp_path)
    spec[0]["sequences"] = [[0, 5]]
    with pytest.raises(ValueError):
        build(tmp_path, voices, spec, tmp_path / "out", seed=42)
