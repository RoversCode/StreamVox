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
