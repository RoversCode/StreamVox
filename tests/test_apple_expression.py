"""Control tags and acoustic response are distinct from the transcript."""

import pytest

from tools.apple_eval.expression import conditions, apply, contrast


def test_controls_do_not_change_asr_target_or_custom_sampling():
    cases = conditions()
    assert len(cases) == 8 and all(len(item) == 2 for item in cases)
    for category, text in cases:
        assert "[" not in text
        raw = {"temperature": 0.82}
        s, opts = apply("s2-pro-4b-gguf", category, text, raw)
        assert s.endswith(text) and s.startswith("[") and opts == raw
        y, opts = apply("breeze-tts-2-gguf", category, text, raw)
        assert y == text and opts["cfg_scale"] == 2 and opts["instruction"] and opts["temperature"] == 0.82
        z, opts = apply("voxcpm2-gguf", category, text, raw)
        assert z == text and opts["mode"] == 1 and opts["control_text"]
        assert raw == {"temperature": 0.82}
    for model in ("qwen3-tts-clone-1.7b-gguf", "moss-tts-nano-onnx"):
        with pytest.raises(ValueError):
            apply(model, *cases[0], {})
    with pytest.raises(ValueError):
        apply("breeze-tts-2-gguf", *cases[0], {"cfg_scale": 1.0})


def test_condition_contrasts_pair_by_speaker_seed_and_same_sentence():
    rows = []
    for role in ("one", "two"):
        for seed in (4, 9):
            for ix, (category, text) in enumerate(conditions()):
                rows.append(
                    dict(
                        ix=ix,
                        category=category,
                        text=text,
                        role=role,
                        seed=seed,
                        cycle=0,
                        f0_median=120 * 2 ** ((ix % 4) / 12),
                        rms_dbfs=-20.0 + ix % 4,
                    )
                )
    x = contrast(rows, rows[::-1])
    assert x["n"] == len(rows)
    for target in x["changes"].values():
        assert target["pitch_st"]["reference"]["n"] == 8
        assert target["pitch_st"]["difference"]["max"] == 0
        assert target["rms_dbfs"]["reference"]["mean"] == pytest.approx(target["pitch_st"]["reference"]["mean"])
    with pytest.raises(ValueError):
        contrast(rows, rows[:-1])
