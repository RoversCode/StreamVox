"""Separate cross-speaker effects from seed changes. Do not disclose voice data in aggregate summaries."""

import json

import pytest


def sample():
    rows = []
    for user in ("voice-private-a", "voice-private-b", "voice-private-c"):
        for ix, length in enumerate((4, 8, 12)):
            for seed in (42, 1387):
                rows.append(
                    dict(
                        case=f"{user}-{ix}-{seed}",
                        role=user,
                        ix=ix,
                        text="local phrase",
                        seed=seed,
                        cycle=0,
                        speaker=0.71 if seed == 42 else 0.76,
                        cer=1 / length,
                        chars=length,
                        substitutions=1,
                        deletions=0,
                        insertions=0,
                        spoken_chars=length,
                        spoken_edits=1,
                        utmos=2.72,
                        audio_s=2.5,
                        rate=1.5,
                    )
                )
    return rows


def test_crossed_uncertainty_preserves_seed_pairs_and_ratio_of_sums():
    from tools.apple_eval.evidence import crossed

    a = sample()
    b = [dict(r, speaker=r["speaker"] + 0.025, substitutions=0) for r in a]
    results = crossed(a, b)
    assert results == crossed(baseline=list(reversed(a)), candidate=b)
    assert results["n"] == 18
    assert results["grid"] == dict(speakers=3, texts=3, seeds=2, cycles=1)
    assert results["micro_cer"]["delta"] == pytest.approx(-3 / 24)
    assert results["speaker"]["ci95"] == pytest.approx([0.025, 0.025])
    assert results["speaker"]["within_reference_seeds"]["mean"] == pytest.approx(0.05)
    assert "voice-private" not in json.dumps(results)
    assert "local phrase" not in json.dumps(results)


def test_unmatched_trials_are_not_silently_discarded():
    from tools.apple_eval.evidence import crossed

    a = sample()
    for b in [a[:-1], a + a[:1], [dict(a[0], text="changed")] + a[1:], [dict(a[0], error="failed")] + a[1:]]:
        with pytest.raises(ValueError):
            crossed(a, b)
    with pytest.raises(ValueError):
        crossed(a[:-1], a[:-1])


def test_moss_policy_only_varies_the_declared_control_on_the_same_checkpoint():
    from tools.apple_eval.evidence import validate_policy

    model = "moss-tts-nano-onnx"
    a = dict(model_manifest="same", options={"max_length": 80})
    b = dict(a, options=dict(a["options"], end_guard=True))
    assert validate_policy(model, [a, a], None) == {}
    assert validate_policy(model, [a, b], "end_guard") == {
        "control": "end_guard",
        "reference": None,
        "candidate": True,
    }
    assert validate_policy(model, [a, dict(a, options={"max_length": 50})], "max_length")["candidate"] == 50
    invalid = [
        (model, [a, b], None),
        (model, [a, a], "end_guard"),
        ("breeze-tts-2-gguf", [a, b], "end_guard"),
        (model, [a, b], "max_length"),
        (model, [a, dict(b, model_manifest="different")], "end_guard"),
        (model, [a, dict(b, options=dict(b["options"], audio_top_k=5))], "end_guard"),
        (model, [a, dict(b, reference_filter="alternate")], "end_guard"),
    ]
    for choice, configs, control in invalid:
        with pytest.raises(ValueError):
            validate_policy(choice, configs, control)


def test_crossed_word_rates_bind_transcripts_and_separate_prompt_and_holdout():
    from tools.apple_eval.language import paired_languages
    from tools.apple_eval.cross_asr import REV, inspect

    records = []
    first, second = {}, {}
    refs = {"a": ["", "I have a question."], "b": ["", "我有一个问题。"]}
    for role in refs:
        for j, text in enumerate(["A short test.", "Another short test here.", "在这里。"]):
            for seed in (17, 2026):
                case = f"{role}-{j}-{seed}"
                records.append(
                    dict(
                        case=case,
                        role=role,
                        text=text,
                        cycle=0,
                        ix=j,
                        seed=seed,
                        sha256=case,
                        category="英文复核" if j == 0 else "英文",
                    )
                )
                first[case] = dict(sha256=case, **inspect(text, text, text))
                changed = "A test." if not j and seed == 17 else text
                second[case] = dict(sha256=case, **inspect(text, changed, changed))
    a, b = [dict(rows=z, revision=REV) for z in (first, second)]
    results = paired_languages(records, records, a, b, refs)
    assert results["all"]["primary_wer"]["candidate"] == pytest.approx(2 / 28)
    assert results["new_texts"]["secondary_wer"]["delta"] == 0
    assert results["new_texts"]["n"] == 4
    assert results["en_prompt"]["n"] == results["zh_prompt"]["n"] == 4
    assert results["all"]["primary_wer"]["worse"] == 2
    assert results["all"]["primary_wer"]["words"] == 28
    assert "Another" not in json.dumps(results)
    first[case]["sha256"] = "changed"
    with pytest.raises(ValueError):
        paired_languages(records, records, a, b, refs)


def test_language_constrained_pass_keeps_automatic_results_separate(tmp_path):
    from tools.apple_eval.cross_asr import REV, inspect
    from tools.apple_eval.language import force_reader
    from tools.apple_eval.generate import write

    sentence = "Wait here for me."
    sha = "a" * 64
    recordings = [dict(case="one", sha256=sha, text=sentence)]
    scores = dict(revision=REV, rows={"one": dict(sha256=sha, **inspect(sentence, "回来", "Wait for me."))})
    write(tmp_path / "recognizer.json", dict(language="auto", weights={"model.gguf": "b" * 64}))
    with pytest.raises(ValueError):
        force_reader(recordings, scores, tmp_path)
    write(tmp_path / "recognizer.json", dict(language="English", weights={"model.gguf": "b" * 64}))
    write(tmp_path / (sha + ".json"), dict(sha256=sha, text=sentence))
    known = force_reader(recordings, scores, tmp_path)
    assert known["rows"]["one"]["primary_words"] == 0
    assert scores["rows"]["one"]["primary_words"] == 4
    assert known["rows"]["one"]["secondary_words"] == 1
    write(tmp_path / (sha + ".json"), dict(sha256="b" * 64, text=sentence))
    with pytest.raises(ValueError):
        force_reader(recordings, scores, tmp_path)


def test_subset_recomputes_per_voice_metrics_and_binds_each_audio_file(tmp_path):
    import numpy as np
    from tools.apple_eval.evidence import paired_subset, crossed

    folder = tmp_path / "features"
    folder.mkdir()
    for i, v in enumerate([[1, 0], [0, 1], [1, 0]]):
        name = f"{i:064x}"
        np.savez(folder / (name + ".npz"), voice=np.array(v, float), pitch=[], parts=[])
        (folder / (name + ".json")).write_text("{}")
    large = [dict(r, role_similarity=0.75, sha256=f'{r["ix"]:064x}') for r in sample()]
    small = [r for r in large if r["ix"] != 2]
    for x, y in [(large, small), (small, large)]:
        left, right = paired_subset(x, y, tmp_path)
        report = crossed(left, right)
        assert report["n"] == 12
        assert report["role_similarity"]["reference"]["mean"] == 0
        assert report["role_similarity"]["candidate"]["mean"] == 0
    assert all(r["role_similarity"] == 0.75 for r in large)
    broken = [dict(small[0], sha256="f" * 64), *small[1:]]
    for x, y in [
        (large, large),
        (large, small[:-1]),
        (large[:-1], small),
        (large, [dict(r, ix=9) if r["ix"] == 0 else r for r in small]),
        (large, broken),
        (large, [dict(small[0], sha256="../x"), *small[1:]]),
    ]:
        with pytest.raises(ValueError):
            paired_subset(x, y, tmp_path)
