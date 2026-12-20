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
