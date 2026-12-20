"""Sanity checks on synthetic signals and known transcript edits."""

import numpy as np

from tools.apple_eval.metrics import acoustics, edit_counts, normalize, score_transcript, silence_intervals


def test_edits_preserve_insertions_deletions_and_replacements():
    assert normalize(" Hello，ＳＤＫ。") == "hellosdk"
    assert edit_counts("甲乙丙", "甲丙丁") == (2, 0, 0) or edit_counts("甲乙丙", "甲丙丁") == (0, 1, 1)
    assert edit_counts("一二三", "一错三") == (1, 0, 0)
    assert edit_counts("一二三", "一三") == (0, 1, 0)
    assert edit_counts("一二", "一二三四") == (0, 0, 2)
    out = score_transcript("明天见。", "明天见，明天见，明天见。")
    assert out["cer"] == 2.0 and out["insertions"] == 6 and out["repeated"]
    assert not score_transcript("好好学习", "好好学习")["repeated"]


def test_pause_excludes_leading_and_trailing_quiet():
    result = silence_intervals(np.array([0] * 30 + [1] * 30 + [0] * 20 + [1] * 21 + [0] * 80))
    assert result == (300, 800, [200])
    assert silence_intervals(np.zeros(20)) == (200, 0, [])


def test_acoustics_signal_levels_and_bands_are_finite():
    t = np.arange(32000) / 16000
    sine = np.sin(2 * np.pi * t * 200).astype(np.float32) * 0.7
    row = acoustics(sine, 16000)
    assert -7 < row["rms_dbfs"] < -5
    assert row["high_band_ratio"] < 1e-4
    assert not row["pause_ms"]
    assert acoustics(np.zeros_like(sine), 16000)["lead_ms"] > 1900


def test_pairing_enforces_reference_and_trajectory_match():
    from tools.apple_eval.report import compare, summary

    rows = [
        dict(
            case=f"v-{i}",
            ix=i,
            role="v",
            session=1,
            ordinal=i,
            seed=4,
            audio_s=1.0,
            cer=0.0,
            chars=3,
            substitutions=0,
            deletions=0,
            insertions=0,
            first_ms=10.0,
            elapsed_s=0.2,
            rtf=0.2,
            score=0.5,
            sha256=str(i),
            speaker=0.8,
        )
        for i in range(4)
    ]
    paired = compare(rows, [{**r, "speaker": 0.6, "sha256": "test"} for r in rows])
    assert paired["n"] == 4 and paired["pcm_identical"] == 0
    assert abs(paired["changes"]["speaker"]["mean"] + 0.2) < 0.00001
    assert summary(rows)["first_ms"]["n"] == 3
    assert abs(summary(rows)["rtf_total"] - 0.2) < 0.0001


def test_utterance_level_bootstrap_treats_seeds_as_repeated_measures():
    from tools.apple_eval.report import summarize_delta

    result = summarize_delta([("a", 0.1), ("a", 0.1), ("b", 0.3), ("b", 0.3)])
    assert result["clusters"] == 2
    assert np.isclose(result["mean"], 0.2)
    assert result["ci95"][0] <= 0.1 and result["ci95"][1] >= 0.3


def test_role_similarity_and_duration_outliers_use_same_set_on_both_sides(tmp_path):
    from tools.apple_eval.report import Store

    store = Store(tmp_path)
    store.voices = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0]), "x": np.array([-1.0, 0.0])}
    store.curves = {k: np.array([]) for k in store.voices}

    def row(k, i):
        return dict(
            case=k,
            ordinal=1,
            role="one",
            ix=i,
            cycle=0,
            seed=5,
            sha256=k,
            first_ms=25,
            audio_s=1.0,
            elapsed_s=0.3,
            role_similarity=-0.7,
            duration_outlier=True,
            speaker=0.75,
        )

    src = [row("a", 0), row("b", 1), row("x", 2)]
    pair = [dict(row("a", 0), role_similarity=0.2), dict(row("b", 1), role_similarity=0.2)]
    result = store.comparison(src, pair)
    assert result["paired_baseline"]["role_similarity"]["mean"] == 0
    assert result["paired_candidate"]["duration_outlier"]["mean"] == 0
    assert src[0]["role_similarity"] == -0.7
