import numpy as np
import pytest


def test_reference_uses_the_same_number_of_draws_regardless_of_batch_order():
    from tools.apple_eval.moss_batch import draws, select

    u = draws([(42, 0), (1387, 2 * 17 + 1), (42, 0)], 3)
    assert u.shape == (51, 3)
    np.testing.assert_array_equal(u[:, 0], np.random.default_rng(42).random(51).astype("f"))
    np.testing.assert_array_equal(u[:, 1], np.random.default_rng(1387).random(86).astype("f")[35:])
    np.testing.assert_array_equal(u[:, 0], u[:, 2])
    probs = np.array([[0.4, 0.0, 0.6], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]], "f")
    np.testing.assert_array_equal(select(probs, np.array([0.15, 0.99999, 0.5])), [2, 1, 1])
    with pytest.raises(ValueError):
        select(probs * 0, u[0])


def test_offline_metrics_do_not_report_fictitious_packet_latency_or_batch_rtf():
    from tools.apple_eval.report import summary

    out = summary([dict(ordinal=0, offline=True, audio_s=4.0)])
    assert not out["first_calls"] and "rtf_total" not in out and "first_ms" not in out


def test_alignment_finds_earliest_different_code_and_preserves_length_mismatches():
    from tools.apple_eval.moss_alignment import divergence, fingerprint, compare

    rows = np.arange(6 * 17).reshape(1, 6, 17)
    stamp = fingerprint(rows)
    assert stamp == fingerprint(rows[0].astype("i"))
    with pytest.raises(ValueError):
        fingerprint(rows[:, :, :-1])
    a = np.arange(48).reshape(3, 16)
    b = a.copy()
    b[1, 7] = 0
    assert divergence(a, a) == dict(exact=True, prefix=48, frame=None, book=None)
    assert divergence(a, b) == dict(exact=False, prefix=23, frame=1, book=7)
    assert divergence(a, a[:-1]) == dict(exact=False, prefix=32, frame=2, book=None)
    with pytest.raises(ValueError):
        divergence(a, b[:, :-1])
    ua = dict(inputs=[stamp], codes=a, reference=a[:2])
    ub = dict(inputs=[stamp], codes=b, reference=a[:2])
    row = compare(ua, ub)
    assert row["inputs"] and row["reference"] and row["frame"] == 1
    ub["inputs"] = [stamp, stamp]
    assert not compare(ua, ub)["inputs"]


def test_eos_uses_descending_candidate_order_and_keeps_acoustic_rng_untouched():
    from tools.apple_eval.moss_endings import Control

    stop = Control("observe", 0)
    assert not stop.step(-2.0, 0.64)[0]
    assert stop.step(-2.0, 0.9)[0]
    assert not stop.step(2.0, 0.9)[0]
    assert stop.step(2.0, 0.85)[0]
    assert Control("offset", 0.75).step(2.0, 0.26)[1] == pytest.approx(0.01)
    assert Control("guard", 0).step(-6, 0.999)[1] == 0
    assert Control("guard", 0).step(-3, 0.999)[1] == 0.999
    with pytest.raises(ValueError):
        Control("invalid", 0)
    with pytest.raises(ValueError):
        stop.step(float("nan"), 0.5)


def test_survival_replay_stops_follow_the_original_distribution():
    from tools.apple_eval.moss_endings import Control

    counts = np.zeros(4)
    for u in (np.arange(4000) + 0.5) / 4000:
        control = Control("survival-mixed", 0.081)
        for i, g in enumerate([np.log(0.2 / 0.8), 0.0, np.log(0.75 / 0.25)]):
            end, induced = control.step(g, u)
            assert end == (induced < 0.75 if g > 0 else induced >= 1 - 1 / (1 + np.exp(-g)))
            if end:
                counts[i] += 1
                break
        else:
            counts[3] += 1
    np.testing.assert_allclose(counts / 4000, [0.2, 0.4, 0.3, 0.1], atol=0.0005)
