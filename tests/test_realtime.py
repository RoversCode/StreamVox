"""Measure what reaches the playback queue, with no clocks or devices required by the tests."""

from dataclasses import replace

import pytest


def test_playout_uses_the_actual_release_not_a_raw_packet_or_a_final_marker():
    from streamvox.realtime import PlaybackMeter

    meter = PlaybackMeter()
    assert meter.finish() is None
    meter.push(elapsed_ms=180, audio_ms=120, leading_ms=40)
    meter.push(elapsed_ms=180, audio_ms=100)
    meter.push(elapsed_ms=455, audio_ms=100)
    meter.push(elapsed_ms=610, audio_ms=100)
    meter.push(elapsed_ms=990, audio_ms=0)
    trial = meter.finish()
    assert trial.onset_ms == 220
    assert trial.elapsed_ms == 610
    assert trial.audio_ms == 420
    assert trial.gap_ms == 110


def test_evaluate_by_total_audio_and_continuity_with_onset_reported_separately():
    from streamvox.realtime import TurnTiming, assess_realtime

    good = TurnTiming(audio_ms=4000, elapsed_ms=2000, onset_ms=180, gap_ms=0)
    short = TurnTiming(audio_ms=200, elapsed_ms=300, onset_ms=252, gap_ms=0)
    gap = replace(good, gap_ms=81)
    report = assess_realtime([short, good])
    assert report.rtf == pytest.approx(2300 / 4200)
    assert report.samples == 2 and report.onset_ms == 216 and report.supported
    assert not assess_realtime([replace(good, elapsed_ms=4000)]).supported
    for onset in (0, 499, 500, 501, 1500, 5000):
        fast = assess_realtime([replace(good, onset_ms=onset)])
        assert fast.supported and fast.onset_ms == onset
    assert not assess_realtime([replace(good, elapsed_ms=4001, onset_ms=20)]).supported
    assert not assess_realtime([replace(gap, onset_ms=20)]).supported
    assert not assess_realtime([good] * 18 + [gap]).supported
    assert assess_realtime([good] * 19 + [gap]).supported
    assert assess_realtime([replace(good, gap_ms=80)]).interruptions == 0


def test_invalid_or_partial_timings_cannot_be_used_as_performance_evidence():
    from streamvox.realtime import PlaybackMeter, TurnTiming, assess_realtime

    with pytest.raises(ValueError):
        assess_realtime([])
    for v in (None, -2, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            assess_realtime([TurnTiming(3000, 2000, 200, v)])
    meter = PlaybackMeter()
    meter.push(250, 80)
    with pytest.raises(ValueError):
        meter.push(100, 80)
    with pytest.raises(ValueError):
        meter.push(350, 80, leading_ms=100)
