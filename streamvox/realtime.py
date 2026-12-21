"""Estimate conversation readiness from actual delivery times, without keeping audio or changing synthesis."""

from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Iterable


def _milliseconds(value: float) -> bool:
    return isinstance(value, (float, int)) and math.isfinite(value) and value >= 0


@dataclass(frozen=True, slots=True)
class TurnTiming:
    """One complete response or opening segment. All units are milliseconds."""

    audio_ms: float
    elapsed_ms: float
    onset_ms: float
    gap_ms: float


@dataclass(frozen=True, slots=True)
class RealtimeAssessment:
    """Aggregate measurements. A gap is counted once per affected utterance."""

    samples: int
    rtf: float
    onset_ms: float
    interruptions: int

    @property
    def supported(self) -> bool:
        """Meet playback speed, typical audible start and delivery continuity together."""
        return (
            self.samples > 0
            and 0 < self.rtf < 1
            and 0 <= self.onset_ms <= 500
            and 0 <= self.interruptions <= 0.05 * self.samples
        )


def assess_realtime(turns: Iterable[TurnTiming]) -> RealtimeAssessment:
    """Aggregate by total time so a short acknowledgement cannot outweigh a long sentence."""
    audio = elapsed = 0.0
    onsets = []
    gaps = 0
    for item in turns:
        if (
            not all(map(_milliseconds, (item.audio_ms, item.elapsed_ms, item.onset_ms, item.gap_ms)))
            or not item.audio_ms
            or not item.elapsed_ms
        ):
            raise ValueError("Expected complete finite playback timings")
        audio += item.audio_ms
        elapsed += item.elapsed_ms
        onsets.append(item.onset_ms)
        gaps += item.gap_ms > 80
    if not onsets:
        raise ValueError("No measured turns")
    return RealtimeAssessment(len(onsets), elapsed / audio, median(onsets), gaps)


class PlaybackMeter:
    """Observe playable chunks after buffering and any leading silence removal.

    Pass monotonic elapsed time from the start of synthesis at each handoff.
    Exclude cancelled or incomplete turns. No wall clock, audio or text is stored.
    """

    def __init__(self) -> None:
        self._start = self._last = self._onset = self._gap = self._audio = 0.0

    def push(self, elapsed_ms: float, audio_ms: float, *, leading_ms: float = 0.0) -> None:
        if (
            not all(map(_milliseconds, (elapsed_ms, audio_ms, leading_ms)))
            or elapsed_ms < self._last
            or leading_ms > audio_ms
        ):
            raise ValueError("Invalid or out-of-order playout chunk")
        if not audio_ms:
            return
        if not self._audio:
            self._start = elapsed_ms
            self._onset = elapsed_ms + leading_ms
        # Total uncovered time after release, including multiple separate stalls.
        self._gap = max(self._gap, elapsed_ms - self._start - self._audio)
        self._last = elapsed_ms
        self._audio += audio_ms

    def finish(self) -> TurnTiming | None:
        if not self._audio or not self._last:
            return None
        return TurnTiming(self._audio, self._last, self._onset, self._gap)
