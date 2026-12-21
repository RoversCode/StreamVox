"""Optional control-token policy. Never trim audio or change any acoustic-code draw."""

from __future__ import annotations

from collections import deque
import math


class EndGuard:
    """Per-segment evidence for stopping at an acoustic frame boundary.

    The model can assign meaningful end probability across several frames
    without sampling an end. After this peak subsides, repeated non-speech
    or extra words can follow. Conversely an isolated extreme uniform can
    select EOS with almost no supporting evidence. Both interventions change
    the stop distribution and should be measured on the actual speaker.
    """

    def __init__(self):
        self._window = deque(maxlen=6)
        self._hazard = 0.0

    def observe(self, margin: float, sampled: bool) -> bool:
        """Return whether to stop, given the temperature-adjusted EOS logit margin and raw draw."""
        if not math.isfinite(margin):
            raise ValueError("Invalid MOSS end-token margin")
        m = max(-80.0, min(80.0, margin))
        chance = 1.0 / (1.0 + math.exp(-m))
        self._window.append(chance)
        self._hazard += math.log1p(math.exp(m))
        if sampled:
            # Never suppress an end which follows meaningful evidence.
            return not (chance < 0.01 and self._hazard < 0.1)
        # Six 80 ms frames. Require both a concentrated peak and at least
        # 80% cumulative probability, then wait for the falling edge.
        return chance < 0.1 and max(self._window) >= 0.33 and math.prod(1 - p for p in self._window) <= 0.2
