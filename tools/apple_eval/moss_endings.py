"""Instrument MOSS termination separately from acoustic sampling.

These are diagnostic interventions. They add a synchronization per frame
and must not be used for speed claims. 'guard' and 'bounded' deliberately change stop
probabilities. Offset and survival change the seed-to-speech mapping.
"""

from __future__ import annotations
import hashlib
import math
import sys
from unittest.mock import patch

from . import generate


class Control:
    def __init__(self, mode, rotation):
        if (
            mode not in ("observe", "offset", "guard", "bounded", "survival", "survival-mixed")
            or not 0 <= rotation < 1
        ):
            raise ValueError("Unknown stop control or invalid offset")
        self.mode = mode
        self.rotation = rotation
        self.cumulative = 0.0
        self.threshold = None
        self.window = []

    def step(self, gap, u):
        """Return expected stop and control draw. gap is the temperature-adjusted EOS margin."""
        if not math.isfinite(gap) or not 0 <= u <= 1:
            raise ValueError("Invalid stop decision")
        p = 1 / (1 + math.exp(-min(80, max(-80, gap))))
        self.cumulative += math.log1p(math.exp(min(gap, 80)))
        if self.mode == "offset":
            u = (u + self.rotation) % 1
        stop = u >= 1 - p if gap <= 0 else u < p
        if self.mode == "bounded":
            # A diagnostic on the control distribution only. Keep all original
            # audio draws. Intervene after a missed, concentrated EOS peak,
            # not during its rise or after a single noisy frame.
            self.window = (*self.window[-5:], p)
            if (
                not stop
                and p < 0.1
                and max(self.window) >= 0.33
                and math.prod(1 - prob for prob in self.window) <= 0.20
            ):
                return True, None
        if self.mode in ("guard", "bounded") and stop and p < 0.01 and self.cumulative < 0.1:
            return False, 0.0
        if self.mode.startswith("survival"):
            if self.threshold is None:
                draw = (u + self.rotation) % 1 if self.mode == "survival-mixed" else u
                self.threshold = -math.log1p(-draw) if draw < 1 else math.inf
            # A single uniform determines where cumulative survival crosses
            # 1-u. Reuse none of the acoustic uniforms for this decision.
            stop = self.cumulative > self.threshold
            return stop, 0.0 if (gap > 0) == stop else 0.99999994
        return stop, u


def run(mode):
    from streamvox.backends.apple import moss_native as m

    Control(mode, 0.0)
    begin = m.MossNetwork.begin
    step = m.MossNetwork.generate
    measure = generate.measure
    log = []

    def start(self, request):
        hit = begin(self, request)
        key = hashlib.sha256(request.suffix_rows.tobytes()).digest()
        value = int.from_bytes(key[:8], "little") / 2**64 % 1.0
        self._control = Control(mode, value)
        self._records = []
        log.append(
            dict(rotation=value, token_rows=len(request.suffix_rows), frames=self._records, hit=bool(hit))
        )
        return hit

    @m.mx.compile
    def scores(hidden, local, tail, rows):
        h, _, _ = m.block(hidden, local, 0)
        logits = (m.norm(h, tail) @ rows.T).reshape(-1)
        return logits[1] - logits[0]

    def inspect(self, uniforms, options):
        if not options.do_sample or options.text_temperature <= 0:
            raise ValueError("Use sampled text control")
        gap = float(scores(self.hidden, self.local, self.tail, self.control).item()) / options.text_temperature
        draw = float(uniforms[0])
        stop, changed = self._control.step(gap, draw)
        if changed is None:
            value = None
        else:
            uniforms[0] = changed
            value = step(self, uniforms, options)
        self._records.append([float(round(gap, 6)), draw, int(value is None)])
        if (value is None) != stop:
            p = 1 / (1 + math.exp(-min(80, max(-80, gap))))
            if abs(float(uniforms[0]) - (p if gap > 0 else 1 - p)) > 1.0e-5:
                raise RuntimeError("Control did not reproduce model's stop decision")
        return value

    def measured(engine, voice, text, seed, options, wav):
        log.clear()
        result = measure(engine, voice, text, seed, options, wav)
        if not log:
            raise RuntimeError("Expected an Apple MOSS generation")
        folder = wav.parent / "ending-traces"
        folder.mkdir(exist_ok=True)
        generate.write(
            folder / (wav.stem + ".json"), dict(strategy=mode, wave_sha256=result["sha256"], segments=log)
        )
        return result

    with (
        patch.object(m.MossNetwork, "begin", start),
        patch.object(m.MossNetwork, "generate", inspect),
        patch.object(generate, "measure", measured),
    ):
        generate.main(experiment={"moss_stop": mode})


if __name__ == "__main__":
    run(sys.argv.pop(1))
