"""Compare upstream and StreamVox at prompt construction and free-running MOSS generation.

Only attribute a first differing code to a decoding difference if the entire
prompt matches. Once a trajectory splits, later frames no longer condition on
the same history. Use moss_probe for teacher-forced probability comparisons.
"""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import generate


def fingerprint(rows):
    rows = np.asarray(rows)
    if rows.ndim == 3 and len(rows) == 1:
        rows = rows[0]
    if rows.ndim != 2 or rows.shape[1] != 17 or rows.dtype.kind not in "iu" or not len(rows):
        raise ValueError("Expected a single complete MOSS prompt")
    return hashlib.sha256(np.ascontiguousarray(rows, dtype="<i4").tobytes()).hexdigest()


def divergence(left, right):
    a, b = map(np.asarray, (left, right))
    if any(x.ndim != 2 or x.shape[1] != 16 or not x.size for x in (a, b)):
        raise ValueError("Expected 16 codebooks")
    n = min(len(a), len(b))
    disagreements = np.flatnonzero(a[:n] != b[:n])
    first = int(disagreements[0]) if disagreements.size else 16 * n
    same = not disagreements.size and len(a) == len(b)
    return dict(
        exact=same,
        prefix=first,
        frame=None if same else first // 16,
        book=first % 16 if disagreements.size else None,
    )


def compare(a, b):
    return dict(
        inputs=np.array_equal(a["inputs"], b["inputs"]),
        reference=np.array_equal(a["reference"], b["reference"]),
        original_frames=len(a["codes"]),
        candidate_frames=len(b["codes"]),
        **divergence(a["codes"], b["codes"]),
    )


def record():
    from streamvox.families.moss_tts_nano.apple import MossAppleRunner
    from streamvox.families.moss_tts_nano.prompt_builder import MossPromptBuilder

    build = MossPromptBuilder.build_request
    gen = MossAppleRunner.generate_frames
    measure = generate.measure

    def measured(engine, voice, text, seed, options, wav):
        records = []
        prompts = []
        frames = []

        def prompt(self, *args, **kwargs):
            result = build(self, *args, **kwargs)
            if result.mode != "voice_clone" or kwargs.get("prompt_audio_codes") is None:
                raise ValueError("Expected MOSS voice cloning")
            records.append(np.array(kwargs["prompt_audio_codes"], dtype=np.int32, copy=True))
            return result

        def run(self, request, **kwargs):
            prompts.append(fingerprint(request.full_rows))
            for frame in gen(self, request, **kwargs):
                frames.append(frame.copy())
                yield frame

        with (
            patch.object(MossPromptBuilder, "build_request", prompt),
            patch.object(MossAppleRunner, "generate_frames", run),
        ):
            result = measure(engine, voice, text, seed, options, wav)
        if not records or not prompts or any(not np.array_equal(c, records[0]) for c in records):
            raise ValueError("Missing or changing reference")
        if not frames or np.asarray(frames).shape != (len(frames), 16):
            raise ValueError("Expected frames of 16 codes")
        np.savez_compressed(wav.with_suffix(".npz"), reference=records[0], codes=frames, inputs=prompts)
        return result

    with patch.object(generate, "measure", measured):
        generate.main(experiment={"capture": "moss-inputs-codes"})


def report(a, b, out):
    def load(path):
        return json.loads(path.read_bytes())

    x, y = [load(f / "settings.json") for f in (a, b)]
    if any(x[k] != y[k] for k in ("references", "corpus", "options")):
        raise ValueError("Incompatible experiments")
    rows = []
    for item in sorted(a.glob("*.npz")):
        pair = b / item.name
        if not pair.is_file():
            raise ValueError("Missing paired recording " + item.name)
        f, g = [load(k.with_suffix(".json")) for k in (item, pair)]
        if any(f[k] != g[k] for k in ["text", "role", "seed", "ix", "cycle"]):
            raise ValueError("Mismatched recordings")
        with np.load(item, allow_pickle=False) as left, np.load(pair, allow_pickle=False) as right:
            rows.append(dict(case=item.stem, **compare(left, right)))
    if not rows:
        raise ValueError("No measurements")
    aligned = [row for row in rows if row["inputs"] and row["reference"]]
    result = dict(
        n=len(rows),
        reference=sum(int(t["reference"]) for t in rows),
        aligned=len(aligned),
        exact=sum(int(t["exact"]) for t in aligned),
        first_frame=sum(t["frame"] == 0 for t in aligned),
        end_only=sum(not t["exact"] and t["book"] is None for t in aligned),
    )
    print(result)
    generate.write(out, dict(summary=result, records=rows))


def main():
    import sys

    if sys.argv[1:2] == ["record"]:
        del sys.argv[1]
        return record()
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    report(args.reference, args.candidate, args.out)


if __name__ == "__main__":
    main()
