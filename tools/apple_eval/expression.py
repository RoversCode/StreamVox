"""Compare responses to explicit direction, keeping the words, voices and seeds fixed.

These contrasts describe acoustic changes, not human identification of the emotion.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from .generate import write
from .report import stats

DIRECTIONS = {
    "平静": ("calm", "平静自然地说，像平时一样。"),
    "兴奋": ("excited", "刚听见一个好消息，语气兴奋，带着笑意。"),
    "难过": ("sad", "心里有点难过，声音低沉，带着失落。"),
    "轻声": ("whisper", "轻轻地耳语，不要吵醒旁边的人。"),
}
SCRIPTS = ("你猜怎么着，我刚刚收到那封信了。", "我还以为，今天见不到你了呢。")


def conditions():
    return [(k, text) for text in SCRIPTS for k in DIRECTIONS]


def apply(model, category, text, options):
    tag, instruction = DIRECTIONS[category]
    if any(k in options for k in ("instruction", "mode", "control_text", "cfg_scale")):
        raise ValueError("Conflicting direction parameters")
    if model == "s2-pro-4b-gguf":
        return f"[{tag}]{text}", dict(options)
    if model == "breeze-tts-2-gguf":
        return text, dict(options, instruction=instruction, cfg_scale=2.0)
    if model == "voxcpm2-gguf":
        return text, dict(options, mode=1, control_text=instruction)
    raise ValueError("This model has no matching instruction interface")


def contrast(before, after):
    def index(rows):
        data = {}
        for r in rows:
            key = (r["role"], r["seed"], r["cycle"], r["text"])
            group = data.setdefault(key, {})
            name = r["category"]
            if "error" in r or name in group or conditions()[r["ix"]] != (name, r["text"]):
                raise ValueError("Invalid direction case")
            group[name] = r
        if not data or any(g.keys() != DIRECTIONS.keys() for g in data.values()):
            raise ValueError("Missing direction or neutral control")
        return data

    left, right = index(before), index(after)
    if left.keys() != right.keys():
        raise ValueError("Unmatched directions")
    if any(
        left[k][label].get("direction") != right[k][label].get("direction")
        for k in left
        for label in DIRECTIONS
    ):
        raise ValueError("Mismatched instruction")
    result = {"n": len(before), "changes": {}}
    for label in list(DIRECTIONS)[1:]:
        values = result["changes"][label] = {}
        for metric in (
            "f0_median",
            "range_st",
            "rate",
            "pause_fraction",
            "rms_dbfs",
            "dynamic_db",
            "voiced_fraction",
            "speaker",
            "utmos",
            "hnr_db",
            "audio_s",
        ):
            pairs = []
            for key in sorted(left):
                v = [z[key][style].get(metric) for z in (left, right) for style in ("平静", label)]
                if None in v:
                    continue
                if metric == "f0_median":
                    v = [12 * math.log2(x) for x in v]
                pairs.append([v[1] - v[0], v[3] - v[2]])
            if not pairs:
                continue
            a, b = np.array(pairs).T
            values["pitch_st" if metric == "f0_median" else metric] = dict(
                reference=stats(a),
                candidate=stats(b),
                difference=stats(b - a),
                absolute_difference=stats(np.abs(b - a)),
            )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("reference", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    a, b = [json.loads(f.read_bytes()) for f in (args.reference, args.candidate)]
    result = contrast(a, b)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    write(args.out, result)


if __name__ == "__main__":
    main()
