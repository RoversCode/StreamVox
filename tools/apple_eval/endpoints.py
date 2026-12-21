"""Flag high-energy endings and isolated steps at packet seams for private listening.
Counts describe candidate recordings for review. They do not diagnose truncated
words, a click, audible noise or its cause.
"""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import wave
import numpy as np

from .generate import digest, write
from .report import stats, fingerprint


def edges(samples, rate, counts):
    x = np.asarray(samples, dtype=np.float32)
    if (
        x.ndim != 1
        or not len(x)
        or rate < 8000
        or not np.isfinite(x).all()
        or not counts
        or any(type(n) is not int or n <= 0 for n in counts)
        or sum(counts) != len(x)
    ):
        raise ValueError("Invalid PCM or inconsistent packet sample counts")

    def tail(ms):
        block = x[-round(rate * ms / 1000) :]
        return float(10 * np.log10(max(1e-12, float(np.mean(block**2)))))

    short, long = tail(5), tail(20)
    joins = np.cumsum(counts)[:-1]
    changes = np.abs(np.diff(x))
    values = changes[joins - 1]
    large = []
    radius = round(rate * 0.005)
    for cut, step in zip(joins, values, strict=True):
        if step <= 0.02:
            continue
        adjacent = np.concatenate((changes[max(0, cut - 1 - radius) : cut - 1], changes[cut : cut + radius]))
        if len(adjacent) >= 32 and step > 4 * np.percentile(adjacent, 99):
            large.append(int(cut))

    return dict(
        last_5ms_dbfs=short,
        last_20ms_dbfs=long,
        active_end=short > -40,
        terminal_jump=bool(abs(x[-1]) > 0.02),
        initial_jump=bool(abs(x[0]) > 0.02),
        joins=int(len(values)),
        outlier_joins=len(large),
        positions=large,
        peak_join=float(values.max(initial=0)),
        terminal_level=float(abs(x[-1])),
    )


def scan(folder):
    rows = {}
    for meta in sorted(folder.glob("*-*-*-*.json")):
        r = json.loads(meta.read_bytes())
        if "error" in r:
            raise ValueError(f"Failed recording {meta.name}")
        wav = meta.with_suffix(".wav")
        if r["sha256"] != digest(wav):
            raise ValueError("Recording mismatch")
        with wave.open(str(wav)) as f:
            if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != r["rate"]:
                raise ValueError("Expected original mono PCM16")
            x = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype("f") / 32768
        rows[meta.stem] = edges(x, r["rate"], [p[1] for p in r["chunks"]])
    if not rows:
        raise ValueError(f"No recordings in {folder}")
    total = {
        k: sum(r[k] for r in rows.values())
        for k in ("active_end", "terminal_jump", "initial_jump", "joins", "outlier_joins")
    }
    summary = dict(n=len(rows), **total)
    for k in ("last_5ms_dbfs", "last_20ms_dbfs", "peak_join", "terminal_level"):
        summary[k] = stats(r[k] for r in rows.values())
    return dict(summary=summary, input_sha256=fingerprint(folder), rows=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for folder in args.folders:
        data = scan(folder)
        write(args.out / (folder.name + ".json"), data)
        print(folder.name, {k: v for k, v in data["summary"].items() if isinstance(v, int)})


if __name__ == "__main__":
    main()
