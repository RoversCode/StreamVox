"""Aggregate GPU TTS process launches and optional machine-wide power counters.

Input comes from generate.py. Use the measured intervals of each actual synthesis,
excluding model loading, prompt enrollment, hashing, WAV writes and between-request idle.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .generate import write
from .report import fingerprint, stats


def active_weights(stamp, intervals):
    """Time spent synthesizing during each measurement, in seconds. No extrapolation."""
    times = np.asarray(stamp, dtype="d")
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Require strictly increasing sample times")
    begin = np.concatenate(([times[0]], times[:-1]))
    weights = np.zeros_like(times)
    last = -np.inf
    for a, b in sorted(intervals):
        if not np.isfinite(a + b) or b < a:
            raise ValueError("Invalid request duration")
        start = max(a, last)
        if b > start:
            weights += np.maximum(0, np.minimum(b, times) - np.maximum(start, begin))
        last = max(b, last)
    return weights


def energy(root, groups):
    samples = []
    window = recorded_audio = 0.0
    for key, rows in groups.items():
        file = root / f"power-{key}.jsonl"
        if not file.is_file():
            continue
        series = [json.loads(line) for line in file.read_text().splitlines() if line]
        if not series:
            continue
        intervals = [(r["unix"], r["unix"] + r["elapsed_s"]) for r in rows]
        weights = active_weights([v["unix"] for v in series], intervals)
        window += sum(r["elapsed_s"] for r in rows)
        recorded_audio += sum(r["audio_s"] for r in rows)
        samples.extend((v, float(w)) for v, w in zip(series, weights, strict=True) if w > 0)
    if not samples:
        return None
    covered = sum(w for _, w in samples)
    result = dict(
        scope="whole_device",
        measurements=len(samples),
        requested_s=window,
        observed_s=covered,
        coverage=covered / window,
        audio_s=recorded_audio,
    )
    for key in (
        "gpu_active_ratio",
        "gpu_freq_mhz",
        "gpu_mem_in_use",
        "gpu_power",
        "ram_power",
        "cpu_power",
        "chip_power",
        "sys_power",
        "ane_power",
    ):
        values = [(r[key], w) for r, w in samples if r.get(key) is not None]
        if not values:
            continue
        field, weights = map(np.asarray, zip(*values, strict=True))
        result[key] = stats(field)
        result[key]["time_mean"] = float(np.average(field, weights=weights))
        if key.endswith("_power"):
            joules = float(field @ weights)
            result[key].update(energy_j=joules, measured_j_per_audio_s=joules / recorded_audio)
    return result


def resource_report(root):
    launches = {int(p.stem.split("-")[1]): json.loads(p.read_bytes()) for p in root.glob("run-*.json")}
    rows = []
    errors = []
    seen = set()
    groups = defaultdict(list)
    for f in sorted(root.glob("*-*-*-*.json")):
        r = json.loads(f.read_bytes())
        if "error" in r:
            errors.append(f.stem)
            continue
        session = r["session"]
        pair = (session, r["ordinal"])
        if pair in seen or session not in launches:
            raise ValueError(f"Duplicate or orphaned sample in {root.name}: {f.name}")
        seen.add(pair)
        groups[session].append(r)
        rows.append(r)
    if not rows:
        raise ValueError(f"Missing completed samples in {root.name}")
    ordered = sorted(groups)
    if len({launches[k]["model"] for k in ordered}) != 1:
        raise ValueError("Mixed model IDs")
    cold = [r for r in rows if not r["ordinal"]]
    hot = [r for r in rows if r["ordinal"]]
    audio = sum(r["audio_s"] for r in rows)
    compute = sum(r["elapsed_s"] for r in rows)
    metrics = (
        "first_ms",
        "prefill_ms",
        "rtf",
        "audio_s",
        "elapsed_s",
        "deficit_ms",
        "footprint_mib",
        "rss_mib",
        "mlx_mib",
        "clipped",
    )
    sessions = []
    for k in ordered:
        launch = launches[k]
        requests = sorted(groups[k], key=lambda x: x["ordinal"])
        n = len(requests) // 4

        def quarter(q):
            return dict(
                rtf=sum(r["elapsed_s"] for r in q) / sum(r["audio_s"] for r in q),
                footprint_mib=stats(r["footprint_mib"] for r in q),
                mlx_mib=stats(r["mlx_mib"] for r in q),
            )

        sessions.append(
            dict(
                id=k,
                requests=len(requests),
                load_s=launch["load_s"],
                backends=launch["backends"],
                precision=launch["precision"],
                prompt_s=launch["prompt_s"],
                early=quarter(requests[:n]) if n >= 4 else None,
                late=quarter(requests[-n:]) if n >= 4 else None,
            )
        )
    result = dict(
        model=launches[ordered[0]]["model"],
        input_sha256=fingerprint(root),
        n=len(rows),
        starts=len(ordered),
        errors=errors,
        load_s=stats(launches[k]["load_s"] for k in ordered),
        first_ms=stats(r["first_ms"] for r in cold),
        first_request_s=stats(r["elapsed_s"] for r in cold),
        hot={k: stats(r.get(k) for r in hot) for k in metrics},
        elapsed_s=compute,
        audio_s=audio,
        rtf_total=compute / audio,
        sessions=sessions,
        peak={
            k: max((launches[i][k] for i in ordered if k in launches[i]), default=None)
            for k in ("peak_mib", "peak_rss_mib", "mlx_peak_mib")
        },
        power=energy(root, groups),
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for folder in args.folders:
        report = resource_report(folder)
        write(args.out / (folder.name + ".json"), report)
        power = report["power"]
        print(
            folder.name,
            report["n"],
            "RTF",
            round(report["rtf_total"], 3),
            "hot ms",
            [round(report["hot"]["first_ms"].get(p, 0.0), 1) for p in ("p50", "p95", "p99")],
            "GPU W",
            round(power["gpu_power"]["time_mean"], 2) if power and "gpu_power" in power else None,
        )


if __name__ == "__main__":
    main()
