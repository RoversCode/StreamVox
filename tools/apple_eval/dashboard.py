"""Create a local-only comparison book with interactive filters and paired numeric CSVs.

The listening tool owns the audio, votes and hidden mapping. This viewer
contains corpus texts and computed metrics, never prompt transcripts, audio
paths, role identifiers, embeddings or answer keys.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

from .report import read, Store

FIELDS = (
    "chars",
    "second_edits",
    "second_cer",
    "disagreement",
    "insertions",
    "deletions",
    "substitutions",
    "spoken_chars",
    "spoken_edits",
    "cer",
    "spoken_cer",
    "wer",
    "repeated",
    "duration_outlier",
    "speaker",
    "role_similarity",
    "speaker_floor",
    "speaker_drift",
    "other_margin",
    "utmos",
    "f0_median",
    "range_st",
    "jumps_st_p95",
    "rate",
    "pause_count",
    "pause_fraction",
    "lead_ms",
    "tail_ms",
    "rms_dbfs",
    "hnr_db",
    "flatness",
    "dynamic_db",
    "high_band_ratio",
    "clipped",
    "audio_s",
    "elapsed_s",
    "rtf",
    "first_ms",
    "prefill_ms",
    "deficit_ms",
    "footprint_mib",
    "mlx_mib",
    "ordinal",
)
PLAY = ("start", "minimum", "remaining_late")
SAFE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,96}")


def safe(name):
    if not isinstance(name, str) or not SAFE.fullmatch(name):
        raise ValueError("Use relative experiment IDs")
    return name


def read_session(cache, label):
    stem = safe(label)
    report = read(cache / "reports" / (stem + "-report.json"))
    rows = read(cache / "reports" / (stem + "-records.json"))
    by_case = {row["case"]: row for row in rows if "error" not in row}
    if len(rows) != len(by_case):
        raise ValueError("Incomplete trials must be inspected before export")
    alternative = cache / "alternative" / (stem + "-records.json")
    if alternative.is_file():
        from .cross_asr import REV

        check = read(alternative)
        if check["revision"] != REV or by_case.keys() != check["rows"].keys():
            raise ValueError("Stale independent transcripts")
        for case, record in by_case.items():
            t = check["rows"][case]
            if t["sha256"] != record["sha256"] or t["chars"] != record["chars"] or t["chars"] <= 0:
                raise ValueError("Incompatible secondary transcript")
            record.update(
                second_edits=t["secondary"],
                second_cer=t["secondary"] / t["chars"],
                disagreement=t["apart"] / t["chars"],
                readings=[record["transcript"], t["independent"]],
            )
    play = cache / "playout" / (stem + ".json")
    if play.is_file():
        seen = read(play)
        if seen["model"] != report["model"] or len(seen["records"]) != len(rows):
            raise ValueError("Stale playback records")
        for item in seen["records"]:
            record = by_case[item["case"]]
            if abs(record["first_ms"] - item["first"]) > 0.01:
                raise ValueError("Mismatched packet times")
            record.update({k: item[k] for k in PLAY})
    resources = cache / "resources" / (stem + ".json")
    overview = dict(pin=report["config"]["model_manifest"])
    if resources.is_file():
        r = read(resources)
        if r["model"] != report["model"] or r["n"] != len(rows):
            raise ValueError("Stale performance report")
        power = r.get("power") or {}
        overview.update(
            n=r["n"],
            load=r["load_s"].get("p50"),
            cold=r["first_ms"].get("p50"),
            first_request=r["first_request_s"].get("p50"),
            peak=r["peak"],
            rtf=r["rtf_total"],
            gpu=power.get("gpu_active_ratio", {}).get("time_mean"),
            watts=power.get("gpu_power", {}).get("time_mean"),
            coverage=power.get("coverage"),
        )
    return report, by_case, overview


def identifier(group, case):
    return hashlib.sha256((group + "-" + case).encode()).hexdigest()[:24]


def point(r):
    return {
        k: round(r[k], 7) if isinstance(r[k], float) else r[k]
        for k in (*FIELDS, *PLAY, "readings")
        if r.get(k) is not None
    }


def export_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        features = [(k, name) for k in ("a", "b") for name in (*FIELDS, *PLAY)]
        writer.writerow(
            ["role_index", "text_index", "seed", "cycle", *(k + "_" + name for k, name in features)]
        )
        for row in rows:
            writer.writerow(
                [
                    row["voice"],
                    row["ix"],
                    row["seed"],
                    row["cycle"],
                    *(row[k].get(name) for k, name in features),
                ]
            )


def comparison(cache, entry):
    a, x, one = read_session(cache, entry["left"])
    b, y, two = read_session(cache, entry["right"])
    if a["model"] != b["model"] or any(a["config"][k] != b["config"][k] for k in ("corpus", "references")):
        raise ValueError("Different model, corpus or prompts")
    if a["config"]["options"] != b["config"]["options"] and not entry.get("strategy"):
        raise ValueError("Label sampling changes explicitly")
    keys = sorted(x.keys() & y.keys())
    if not keys:
        raise ValueError("Need at least one pair")
    roles = {k: i + 1 for i, k in enumerate(sorted({x[c]["role"] for c in keys}))}
    if len(x) != len(y) or len(keys) != len(x):
        store = Store(cache)
        for source in (x, y):
            values = [source[k] for k in keys]
            for row in values:
                if "speaker" in row:
                    store.open(row["sha256"])
            store.group_metrics(values)
    rows = []
    group = safe(entry["id"])
    for c in keys:
        left, right = x[c], y[c]
        if any(left[k] != right[k] for k in ("role", "seed", "ix", "text", "category", "cycle")):
            raise ValueError("Unpaired trial")
        row = dict(
            voice=roles[left["role"]],
            ix=int(left["ix"]),
            seed=int(left["seed"]),
            cycle=int(left["cycle"]),
            category=left["category"],
            text=left["text"],
            a=point(left),
            b=point(right),
            same=left["sha256"] == right["sha256"],
        )
        if entry.get("listen"):
            row["item"] = identifier(group, c)
        rows.append(row)
    return dict(
        id=group,
        name=entry["title"],
        labels=entry["names"],
        model=a["model"],
        runs=[one, two],
        rows=rows,
        listen=safe(entry["listen"]) if entry.get("listen") else None,
        description=entry.get("note", ""),
    )


def build(cache, spec, out):
    ids = {safe(x["id"]) for x in spec}
    if len(ids) != len(spec) or not ids:
        raise ValueError("Missing or duplicated group")
    groups = [comparison(cache, entry) for entry in spec]
    out.mkdir(parents=True, exist_ok=True)
    for item in groups:
        export_csv(out / (item["id"] + ".csv"), item["rows"])
    data = json.dumps(groups, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    path = out / "index.tmp"
    path.write_text(template.replace("__GROUPS__", data), encoding="utf-8")
    path.replace(out / "index.html")
    print(len(groups), sum(len(g["rows"]) for g in groups), out / "index.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ("cache", "spec", "out"):
        p.add_argument("--" + x, type=Path, required=True)
    a = p.parse_args()
    build(a.cache, read(a.spec), a.out)


if __name__ == "__main__":
    main()
