"""Build one local, aggregate-only entry page for listening panels and measurements.

Reference recordings, individual scores and seeds stay with the blind test.
Each row joins three files from the same experiment and rejects missing data.
"""

from __future__ import annotations

import argparse
import csv
from io import StringIO
import json
import math
from pathlib import Path

from .dashboard import safe
from .report import read, session_digest


def location(root, page):
    if not page:
        return None
    path = root / safe(page) / "index.html"
    if not path.is_file() or path.resolve().parent.parent != root.resolve():
        raise ValueError("Required local page missing or linked outside the study")
    return path.relative_to(root).as_posix()


def _onset(summary, n):
    """Optional measurements available only when the actual gate was replayed."""
    gate = summary.get("gate")
    if gate is None:
        return [None] * 4, None, None
    silent = gate.get("silent")
    if gate.get("n") != n or not isinstance(silent, int) or not 0 <= silent <= n:
        raise ValueError("Wrong playback gate sample count")
    if silent == n:
        return [None] * 4, None, silent
    onset = gate.get("audible", [])
    late = gate.get("remaining_late_80")
    if (
        not isinstance(late, int)
        or not 0 <= late <= n - silent
        or not isinstance(onset, list)
        or len(onset) != 4
        or not all(isinstance(x, (int, float)) and math.isfinite(x) and x >= 0 for x in onset)
        or sorted(onset) != onset
    ):
        raise ValueError("Malformed playback gate summary")
    return onset, late, silent


def _device_memory(power):
    """Whole-GPU samples during synthesis, separate from process and MLX counters."""
    memory = power.get("gpu_mem_in_use")
    if not memory:
        return None, None
    values = memory.get("p50"), memory.get("max")
    if not all(type(x) in (int, float) and math.isfinite(x) for x in values) or not 0 <= values[0] <= values[1]:
        raise ValueError("Malformed GPU memory samples")
    return values[0] / 2**20, values[1] / 2**20


def export_row(cache, root, spec):
    key = safe(spec["run"])
    model = safe(spec["model"])
    measurements = read(cache / "resources" / (key + ".json"))
    playout = read(cache / "playout" / (key + ".json"))
    report = read(cache / "reports" / (key + "-report.json"))
    quality = report["overall"]
    n = quality["n"]
    if (
        not n
        or n != playout["n"]
        or n != measurements["n"]
        or any(x["model"] != model for x in (report, playout, measurements))
        or not playout.get("inputs")
        or report.get("input_sha256") != measurements.get("input_sha256")
        or report.get("input_sha256") != session_digest(playout["inputs"])
        or quality["failed"]
        or measurements["errors"]
    ):
        raise ValueError("Incomplete measurements or wrong run")

    def value(name):
        return quality.get(name, {}).get("mean")

    def rate(name):
        item = quality.get(name)
        return 100 * item if item is not None else None

    initial = playout["summary"]
    onset, post_gate_late, silent = _onset(initial, n)
    timing = measurements["hot"]["first_ms"]
    peak = measurements["peak"]
    power = measurements.get("power") or {}
    typical, maximum = _device_memory(power)
    gpu = power.get("gpu_power") or {}
    activity = power.get("gpu_active_ratio") or {}
    return dict(
        model=model,
        run=key,
        manifest=report["config"]["model_manifest"],
        input_sha256=report["input_sha256"],
        n=n,
        name=spec["name"],
        variant=spec.get("variant", ""),
        note=spec.get("note", ""),
        size_bytes=spec.get("bytes"),
        listen=location(root, spec.get("listen")),
        report=location(root, spec.get("report")),
        samples_hot=timing["n"],
        load_s=measurements["load_s"]["p50"],
        first_request_ms=measurements["first_ms"]["p50"],
        hot_ms=timing["p50"],
        p95_ms=timing["p95"],
        p99_ms=timing["p99"],
        rtf=measurements["rtf_total"],
        play_ms=initial["start"][0],
        play_p95_ms=initial["start"][1],
        play_p99_ms=initial["start"][2],
        late80=initial["remaining_late_80"],
        onset_ms=onset[0],
        onset_p95_ms=onset[1],
        onset_p99_ms=onset[2],
        post_gate_late80=post_gate_late,
        silent=silent,
        physical_mib=peak.get("peak_mib"),
        mlx_mib=peak.get("mlx_peak_mib"),
        rss_mib=peak.get("peak_rss_mib"),
        device_gpu_median_mib=typical,
        device_gpu_peak_mib=maximum,
        system_w=(power.get("sys_power") or {}).get("time_mean"),
        gpu_w=gpu.get("time_mean"),
        gpu_j_per_audio_s=gpu.get("measured_j_per_audio_s"),
        gpu_active=activity.get("time_mean"),
        coverage=power.get("coverage"),
        cer_pct=rate("micro_cer"),
        spoken_cer_pct=rate("spoken_micro_cer"),
        speaker=value("speaker"),
        consistency=value("role_similarity"),
        utmos=value("utmos"),
        f0_hz=value("f0_median"),
        pitch_st=value("range_st"),
        tail_ms=value("tail_ms"),
        pauses=value("pause_fraction"),
        hnr_db=value("hnr_db"),
        repeated=value("repeated"),
        long_insertion=value("insert5"),
        long_deletion=value("delete3"),
    )


def build(cache, spec, out):
    rows = [export_row(cache, out, x) for x in spec["experiments"]]
    if not rows or len({r["run"] for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate experiments")
    links = [
        dict(title=x["title"], description=x["description"], file=location(out, x["page"]))
        for x in spec.get("links", [])
    ]
    if any(not x["file"] for x in links):
        raise ValueError("Missing overview link")
    data = json.dumps(
        dict(device=spec["device"], rows=rows, links=links),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    page = Path(__file__).with_name("overview.html").read_text(encoding="utf-8").replace("__OVERVIEW__", data)
    csv_data = StringIO(newline="")

    def cell(v):
        if isinstance(v, str) and v.lstrip().startswith(("=", "@", "-", "+")):
            return "'" + v
        return v

    w = csv.writer(csv_data)
    w.writerow(list(rows[0]))
    for row in rows:
        w.writerow([cell(v) for v in row.values()])
    out.mkdir(exist_ok=True, parents=True)
    for key, body in (("measurements.csv", "\ufeff" + csv_data.getvalue()), ("index.html", page)):
        intermediate = out / (key + ".tmp")
        intermediate.write_text(body, encoding="utf-8", newline="\n")
        intermediate.replace(out / key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "spec", "out"):
        p.add_argument("--" + k, required=True, type=Path)
    opts = p.parse_args()
    build(opts.cache, read(opts.spec), opts.out)


if __name__ == "__main__":
    main()
