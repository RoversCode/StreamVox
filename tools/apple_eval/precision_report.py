"""Build an offline, aggregate-only numerical report for two dual-stage TTS models.

Keep hidden-state drift distinct from local projection error, and both distinct
from end-to-end audio. Never export a prompt ID, calibration vector or token.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

from .report import read

STAGES = {
    "s2_slow": ("S2-Pro · 语义主干", 36),
    "s2_fast": ("S2-Pro · 帧内网络", 4),
    "breeze_backbone": ("Breeze · 语义主干", 28),
    "breeze_depth": ("Breeze · 帧内网络", 12),
}
MODES = {
    "bf16": "BF16",
    "fp16": "FP16",
    "gguf": "GGUF Q8_0",
    "q8": "8 位",
    "fit8": "8 位校准",
    "q6": "6 位",
    "fit6": "6 位校准",
    "q4": "4 位",
    "fit4": "4 位校准",
    "mxfp8": "MXFP8",
    "mxfp4": "MXFP4",
    "mix34": "原始权重混合",
    "legacy": "3.0 旧方案",
}
SCOPES = {
    "hidden": "层输出（累积）",
    "qkv": "QKV 投影",
    "out": "注意力输出投影",
    "gate_up": "门控与升维",
    "down": "降维投影",
}
PERCENTILES = ("mean", "p50", "p95", "p99", "max")
ERRORS = ("relative_l2", "cosine", "max_abs")
SCORES = ("kl", "tv", "argmax_flip")


def _validated(data, stage):
    math_check = data.get("reference_math", {})
    if (
        math_check.get("precision") != "float32"
        or math_check.get("MLX_ENABLE_TF32") != 0
        or not 0 <= math_check.get("matmul_relative_l2", 1) < 5e-6
    ):
        raise ValueError("Missing verified FP32 control")
    if not re.fullmatch(r"[a-f0-9]{64}", data["sources"]):
        raise ValueError("Invalid history manifest")
    meta = data["stages"][stage]
    if min(meta[k] for k in ("test_positions", "held_out", "calibration", "calibration_positions")) < 1 or meta[
        "held_out"
    ] + meta["calibration"] != len(data["files"]):
        raise ValueError("Unexpected sample count")
    return meta


def _condition(trial, mode, name, blocks):
    def measures(key, count, metrics):
        result = {}
        row = trial["statistics"].get(key)
        if not row or not set(metrics).issubset(row):
            raise ValueError("Missing projection or token scores at " + key)
        for metric in metrics:
            x = row[metric]
            if x["n"] != count:
                raise ValueError("Wrong observation count at " + key)
            values = {k: x[k] for k in PERCENTILES}
            if not all(math.isfinite(v) for v in values.values()):
                raise ValueError("Expected finite observations at " + key)
            result[metric] = values
        return result

    n = trial["test_positions"]
    return dict(
        name=name,
        final=measures(mode + "/final", n, ERRORS),
        distribution=measures(mode + "/distribution", n, SCORES),
        layers=[
            {k: measures(f"{mode}/{layer}/{k}", n if k == "hidden" else min(64, n), ERRORS) for k in SCOPES}
            for layer in range(blocks)
        ],
    )


def stage_data(data, stage, additional=()):
    title, blocks = STAGES[stage]
    meta = _validated(data, stage)
    counts = {k: meta[k] for k in ("held_out", "calibration", "calibration_positions", "test_positions")}
    modes = {k: _condition(meta, k, name, blocks) for k, name in MODES.items()}
    for extra in additional:
        trial = _validated(extra, stage)
        if any(extra[k] != data[k] for k in ("files", "sources", "calibration_roles")) or any(
            trial[k] != v for k, v in counts.items()
        ):
            raise ValueError("Different histories or calibration sample")
        bits = trial["adaptive_bits"]
        key = f"adaptive{bits}"
        if bits not in (4, 6, 8) or key in modes:
            raise ValueError("Invalid or duplicate mixed-precision mode")
        plan = [trial["schedule"][str(i)] for i in range(blocks)]
        if any(len(row) != 4 or any(v not in (0, 8, 6, 4) or 0 < v < bits for v in row) for row in plan):
            raise ValueError("Invalid projection schedule")
        modes[key] = dict(_condition(trial, "adaptive", f"混合 ≥ {bits} 位", blocks), plan=plan)
    return dict(title=title, blocks=blocks, source=data["sources"], modes=modes, **counts)


def export(out, panels):
    with (
        (out / "projections.csv").open("w", encoding="utf-8", newline="") as f,
        (out / "distributions.csv").open("w", encoding="utf-8", newline="") as g,
    ):
        rows, summary = csv.writer(f), csv.writer(g)

        def headings(names):
            return [f"{name}_{q}" for name in names for q in PERCENTILES]

        def values(v, names):
            return [v[name][q] for name in names for q in PERCENTILES]

        rows.writerow(["stage", "mode", "layer", "scope", "n", "adaptive_bits", *headings(ERRORS)])
        summary.writerow(["stage", "mode", "positions", *headings(SCORES), *headings(ERRORS)])
        for stage, panel in panels.items():
            n = panel["test_positions"]
            for mode, trial in panel["modes"].items():
                summary.writerow(
                    [stage, mode, n, *values(trial["distribution"], SCORES), *values(trial["final"], ERRORS)]
                )
                for i, layer in enumerate(trial["layers"]):
                    for j, (key, v) in enumerate(layer.items()):
                        bits = trial["plan"][i][j - 1] if j and "plan" in trial else ""
                        rows.writerow(
                            [stage, mode, i, key, n if not j else min(64, n), bits, *values(v, ERRORS)]
                        )


def build(s2, breeze, out, extra_s2=(), extra_breeze=()):
    panels = {}
    for file, extras, model in ((s2, extra_s2, "s2"), (breeze, extra_breeze, "breeze")):
        raw = read(file)
        additional = [read(p) for p in extras]
        for stage in STAGES:
            if stage.startswith(model + "_"):
                panels[stage] = stage_data(raw, stage, additional)
    out.mkdir(exist_ok=True, parents=True)
    export(out, panels)
    template = Path(__file__).with_name("precision_report.html").read_text(encoding="utf-8")
    obj = json.dumps(
        dict(panels=panels, scopes=SCOPES), ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    (out / "index.html").write_text(
        template.replace("__PANEL__", obj.replace("<", r"\u003c")), encoding="utf-8"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("s2", "breeze", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("s2", "breeze"):
        p.add_argument("--extra-" + name, type=Path, action="append", default=[])
    args = p.parse_args()
    build(**vars(args))


if __name__ == "__main__":
    main()
