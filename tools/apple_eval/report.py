"""Paired evaluation including text-cluster bootstrap, tails and within-role drift."""

from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .generate import digest, write
from .metrics import normalize, score_transcript

FIELDS = (
    "first_ms",
    "rtf",
    "deficit_ms",
    "audio_s",
    "prefill_ms",
    "cer",
    "spoken_cer",
    "wer",
    "repeated",
    "insert5",
    "delete3",
    "speaker",
    "role_similarity",
    "speaker_floor",
    "speaker_drift",
    "other_margin",
    "utmos",
    "pitch_shift_st",
    "f0_median",
    "range_st",
    "jumps_st_p95",
    "rate",
    "pause_count",
    "pause_fraction",
    "lead_ms",
    "tail_ms",
    "rms_dbfs",
    "dynamic_db",
    "hnr_db",
    "flatness",
    "high_band_ratio",
    "step_p999",
    "clipped",
    "voiced_fraction",
    "footprint_mib",
    "mlx_mib",
    "gap80",
    "gap200",
    "duration_outlier",
)


def read(path):
    return json.loads(path.read_bytes())


def stats(values):
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if not v.size:
        return {"n": 0}
    if not np.all(np.isfinite(v)):
        raise ValueError("Nonfinite measurements")
    p = np.percentile(v, [1, 5, 50, 95, 99])
    return dict(
        n=len(v),
        mean=float(v.mean()),
        sd=float(v.std()),
        min=float(v.min()),
        max=float(v.max()),
        **dict(zip(("p01", "p05", "p50", "p95", "p99"), map(float, p), strict=True)),
    )


def summarize_delta(items):
    """Resample whole utterances, never individual frames or seeds."""
    groups = defaultdict(list)
    for text, delta in items:
        groups[text].append(delta)
    means = np.array([np.mean(v) for v in groups.values()])
    rng = np.random.default_rng(123)
    means_resampled = rng.choice(means, (4000, len(means))).mean(axis=1)
    return dict(
        **stats([v for _, v in items]),
        clusters=len(groups),
        cluster_mean=float(means.mean()),
        ci95=np.percentile(means_resampled, [2.5, 97.5]).tolist(),
    )


def summary(rows):
    good = [r for r in rows if "error" not in r]
    if not good:
        return dict(n=0, failed=len(rows))
    times = {"first_ms", "rtf", "deficit_ms", "prefill_ms"}
    out = {
        k: stats(r.get(k) for r in good if k not in times or r["ordinal"] != 0)
        for k in FIELDS
        if any(r.get(k) is not None for r in good)
    }
    out.update(
        n=len(good),
        failed=len(rows) - len(good),
        first_calls=[r["first_ms"] for r in good if r["ordinal"] == 0 and r.get("first_ms") is not None],
        audio_seconds=sum(x["audio_s"] for x in good),
    )
    if all("elapsed_s" in r for r in good):
        out["rtf_total"] = sum(x["elapsed_s"] for x in good) / sum(x["audio_s"] for x in good)
    scored = [r for r in good if "cer" in r]
    if scored:
        out["edits"] = {
            k: sum(int(r[k]) for r in scored) for k in ("chars", "substitutions", "deletions", "insertions")
        }
        if all("spoken_edits" in r for r in scored):
            out["spoken_micro_cer"] = sum(r["spoken_edits"] for r in scored) / max(
                1, sum(r["spoken_chars"] for r in scored)
            )
        e = out["edits"]
        out["micro_cer"] = (e["substitutions"] + e["deletions"] + e["insertions"]) / max(1, e["chars"])
    return out


def compare(baseline, candidate):
    by_id = {r["case"]: r for r in baseline if "error" not in r}
    pairs = [(by_id[r["case"]], r) for r in candidate if "error" not in r and r["case"] in by_id]
    changes = {}
    for k in FIELDS:
        items = [
            (base["ix"], float(other[k]) - float(base[k]))
            for base, other in pairs
            if base.get(k) is not None
            and other.get(k) is not None
            and (k not in {"first_ms", "rtf", "prefill_ms", "deficit_ms"} or base["ordinal"] * other["ordinal"])
        ]
        if items:
            changes[k] = summarize_delta(items)

    def worst(k, direction):
        delta = [
            (a["case"], float(b[k]) - float(a[k]))
            for a, b in pairs
            if a.get(k) is not None and b.get(k) is not None
        ]
        return sorted(delta, key=lambda pair: direction * pair[1])[:12]

    return dict(
        n=len(pairs),
        pcm_identical=sum(a["sha256"] == b["sha256"] for a, b in pairs),
        changes=changes,
        paired_baseline=summary([a for a, b in pairs]),
        paired_candidate=summary([b for a, b in pairs]),
        worst={
            k: worst(k, direction)
            for k, direction in (("speaker", 1), ("utmos", 1), ("cer", -1), ("audio_s", -1))
        },
    )


def seed_variation(rows, voices, curves):
    by_text = defaultdict(list)
    for row in rows:
        if "error" not in row:
            by_text[(row["role"], row["ix"])].append(row)
    metrics = defaultdict(list)
    for group in by_text.values():
        for a, b in combinations(group, 2):
            if a["seed"] == b["seed"]:
                continue
            for k in ("speaker", "cer", "utmos", "audio_s", "f0_median", "range_st", "pause_fraction"):
                if a.get(k) is not None and b.get(k) is not None:
                    metrics["abs_" + k].append(abs(a[k] - b[k]))
            for name, value in trajectory(a, b, voices, curves).items():
                metrics[name].append(value)
    return {k: stats(v) for k, v in metrics.items()}


def trajectory(a, b, voices, curves):
    key, other = a["sha256"], b["sha256"]
    if key not in voices or other not in voices:
        return {}
    matches = dict(voice_cos=float(voices[key] @ voices[other]))
    grid = np.linspace(0, 1, 101)

    def resample(id):
        x = curves[id]
        if len(x) < 5:
            return None
        return np.interp(grid, np.linspace(0, 1, len(x)), x)

    x, y = resample(key), resample(other)
    if x is not None and y is not None:
        mask = (x > 65) & (y > 65)
        matches["voicing_disagreement"] = float(np.mean((x > 65) != (y > 65)))
        if mask.sum() >= 15:
            log_x, log_y = np.log2(x[mask]), np.log2(y[mask])
            matches["pitch_mae_st"] = float(12 * np.mean(np.abs(log_x - log_y)))
            if log_x.std() > 1e-6 and log_y.std() > 1e-6:
                matches["pitch_r"] = float(np.corrcoef(log_x, log_y)[0, 1])
    return matches


def session_digest(inputs):
    """Identify one complete set of recorded settings, measurements and launches."""
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def fingerprint(folder):
    return session_digest(
        {
            path.name: digest(path)
            for pattern in ("settings.json", "run-*.json", "*-*-*-*.json")
            for path in folder.glob(pattern)
        }
    )


class Store:
    def __init__(self, cache):
        self.root = cache
        self.voices, self.curves, self.parts, self.values = {}, {}, {}, {}

    def open(self, key):
        if key in self.values:
            return
        f = self.root / "features" / (key + ".json")
        if not f.exists():
            return
        with np.load(f.with_suffix(".npz"), allow_pickle=False) as arrays:
            self.voices[key] = arrays["voice"]
            self.curves[key] = arrays["pitch"]
            self.parts[key] = arrays["parts"]
        self.values[key] = read(f)

    def run(self, folder):
        cfg = read(folder / "settings.json")
        refs = {k: val[0] for k, val in cfg["references"].items()}
        for key in refs.values():
            self.open(key)
        rows = []
        for p in sorted(folder.glob("*-*-*-*.json")):
            row = read(p)
            row.pop("chunks", None)
            row["case"] = p.stem
            rows.append(row)
            if "error" in row:
                continue
            sha, ref = row["sha256"], refs[row["role"]]
            if not row.get("offline"):
                row["gap80"] = row["deficit_ms"] > 80
                row["gap200"] = row["deficit_ms"] > 200
            row["sample_rate"] = row.pop("rate")
            row["rate"] = len(normalize(row["text"])) / row["audio_s"]
            t = self.root / "asr" / (sha + ".json")
            if t.exists():
                row.update(score_transcript(row["text"], read(t)["text"]))
                row.update(insert5=row["insertions"] >= 5, delete3=row["deletions"] >= 3)
            mos_file = self.root / "utmos" / (sha + ".json")
            if mos_file.exists():
                row["utmos"] = read(mos_file)["score"]
            self.open(sha)
            if sha in self.voices and ref in self.voices:
                row.update(self.values[sha])
                vec = self.voices[sha]
                row["speaker"] = float(vec @ self.voices[ref])
                other = [float(vec @ self.voices[k]) for k in refs.values() if k != ref and k in self.voices]
                if other:
                    row["other_margin"] = row["speaker"] - max(other)
                ref_pitch = self.values[ref].get("f0_median")
                if row.get("f0_median") and ref_pitch:
                    row["pitch_shift_st"] = float(12 * np.log2(row["f0_median"] / ref_pitch))
                if len(self.parts[sha]) >= 2:
                    margins = self.parts[sha] @ self.voices[ref]
                    row.update(
                        speaker_floor=float(margins.min()), speaker_drift=float(margins[-1] - margins[0])
                    )
        self.group_metrics(rows)
        return cfg, rows

    def group_metrics(self, rows):
        """Do not compare a per-role average over 40 texts to an average over a smaller set."""
        groups = defaultdict(list)
        by_text = defaultdict(list)
        for r in rows:
            if "error" not in r:
                r.pop("role_similarity", None)
                by_text[r["ix"]].append(r)
                if "speaker" in r:
                    groups[(r["role"], r["seed"], r["cycle"])].append(r)
        for group in groups.values():
            if len(group) < 2:
                continue
            embeddings = np.stack([self.voices[r["sha256"]] for r in group])
            cos = embeddings @ embeddings.T
            np.fill_diagonal(cos, 0)
            for r, mean in zip(group, cos.sum(axis=1) / (len(group) - 1), strict=True):
                r["role_similarity"] = float(mean)
        for group in by_text.values():
            median = np.median([r["audio_s"] for r in group])
            for r in group:
                r["duration_outlier"] = bool(
                    r["audio_s"] > max(median * 1.8, median + 3) or r["audio_s"] < median * 0.5
                )

    def comparison(self, base, new):
        ids = {r["case"] for r in base if "error" not in r} & {r["case"] for r in new if "error" not in r}
        base, new = ([dict(r) for r in group if r["case"] in ids] for group in (base, new))
        for group in (base, new):
            self.group_metrics(group)
        matched = compare(base, new)
        by_case = {r["case"]: r for r in base if "error" not in r}
        traj = defaultdict(list)
        for r in new:
            if "error" in r or r["case"] not in by_case:
                continue
            for k, v in trajectory(r, by_case[r["case"]], self.voices, self.curves).items():
                traj[k].append(v)
        matched["trajectories"] = {k: stats(v) for k, v in traj.items()}
        return matched


def prepare(cache, folders, out):
    out.mkdir(parents=True, exist_ok=True)
    data = Store(cache)
    baseline = {}
    for folder in folders:
        cfg, rows = data.run(folder)
        runs = [read(p) for p in sorted(folder.glob("run-*.json"))]
        if not runs:
            raise ValueError(f"Missing launch metadata: {folder}")
        model = runs[0]["model"]
        report = {
            "model": model,
            "config": cfg,
            "input_sha256": fingerprint(folder),
            "runs": runs,
            "overall": summary(rows),
            "randomness": seed_variation(rows, data.voices, data.curves),
        }
        for key in ["role", "category", "seed"]:
            report[key] = {v: summary([r for r in rows if r[key] == v]) for v in sorted({r[key] for r in rows})}
        if model not in baseline:
            baseline[model] = (folder.name, cfg, rows)
        else:
            label, orig, a = baseline[model]
            if orig["corpus"] != cfg["corpus"] or orig["references"] != cfg["references"]:
                raise ValueError(f"Unpaired corpus or voice prompt: {label}, {folder.name}")
            report["comparison"] = {
                "against": label,
                "sampling_changed": orig["options"] != cfg["options"],
                **data.comparison(a, rows),
            }
        write(out / (folder.name + "-records.json"), rows)
        write(out / (folder.name + "-report.json"), report)
        s = report["overall"]
        print(
            folder.name,
            s["n"],
            {
                k: round(s[k]["mean"], 4)
                for k in (
                    "speaker",
                    "role_similarity",
                    "speaker_floor",
                    "cer",
                    "utmos",
                    "repeated",
                    "duration_outlier",
                    "gap80",
                )
                if k in s
            },
            "microCER",
            round(s.get("micro_cer", 0), 4),
            flush=True,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("folders", nargs="+", type=Path, help="First run per model is the baseline")
    args = p.parse_args()
    prepare(args.cache, args.folders, args.out)


if __name__ == "__main__":
    main()
