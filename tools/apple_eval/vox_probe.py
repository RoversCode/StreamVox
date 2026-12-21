"""VoxCPM2 on-policy BF16 reference and Q8 comparison conditional on the *same* patch history."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .generate import digest, write
from .probe import differences, distributions, Observations


class Trajectory:
    """Feed back the reference latent, after measuring the local candidate error."""

    def __init__(self, teacher=None):
        self.teacher = teacher
        self.rows = defaultdict(list)

    def append(self, inputs, patch, stop):
        idx = len(self.rows["latent"])
        if inputs["inference_timesteps"] != 10 or inputs["cfg_value"] != 2.0:
            raise ValueError("Keep the full VoxCPM2 CFM schedule and guidance")
        prefix = inputs["prefix_patch"]
        if self.teacher is not None and (
            idx >= len(self.teacher["prefix_patch"])
            or not np.array_equal(prefix, self.teacher["prefix_patch"][idx])
        ):
            raise ValueError("Two different reference histories")
        for name in ("prefix_patch", "lm_hidden", "residual_hidden"):
            self.rows[name].append(inputs[name].copy())
        self.rows["latent"].append(patch.copy())
        self.rows["stop"].append(stop.copy())
        if self.teacher is not None:
            return self.teacher["latent"][idx].copy(), self.teacher["stop"][idx].copy()
        return patch, stop

    def arrays(self):
        data = {k: np.stack(a) for k, a in self.rows.items()}
        if not data or not all(np.isfinite(a).all() for a in data.values()):
            raise ValueError("Empty or nonfinite trajectory")
        return data

    def score(self, stats):
        data = self.arrays()
        if self.teacher is None or any(self.teacher[k].shape != x.shape for k, x in data.items()):
            raise ValueError("Different reference horizon")
        for tag in ("lm_hidden", "residual_hidden", "latent"):
            a, b = self.teacher[tag], data[tag]
            stats.add(tag, differences(a.reshape(len(a), -1), b.reshape(len(b), -1)))
        stats.add("stop", distributions(self.teacher["stop"], data["stop"]))


def run(args):
    from streamvox import TTSEngine
    from streamvox.families.voxcpm2.runtime import VoxCPM2GGUFRuntime

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    voices = json.loads(args.voices.read_bytes())
    ranks = [int(k) for k in args.sentences.split(",")]
    texts = [row.split("\t", 1)[1] for row in args.corpus.read_text(encoding="utf-8").splitlines() if row]
    signature = dict(
        corpus=digest(args.corpus),
        seed=args.seed,
        ids=ranks,
        speakers={v["id"]: v["sha256"] for v in voices},
        input_voices=digest(args.voices),
    )
    pin = out / "capture.json"
    model = digest(args.model / "manifest.json")
    capture = args.mode == "capture"
    if capture:
        if not (args.model / "ckpt/base_lm.bf16.gguf").exists():
            raise ValueError("Use original BF16 reference weights")
        entries = {"setup": signature, "model": model, "files": {}}
        if pin.exists():
            entries = json.loads(pin.read_bytes())
            if entries["setup"] != signature or entries["model"] != model:
                raise ValueError("Refusing to mix conditions")
    else:
        entries = json.loads(pin.read_bytes())
        if entries["setup"] != signature or not (args.model / "ckpt/base_lm_q8_0.gguf").exists():
            raise ValueError("Different conditioning inputs or missing Q8 control")
    observations = Observations()
    f = VoxCPM2GGUFRuntime._decode_single_patch
    trajectory = None

    def observe(runtime, **kw):
        generated, stop = f(runtime, **kw)
        return trajectory.append(kw, generated, stop)

    count = 0
    with (
        TTSEngine(
            model=args.model, device="gpu", voice_store_dir=out / ("bf16" if capture else "q8")
        ) as engine,
        patch.object(VoxCPM2GGUFRuntime, "_decode_single_patch", observe),
    ):
        print("loaded", engine.actual_backends, flush=True)
        if engine.actual_backends.get("llama") != "metal":
            raise ValueError("VoxCPM2 LM requires Metal")
        for v in voices:
            name = v["id"]
            if digest(v["reference"]) != v["sha256"] or not name.replace("-", "").replace("_", "").isalnum():
                raise ValueError("Invalid voice")
            if name not in engine.list_voices():
                engine.create_voice(name, audio_path=v["reference"], prompt_text=v["prompt"], persist=True)
            for ix in ranks:
                file = out / f"{name}-{ix:03d}.npz"
                if capture:
                    if file.name in entries["files"] and digest(file) == entries["files"][file.name]:
                        continue
                    trajectory = Trajectory()
                else:
                    if digest(file) != entries["files"][file.name]:
                        raise ValueError("Changed reference activation")
                    with np.load(file, allow_pickle=False) as z:
                        trajectory = Trajectory({k: z[k] for k in z.files})
                with closing(engine.stream(texts[ix], voice=name, seed=args.seed)) as stream:
                    for _ in stream:
                        pass
                if capture:
                    np.savez(file, **trajectory.arrays())
                    entries["files"][file.name] = digest(file)
                    write(pin, entries)
                else:
                    trajectory.score(observations)
                count += 1
                print(file.name, len(trajectory.rows["latent"]), flush=True)
    if not capture:
        report = dict(
            n=count,
            original=entries["model"],
            candidate=model,
            reference=digest(pin),
            inference_timesteps=10,
            cfg_value=2.0,
            statistics=observations.export(),
        )
        write(out / "probe.json", report)
        for name, values in report["statistics"].items():
            print(name, {k: r["mean"] for k, r in values.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("capture", "compare"))
    for name in ("voices", "model", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.tsv"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sentences", default="2,3,4,7")
    run(p.parse_args())
