"""One-process GPU soak, including voice switches, interruption and deterministic replay."""

from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .generate import Memory, digest, write
from .report import stats


def repeatability(rows):
    original = {}
    changed = []
    matched = complete = cancelled = 0
    for i, r in enumerate(rows):
        if r["stopped"]:
            cancelled += 1
            continue
        complete += 1
        key = r["case"]
        if key not in original:
            original[key] = r["pcm"]
        elif r["pcm"] == original[key]:
            matched += 1
        else:
            changed.append(i)
    return dict(
        complete=complete, controls=len(original), matched=matched, changed=changed, cancelled=cancelled
    )


def sequence(roles, corpus, cycles):
    for step in range(cycles):
        a, b = roles[step % len(roles)], roles[(step + 1) % len(roles)]
        ix = (0, 1, 13, 3)[step // len(roles) % 4]
        # Quiescent warm cache, same-speaker interrupt, cross-speaker interrupt,
        # other completed turn and a return to the first voice.
        for voice, index, blocks in [
            (a, ix, 0),
            (a, ix, 0),
            (a, 32, 2),
            (a, ix, 0),
            (b, 33, 1),
            (b, 16, 0),
            (a, ix, 0),
            (a, 18, 0),
        ]:
            yield voice, index, corpus[index], blocks


def run(args):
    import mlx.core as mx
    import streamvox

    if not mx.metal.is_available():
        raise RuntimeError("Requires Metal")
    args.out.mkdir(parents=True, exist_ok=True)
    monitor = nullcontext()
    if args.macmon:
        from .power import Monitor

        monitor = Monitor(args.macmon, args.out / "power.jsonl")
    audio = json.loads(args.voices.read_bytes())
    roles = [audio[int(i)] for i in args.speakers.split(",")]
    corpus = [line.split("\t", 1)[1] for line in args.corpus.read_text(encoding="utf-8").splitlines() if line]
    model = args.model.resolve(strict=True)
    notes = dict(
        model=digest(model / "manifest.json"),
        sdk=streamvox.__version__,
        seed=args.seed,
        corpus=digest(args.corpus),
        voices={r["id"]: r["sha256"] for r in roles},
    )
    if (args.out / "conditions.json").exists() and json.loads(
        (args.out / "conditions.json").read_bytes()
    ) != notes:
        raise ValueError("Benchmark inputs have changed")
    write(args.out / "conditions.json", notes)
    times = {}
    rows = []
    clock = time.perf_counter
    with monitor, Memory() as memory, (args.out / "requests.jsonl").open("w", encoding="utf-8") as log:
        start = clock()
        with streamvox.TTSEngine(model=str(model), voice_store_dir=args.out / "voices") as engine:
            load = clock() - start
            actual = engine.actual_backends
            if not (actual.get("mlx") or actual.get("llama") == "metal"):
                raise ValueError(f"Expected GPU, got {actual}")
            print("ready", round(load, 3), actual, flush=True)
            for v in roles:
                if digest(v["reference"]) != v["sha256"]:
                    raise ValueError("Edited voice")
                begin = clock()
                if v["id"] not in engine.list_voices():
                    engine.create_voice(
                        v["id"], audio_path=v["reference"], prompt_text=v["prompt"], persist=True
                    )
                engine.preload_voice(v["id"])
                times[v["id"]] = clock() - begin

            items = sequence([v["id"] for v in roles], corpus, args.cycles)
            for i, (role, ix, text, stop) in enumerate(items):
                t = clock()
                samples = chunks = 0
                at = None
                pcm = hashlib.sha256()
                with closing(engine.stream(text, voice=role, seed=args.seed)) as stream:
                    for block in stream:
                        if not block.size:
                            continue
                        if at is None:
                            at = clock()
                        if not np.all(np.isfinite(block)):
                            raise ValueError("Non-finite audio")
                        samples += block.size
                        pcm.update(np.clip(np.rint(block * 32768), -32768, 32767).astype("<i2").tobytes())
                        chunks += 1
                        last = clock()
                        if chunks == stop:
                            break
                done = clock()
                if at is None or (stop and stop != chunks):
                    raise ValueError(f"Premature end of stream {role} {ix}")
                telemetry = engine.last_telemetry
                row = dict(
                    case=f"{role}-{ix:03d}",
                    stopped=bool(stop),
                    pcm=pcm.hexdigest(),
                    chunks=chunks,
                    samples=samples,
                    first_ms=1e3 * (at - t),
                    finish_ms=1e3 * (done - last),
                    elapsed_s=done - t,
                    second=t - start,
                    rtf=(done - t) * engine.sample_rate / samples,
                    prefix_hit=telemetry.prefix_cache_hit,
                    prefill_ms=telemetry.prefill_ms,
                    ar_ms=telemetry.ar_ms,
                    vocoder_ms=telemetry.vocoder_ms,
                    mlx_active_mib=mx.get_active_memory() / 2**20,
                    mlx_cache_mib=mx.get_cache_memory() / 2**20,
                    footprint_mib=memory.sample(),
                    rss_mib=memory.rss,
                )
                rows.append(row)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if i < 8 or (i + 1) % 32 == 0:
                    print(i + 1, row["case"], stop, round(row["first_ms"], 1), row["footprint_mib"], flush=True)
                if (args.out / "STOP").exists():
                    break
            result = dict(
                load_s=load,
                enrollment_s=times,
                actual=actual,
                elapsed_s=clock() - start,
                repeatability=repeatability(rows),
                first=rows[0],
                peak_mib=memory.peak / 2**20,
                mlx_peak_mib=mx.get_peak_memory() / 2**20,
                rss_peak_mib=memory.peak_rss,
            )
            complete = [r for r in rows[1:] if not r["stopped"]]
            windows = {
                "all": complete,
                "first_quarter": complete[: len(complete) // 4],
                "last_quarter": complete[-max(1, len(complete) // 4) :],
            }
            for key, records in windows.items():
                result[key] = {
                    k: stats(row[k] for row in records)
                    for k in (
                        "first_ms",
                        "rtf",
                        "mlx_active_mib",
                        "mlx_cache_mib",
                        "footprint_mib",
                        "rss_mib",
                        "ar_ms",
                        "vocoder_ms",
                        "prefill_ms",
                        "prefix_hit",
                    )
                }
            result["cancel_ms"] = stats(r["finish_ms"] for r in rows if r["stopped"])
            write(args.out / "summary.json", result)
            print("complete", result["repeatability"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "voices", "model"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--macmon", type=Path)
    p.add_argument("--speakers", default="0,1,2,3,4,5")
    p.add_argument("--cycles", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.tsv"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
