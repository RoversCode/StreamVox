"""一次进程只测一个模型的一种音色条件。计时沿用原生 Mac 和 Windows 基准的语料与首包定义。"""

from __future__ import annotations

import argparse
import json
import os
import platform
import runpy
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent


def summarize(runs):
    if not runs or any(len(run["requests"]) < 2 for run in runs):
        raise ValueError("每轮需要一句首次请求和至少一句热请求")
    hot = [r for run in runs for r in run["requests"][1:]]
    timings = [r["first_ms"] for r in hot]
    keys = set.intersection(*(set(run["peak_mib"]) for run in runs))
    return {
        "hot_count": len(hot),
        "load_s": [run["load_s"] for run in runs],
        "voice_s": [run["voice_s"] for run in runs],
        "cold_ms": [run["requests"][0]["first_ms"] for run in runs],
        "first_p50_ms": round(float(np.median(timings)), 2),
        "first_p95_ms": round(float(np.percentile(timings, 95)), 2),
        "packet_audio_ms": round(float(np.median([r["packet_audio_ms"] for r in hot])), 2),
        "onset_p50_ms": round(float(np.median([r["onset_ms"] for r in hot])), 2),
        "rtf": round(sum(r["elapsed_s"] for r in hot) / sum(r["audio_s"] for r in hot), 5),
        "gaps_over_80ms": sum(r["deficit_ms"] > 80 for r in hot),
        "peak_mib": {key: max(run["peak_mib"][key] for run in runs) for key in sorted(keys)},
        "synthesis_peak_mib": max(run["synthesis_peak_mib"] for run in runs),
    }


def benchmark(args):
    import streamvox

    apple = sys.platform == "darwin"
    shared = runpy.run_path(str(HERE / "apple_eval" / "generate.py"))
    win = runpy.run_path(str(HERE / "benchmark_windows.py"))
    sentences = [
        line.split("\t", 1)[1] for line in args.corpus.read_text(encoding="utf-8").splitlines() if line
    ]
    indices = [int(n) for n in win["DEFAULT_INDICES"].split(",")]
    if args.mode == "reference" and args.model != "ZONOS3":
        raise ValueError("音频前缀仅适用于 ZONOS3")
    if args.mode == "continuation" and (args.model != "Ming-3.0-TTS" or not args.transcript.strip()):
        raise ValueError("Ming 续读需要准确的 --transcript")
    if not apple and sys.platform != "win32":
        raise ValueError("此资源基准使用 macOS 的 MLX 或 Windows 的单卡 NVML")
    data = {
        "model": args.model,
        "mode": args.mode,
        "platform": platform.system(),
        "sdk": streamvox.__version__,
        "python": platform.python_version(),
        "seed": args.seed,
        "reference_sha256": shared["digest"](args.audio),
        "corpus_sha256": shared["digest"](args.corpus),
        "peak_mib": {},
        "requests": [],
    }
    if apple:
        import mlx.core as mx

        data["gpu"] = mx.device_info()["device_name"]
    args.out.mkdir(parents=True, exist_ok=False)
    intervals = []
    with ExitStack() as stack:
        tmp = Path(stack.enter_context(TemporaryDirectory()))
        if apple:
            monitor = stack.enter_context(shared["Memory"]())
            stack.enter_context(shared["power_monitor"](args.macmon, args.out / "gpu.jsonl"))
            monitor.sample()
        else:
            card = stack.enter_context(win["Nvidia"]())
            data["gpu"] = card.name
            sampler = stack.enter_context(win["Sampler"](card))
        start = time.perf_counter()
        with streamvox.TTSEngine(args.model, device="gpu", voice_store_dir=tmp) as engine:
            data["load_s"] = round(time.perf_counter() - start, 4)
            data["backends"] = engine.actual_backends
            if not data["backends"].get("mlx" if apple else "cuda"):
                raise RuntimeError("未使用预期的加速后端")
            create = {}
            if args.mode == "continuation":
                create["prompt_text"] = args.transcript
            elif args.mode == "reference":
                create["speaker_mode"] = "reference"
            start = time.perf_counter()
            voice = engine.create_voice("demo", audio_path=str(args.audio), persist=False, **create)
            data["voice_s"] = round(time.perf_counter() - start, 4)
            if apple:
                monitor.sample()
                setup_peak = mx.get_peak_memory()
                mx.reset_peak_memory()
            else:
                sampler.sample()
                setup_count = len(sampler.samples) - 1
            for i, idx in enumerate(indices):
                target = (args.out if args.save_audio else tmp) / f"{i:02d}.wav"
                start = time.perf_counter()
                row = shared["measure"](
                    engine, voice, sentences[idx], args.seed, {"mode": args.mode}, target
                )
                intervals.append((start, start + row["elapsed_s"]))
                x = np.fromfile(target, dtype="<i2", offset=44)
                hits = np.flatnonzero(np.abs(x.astype(np.int32)) > 327.68)
                if not hits.size:
                    raise ValueError(f"第 {i} 条没有可听见的声音")
                row.update(
                    index=idx,
                    packet_audio_ms=round(row["chunks"][0][1] * 1000 / row["rate"], 3),
                    onset_ms=round(row["first_ms"] + int(hits[0]) * 1000 / row["rate"], 3),
                )
                data["requests"].append(row)
                print(i, idx, row["first_ms"], row["rtf"], row["deficit_ms"], flush=True)
            if apple:
                monitor.sample()
                data["synthesis_peak_mib"] = round(mx.get_peak_memory() / 2**20, 2)
                data["peak_mib"].update(
                    mlx=round(max(setup_peak, mx.get_peak_memory()) / 2**20, 2),
                    rss=monitor.peak_rss,
                    footprint=round(monitor.peak / 2**20, 2),
                )
            else:
                sampler.sample()
                data["synthesis_peak_mib"] = round(
                    max(row[2] for row in sampler.samples[setup_count:]) - sampler.samples[0][2], 2
                )
                data["peak_mib"]["working_set"] = round(win["peak_working_set_mib"](), 2)
    if apple and args.macmon:
        samples = [json.loads(line) for line in (args.out / "gpu.jsonl").read_text().splitlines()]
        data["peak_mib"]["device_gpu"] = round(max(row["gpu_mem_in_use"] for row in samples) / 2**20, 2)
    if not apple:
        gpu = win["summarize"](sampler.samples, intervals, os.cpu_count())
        data["peak_mib"]["gpu_delta"] = round(gpu["gpu_delta_mib"], 2)
        data["device"] = gpu
    shared["write"](args.out / "results.json", data)
    print(json.dumps(summarize([data]), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["ZONOS3", "Ming-3.0-TTS"])
    parser.add_argument("--mode", default="embedding", choices=["embedding", "reference", "continuation"])
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--transcript", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--save-audio", action="store_true")
    parser.add_argument("--macmon", type=Path)
    parser.add_argument("--corpus", type=Path, default=HERE / "apple_eval" / "corpus.tsv")
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()
