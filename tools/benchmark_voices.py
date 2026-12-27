"""用两段同文单人录音复测声纹模型。默认仅记录计时和帧数，音色不落盘。"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from streamvox import TTSEngine, __version__
from streamvox.realtime import PlaybackMeter


def cases_for(model):
    data = json.loads(Path(__file__).with_name("voice_cases.json").read_text("utf-8"))
    return data[model]


def measure(engine, voices, case, target):
    chunks = []
    meter = PlaybackMeter()
    stamps = []
    samples = 0
    audible = None
    started = time.perf_counter()
    with closing(
        engine.stream(
            case["text"],
            voice=voices[case["voice"]],
            seed=case["seed"],
            max_frames=case["max_frames"],
            **case["options"],
        )
    ) as stream:
        for block in stream:
            arrival = (time.perf_counter() - started) * 1000
            meter.push(arrival, len(block) * 1000 / engine.sample_rate)
            stamps.append((arrival, len(block)))
            chunks.append(block)
            if audible is None:
                indices = np.flatnonzero(np.abs(block) > 0.01)
                if indices.size:
                    audible = samples + int(indices[0])
            samples += len(block)
    seconds = time.perf_counter() - started
    turn = meter.finish()
    if not samples or turn is None or audible is None:
        raise RuntimeError("没有可播放的音频")
    wave = np.concatenate(chunks)
    if wave.dtype != np.float32 or wave.ndim != 1 or not np.isfinite(wave).all():
        raise RuntimeError("输出含无效样本")
    if target is not None:
        sf.write(target, wave, engine.sample_rate, subtype="FLOAT")
    duration = samples / engine.sample_rate
    return {
        "first_ms": round(stamps[0][0], 3),
        "onset_ms": round(stamps[0][0] + audible * 1000 / engine.sample_rate, 3),
        "elapsed_ms": round(seconds * 1000, 3),
        "samples": samples,
        "duration": duration,
        "rtf": seconds / duration,
        "gap_ms": round(turn.gap_ms, 3),
        "frames": engine.last_telemetry.frames_generated,
        "schedule": [[round(t, 3), n] for t, n in stamps],
    }


def summarize(rows):
    return {
        "requests": len(rows),
        "first_ms_p50": round(statistics.median(row["first_ms"] for row in rows), 2),
        "onset_ms_p50": round(statistics.median(row["onset_ms"] for row in rows), 2),
        "rtf_p50": round(statistics.median(row["rtf"] for row in rows), 5),
        "total_rtf": round(sum(r["elapsed_ms"] for r in rows) / 1000 / sum(r["duration"] for r in rows), 5),
        "gaps_over_80ms": sum(r["gap_ms"] > 80 for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ZONOS3", "Ming-3.0-TTS"), required=True)
    parser.add_argument("--voice-f", type=Path, required=True, help="第一条单人录音")
    parser.add_argument("--voice-m", type=Path, required=True, help="另一人朗读同一段文字的录音")
    parser.add_argument("--transcript", help="两段录音的准确转写，Ming 续读需要")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, required=True, help="新建的输出目录")
    parser.add_argument("--save-audio", action="store_true", help="另存逐条 WAV 到输出目录")
    args = parser.parse_args()
    if args.model == "Ming-3.0-TTS" and not (args.transcript or "").strip():
        parser.error("Ming 续读需要 --transcript")
    cases = cases_for(args.model)
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    with TemporaryDirectory() as folder:
        start = time.perf_counter()
        with TTSEngine(args.model, device=args.device, voice_store_dir=folder) as engine:
            load_seconds = time.perf_counter() - start
            print(engine.actual_backends, flush=True)
            voices = {None: None}
            build_seconds = {}
            for key, path in [("F", args.voice_f), ("M", args.voice_m)]:
                start = time.perf_counter()
                voices[key] = engine.create_voice(
                    key, audio_path=str(path), prompt_text=args.transcript, persist=False
                )
                build_seconds[key] = time.perf_counter() - start
            with closing(
                engine.stream("你好，欢迎你。", voice=voices["F"], seed=187, max_frames=30)
            ) as stream:
                for _ in stream:
                    pass
            for i, case in enumerate(cases, 1):
                path = args.out / f"{i:02}.wav" if args.save_audio else None
                row = measure(engine, voices, case, path)
                rows.append(row)
                print(f"{i}/{len(cases)}  首包 {row['first_ms']:.1f} ms  RTF {row['rtf']:.3f}", flush=True)
            report = {
                "version": __version__,
                "model": engine.model,
                "sample_rate": engine.sample_rate,
                "backends": engine.actual_backends,
                "load_s": load_seconds,
                "voice_s": build_seconds,
                "summary": summarize(rows),
                "results": rows,
            }
    (args.out / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(report["summary"])


if __name__ == "__main__":
    main()
