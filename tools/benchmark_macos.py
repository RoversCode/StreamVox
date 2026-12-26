"""通过 StreamVox 公开接口验证本机流式语音，单独记录准备时间与音频供应时序。"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import platform
from statistics import median
import sys
import time

import numpy as np


def measure_stream(chunks, rate: int, *, clock=time.perf_counter):
    """记录每个非空块的到达时间和时长，测量结束后才拼接或保存音频。"""
    start = clock()
    first = None
    total = 0
    extra = 0.0
    trace = []
    parts = []
    for pcm in chunks:
        if not pcm.size:
            continue
        now = clock() - start
        if pcm.ndim != 1 or not np.isfinite(pcm).all():
            raise ValueError("输出必须是有限的单声道音频")
        if first is None:
            first = now
        # 到达时刻减去此前可播放的总时长，取峰值即本句从头连续播放所需的额外缓冲。
        extra = max(extra, now - first - total / rate)
        trace.append({"arrival_ms": round(now * 1000, 3), "samples": int(pcm.size)})
        parts.append(pcm.copy())
        total += int(pcm.size)
    elapsed = clock() - start
    if first is None:
        raise ValueError("模型未生成语音")
    audio = np.concatenate(parts)
    if not np.any(audio):
        raise ValueError("输出全部静音")
    return {
        "first_ms": round(first * 1000, 3),
        "extra_buffer_ms": round(extra * 1000, 3),
        "duration_s": round(total / rate, 5),
        "rtf": round(elapsed / (total / rate), 5),
        "chunks": trace,
    }, audio


def benchmark(args):
    import resource
    import soundfile as sf
    from streamvox import TTSEngine, __version__

    start = time.perf_counter()
    options = {key: value for key, value in (("precision", args.precision), ("device", args.device))
               if value is not None}
    with TTSEngine(model=args.model, variant=args.variant, **options) as engine:
        loaded = time.perf_counter()
        voice = engine.create_voice(
            "benchmark", audio_path=str(args.reference_audio), prompt_text=args.reference_text, persist=False,
        )
        prepared = time.perf_counter()
        report = {
            "streamvox": __version__, "macos": platform.mac_ver()[0], "arch": platform.machine(),
            "model": engine.model, "model_id": engine.model_id,
            "precision": engine.precision.value, "sample_rate": engine.sample_rate,
            "load_and_verify_s": round(loaded - start, 3), "prepare_voice_s": round(prepared - loaded, 3),
            "backends": engine.actual_backends, "seed": args.seed, "text": args.text,
        }
        runs = []
        for _ in range(args.rounds + 1):
            with closing(engine.stream(args.text, voice=voice, seed=args.seed)) as stream:
                run, audio = measure_stream(stream, engine.sample_rate)
            telemetry = engine.last_telemetry
            run["prefix_hit"] = telemetry.prefix_cache_hit
            run["prefill_ms"] = round(telemetry.prefill_ms, 3)
            run["frames"] = telemetry.frames_generated
            runs.append(run)
        report["first_request"] = runs[0]
        report["warm"] = runs[1:]
        report["warm_median"] = {
            key: round(median(run[key] for run in runs[1:]), 4)
            for key in ("first_ms", "rtf", "extra_buffer_ms")
        }
        report["max_extra_buffer_ms"] = max(run["extra_buffer_ms"] for run in runs)
        # Darwin 的 ru_maxrss 单位为字节。Metal 分配与 RSS 有交集，不能直接相加。
        report["process_peak_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
        if "mlx" in engine.actual_backends:
            import mlx.core as mx

            report["mlx_peak_mib"] = round(mx.get_peak_memory() / 2**20, 1)
        if args.wav:
            args.wav.parent.mkdir(exist_ok=True, parents=True)
            sf.write(args.wav, audio, engine.sample_rate, subtype="PCM_16")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="模型名或本地完整模型目录")
    parser.add_argument(
        "--variant", choices=("auto", "original", "realtime"), default="auto",
        help="保留指定模型版本，或显式选择原版或 Breeze 实时版",
    )
    parser.add_argument("--reference-audio", required=True, type=Path)
    parser.add_argument("--reference-text", required=True)
    parser.add_argument("--text", default="先检查一下麦克风，然后打开日历。你还可以随时叫我停下来。")
    parser.add_argument("--rounds", type=int, default=3, help="首轮之后的测量次数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--precision", choices=("lossless", "apple_mixed", "strict_fp32"))
    parser.add_argument("--device")
    parser.add_argument("--json", type=Path, help="保存逐块时序，仅含目标文本和计时数据")
    parser.add_argument("--wav", type=Path, help="可选，仅保存最后一轮音频")
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("这个工具按 macOS 的内存计数规则报告数据")
    if args.rounds < 1 or not args.reference_audio.is_file() or not args.reference_text.strip():
        parser.error("请提供参考音频和转写，轮数应大于 0")
    paths = [p.resolve() for p in (args.reference_audio, args.json, args.wav) if p is not None]
    if len(paths) != len(set(paths)):
        parser.error("参考录音与输出文件必须使用不同路径")
    if args.wav and args.wav.suffix.lower() != ".wav":
        parser.error("音频输出须为 WAV 格式")
    report = benchmark(args)
    result = json.dumps(report, ensure_ascii=False, indent=2)
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(result + "\n", encoding="utf-8")
        print(report["model_id"], report["warm_median"], args.json)
    else:
        print(result)


if __name__ == "__main__":
    main()
