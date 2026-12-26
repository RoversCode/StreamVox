"""用 Windows 正式 wheel 逐句测量首包、播放缺口、进程工作集和 NVIDIA 显存。

在独立的 CPython 3.12 环境用 python -I tools/benchmark_windows.py 运行。
一次执行测一个模型和一个种子，按顺序消费流。计时与 Mac 使用同一份 measure()。
"""

from __future__ import annotations

import argparse
import ctypes as c
from ctypes import wintypes
import json
import os
from pathlib import Path
import platform
import runpy
import sys
import threading
import time

DEFAULT_INDICES = "0,1,2,5,6,7,8,9,13,14,15,16,17,21,22,23,24,25,26,29,30"
SHARED = Path(__file__).resolve().parent / "apple_eval"
MIB = 1024**2


class _ProcessMemory(c.Structure):
    # PROCESS_MEMORY_COUNTERS: DWORD cb, DWORD PageFaultCount, then eight SIZE_T values.
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("page_faults", wintypes.DWORD),
        ("peak_working_set", c.c_size_t),
        ("working_set", c.c_size_t),
        ("other", c.c_size_t * 6),
    ]


def peak_working_set_mib():
    kernel = c.WinDLL("kernel32", use_last_error=True)
    psapi = c.WinDLL("psapi", use_last_error=True)
    kernel.GetCurrentProcess.argtypes = []
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    query = psapi.GetProcessMemoryInfo
    query.argtypes = (wintypes.HANDLE, c.POINTER(_ProcessMemory), wintypes.DWORD)
    query.restype = wintypes.BOOL
    data = _ProcessMemory()
    data.cb = c.sizeof(data)
    if not query(kernel.GetCurrentProcess(), c.byref(data), data.cb):
        raise c.WinError(c.get_last_error())
    if not 0 < data.working_set <= data.peak_working_set:
        raise RuntimeError("Windows 工作集数据无效")
    return data.peak_working_set / MIB


class _GpuMemory(c.Structure):
    _fields_ = [("version", c.c_uint)] + [
        (k, c.c_ulonglong) for k in ("total", "reserved", "free", "used")
    ]


class _GpuUse(c.Structure):
    _fields_ = [(k, c.c_uint) for k in ("gpu", "memory")]


class Nvidia:
    """单卡 NVML 采样。记录整卡值，桌面应用和其他进程也会影响读数。"""

    def __init__(self):
        self.lib = c.WinDLL(str(Path(os.environ["SystemRoot"]) / "System32" / "nvml.dll"))
        self.device = c.c_void_p()

    def call(self, symbol, *args):
        status = getattr(self.lib, symbol)(*args)
        if status:
            raise RuntimeError(f"{symbol} failed (NVML {status})")

    def __enter__(self):
        self.call("nvmlInit_v2")
        try:
            count = c.c_uint()
            self.call("nvmlDeviceGetCount_v2", c.byref(count))
            if count.value != 1:
                raise RuntimeError("此测试需要单张 NVIDIA 显卡，避免设备索引映射错误")
            self.call("nvmlDeviceGetHandleByIndex_v2", 0, c.byref(self.device))
            name = c.create_string_buffer(128)
            self.call("nvmlDeviceGetName", self.device, name, len(name))
            self.name = name.value.decode()
            return self
        except BaseException:
            self.call("nvmlShutdown")
            raise

    def __exit__(self, *exc):
        self.call("nvmlShutdown")

    def read(self):
        mem, use, power = _GpuMemory(), _GpuUse(), c.c_uint()
        # NVML v1 包含驱动预留量。v2 的 used 可直接与 nvidia-smi 的 memory.used 核对。
        mem.version = c.sizeof(mem) | (2 << 24)
        self.call("nvmlDeviceGetMemoryInfo_v2", self.device, c.byref(mem))
        self.call("nvmlDeviceGetUtilizationRates", self.device, c.byref(use))
        self.call("nvmlDeviceGetPowerUsage", self.device, c.byref(power))
        return mem.used / MIB, use.gpu, power.value / 1000


def summarize(samples, intervals, cores):
    """按采样区间与合成区间的交集加权。进程 CPU 时间按整机逻辑处理器数归一。"""
    if not intervals or len(samples) < 2 or cores < 1:
        raise ValueError("无有效测量")
    nominal = sum(b - a for a, b in intervals)
    active = cpu = gpu = power = 0.0
    for left, right in zip(samples, samples[1:]):
        dt = right[0] - left[0]
        if dt <= 0 or right[1] < left[1]:
            raise ValueError("采样时间错误")
        overlap = sum(max(0, min(right[0], b) - max(left[0], a)) for a, b in intervals)
        active += overlap
        cpu += (right[1] - left[1]) * overlap / dt
        if len(right) > 2:
            gpu += right[3] * overlap
            power += right[4] * overlap
    if not active or abs(active - nominal) > 1e-5:
        raise ValueError("采样未覆盖全部合成请求")
    result = {"process_cpu_pct": 100 * cpu / cores / active, "sample_count": len(samples)}
    if len(samples[0]) > 2:
        baseline = samples[0][2]
        peak = max(r[2] for r in samples)
        result.update(
            gpu_baseline_mib=baseline, gpu_peak_mib=peak, gpu_delta_mib=peak - baseline,
            gpu_active_pct=gpu / active, gpu_power_w=power / active,
        )
    return result


class Sampler:
    def __init__(self, gpu):
        self.gpu = gpu
        self.samples = []
        self.done = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def sample(self):
        device = self.gpu.read() if self.gpu else ()
        self.samples.append((time.perf_counter(), time.process_time(), *device))

    def loop(self):
        try:
            while not self.done.wait(0.1):
                self.sample()
        except Exception as exc:
            self.error = exc

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()
        if self.error:
            raise self.error
        self.sample()


def benchmark(args):
    from contextlib import nullcontext

    import numpy as np
    import streamvox

    shared = runpy.run_path(str(SHARED / "generate.py"))
    digest, measure, write = (shared[k] for k in ("digest", "measure", "write"))
    corpus = [s.split("\t", 1)[1] for s in args.corpus.read_text(encoding="utf-8").splitlines() if s]
    indices = [int(k) for k in args.sentences.split(",")]
    options = json.loads(args.options)
    if len(indices) < 2 or any(i < 0 or i >= len(corpus) for i in indices):
        raise ValueError("至少提供一条首次请求和一条热请求，语料从 0 编号")
    if not isinstance(options, dict):
        raise ValueError("合成参数需要 JSON 对象")
    if bool(args.reference_audio) != bool(args.reference_text.strip()):
        raise ValueError("参考音和转写须同时提供或同时省略")
    model = args.model.resolve(strict=True)
    ref = args.reference_audio.resolve(strict=True) if args.reference_audio else None
    out = args.output
    config = dict(
        sdk=streamvox.__version__, python=platform.python_version(), os=platform.version(),
        cpu_threads=os.cpu_count(), seed=args.seed, indices=indices, options=options,
        corpus=digest(args.corpus), reference=digest(ref) if ref else None,
        model_manifest=digest(model / "manifest.json"),
    )
    cuda = args.backend == "cuda"
    out.mkdir(parents=True, exist_ok=False)
    metrics, bounds = [], []
    with Nvidia() if cuda else nullcontext() as gpu:
        if gpu:
            config["gpu"] = gpu.name
        with Sampler(gpu) as sampler:
            start = time.perf_counter()
            with streamvox.TTSEngine(
                model=model, device="gpu:0" if cuda else "cpu", llama_backend=args.backend,
                onnx_provider=args.backend, precision=args.precision, voice_store_dir=out / "voices",
            ) as engine:
                config["load_s"] = time.perf_counter() - start
                config["backends"] = engine.actual_backends
                config["model_id"] = engine.model_id
                config["precision"] = engine.precision.value
                config["metadata"] = {
                    k: v for k, v in engine.runtime_info.metadata.items()
                    if k in {"engine_mode", "predictor_mode", "slow_subset_head", "text_encoder_bf16",
                             "depth_split_heads", "locdit_asset", "locenc_asset", "native_core", "fast_verified"}
                }
                if any(config["backends"].get(k) != args.backend for k in ("llama", "onnx")):
                    raise RuntimeError(f"实际后端与请求不符 {config['backends']}")
                config["voice_s"] = None
                if ref:
                    start = time.perf_counter()
                    engine.create_voice("demo", audio_path=str(ref), prompt_text=args.reference_text, persist=True)
                    engine.preload_voice("demo")
                    config["voice_s"] = time.perf_counter() - start
                write(out / "settings.json", config)
                for ordinal, ix in enumerate(indices):
                    wav = out / f"{ordinal:03}.wav"
                    start = time.perf_counter()
                    row = measure(engine, "demo" if ref else None, corpus[ix], args.seed, options, wav)
                    bounds.append((start, start + row["elapsed_s"]))
                    if not np.any(np.fromfile(wav, dtype="<i2", offset=44)):
                        raise ValueError("输出全静音")
                    row.update(ix=ix, ordinal=ordinal)
                    write(wav.with_suffix(".json"), row)
                    metrics.append(row)
                    print(ordinal, ix, row["first_ms"], row["rtf"], row["deficit_ms"], flush=True)
        result = summarize(sampler.samples, bounds, config["cpu_threads"])
        result["peak_working_set_mib"] = peak_working_set_mib()
        write(out / "samples.json", dict(samples=sampler.samples, intervals=bounds))
    hot = metrics[1:]
    result.update(
        first_ms=metrics[0]["first_ms"],
        hot_p50_ms=float(np.percentile([r["first_ms"] for r in hot], 50)),
        hot_p95_ms=float(np.percentile([r["first_ms"] for r in hot], 95)),
        rtf=sum(r["elapsed_s"] for r in hot) / sum(r["audio_s"] for r in hot),
        gaps=sum(r["deficit_ms"] > 80 for r in hot),
    )
    write(out / "result.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="已安装的通用模型目录")
    parser.add_argument("--reference-audio", type=Path)
    parser.add_argument("--reference-text", default="")
    parser.add_argument("--corpus", type=Path, default=SHARED / "corpus.tsv")
    parser.add_argument("--sentences", default=DEFAULT_INDICES)
    parser.add_argument("--backend", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("lossless", "native_bf16"), default="lossless")
    parser.add_argument("--options", default="{}", help="传给 stream() 的 JSON 参数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="新目录，含本地音色、WAV 和时序")
    args = parser.parse_args()
    if sys.platform != "win32" or c.sizeof(c.c_void_p) != 8:
        parser.error("请使用 Windows x64 Python")
    benchmark(args)


if __name__ == "__main__":
    main()
