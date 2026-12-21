"""Paired streaming evaluation from a fixed local bundle and a hashed reference set."""

from __future__ import annotations

import argparse
from contextlib import closing
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import threading
import time
import wave

import numpy as np

CLOCK = time.perf_counter


class Usage(ctypes.Structure):
    _fields_ = (
        [("uuid", ctypes.c_uint8 * 16)]
        + [
            (field, ctypes.c_uint64)
            for field in (
                "user",
                "system",
                "idle",
                "interrupts",
                "pageins",
                "wired",
                "rss",
                "footprint",
                "start",
                "exit",
            )
        ]
        + [
            ("reserved_v1_3", ctypes.c_uint64 * 18),
            ("lifetime_peak", ctypes.c_uint64),
            ("reserved_v4_5", ctypes.c_uint64 * 11),
            ("energy_nj", ctypes.c_uint64),
            ("trailing", ctypes.c_uint64 * 15),
        ]
    )


class Memory:
    def __init__(self):
        self.peak = self.rss = self.peak_rss = self.energy_nj = 0
        self.done = threading.Event()
        self.proc = ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage
        self.proc.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(Usage))
        self.proc.restype = ctypes.c_int
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def sample(self):
        result = Usage()
        if self.proc(os.getpid(), 6, ctypes.byref(result)) and self.proc(os.getpid(), 0, ctypes.byref(result)):
            raise RuntimeError("proc_pid_rusage")
        self.rss = round(result.rss / 2**20, 2)
        self.peak_rss = max(self.rss, self.peak_rss)
        self.energy_nj = result.energy_nj
        self.peak = max(result.footprint, self.peak, result.lifetime_peak)
        return round(result.footprint / 2**20, 2)

    def monitor(self):
        while not self.done.wait(0.1):
            self.sample()

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.done.set()
        self.thread.join()


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, data):
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)


def power_monitor(executable, target):
    if __package__:
        from .power import Monitor
    else:
        # An isolated driver may be exercising an older, installed wheel.
        # Do not put the new SDK checkout ahead of that wheel on sys.path.
        import runpy

        Monitor = runpy.run_path(str(Path(__file__).with_name("power.py")))["Monitor"]
    return Monitor(executable, target)


def measure(engine, voice, text, seed, options, wav):
    times = []
    samples = 0
    excess = 0.0
    pcm = []
    start = CLOCK()
    with closing(engine.stream(text, voice=voice, seed=seed, **options)) as stream:
        for block in stream:
            now = (CLOCK() - start) * 1000
            if not block.size:
                continue
            if not times:
                first = now
                first_telemetry = getattr(engine, "last_telemetry", None)
                prefill_at_first = getattr(first_telemetry, "prefill_ms", 0.0)
                packet_ms = getattr(first_telemetry, "first_chunk_ms", 0.0)
                schedule = tuple(getattr(first_telemetry, "packet_schedule_ms", ()))
            excess = max(excess, now - first - samples * 1000 / engine.sample_rate)
            samples += block.size
            times.append([round(now, 3), int(block.size)])
            pcm.append(block.copy())
    elapsed = CLOCK() - start
    if not samples:
        raise ValueError("empty synthesis")
    x = np.concatenate(pcm).reshape(-1)
    if not np.all(np.isfinite(x)):
        raise ValueError("non-finite synthesis")
    rate = engine.sample_rate
    with wave.open(str(wav), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(np.clip(np.rint(x * 32768), -32768, 32767).astype("<i2").tobytes())
    return dict(
        rate=rate,
        first_ms=round(first, 3),
        audio_s=samples / rate,
        elapsed_s=round(elapsed, 6),
        rtf=round(elapsed * rate / samples, 6),
        deficit_ms=round(excess, 2),
        clipped=float(np.mean(np.abs(x) >= 1)),
        prefill_ms=round(engine.last_telemetry.prefill_ms, 3),
        packet_schedule_ms=list(schedule),
        initial_decode_ms=round(max(0.0, packet_ms - prefill_at_first), 3),
        frames=int(engine.last_telemetry.frames_generated),
        chunks=times,
        sha256=digest(wav),
    )


def run(args, *, experiment=None):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("Run on Apple Silicon")
    import streamvox
    import mlx.core as mx

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    corpus = [
        line.split("\t", 1) for line in args.corpus.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if args.expression:
        from .expression import conditions

        corpus = conditions()
    fingerprints = {}
    for entry in voices:
        if not entry["id"].replace("-", "").replace("_", "").isalnum():
            raise ValueError("invalid reference ID")
        sha = digest(entry["reference"])
        if sha != entry["sha256"] or entry["id"] in fingerprints:
            raise ValueError("unmatched or duplicate reference")
        fingerprints[entry["id"]] = [sha, entry["prompt"]]
    seeds = [int(x) for x in args.seeds.split(",")]
    voices = [voices[i] for i in map(int, args.speakers.split(","))]
    indices = [int(v) for v in args.sentences.split(",")] if args.sentences else list(range(len(corpus)))
    model = args.model.resolve(strict=True)
    options = json.loads(args.options)
    config = dict(
        model_manifest=digest(model / "manifest.json"),
        corpus=digest(args.corpus),
        references=fingerprints,
        sdk=streamvox.__version__,
        requested_precision=args.precision,
        options=options,
    )
    if args.expression:
        from .expression import apply

        model_name = json.loads((model / "manifest.json").read_bytes())["model"]
        deliveries = [apply(model_name, k, text, options) for k, text in corpus]
        config["corpus"] = hashlib.sha256(
            json.dumps([corpus, deliveries], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
    if args.moss_filter:
        if json.loads((model / "manifest.json").read_bytes())["model"] != "moss-tts-nano-onnx":
            raise ValueError("The resampler control is for MOSS only")
        config["reference_filter"] = args.moss_filter
    if experiment is not None:
        config["experiment"] = experiment
    if (root / "settings.json").exists():
        if json.loads((root / "settings.json").read_text(encoding="utf-8")) != config:
            raise ValueError("refusing to mix different conditions")
    else:
        write(root / "settings.json", config)
    serial = time.time_ns()
    from contextlib import nullcontext

    monitor = nullcontext()
    if args.macmon:
        monitor = power_monitor(args.macmon, root / f"power-{serial}.jsonl")
    with monitor, Memory() as memory:
        started = CLOCK()
        with streamvox.TTSEngine(
            model=model,
            device="gpu",
            llama_backend="metal",
            onnx_provider="cpu",
            precision=args.precision,
            voice_store_dir=root / "voices",
        ) as engine:
            loaded = CLOCK()
            actual = engine.actual_backends
            if not (actual.get("mlx") or actual.get("llama") == "metal"):
                raise RuntimeError(f"not on GPU {actual}")
            launch = dict(
                load_s=round(loaded - started, 4),
                footprint_mib=memory.sample(),
                backends=actual,
                model=engine.model,
                precision=engine.precision.value,
                mode=engine.runtime_info.metadata.get("engine_mode"),
                prompt_s={},
                os=platform.mac_ver()[0],
            )
            print("LOADED", launch, flush=True)
            pending = []
            for epoch in range(args.repeat):
                for seed in seeds:
                    for v in voices:
                        for i in indices:
                            key = f"{v['id']}-{i:03d}-{seed}-{epoch:03d}"
                            record = root / (key + ".json")
                            wav = root / (key + ".wav")
                            if record.exists() and not args.retry:
                                old = json.loads(record.read_bytes())
                                if "error" in old or (wav.is_file() and old["sha256"] == digest(wav)):
                                    continue
                            pending.append((v, i, seed, epoch, record, wav))
            prior = None
            for ordinal, (v, i, seed, epoch, record, wav) in enumerate(pending):
                voice = v["id"]
                if prior != voice:
                    t = CLOCK()
                    if voice not in engine.list_voices():
                        if args.moss_filter:
                            from .moss_frontend import audio

                            engine.create_voice(
                                voice,
                                audio_data=audio(v["reference"], args.moss_filter),
                                sample_rate=48000,
                                prompt_text=v["prompt"],
                                persist=True,
                            )
                        else:
                            engine.create_voice(
                                voice, audio_path=v["reference"], prompt_text=v["prompt"], persist=True
                            )
                    engine.preload_voice(voice)
                    launch["prompt_s"].setdefault(voice, []).append(round(CLOCK() - t, 5))
                    prior = voice
                category, text = corpus[i]
                base = dict(
                    role=voice,
                    gender=v["gender"],
                    ix=i,
                    category=category,
                    text=text,
                    seed=seed,
                    cycle=epoch,
                    session=serial,
                    ordinal=ordinal,
                    unix=time.time(),
                )
                try:
                    if args.expression:
                        spoken, controls = deliveries[i]
                        base["direction"] = dict(spoken=spoken, options=controls)
                    else:
                        spoken, controls = text, options
                    result = measure(engine, voice, spoken, seed, controls, wav)
                    print(
                        "RUN",
                        ordinal + 1,
                        len(pending),
                        wav.stem,
                        result["first_ms"],
                        round(result["rtf"], 3),
                        round(result["audio_s"], 2),
                        result["deficit_ms"],
                        flush=True,
                    )
                except Exception as error:
                    result = {"error": f"{type(error).__name__}: {error}"}
                    print("ERROR", wav.stem, result["error"][:180], flush=True)
                    if args.strict:
                        raise
                write(
                    record,
                    dict(
                        **base,
                        **result,
                        footprint_mib=memory.sample(),
                        rss_mib=memory.rss,
                        proc_energy_nj=memory.energy_nj,
                        mlx_mib=round(mx.get_active_memory() / 2**20, 2),
                    ),
                )
                launch.update(
                    peak_rss_mib=memory.peak_rss,
                    peak_mib=round(memory.peak / 2**20, 2),
                    mlx_peak_mib=round(mx.get_peak_memory() / 2**20, 2),
                )
                write(root / f"run-{serial}.json", launch)
                if (root / "STOP").exists():
                    return


def main(*, experiment=None):
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "output", "voices"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.tsv"))
    p.add_argument(
        "--expression", action="store_true", help="Use matched direction prompts instead of the main corpus"
    )
    p.add_argument("--moss-filter", choices=["torchaudio", "numpy"])
    p.add_argument("--seeds", default="42,1387,2026")
    p.add_argument("--sentences")
    p.add_argument("--speakers", default="0,1,2,3,4,5")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--macmon", type=Path, help="Optional macmon executable for system-wide GPU and energy counters"
    )
    p.add_argument("--precision")
    p.add_argument("--options", default="{}")
    p.add_argument("--retry", action="store_true", help="regenerate even if present")
    p.add_argument("--strict", action="store_true", help="abort on first synthesis error")
    run(p.parse_args(), experiment=experiment)


if __name__ == "__main__":
    main()
