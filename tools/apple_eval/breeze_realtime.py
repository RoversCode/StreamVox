"""Measure a local Breeze checkpoint and save WAVs + unbuffered packet traces.

Run the original, realtime and same-weight MLX control in separate processes.
No speaker files are created or changed. Measurements stay in a new directory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from streamvox.realtime import TurnTiming, assess_realtime

from .generate import digest, measure, write


def summarize(rows):
    if not rows:
        raise ValueError("No complete responses")
    timing = assess_realtime(
        TurnTiming(
            audio_ms=r["audio_s"] * 1000,
            elapsed_ms=r["elapsed_s"] * 1000,
            onset_ms=r["first_ms"],
            gap_ms=r["deficit_ms"],
        )
        for r in rows
    )
    p50, p95 = np.percentile([r["first_ms"] for r in rows], [50, 95])
    return dict(
        samples=timing.samples,
        rtf=timing.rtf,
        supported=timing.supported,
        first_ms=dict(p50=float(p50), p95=float(p95)),
        audio_s=sum(r["audio_s"] for r in rows),
        elapsed_s=sum(r["elapsed_s"] for r in rows),
        rtf_at_least_one=sum(r["elapsed_s"] >= r["audio_s"] for r in rows),
        interruptions=timing.interruptions,
        max_gap_ms=max(r["deficit_ms"] for r in rows),
    )


def _cases(args):
    from streamvox.breeze_realtime import MANDARIN_INSTRUCTION

    if args.corpus == "style":
        if args.mandarin:
            raise ValueError("Style and Mandarin guidance use separate instructions")
        from .expression import conditions, apply

        pairs = conditions()
    else:
        corpus = "breeze_language.tsv" if args.corpus == "language" else "corpus.tsv"
        pairs = [row.split("\t", 1) for row in Path(__file__).with_name(corpus).read_text().splitlines()]
    indices = args.indices if args.indices is not None else range(len(pairs))
    for ix in indices:
        if ix < 0 or ix >= len(pairs):
            raise ValueError("Index outside the selected corpus")
        category, text = pairs[ix]
        options = {"instruction": MANDARIN_INSTRUCTION} if args.mandarin else {}
        if args.corpus == "style":
            text, options = apply("breeze-tts-2-gguf", category, text, {})
        yield ix, category, text, options


def main():
    from streamvox import TTSEngine, __version__
    from streamvox.assets.model_bundle import load_local_manifest
    from streamvox.breeze_realtime import FAMILY, VARIANT, default_path
    from streamvox.variants import manifest_id
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--voice-dir", type=Path)
    parser.add_argument(
        "--voices", nargs="+", help="Existing Breeze prompt IDs; omit for unprompted synthesis"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[17])
    parser.add_argument("--corpus", choices=("language", "dialogue", "style"), default="language")
    parser.add_argument("--mandarin", action="store_true", help="Use the Mandarin reading instruction")
    parser.add_argument("--indices", type=int, nargs="+", help="Zero-based")
    mode = parser.add_mutually_exclusive_group()
    parser.set_defaults(sdk_mode="realtime")
    mode.add_argument(
        "--standard",
        dest="sdk_mode",
        action="store_const",
        const="standard",
        help="Use the original Breeze checkpoint",
    )
    mode.add_argument(
        "--mlx-projections",
        dest="sdk_mode",
        action="store_const",
        const="mlx-projections",
        help="Control: run the realtime checkpoint with stock MLX projections and serial CFG",
    )
    args = parser.parse_args()
    standard = args.sdk_mode == "standard"
    if standard and not args.model:
        parser.error("--standard requires --model")
    model = (args.model or default_path()).expanduser().resolve(strict=True)
    expected = FAMILY if standard else VARIANT
    if manifest_id(load_local_manifest(model)) != expected:
        parser.error(f"Selected benchmark requires {expected}")
    manifest = digest(model / "manifest.json")
    cases = list(_cases(args))
    args.out.mkdir(parents=True, exist_ok=False)
    mx.reset_peak_memory()
    then = time.perf_counter()
    registry = None
    if args.sdk_mode == "mlx-projections":
        # A private stock family bypasses the specialized projections, while
        # preserving the exact same quantized checkpoint, decoder and sampler.
        from streamvox.families.breeze.family import BreezeTTS2GGUFFamily
        from streamvox.families.registry import FamilyRegistry

        registry = FamilyRegistry()
        registry.register(BreezeTTS2GGUFFamily())
    engine = TTSEngine(
        model=model,
        variant="original" if standard else "realtime",
        registry=registry,
        voice_store_dir=args.voice_dir,
        precision="apple_mixed",
        fast_verify=True,
    )
    load_s = time.perf_counter() - then
    rows = []
    with engine:
        for voice in args.voices or [None]:
            if voice is not None:
                engine.preload_voice(voice)
            for seed in args.seeds:
                for ix, category, text, options in cases:
                    stem = f"clip-{len(rows):04d}"
                    row = measure(engine, voice, text, seed, options, args.out / (stem + ".wav"))
                    row.update(role=voice, ix=ix, category=category, text=text, seed=seed, options=options)
                    rows.append(row)
                    write(args.out / (stem + ".json"), row)
                    print(stem, row["rtf"], row["first_ms"], row["deficit_ms"], flush=True)
        stats = summarize(rows)
        stats.update(
            manifest=manifest,
            sdk=__version__,
            mlx=mx.__version__,
            model_id=engine.model_id,
            sdk_mode=args.sdk_mode,
            gpu=mx.device_info()["device_name"],
            mlx_peak_mib=mx.get_peak_memory() / 2**20,
            load_s=load_s,
            corpus=args.corpus,
            rate=engine.sample_rate,
        )
        write(args.out / "results.json", stats)
        print(stats, flush=True)


if __name__ == "__main__":
    main()
