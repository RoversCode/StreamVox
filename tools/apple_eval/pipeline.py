"""Streaming wall times on the host, not synchronous GPU dispatch times.

Only used in a dedicated profiling process. Intervals include queueing, delivery and
unavoidable readbacks. Avoid a forced mx.eval between stages. Limit calls are never changed.
"""

from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import closing, contextmanager, ExitStack
from functools import wraps
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np

from .generate import digest, write
from .report import stats


def timeline(events, elapsed):
    """Measure the union of active intervals and the time shared by two or more stages."""
    if not np.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid request duration")
    changes = []
    wall = defaultdict(list)
    for label, start, end in events:
        if not np.isfinite([start, end]).all() or not 0 <= start <= end <= elapsed:
            raise ValueError("Invalid call interval")
        changes.extend(((start, label, 1), (end, label, -1)))
        wall[label].append(end - start)
    active = defaultdict(float)
    counts = defaultdict(int)
    cursor = overlap = covered = 0.0
    for at, label, sign in sorted(changes):
        if counts:
            duration = at - cursor
            covered += duration
            if len(counts) > 1:
                overlap += duration
            for k in counts:
                active[k] += duration
        counts[label] += sign
        if not counts[label]:
            del counts[label]
        cursor = at
    return dict(
        elapsed_ms=elapsed,
        overlap_ms=overlap,
        unattributed_ms=elapsed - covered,
        stages={k: dict(calls=len(v), active_ms=active[k], wall_ms=stats(v)) for k, v in wall.items()},
    )


def clock():
    return time.perf_counter_ns() / 1.0e6


@contextmanager
def observed(specs):
    events = []

    def wrap(fn, label):
        @wraps(fn)
        def track(*a, **kw):
            start = clock()
            try:
                return fn(*a, **kw)
            finally:
                events.append((label, start, clock()))

        return track

    with ExitStack() as stack:
        for cls, attr, label in specs:
            stack.enter_context(patch.object(cls, attr, wrap(getattr(cls, attr), label)))
        yield events


def stages(model):
    if model.startswith("s2-pro"):
        from streamvox.families.s2_pro.runtime import S2ProRuntime
        from streamvox.families.s2_pro.apple import AppleSlowStage, AppleFastStage, AppleVocoder

        return [
            (AppleSlowStage, "prefill_embeddings", "prefill"),
            (AppleSlowStage, "step_embeddings", "slow"),
            (S2ProRuntime, "_sample_semantic_token", "sample"),
            (AppleFastStage, "generate", "fast"),
            (AppleVocoder, "decode_chunk", "vocoder"),
        ]
    if model.startswith("breeze"):
        from streamvox.backends.apple.breeze_backbone import BreezeBackbone
        from streamvox.backends.apple.breeze_depth import BreezeDepth
        from streamvox.backends.apple.breeze_codec import BreezeCodec

        return [
            (BreezeBackbone, "prefill_embeddings", "prefill"),
            (BreezeBackbone, "step_embeddings", "backbone"),
            (BreezeDepth, "frame", "depth"),
            (BreezeCodec, "run", "codec"),
        ]
    if model.startswith("qwen3-tts"):
        from streamvox.families.qwen3.talker import Qwen3Talker
        from streamvox.backends.apple.qwen_depth import QwenDepth
        from streamvox.backends.apple.qwen_codec import QwenCodec

        return [
            (Qwen3Talker, "prefill", "prefill"),
            (Qwen3Talker, "decode_step", "talker"),
            (QwenDepth, "frame", "predictor"),
            (QwenCodec, "stream", "codec"),
        ]
    if model.startswith("moss"):
        from streamvox.backends.apple.moss_native import MossNetwork
        from streamvox.backends.apple.moss_codec import MossDecoder

        return [
            (MossNetwork, "begin", "prefill"),
            (MossNetwork, "generate", "generate"),
            (MossDecoder, "decode_chunk", "codec"),
        ]
    if model.startswith("vox"):
        from streamvox.families.voxcpm2.runtime import VoxCPM2GGUFRuntime
        from streamvox.backends.apple.voxcpm_vae import AudioDecoder
        from streamvox.stages.autoregressive import AutoregressiveStage

        return [
            (VoxCPM2GGUFRuntime, "_prefill_prepared", "prefill"),
            (AutoregressiveStage, "step_embeddings", "base_and_residual"),
            (VoxCPM2GGUFRuntime, "_decode_single_patch", "diffusion_and_stop"),
            (VoxCPM2GGUFRuntime, "_encode_patch_for_next_step", "local_encoding"),
            (AudioDecoder, "step", "codec"),
        ]
    raise ValueError("Expected a supported native TTS model")


def profile(args):
    import streamvox

    voice = json.loads(args.voices.read_bytes())[args.speaker]
    if digest(voice["reference"]) != voice["sha256"]:
        raise ValueError("Wrong speaker reference")
    texts = [x.split("\t", 1)[1] for x in args.corpus.read_text().splitlines() if x]
    indices = list(map(int, args.sentences.split(",")))
    args.out.mkdir(parents=True, exist_ok=True)
    with streamvox.TTSEngine(model=args.model, voice_store_dir=args.out / "voices") as engine:
        if not engine.actual_backends.get("mlx"):
            raise ValueError("Requires native MLX graph")
        name = voice["id"]
        if name not in engine.list_voices():
            engine.create_voice(name, audio_path=voice["reference"], prompt_text=voice["prompt"], persist=True)
        engine.preload_voice(name)
        results = []
        for i, ix in enumerate([indices[0]] + indices):
            with observed(stages(engine.model)) as events:
                t = clock()
                n = 0
                sha = hashlib.sha256()
                with closing(engine.stream(texts[ix], voice=name, seed=args.seed)) as blocks:
                    for pcm in blocks:
                        n += pcm.size
                        sha.update(pcm.tobytes())
                end = clock()
            if not n or not events:
                raise ValueError("Missing profile")
            if i:
                row = timeline([(k, a - t, b - t) for k, a, b in events], end - t)
                row.update(
                    id=ix,
                    pcm=sha.hexdigest(),
                    audio_s=n / engine.sample_rate,
                    frames=engine.last_telemetry.frames_generated,
                    events=[[k, a - t, b - t] for k, a, b in events],
                )
                results.append(row)
                print(
                    ix,
                    "RTF",
                    round(row["elapsed_ms"] / 1.0e3 / row["audio_s"], 3),
                    {k: round(v["active_ms"], 2) for k, v in row["stages"].items()},
                    flush=True,
                )
        write(
            args.out / "timelines.json",
            dict(
                model=engine.model,
                backends=engine.actual_backends,
                manifest=digest(args.model / "manifest.json"),
                corpus=digest(args.corpus),
                voice=voice["sha256"],
                seed=args.seed,
                rows=results,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("voices", "model", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--sentences", default="0,1,2,3,7,8,18,24")
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.tsv"))
    p.add_argument("--speaker", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    profile(p.parse_args())
