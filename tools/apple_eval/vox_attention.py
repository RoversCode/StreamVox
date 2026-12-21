"""Check fused attention on real VoxCPM2 hidden states, with identical noise and the full CFM schedule."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from .generate import digest, write
from .report import read, stats


def trajectories(folder):
    index = read(folder / "capture.json")
    for name, sha in sorted(index["files"].items()):
        file = folder / name
        if Path(name).name != name or file.suffix != ".npz" or file.is_symlink() or digest(file) != sha:
            raise ValueError("Changed or invalid VoxCPM2 history")
        with np.load(file, allow_pickle=False) as data:
            frames = len(data["latent"])
            if not frames or any(
                len(data[k]) != frames for k in ("lm_hidden", "residual_hidden", "prefix_patch")
            ):
                raise ValueError("Incomplete VoxCPM2 history")
            for position in sorted({0, frames // 2, frames - 1}):
                yield {k: data[k][position].copy() for k in ("lm_hidden", "residual_hidden", "prefix_patch")}


def measure(runtime, folder):
    import mlx.core as mx
    from streamvox.backends.apple import voxcpm
    from streamvox.backends.apple.voxcpm_attention import local_attention, reference_attention

    cases = list(trajectories(folder))
    if not cases:
        raise ValueError("Need recorded generation histories")
    solver = runtime.locdit_base_runner
    encoder = runtime.locenc_runner
    worker = runtime._apple_worker
    if not worker or not mx.metal.is_available():
        raise RuntimeError("Requires Apple GPU")

    def compile_pair():
        return mx.compile(lambda x, c: solver._velocity(x, c)), mx.compile(lambda x: encoder._encode(x))

    original = solver._predict, encoder._run
    graphs = [worker.call(compile_pair) for _ in range(2)]
    timings = [[], []]
    memory = [[], []]
    limits = (reference_attention, local_attention)
    elements = 0
    rng = np.random.default_rng(4907)
    try:
        for j in range(-2, len(cases)):
            outputs = []
            for side in rng.permutation(2):
                solver._predict, encoder._run = graphs[side]
                noise = np.random.default_rng(805 + j)
                with patch.object(voxcpm, "local_attention", limits[side]):
                    mx.reset_peak_memory()
                    baseline = mx.get_active_memory()
                    begin = perf_counter()
                    latent, stop = runtime._decode_single_patch(
                        **cases[max(j, 0)], inference_timesteps=10, cfg_value=2.0, rng=noise
                    )
                    encoded = runtime._encode_patch_for_next_step(latent)
                    ms = (perf_counter() - begin) * 1000
                    footprint = mx.get_peak_memory() - baseline
                    outputs.append([x.copy() for x in (latent, stop, encoded)])
                    if j >= 0:
                        timings[side].append(ms)
                        memory[side].append(footprint / 2**20)
            for left, right in zip(*outputs, strict=True):
                if not np.isfinite(left).all() or not np.array_equal(left, right):
                    raise ValueError("Fused attention changed a generation step")
                if j >= 0:
                    elements += left.size
    finally:
        solver._predict, encoder._run = original
    return dict(
        cases=len(cases),
        identical=elements,
        control_ms=stats(timings[0]),
        fused_ms=stats(timings[1]),
        control_peak_mib=stats(memory[0]),
        fused_peak_mib=stats(memory[1]),
        speedup=sum(timings[0]) / sum(timings[1]),
    )


def main():
    from streamvox import TTSEngine

    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "traces", "out"):
        parser.add_argument("--" + k, required=True, type=Path)
    args = parser.parse_args()
    with TTSEngine(model=args.model, device="gpu") as engine:
        if engine.model != "voxcpm2-gguf":
            raise ValueError("Use a VoxCPM2 native checkpoint")
        data = measure(engine.runtime, args.traces)
    data.update(model=digest(args.model / "manifest.json"), traces=digest(args.traces / "capture.json"))
    write(args.out, data)
    print(data["cases"], data["identical"], data["speedup"])


if __name__ == "__main__":
    main()
