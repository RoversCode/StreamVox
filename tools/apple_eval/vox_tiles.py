"""A/B VoxCPM2 reference prompt projection layouts with the same full LocEnc and inputs."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def measure(path: Path, repeats: int):
    import mlx.core as mx
    from streamvox.backends.apple import voxcpm as vox
    from streamvox.backends.apple import voxcpm_linear as kernel

    original_linear = vox.linear

    def unpacked(x, weight):
        if weight.dtype != mx.bfloat16:
            return kernel.product(x, weight)
        k, n = weight.shape
        if x.size // k in (5, 22):
            return original_linear(x, weight)
        plain = weight.reshape(n // 8, k // 8, 8, 8).transpose(1, 2, 0, 3)
        return kernel.product(x, plain.reshape(k, n))

    def bits(x, w):
        return kernel._project(x, w, "bits") if w.dtype == mx.bfloat16 else kernel.product(x, w)

    modes = {"expanded": unpacked, "direct": original_linear, "portable": bits}
    counts = (1, 8, 25, 26, 50, 85, 100)
    rows = []
    rng = np.random.default_rng(852)
    inputs = {n: rng.standard_normal((1, n, 4, 64), dtype="f") for n in counts}
    controls = {}
    if kernel.packed_mode() is None:
        raise RuntimeError("Packed BF16 unsupported")
    for mode, linear in modes.items():
        gc.collect()
        mx.clear_cache()
        vox.linear = linear
        model = None
        try:
            model = vox.LocalEncoder(path, None)
            if not any(layer[1].dtype == mx.bfloat16 for layer in model.layers):
                raise ValueError("Expected packed local weights")
            for count, x in inputs.items():
                mx.synchronize()
                before = mx.get_active_memory()
                mx.reset_peak_memory()
                times = []
                for _ in range(repeats + 1):
                    start = perf_counter()
                    if mode == "expanded":
                        value = np.asarray(model._run(mx.array(x)))
                    else:
                        value = model._apply(x)
                    times.append((perf_counter() - start) * 1000)
                    if count not in controls:
                        controls[count] = value.copy()
                    np.testing.assert_array_equal(value, controls[count])
                rows.append(
                    dict(
                        mode=mode,
                        patches=count,
                        first_ms=times[0],
                        median_ms=float(np.median(times[1:])),
                        p95_ms=float(np.percentile(times[1:], 95)),
                        active_extra_mib=(mx.get_peak_memory() - before) / (1 << 20),
                    )
                )
        finally:
            vox.linear = original_linear
            if model is not None:
                model.close()
    return dict(
        device=mx.device_info()["device_name"],
        selected=kernel.packed_mode(),
        repeats=repeats,
        measurements=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    data = measure(args.model / "ckpt" / "vox_locenc.mlx.json", args.repeats)
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    for m in data["measurements"]:
        print(
            m["mode"],
            m["patches"],
            *(round(m[key], 3) for key in ("first_ms", "median_ms", "active_extra_mib")),
        )


if __name__ == "__main__":
    main()
