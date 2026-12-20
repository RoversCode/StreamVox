"""Measure direct Metal access to Q8_0 blocks in the legacy GGUF compatibility path.

The calibrated Apple native weights have a different representation. Do not
apply this to them. Tests separate the original block layout, one/two-row
reduction order, and the rounding error on wide prefill.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


# MLX fast affine GEMV subtracts a per-group offset. Keep the same sum to
# isolate the cost of changing storage, including the original sign shift.
_ONE = """
    const uint lane = thread_index_in_simdgroup;
    const uint row = (thread_position_in_grid.x >> 5) * 2;
    /*ROW*/
    float out[2] = {};
    for (uint k = lane*8; k<K; k+=256) {
        float a[8];
        float total = 0.f;
        for (uint i = 0; i < 8; ++i) {
            a[i] = float(x[k+i]);
            total += a[i];
        }
        for (uint r = 0; r<2; ++r) {
            const device uchar* tile = w + 34 * ((r*K+k) >> 5);
            const float scale = float(*reinterpret_cast<const device half*>(tile));
            const device uchar* codes = tile + 2 + (k & 31);
            float value = 0.f;
            for (uint i=0; i<8; ++i)
                value += float(codes[i] ^ 128) * a[i];
            out[r] += scale*value + total*(-128.f*scale);
        }
    }
    for (uint r=0; r<2; ++r) {
        float v = simd_sum(out[r]);
        if (lane == 0) y[row+r] = half(v);
    }
"""

_WIDE = """
    const uint lane = thread_index_in_simdgroup & 7;
    const uint row = thread_position_in_grid.x >> 3;
    /*ROW*/
    float sums[M] = {};
    for (uint k=lane*32; k<K; k+=256) {
        const device uchar* tile = w + 34 * (k >> 5);
        const float scale = float(*reinterpret_cast<const device half*>(tile));
        const device char* codes = reinterpret_cast<const device char*>(tile+2);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 32; d+=8) {
            float a[M] = {};
            for (uint i=0; i<8; ++i) {
                float value = scale * float(codes[d+i]);
                for (uint j=0; j<M; ++j) a[j] += value * float(x[j*K+k+d+i]);
            }
            for (uint j=0; j<M; ++j) sums[j] += a[j];
        }
    }
    for (uint j=0; j<M; ++j) {
        float value = sums[j];
        value += simd_shuffle_down(value, 4);
        value += simd_shuffle_down(value, 2);
        value += simd_shuffle_down(value, 1);
        if(lane == 0) y[j*N+row] = half(value);
    }
"""

_PREFILL = """
    const uint lane = thread_index_in_simdgroup;
    const uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
    const uint c = ((lane >> 1) & 4) + 2 * (lane & 1);
    const uint first = (thread_position_in_grid.x >> 5) * 8;
    const uint start = thread_position_in_grid.y * T * 8;
    const uint row = first + r;
    /*ROW*/
    simdgroup_float8x8 values[T];
    for (uint t=0; t<T; ++t) values[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k=0; k<K; k+=32) {
        const device uchar* tile = w + 34 * (k >> 5);
        const float scale = float(*reinterpret_cast<const device half*>(tile));
        const device char* codes = reinterpret_cast<const device char*>(tile+2) + c;
        #pragma clang loop unroll(full)
        for (uint d=0; d<32; d+=8) {
            simdgroup_half8x8 weights;
            weights.thread_elements()[0] = half(scale * float(codes[d]));
            weights.thread_elements()[1] = half(scale * float(codes[d+1]));
            for (uint t=0; t<T; ++t) {
                simdgroup_half8x8 a;
                simdgroup_load(a, x+(start+t*8)*K+k+d, K, ulong2(0,0), true);
                simdgroup_multiply_accumulate(values[t], weights, a, values[t]);
            }
        }
    }
    for (uint t=0; t<T; ++t) {
        const uint at = (start+t*8+c)*N+row;
        y[at] = half(values[t].thread_elements()[0]);
        y[at+N] = half(values[t].thread_elements()[1]);
    }
"""


@lru_cache(maxsize=9)
def _kernel(geometry, count):
    names = ["w0", "w1", "w2"][:count]
    # Concatenate output channels logically, so Q,K,V can use three disjoint
    # file offsets without writes or an extra kernel launch.
    target = "w0 + row*(K/32)*34"
    for i in range(1, count):
        target = f"row >= B{i} ? w{i} + (row - B{i})*(K/32)*34 : ({target})"
    body = f"const device uchar* w = {target};"
    code = {"one": _ONE, "wide": _WIDE, "prefill": _PREFILL}[geometry]
    return mx.fast.metal_kernel(
        name=f"svx_direct_q8_{geometry}_{count}",
        header="#include <metal_simdgroup_matrix>\n",
        input_names=["x", *names],
        output_names=["y"],
        source=code.replace("/*ROW*/", body),
    )


def direct(x, matrices):
    if x.ndim < 1 or not x.size or x.dtype != mx.float16 or len(matrices) not in (1, 2, 3):
        raise ValueError("Expected FP16 activations and one to three GGUF projections")
    k = x.shape[-1]
    m = x.size // k
    splits = []
    n = 0
    for idx, w in enumerate(matrices):
        if (
            w.ndim != 3
            or w.dtype != mx.uint8
            or k % 256
            or w.shape[1:] != (k // 32, 34)
            or not len(w)
            or len(w) % 8
            or w.size >= 2**32
        ):
            raise ValueError("Invalid raw Q8_0 block geometry")
        if idx:
            splits.append((f"B{idx}", n))
        n += len(w)
    arch = mx.device_info()["architecture"]
    tile = 1
    if m >= 6:
        geom = "prefill"
        tile = min((m + 7) // 8, 4)
        groups = (m + tile * 8 - 1) // (tile * 8)
        grid = (n * 4, groups, 1)
        values = x.reshape(m, k)
        if groups * tile * 8 != m:
            values = mx.pad(values, ((0, groups * tile * 8 - m), (0, 0)))
    elif m == 1 or arch.startswith(("applegpu_g13", "applegpu_g14")):
        geom = "one"
        if m != 1:
            single = x.reshape(m, k)
            return mx.stack([direct(single[i], matrices) for i in range(m)]).reshape(*x.shape[:-1], n)
        grid, values = (16 * n, 1, 1), x.reshape(m, k)
    else:
        geom = "wide"
        grid, values = (8 * n, 1, 1), x.reshape(m, k)
    if values.shape[0] * n >= 2**32 or values.size >= 2**32:
        raise ValueError("Q8_0 projection exceeds 32-bit kernel indices")
    y = _kernel(geom, len(matrices))(
        inputs=[values, *matrices],
        template=[("K", k), ("N", n), ("M", m), ("T", tile), *splits],
        grid=grid,
        threadgroup=(32, 1, 1),
        output_shapes=[(values.shape[0], n)],
        output_dtypes=[mx.float16],
    )[0]
    return y[:m].reshape(*x.shape[:-1], n)


def bench(bundle, traces, repeats):
    from streamvox.backends.apple import voice_transformer as vt
    import numpy as np
    from time import perf_counter

    mx.set_cache_limit(96 << 20)
    ran = []
    stream = np.random.default_rng(448)
    data = sorted(traces.glob("*.npz"))
    specs = {
        "qkv": ("attn_q", "attn_k", "attn_v"),
        "output": ("attn_output",),
        "gates": ("ffn_gate", "ffn_up"),
        "down": ("ffn_down",),
    }

    def view(mapped, d):
        # GGUF files can exceed MLX's maximum dimension. Import only
        # the needed page range and keep the byte offset inside MLX.
        from mmap import PAGESIZE

        begin = d.offset - d.offset % PAGESIZE
        end = d.offset + int(np.prod(d.shape))
        piece = mx.from_dlpack(mapped[begin:end], copy=False)
        return piece[d.offset - begin :].reshape(d.shape)

    for stage, name in vt.NATIVE_MODELS.items():
        file = bundle / "ckpt" / name
        if not file.exists():
            continue
        meta = vt._tensors(file, vt._MODELS[name])
        mapped = np.memmap(file, mode="c", dtype=np.uint8)
        tag = "condition" if stage in ("s2_fast", "breeze_depth") else "inputs"
        source = []
        for f in data[:4]:
            with np.load(f, allow_pickle=False) as pack:
                source.append(pack[tag])
        x = np.concatenate(source)[:96]
        with file.open("rb") as fd:
            for key, tensors in specs.items():
                desc = [meta["blk.0." + k] for k in tensors]
                byte_count = sum(np.prod(d.shape).item() for d in desc)
                raw = tuple(view(mapped, d) for d in desc)
                width = raw[0].shape[1] * 32
                old = vt._matrices([d.read(fd.fileno()) for d in desc], 8, 32)
                mx.eval(raw, old)

                def graph(fn, w):
                    def go(v):
                        return fn(v, w)

                    return mx.compile(go)

                funcs = {"affine": graph(vt._linear, old), "raw": graph(direct, raw)}
                for m in [1, 2, 64]:
                    # The column geometry of output and down projections
                    # differs from the frame input. Match shapes, not semantics.
                    values = mx.array(np.resize(x, (1, m, width)), dtype=mx.float16)
                    a, b = (np.asarray(f(values)) for f in funcs.values())
                    diff = int((a != b).sum())
                    rel_l2 = float(
                        np.linalg.norm(a.astype("f") - b.astype("f"))
                        / max(np.linalg.norm(a.astype("f")), 1e-10)
                    )
                    if (m <= 2 and diff) or not np.isfinite(rel_l2):
                        raise ValueError((stage, key, m, "inexact or invalid", diff, rel_l2))
                    times = {k: [] for k in funcs}
                    for i in range(repeats):
                        for k in stream.permutation(list(funcs)):
                            start = perf_counter()
                            mx.eval(funcs[k](values))
                            times[k].append((perf_counter() - start) * 1000)
                    p50 = {k: float(np.median(v)) for k, v in times.items()}
                    speed = p50["affine"] / p50["raw"]
                    print(
                        stage,
                        key,
                        m,
                        "diff",
                        diff,
                        "delta",
                        round(rel_l2, 7),
                        "speedup",
                        round(speed, 3),
                        flush=True,
                    )
                    ran.append(
                        dict(
                            stage=stage,
                            operator=key,
                            rows=m,
                            cols=width,
                            bytes=byte_count,
                            elements=a.size,
                            different=diff,
                            relative_l2=rel_l2,
                            speedup=speed,
                            ms=p50,
                        )
                    )
                del raw, old, funcs
        del mapped
    if not ran:
        raise ValueError("Missing universal GGUF source")
    return dict(model=bundle.name, device=mx.device_info()["device_name"], repeats=repeats, measurements=ran)


def main():
    import argparse
    from pathlib import Path
    from .generate import write

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "traces", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--repeats", type=int, default=25)
    a = p.parse_args()
    if a.repeats < 1:
        p.error("Expected one or more observations")
    write(a.out, bench(a.bundle, a.traces, a.repeats))


if __name__ == "__main__":
    main()
