"""Metal lookup on packed BF16 matrices, without materializing dense weights.

The step kernels preserve the accumulation order of MLX 0.33 GEMV and
wide GEMV on M3+ for aligned single and short inputs, respectively.
Check against dense results per backend. Tiled prefill can round differently.
"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _step():
    return mx.fast.metal_kernel(
        name="streamvox_indexed_bf16",
        input_names=["x", "lo", "hi", "dictionary"],
        output_names=["y"],
        source="""
        const uint lane = thread_index_in_simdgroup;
        const uint row = thread_position_in_grid.y * R;
        float a[M][R] = {};
        const uint chunk = 128 * U;
        for (uint t = 0; t < K; t += chunk) {
            float c[M][R] = {};
            #pragma clang loop unroll(full)
            for (uint j = 0; j < U; ++j) {
                const uint k = t + j * 128 + lane * 4;
                if (k < K) {
                    float4 xv[M];
                    for (uint m = 0; m < M; ++m)
                        xv[m] = float4(*reinterpret_cast<const device bfloat4 *>(x + m * K + k));
                    for (uint r = 0; r < R; ++r) {
                        const uint p = ((row + r) * K + k) >> 2;
                        const uint4 off = ((uint4(lo[p]) >> uint4(0, 8, 16, 24)) & 255u) |
                                          (((uint4(hi[p]) >> uint4(0, 4, 8, 12)) & 15u) << 8);
                        const uint4 w = off + ((p >> SHIFT) << 12);
                        const uint4 bits =
                            uint4(dictionary[w.x], dictionary[w.y], dictionary[w.z], dictionary[w.w]);
                        float4 v = as_type<float4>(bits << 16);
                        for (uint m = 0; m < M; ++m) {
                            if constexpr (M == 1) {
                                a[m][r] += v[0] * xv[m][0];
                                a[m][r] += v[1] * xv[m][1];
                                a[m][r] += v[2] * xv[m][2];
                                a[m][r] += v[3] * xv[m][3];
                            } else if (t + chunk <= K) {
                                c[m][r] += dot(xv[m], v);
                            } else {
                                a[m][r] += dot(xv[m], v);
                            }
                        }
                    }
                }
            }
            if constexpr (M > 1)
                for (uint r = 0; r < R; ++r)
                    for (uint m = 0; m < M; ++m)
                        a[m][r] += c[m][r];
        }
        for (uint r = 0; r < R; ++r)
            for (uint m = 0; m < M; ++m) {
                float acc = a[m][r];
                #pragma clang loop unroll(full)
                for (ushort i = 16; i >= 1; i >>= 1)
                    acc += simd_shuffle_down(acc, i);
                if (lane == 0)
                    y[m * N + row + r] = bfloat(acc);
            }
        """,
    )


def project_bf16(x, weights):
    lo, hi, dictionary = weights
    if x.ndim < 1 or lo.ndim != 2 or dictionary.ndim != 2 or not dictionary.size:
        raise ValueError("Missing indexed matrix dimensions")
    k = x.shape[-1]
    n = lo.shape[0]
    if (
        not k
        or k % 128
        or not n
        or n % 8
        or not x.size
        or n * k > 1 << 32
        or lo.shape != (n, k // 4)
        or hi.shape != lo.shape
        or (lo.dtype, hi.dtype, dictionary.dtype) != (mx.uint32, mx.uint16, mx.uint16)
        or x.dtype not in (mx.bfloat16, mx.float32)
        or dictionary.shape[1] != 4096
    ):
        raise ValueError("Inconsistent indexed BF16 input or projection")
    span, rem = divmod(n * k, len(dictionary))
    if rem or span not in (1 << 18, 1 << 17, 1 << 16, 1 << 15):
        raise ValueError("Invalid dictionary span")
    shift = span.bit_length() - 3  # four addresses packed per low/high pair
    if x.dtype == mx.float32:
        return project_f32(x, weights, shift)
    m = x.size // k
    if m > 5:
        return prefill(x.astype(mx.float32), weights, shift).astype(mx.bfloat16)
    r = 4 if m == 1 and k in (1024, 2048, 8192) and n % 16 == 0 else (2 if m == 1 else 1)
    return _step()(
        inputs=[x, *weights],
        template=[("M", m), ("N", n), ("K", k), ("R", r), ("U", 1 if m == 1 else 8), ("SHIFT", shift)],
        grid=(32, n // r, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[mx.bfloat16],
    )[0]


@lru_cache(maxsize=1)
def _tile():
    return mx.fast.metal_kernel(
        name="streamvox_prefill_dictionary",
        input_names=["x", "lo", "hi", "book"],
        output_names=["y"],
        header="#include <metal_simdgroup_matrix>\n",
        source="""
        // Each SIMD group computes eight output channels. A lane owns
        // two adjacent values of an 8 by 8 Apple matrix fragment.
        const uint col = thread_position_in_grid.x / 32 * 8;
        const uint row = thread_position_in_grid.y * 8 * T;
        const uint lane = thread_index_in_simdgroup;
        const uint out = col + ((lane >> 1) & 3) + ((lane >> 2) & 4);
        const uint ki = ((lane >> 1) & 4) + 2 * (lane & 1);
        simdgroup_float8x8 sums[T];
        for (uint t = 0; t < T; ++t)
            sums[t] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint k = 0; k < K; k += 8) {
            const uint at = (out * K + k + ki) >> 2;
            uint low = lo[at] >> ((ki & 2) * 8), upper = hi[at] >> ((ki & 2) * 4);
            const uint base = (at >> SHIFT) << 12;
            uint a = book[base + (low & 255) + ((upper & 15) << 8)];
            uint b = book[base + ((low >> 8) & 255) + ((upper & 240) << 4)];
            simdgroup_float8x8 w;
            w.thread_elements()[0] = as_type<float>(a << 16);
            w.thread_elements()[1] = as_type<float>(b << 16);
            for (uint t = 0; t < T; t++) {
                simdgroup_float8x8 input;
                simdgroup_load(input, x + (row + 8 * t) * K + k, K, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(sums[t], w, input, sums[t]);
            }
        }
        for (uint t = 0; t < T; t++)
            simdgroup_store(sums[t], y + (row + 8 * t) * N + col, N, ulong2(0, 0), true);
        """,
    )


def prefill(x, weights, shift=16):
    n = weights[0].shape[0]
    k = x.shape[-1]
    m = x.size // k
    t = 1 if m <= 8 else (2 if m <= 16 else (4 if m <= 32 else 8))
    count = (m + t * 8 - 1) // (t * 8)
    rows = count * t * 8
    a = x.reshape(m, k)
    if rows != m:
        a = mx.pad(a, [(0, rows - m), (0, 0)])
    result = _tile()(
        inputs=[a, *weights],
        template=[("N", n), ("K", k), ("T", t), ("SHIFT", shift)],
        grid=(4 * n, count, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[mx.float32],
    )[0]
    return result[:m].reshape(*x.shape[:-1], n)


@lru_cache(maxsize=1)
def _lookup():
    return mx.fast.metal_kernel(
        name="streamvox_indexed_half",
        input_names=["x", "lo", "hi", "table"],
        output_names=["y"],
        source="""
        const uint lane = thread_index_in_simdgroup;
        const uint n = thread_position_in_grid.y * 2;
        float accum[M][2] = {};
        for (uint k = lane * 4; k < K; k += 128) {
            float4 rows[M];
            for (uint m = 0; m < M; ++m)
                rows[m] = *reinterpret_cast<const device float4 *>(x + m * K + k);
            for (uint r = 0; r < 2; ++r) {
                uint pos = ((n + r) * K + k) >> 2;
                uint p = lo[pos], q = hi[pos];
                uint4 low = (uint4(p) >> uint4(0, 8, 16, 24)) & 255u;
                uint4 high = (uint4(q) >> uint4(0, 4, 8, 12)) & 15u;
                uint4 idx = (low | (high << 8)) + ((pos >> SHIFT) << 12);
                float4 weight;
                if constexpr (RAW) {
                    uint4 bits = uint4(table[idx.x], table[idx.y], table[idx.z], table[idx.w]);
                    weight = as_type<float4>(bits << 16);
                } else {
                    weight = float4(table[idx.x], table[idx.y], table[idx.z], table[idx.w]);
                }
                for (uint m = 0; m < M; ++m)
                    accum[m][r] += dot(rows[m], weight);
            }
        }
        for (uint m = 0; m < M; ++m)
            for (uint r = 0; r < 2; ++r) {
                float v = simd_sum(accum[m][r]);
                if (lane == 0)
                    y[m * N + n + r] = v;
            }
        """,
    )


def project_f32(x, weights, shift):
    k = x.shape[-1]
    m = x.size // k
    n = weights[0].shape[0]
    if m > 2 and x.dtype == mx.float32 and weights[2].dtype == mx.uint16:
        return prefill(x, weights, shift)
    if m not in (1, 2) or x.dtype != mx.float32:
        raise ValueError("Expected one or two FP32 inputs")
    return _lookup()(
        inputs=[x, *weights],
        template=[("K", k), ("SHIFT", shift), ("N", n), ("M", m), ("RAW", int(weights[2].dtype == mx.uint16))],
        grid=(32, n // 2, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[mx.float32],
    )[0]
