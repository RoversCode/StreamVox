"""Offline affine fitting for MLX. Only the packed tensors are needed for inference."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _fitter():
    # One SIMD group per 32/64 weights. Test several starting intervals because
    # integer rounding makes this objective non-convex. Evaluate the parameters
    # *after* rounding them to the actual FP16 representation used by MLX.
    return mx.fast.metal_kernel(
        name="breeze_realtime_fit",
        input_names=["w", "power"],
        output_names=["packed", "scale", "bias"],
        source=r"""
        const uint lane = thread_index_in_simdgroup;
        const uint group = thread_position_in_grid.x / 32;
        constexpr int count = GROUP / 32;
        constexpr float last = float((1 << BITS) - 1);
        float v[count], p[count];
        float lo = INFINITY, hi = -INFINITY, sx = 0.f, sw = 0.f;
        for (int j=0; j<count; ++j) {
            uint k = group*GROUP + lane + j*32;
            v[j] = float(w[k]);
            p[j] = power[k % WIDTH];
            lo = min(lo, v[j]);
            hi = max(hi, v[j]);
            sx += v[j] * p[j];
            sw += p[j];
        }
        lo = simd_min(lo);
        hi = simd_max(hi);
        sx = simd_sum(sx);
        sw = simd_sum(sw);

        float best = INFINITY, a = 1.f, b = lo;
        constexpr float spans[] = {1.f, .94f, .86f, .76f, .62f, .995f, .97f};
        // Half subnormals can flush to zero on some devices. Keep the slope
        // positive during the fit, including for all-zero or constant groups.
        constexpr float eps = 0x1p-24f;
        for (int trial=0; trial<7 && hi>lo; ++trial) {
            float s = max((hi - lo) * spans[trial] / last, eps);
            float t = trial==5 ? lo : (trial==6 ? hi - s*last : (lo + hi - s*last)*.5f);
            for (int iter=0; iter<4; ++iter) {
                float sq = 0.f, sqq = 0.f, sxq = 0.f;
                for (int j=0; j<count; ++j) {
                    float q = clamp(rint((v[j] - t)/s), 0.f, last);
                    sq += p[j] * q;
                    sqq += p[j] * q * q;
                    sxq += p[j] * q * v[j];
                }
                sq = simd_sum(sq);
                sqq = simd_sum(sqq);
                sxq = simd_sum(sxq);
                float det = sw*sqq - sq*sq;
                if (det > 1.e-6f) {
                    s = max((sw*sxq - sq*sx)/det, eps);
                    t = (sx - s*sq)/sw;
                }
            }
            s = max(float(half(s)), eps);
            t = float(half(t));
            float error = 0.f;
            for (int j=0; j<count; ++j) {
                float q = clamp(rint((v[j] - t)/s), 0.f, last);
                float diff = v[j] - (q*s + t);
                error += p[j] * diff * diff;
            }
            error = simd_sum(error);
            if (error < best) {
                best = error;
                a = s;
                b = t;
            }
        }
        if (lane==0) {
            scale[group] = half(a);
            bias[group] = half(b);
        }
        // MLX stores consecutive unsigned codes, least significant bits first.
        for (int j=0; j<count; ++j) {
            uint k = group*GROUP + lane + j*32;
            uint q = uint(clamp(rint((v[j] - b)/a), 0.f, last));
            if (BITS==8) {
                packed[k] = uchar(q);
            } else if (BITS==4) {
                uint pair = q | (simd_shuffle_xor(q, 1) << 4);
                if ((lane & 1)==0) packed[k/2] = uchar(pair);
            } else {
                uint word = q << ((lane & 3)*6);
                word |= simd_shuffle_xor(word, 1);
                word |= simd_shuffle_xor(word, 2);
                if ((lane & 3)==0) {
                    uint offset = k/4*3;
                    packed[offset] = uchar(word);
                    packed[offset+1] = uchar(word >> 8);
                    packed[offset+2] = uchar(word >> 16);
                }
            }
        }
        """,
    )


def pack(w, power, *, bits: int, group_size: int):
    """Minimize activation-weighted projection error for each affine group."""
    if (
        bits not in (4, 6, 8)
        or group_size not in (32, 64)
        or w.ndim != 2
        or w.dtype != mx.float16
        or not w.size
        or w.size > 2**32 - 1
        or w.shape[1] % group_size
        or power.shape != (w.shape[1],)
    ):
        raise ValueError("无效的 Breeze 量化位宽、矩阵或分组")
    rows, width = w.shape
    shape = (rows, width // group_size)
    data, scales, biases = _fitter()(
        inputs=[w, power.astype(mx.float32)],
        template=[("GROUP", group_size), ("BITS", bits), ("WIDTH", width)],
        grid=(rows * shape[1] * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width // 8 * bits), shape, shape],
        output_dtypes=[mx.uint8, mx.float16, mx.float16],
    )
    return data.view(mx.uint32), scales, biases


def restore(projection):
    """Recover the exact BF16 values behind the original depth dictionary."""
    if len(projection) == 1 and projection[0].dtype == mx.bfloat16:
        return projection[0]
    lo, hi, table = projection
    count, rem = divmod(4 * lo.size, len(table))
    if (
        lo.ndim != 2
        or lo.shape != hi.shape
        or (lo.dtype, hi.dtype, table.dtype) != (mx.uint32, mx.uint16, mx.uint16)
        or table.ndim != 2
        or table.shape[1] != 4096
        or rem
        or count not in (1 << 15, 1 << 16, 1 << 17, 1 << 18)
    ):
        raise ValueError("无效的 BF16 深度网络字典")
    upper = (hi.reshape(-1, 1) >> mx.array([0, 4, 8, 12], dtype=mx.uint16)) & 15
    lower = lo.view(mx.uint8).reshape(-1, 4).astype(mx.uint16)
    addresses = ((upper << 8) | lower).reshape(-1, count)
    return mx.take_along_axis(table, addresses, axis=1).reshape(len(lo), -1).view(mx.bfloat16)
