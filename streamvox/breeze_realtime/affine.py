"""Exact, shape-specific 6/8-bit Metal projections for one or two vectors."""

from __future__ import annotations

from functools import lru_cache

# (outputs, inputs, bits) -> (rows per SIMD group, SIMD groups per threadgroup).
# The sequence length, batch size, bit layout and group size are checked at dispatch.
_SINGLE = {
    (1536, 1024, 8): (1, 2),
    (1024, 1024, 8): (1, 2),
    (4096, 2048, 8): (1, 8),
    (2048, 2048, 8): (2, 2),
    (12288, 2048, 6): (2, 1),
    (2048, 6144, 6): (4, 4),
}


@lru_cache(maxsize=1)
def _kernel():
    import mlx.core as mx

    return mx.fast.metal_kernel(
        name="breeze_affine_decode",
        input_names=["x", "data", "scales", "bias"],
        output_names=["y"],
        source=r"""
        // The conditional and unconditional vectors share a weight fetch.
        // Each lane handles the same eight values as single-vector MLX.
        const uint row = thread_position_in_grid.y * ROWS;
        const device uchar *bytes = reinterpret_cast<const device uchar *>(data);
        float total[VECTORS][ROWS] = {};
        for (uint col = 8 * thread_index_in_simdgroup; col < K; col += 256) {
            float4 vec[VECTORS][2];
            float sum[VECTORS] = {};
            for (int m = 0; m < VECTORS; ++m) {
                for (int i = 0; i < 2; ++i) {
                    const device half *ptr = x + m*K + col + i*4;
                    float4 v = float4(*reinterpret_cast<const device half4 *>(ptr));
                    if (BITS == 8) {
                        for (int j = 0; j < 4; ++j) sum[m] += v[j];
                        vec[m][i] = v;
                    } else {
                        sum[m] += dot(v, float4(1));
                        vec[m][i] = v * float4(1.f, 1.f/64, 1.f/16, 1.f/4);
                    }
                }
            }
            for (int r = 0; r < ROWS; ++r) {
                uint base = (row+r)*K + col;
                float dotp[VECTORS] = {};
                for (int i = 0; i < 2; ++i) {
                    const device uchar *ptr = bytes + (base + i*4)*BITS/8;
                    if (BITS == 8) {
                        float4 q = float4(*reinterpret_cast<const device uchar4 *>(ptr));
                        for (int m = 0; m < VECTORS; ++m)
                            for (int j = 0; j < 4; ++j) dotp[m] += vec[m][i][j] * q[j];
                    } else {
                        // Two of four 6-bit values straddle bytes. Accumulate the
                        // portions separately to retain the serial FP32 ordering.
                        uint a = ptr[0], b = ptr[1], c = ptr[2];
                        for (int m = 0; m < VECTORS; ++m) {
                            float4 v = vec[m][i];
                            dotp[m] += v.x * (a & 63);
                            dotp[m] += v.y * (a & 192);
                            dotp[m] += (v.y * 256.f) * (b & 15);
                            dotp[m] += v.z * (b & 240);
                            dotp[m] += (v.z * 256.f) * (c & 3);
                            dotp[m] += v.w * (c & 252);
                        }
                    }
                }
                float mul = scales[base / 32], add = bias[base / 32];
                for (int m = 0; m < VECTORS; ++m)
                    total[m][r] += mul * dotp[m] + add * sum[m];
            }
        }
        for (int m = 0; m < VECTORS; ++m)
            for (int r = 0; r < ROWS; ++r) {
                float value = simd_sum(total[m][r]);
                if (!thread_index_in_simdgroup) y[m*N + row + r] = half(value);
            }
        """,
    )


def _launch(x, weights, bits, rows_per_group, groups):
    import mlx.core as mx

    vectors, _, width = x.shape
    rows = weights[0].shape[0]
    return _kernel()(
        inputs=[x, *weights],
        template=[
            ("K", width),
            ("N", rows),
            ("BITS", bits),
            ("ROWS", rows_per_group),
            ("VECTORS", vectors),
        ],
        grid=(32, rows // rows_per_group, 1),
        threadgroup=(32, groups, 1),
        output_shapes=[(vectors, 1, rows)],
        output_dtypes=[mx.float16],
    )[0]


def _layout(x, weights, vectors):
    import mlx.core as mx

    if len(weights) != 3:
        return None
    packed, scales, offsets = weights
    width = x.shape[-1]
    rows, words = packed.shape
    if (
        x.shape != (vectors, 1, width)
        or x.dtype != mx.float16
        or packed.dtype != mx.uint32
        or scales.dtype != mx.float16
        or offsets.dtype != mx.float16
        or not rows
        or not width
        or rows * width >= 1 << 32
        or width % 32
        or scales.shape != (rows, width // 32)
        or offsets.shape != scales.shape
        or words * 32 not in (width * 6, width * 8)
    ):
        return None
    return rows, width, words * 32 // width


def single_projection(x, weights):
    layout = _layout(x, weights, 1)
    config = _SINGLE.get(layout)
    if config is None:
        from ..backends.apple.voice_transformer import _linear

        return _linear(x, weights)
    return _launch(x, weights, layout[2], *config)


def paired_projection(x, weights):
    import mlx.core as mx
    from ..backends.apple.voice_transformer import _linear

    layout = _layout(x, weights, 2)
    if layout is None:
        raise ValueError("Breeze realtime 双路投影布局不符")
    rows, width, bits = layout
    if width % 512 or rows % 8:
        return mx.concatenate([_linear(x[i : i + 1], weights) for i in (0, 1)])
    return _launch(x, weights, bits, 2, 4)


def decode(net, x, offset, cache, mask, project):
    """Share the SDK block, attention, RoPE and cache logic between the two stages."""
    import mlx.core as mx

    updated = []
    for i, layer in enumerate(net.layers):
        kv = None if cache is None else cache[2 * i : 2 * i + 2]
        x, k, v = net._block(x, layer, offset, kv, mask, last=i == len(net.layers) - 1, project=project)
        updated.extend((k, v))
    return mx.fast.rms_norm(x, net.norm, net.eps), updated
