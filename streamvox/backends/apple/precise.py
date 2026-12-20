"""用 Metal 的 FP32 SIMD 乘加执行小投影，不改变宿主进程的 MLX 浮点设置。"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="streamvox_f32_product",
        input_names=["x", "w"],
        output_names=["y"],
        header="#include <metal_simdgroup_matrix>\n",
        source="""
            const uint col = thread_position_in_grid.x / 32 * 8;
            const uint row = thread_position_in_grid.y * 8;
            const uint batch = thread_position_in_grid.z;
            simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint k = 0; k < K; k += 8) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, x + (batch * M + row) * K + k, K);
                simdgroup_load(b, w + (batch * K + k) * N + col, N);
                simdgroup_multiply_accumulate(acc, a, b, acc);
            }
            simdgroup_store(acc, y + (batch * M + row) * N + col, N);
        """,
    )


def product(x, weight):
    """FP32 乘积，支持共享投影及按注意力头分别计算，8×8 对齐只补零。"""
    k, n = weight.shape[-2:]
    if x.shape[-1] != k or (weight.ndim != 2 and x.shape[:-2] != weight.shape[:-2]):
        raise ValueError(f"FP32 投影的维度不匹配 {x.shape} 和 {weight.shape}")
    batch = weight.size // (k * n)
    m = x.size // (k * batch)
    rows, inner, cols = (m + 7) // 8 * 8, (k + 7) // 8 * 8, (n + 7) // 8 * 8
    values = x.astype(mx.float32).reshape(batch, m, k)
    matrices = weight.astype(mx.float32).reshape(batch, k, n)
    if m != rows or k != inner:
        values = mx.pad(values, ((0, 0), (0, rows - m), (0, inner - k)))
    if n != cols or k != inner:
        matrices = mx.pad(matrices, ((0, 0), (0, inner - k), (0, cols - n)))
    y = _kernel()(
        inputs=[values, matrices],
        template=[("M", rows), ("K", inner), ("N", cols)],
        grid=(cols // 8 * 32, rows // 8, batch),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, rows, cols)],
        output_dtypes=[mx.float32],
    )[0]
    return y[:, :m, :n].reshape(*x.shape[:-1], n)


def projection(x, weight):
    """Respect FP32 decoder projections without changing global MLX settings."""
    return product(x, weight) if x.dtype == mx.float32 else x @ weight


@lru_cache(maxsize=1)
def _tiny_projection():
    return mx.fast.metal_kernel(
        name="streamvox_row_pair",
        input_names=["x", "w"],
        output_names=["y"],
        source="""
            const uint n = thread_position_in_grid.y * 4;
            const uint lane = thread_position_in_grid.x;
            float a[M][4] = {};
            for (uint k = lane * 4; k < K; k += 128) {
                float4 rows[M];
                for (uint m = 0; m < M; ++m) {
                    uint j = m * K + k;
                    rows[m] = float4(x[j], x[j+1], x[j+2], x[j+3]);
                }
                for (uint c = 0; c < 4; ++c) {
                    uint j = (n + c) * K + k;
                    const float4 weight(w[j], w[j+1], w[j+2], w[j+3]);
                    for (uint m = 0; m < M; ++m)
                        a[m][c] += dot(rows[m], weight);
                }
            }
            for (uint m = 0; m < M; ++m) {
                for (uint c = 0; c < 4; ++c) {
                    float total = simd_sum(a[m][c]);
                    if (lane == 0) y[m * N + n + c] = total;
                }
            }
        """,
    )


def project_half(x, weight):
    """FP16 权重驻留，1 或 2 行输入共用读带宽，门控异常值及累加全程 FP32。"""
    n, k = weight.shape
    m = x.size // k
    if m not in (1, 2) or x.shape[-1] != k or k % 128 or n % 4 or weight.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("Unsupported projection geometry")
    return _tiny_projection()(
        inputs=[x.astype(mx.float32), weight],
        template=[("M", m), ("N", n), ("K", k)],
        grid=(32, n // 4, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[mx.float32],
    )[0]
