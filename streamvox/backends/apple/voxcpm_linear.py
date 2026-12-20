"""VoxCPM2 局部网络的 FP32 小矩阵乘法，权重以可逆的 16 位格式存储。"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .precise import product

# 单步 LocEnc 的输入是 5 个位置。LocDiT 同时推理正负条件，共 22 个位置。
# 每组 32 个线程处理一到两个 8 列块，在寄存器里恢复原始 FP32 权重。
# 保留 FP32 输入、乘法与累计，避免把 800 MiB 权重逐步展开到统一内存。
_SOURCE = """
    const uint col = thread_position_in_grid.x / 32;
    const uint slice = thread_position_in_grid.y;
    const uint n = col * 8 * TN;
    simdgroup_float8x8 acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k = slice*(K/S); k < (slice+1)*(K/S); k += 8) {
        simdgroup_float8x8 b[TN];
        for (int j = 0; j < TN; ++j) {
            simdgroup_matrix<bfloat, 8, 8> raw;
            simdgroup_load(raw, w + (n + 8*j)*K + 8*k, 8);
            b[j].thread_elements()[0] = float(raw.thread_elements()[0]);
            b[j].thread_elements()[1] = float(raw.thread_elements()[1]);
        }
        for (int i = 0; i < TM; ++i) {
            simdgroup_float8x8 a;
            simdgroup_load(a, x + 8*i*K+k, K);
            for (int j = 0; j < TN; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
        }
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            simdgroup_store(acc[i][j], y + (slice*TM+i)*8*N+n+8*j, N);
"""


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="streamvox_voxcpm_fp32",
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE,
        header="#include <metal_simdgroup_matrix>\n",
    )


@lru_cache(maxsize=1)
def supports_packed_weights() -> bool:
    """实际编译并执行一块金属矩阵，不支持 bfloat SIMD 的设备仍可使用常规 FP32。"""
    if not mx.metal.is_available():
        return False
    try:
        x = mx.ones((5, 1024), dtype=mx.float32)
        weight = pack(mx.ones((1024, 16), dtype=mx.bfloat16))
        return mx.all(linear(x, weight) == 1024.0).item()
    except (RuntimeError, ValueError, MemoryError):
        return False


def pack(weight):
    """按 8×8 块排列权重。保留原始形状，只改变各块在内存中的排列。"""
    if weight.dtype != mx.bfloat16:
        return weight
    k, n = weight.shape
    if k not in (1024, 2048, 4096) or n % 16:
        return weight.astype(mx.float32)
    tiles = weight.reshape(k // 8, 8, n // 8, 8).transpose(2, 0, 1, 3)
    return mx.contiguous(tiles).reshape(k, n)


def linear(x, weight):
    """单步推理使用小矩阵内核，参考音色的长序列交给标准 MLX 矩阵乘法。"""
    if weight.dtype != mx.bfloat16:
        return product(x, weight)
    k, n = weight.shape
    m = x.size // k
    if x.shape[-1] != k or x.dtype != mx.float32:
        raise ValueError("VoxCPM2 局部投影需要匹配的 FP32 特征")
    if m not in (5, 22):
        unpacked = weight.reshape(n // 8, k // 8, 8, 8).transpose(1, 2, 0, 3)
        return product(x, unpacked.reshape(k, n))
    rows = (m + 7) // 8
    columns = 1 if m == 5 else 2
    # 与固定版本 MLX 的 FP32 归约一致。窄输出矩阵按 K 拆分以提高并行度。
    parts = 1 if k == 1024 else k // 512
    padded = mx.pad(x.reshape(m, k), [(0, rows * 8 - m), (0, 0)])
    y = _kernel()(
        inputs=[padded, weight],
        template=[("TM", rows), ("TN", columns), ("K", k), ("N", n), ("S", parts)],
        grid=(n // columns // 8 * 32, parts, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(parts, rows * 8, n)],
        output_dtypes=[mx.float32],
    )[0]
    if parts > 1:
        y = mx.sum(y, axis=0)
    return y.reshape(-1, n)[:m].reshape(*x.shape[:-1], n)
