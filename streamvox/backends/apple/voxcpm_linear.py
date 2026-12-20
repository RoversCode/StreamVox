"""VoxCPM2 局部网络的 FP32 小矩阵乘法，权重以可逆的 16 位格式存储。"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .precise import product

# 单步 LocEnc 的输入是 5 个位置。LocDiT 同时推理正负条件，共 22 个位置。
# 每组 32 个线程处理一到两个 8 列块，在寄存器里恢复原始 FP32 权重。
# 保留 FP32 输入、乘法与累计，避免把 800 MiB 权重逐步展开到统一内存。
_NATIVE = """
            simdgroup_matrix<bfloat, 8, 8> raw;
            simdgroup_load(raw, w + offset, 8);
            b[j].thread_elements()[0] = float(raw.thread_elements()[0]);
            b[j].thread_elements()[1] = float(raw.thread_elements()[1]);
"""

# Older toolchains may lack BF16 SIMD matrix loads. Each SIMD lane holds
# two adjacent elements in an Apple 8x8 FP32 fragment.
_BITS = """
            const uint lane = thread_index_in_simdgroup;
            const uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
            const uint c = ((lane >> 1) & 4) + 2 * (lane & 1);
            const uint p = offset + r*8 + c;
            b[j].thread_elements()[0] = as_type<float>(uint(w[p]) << 16);
            b[j].thread_elements()[1] = as_type<float>(uint(w[p+1]) << 16);
"""

_SOURCE = """
    const uint col = thread_position_in_grid.x / 32;
    const uint slice = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z * TM * 8;
    const uint n = col * 8 * TN;
    simdgroup_float8x8 acc[TM][TN];
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (uint k = slice*(K/S); k < (slice+1)*(K/S); k += 8) {
        simdgroup_float8x8 b[TN];
        for (int j = 0; j < TN; ++j) {
            const uint offset = (n + 8*j)*K + 8*k;
            /*LOAD_TILE*/
        }
        for (int i = 0; i < TM; ++i) {
            simdgroup_float8x8 a;
            simdgroup_load(a, x + (row + 8*i)*K+k, K);
            for (int j = 0; j < TN; ++j)
                simdgroup_multiply_accumulate(acc[i][j], a, b[j], acc[i][j]);
        }
    }
    for (int i = 0; i < TM; ++i)
        for (int j = 0; j < TN; ++j)
            simdgroup_store(acc[i][j], y + (slice*threadgroups_per_grid.z*TM*8+row+8*i)*N+n+8*j, N);
"""


@lru_cache(maxsize=2)
def _kernel(mode):
    return mx.fast.metal_kernel(
        name="streamvox_voxcpm_fp32_" + mode,
        input_names=["x", "w"],
        output_names=["y"],
        source=_SOURCE.replace("/*LOAD_TILE*/", _NATIVE if mode == "native" else _BITS),
        header="#include <metal_simdgroup_matrix>\n",
    )


@lru_cache(maxsize=1)
def packed_mode() -> str | None:
    """用非均匀的矩阵检测实际的寄存器布局。每个进程只检查一次。"""
    if not mx.metal.is_available():
        return None
    for mode in ("native", "bits"):
        try:
            x = mx.eye(8, 1024, dtype=mx.float32)
            w = (mx.arange(1024 * 16).reshape(1024, 16) % 137 - 64).astype(mx.bfloat16)
            if mx.all(_project(x, pack(w), mode) == w[:8]).item():
                return mode
        except (RuntimeError, ValueError, MemoryError):
            continue
    return None


def supports_packed_weights() -> bool:
    return packed_mode() is not None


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
    """参考音频与单步均直接从预排布的权重读取，无需解包整层。"""
    if weight.dtype != mx.bfloat16:
        return product(x, weight)
    mode = packed_mode()
    if mode is None:
        raise ValueError("此设备不支持已打包的 BF16 投影")
    return _project(x, weight, mode)


def _project(x, weight, mode):
    k, n = weight.shape
    if (
        k not in (1024, 2048, 4096)
        or not n
        or n % 16
        or not x.size
        or x.shape[-1] != k
        or x.dtype != mx.float32
        or k * n >= 2**32
    ):
        raise ValueError("VoxCPM2 局部投影需要匹配的 FP32 特征和预排布权重")
    m = x.size // k
    tiles = min(4, (m + 7) // 8)
    blocks = (m + tiles * 8 - 1) // (tiles * 8)
    rows = blocks * tiles * 8
    columns = 1 if m <= 8 else 2
    # Only fixed single-step kernels used split K. Preserve prefill's FP32 summation order.
    parts = k // 512 if m in (5, 22) and k > 1024 else 1
    values = x.reshape(m, k)
    if rows != m:
        values = mx.pad(values, [(0, rows - m), (0, 0)])
    y = _kernel(mode)(
        inputs=[values, weight if mode == "native" else weight.view(mx.uint16)],
        template=[("TM", tiles), ("TN", columns), ("K", k), ("N", n), ("S", parts)],
        grid=(n // columns // 8 * 32, parts, blocks),
        threadgroup=(32, 1, 1),
        output_shapes=[(parts, rows, n)],
        output_dtypes=[mx.float32],
    )[0]
    if parts > 1:
        y = mx.sum(y, axis=0)
    return y.reshape(-1, n)[:m].reshape(*x.shape[:-1], n)
