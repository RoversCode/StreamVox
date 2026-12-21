"""VoxCPM2 5/11 位置的局部全注意力。一个 SIMD 组处理一个查询头的一行。"""

from functools import lru_cache

import mlx.core as mx


# 保留原图的单精度运算边界。旋转和加权求和若被合并为 FMA，声学轨迹可能改变。
# 每个输入头为 128 个连续 float，每个线程读 4 个，权重不需要额外转换。
_HEADER = """
inline float4 rounded(float4 x) {
    volatile float4 y = x;
    return y;
}
inline float4 rotated(const device float *h, const device float *c,
                      const device float *s, uint col) {
    const float4 x = *(const device float4*)(h + col);
    const float4 other = *(const device float4*)(h + (col ^ 64));
    const float4 cosine = *(const device float4*)(c + col);
    const float4 sine = *(const device float4*)(s + col);
    return rounded(x * cosine) + rounded((col < 64 ? -other : other) * sine);
}
"""

_SOURCE = """
    const uint row = thread_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup;
    const uint col = lane * 4;
    const uint head = row % 16;
    const uint t = (row / 16) % L;
    const uint group = head / 8;
    const device float *batch = features + row / (16 * L) * (L * 2560);
    const float4 q = rotated(batch + t*2560 + head*128, cs + 128*t, sn + 128*t, col);
    float scores[L];
    float peak = -INFINITY;
    for (uint i = 0; i < L; ++i) {
        const float4 k = rotated(batch + i*2560 + (16+group)*128, cs + 128*i, sn + 128*i, col);
        const float4 z = q * k;
        scores[i] = simd_sum(z.x + z.y + z.z + z.w) * 0.08838834764831845f;
        peak = max(peak, scores[i]);
    }
    // Match the four-value reduction lanes of the FP32 softmax.
    float denom = 0.0f;
    for (uint i = 0; i < L; ++i) {
        scores[i] = fast::exp(scores[i] - peak);
        if (i / 4 == lane) denom += scores[i];
    }
    const float inv = 1.0f / simd_sum(denom);
    float4 terms[L];
    for (uint i = 0; i < L; ++i) {
        const device float *p = batch + i*2560 + (18+group)*128 + col;
        terms[i] = rounded((scores[i] * inv) * *(const device float4*)p);
    }
    // Same eight strided column sums as the unrolled MLX 0.33 reference.
    float4 answer = 0.0f;
    for (uint i = 0; i < min(uint(L), 8u); ++i) {
        float4 value = terms[i];
        if (i + 8 < L) value += terms[i + 8];
        answer += value;
    }
    *(device float4*)(out + row*128 + col) = answer;
"""


@lru_cache(maxsize=1)
def _attention():
    return mx.fast.metal_kernel(
        name="streamvox_vox_attention",
        input_names=["features", "cs", "sn"],
        output_names=["out"],
        source=_SOURCE,
        header=_HEADER,
    )


def reference_attention(y, cos, sin):
    """按原顺序展开分组注意力，供非固定宽度和逐值验证使用。"""
    batch, length, _ = y.shape

    def rotate(h):
        a, b = mx.split(h, 2, axis=-1)
        return h * cos + mx.concatenate([-b, a], axis=-1) * sin

    heads = y.reshape(batch, length, 20, 128).transpose(0, 2, 1, 3)
    q, k, v = mx.split(heads, [16, 18], axis=1)
    q = rotate(q).reshape(batch, 2, 8, length, 128)
    k = rotate(k)
    score = mx.sum(q[..., None, :] * k[:, :, None, None, :, :], axis=-1) * (128**-0.5)
    probabilities = mx.softmax(score, axis=-1, precise=True)
    y = mx.sum(probabilities[..., None] * v[:, :, None, None, :, :], axis=-2)
    return y.reshape(batch, 16, length, 128).transpose(0, 2, 1, 3).reshape(batch, length, 2048)


def local_attention(y, cos, sin):
    batch, length, width = y.shape
    if (
        width != 2560
        or batch < 1
        or length < 1
        or cos.shape != (length, 128)
        or sin.shape != cos.shape
        or any(a.dtype != mx.float32 for a in (y, cos, sin))
    ):
        raise ValueError("VoxCPM2 局部注意力的输入布局或精度不正确")
    if length not in (5, 11) or y.size >= 2**32:
        return reference_attention(y, cos, sin)
    return _attention()(
        inputs=[y, cos, sin],
        template=[("L", length)],
        grid=(32, batch * length * 16, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, length, 2048)],
        output_dtypes=[mx.float32],
    )[0]
