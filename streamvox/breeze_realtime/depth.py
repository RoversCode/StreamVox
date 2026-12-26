"""Single-frame projection for the Breeze acoustic model on Apple Silicon."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .affine import decode, single_projection


@lru_cache(maxsize=1)
def _gemv():
    # One output per SIMD group improves occupancy on the 1024-row down
    # projection. Keep 16 elements per lane, including MLX's reduction order.
    return mx.fast.metal_kernel(
        name="breeze_depth_q4",
        input_names=["x", "codes", "scale", "bias"],
        output_names=["result"],
        source=r"""
        const uint row = thread_position_in_grid.y;
        float acc = 0.f;
        for (uint k = thread_index_in_simdgroup*16; k < K; k += 512) {
            const uint offset = row*K + k;
            const uint2 words = *reinterpret_cast<const device uint2 *>(codes + offset / 8);
            float sum = 0.f;
            float value = 0.f;
            for (int j = 0; j < 4; ++j) {
                float4 v = float4(*reinterpret_cast<const device half4 *>(x + k + 4*j));
                ushort part = ushort(words[j/2] >> ((j%2)*16));
                float4 q = float4((ushort4(part) >> ushort4(0, 4, 8, 12)) & 15);
                sum += dot(v, float4(1));
                value += dot(v, q);
            }
            acc += float(scale[offset/G]) * value + float(bias[offset/G]) * sum;
        }
        float row_sum = simd_sum(acc);
        if (!thread_index_in_simdgroup) result[row] = half(row_sum);
        """,
    )


def project(x, weights):
    w, scale, bias = weights
    n, words = w.shape
    k = x.shape[-1]
    if (
        x.shape != (1, 1, k)
        or (n, k) not in {(16384, 1024), (1024, 8192)}
        or words * 8 != k
        or scale.shape not in {(n, k // 32), (n, k // 64)}
        or bias.shape != scale.shape
        or (x.dtype, w.dtype, scale.dtype, bias.dtype) != (mx.float16, mx.uint32, mx.float16, mx.float16)
    ):
        return single_projection(x, weights)
    return _gemv()(
        inputs=[x, *weights],
        template=[("K", k), ("G", k // scale.shape[1])],
        grid=(32, n, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(1, 1, n)],
        output_dtypes=[mx.float16],
    )[0]


class DepthModel:
    """Use the same per-frame KV history, attention, logits and sampler as the SDK."""

    def __init__(self, model):
        self._model = model
        self.dtype, self.width = model.dtype, model.width

    @property
    def embedding(self):
        return self._model.embedding

    def logits(self, *args, **kwargs):
        return self._model.logits(*args, **kwargs)

    def forward(self, x, offset, cache):
        return decode(self._model, x, offset, cache, None, project)

    def close(self):
        self._model.close()
