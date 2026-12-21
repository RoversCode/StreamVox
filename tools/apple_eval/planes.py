"""Study sharing the target byte stream with a 4-bit acoustic proposal.

Offline rearrangement only. Pack high and low nibbles separately. The high
plane predicts bin midpoints. Every verification projection uses both planes,
the original scale and bias, and the same arithmetic as an affine Q8 step.
"""

from __future__ import annotations

from functools import lru_cache
import numpy as np
import mlx.core as mx
from streamvox.backends.apple.voice_transformer import VoiceTransformer, _linear


def restore(high, low):
    if high.shape != low.shape or high.dtype != mx.uint32 or low.dtype != mx.uint32:
        raise ValueError("Incompatible nibble planes")
    upper, lower = [np.ascontiguousarray(np.asarray(x)).view("u1") for x in (high, low)]
    out = np.empty((len(upper), 2 * upper.shape[-1]), dtype=np.uint8)
    out[:, ::2] = (upper << 4) | (lower & 15)
    out[:, 1::2] = (upper & 240) | (lower >> 4)
    return out.view("<u4")


def decompose(weights):
    raw, scale, bias = weights
    if (
        raw.dtype != mx.uint32
        or raw.ndim != 2
        or raw.shape[1] % 64
        or scale.shape != bias.shape
        or scale.shape != (len(raw), raw.shape[1] // 8)
    ):
        raise ValueError("Expected a group-32 affine byte matrix")
    q = np.ascontiguousarray(np.asarray(raw)).view("u1")
    even, odd = q[:, ::2], q[:, 1::2]
    upper = mx.array(np.ascontiguousarray((even >> 4) | (odd & 240)).view("<u4"))
    lower = mx.array(np.ascontiguousarray((even & 15) | (odd << 4)).view("<u4"))
    if not np.array_equal(restore(upper, lower), np.asarray(raw)):
        raise ValueError("Reversible nibble mapping failed")
    return upper, lower, scale, bias


@lru_cache(maxsize=1)
def _multiply():
    return mx.fast.metal_kernel(
        name="svx_plane_project",
        input_names=["a", "upper", "lower", "scale", "bias"],
        output_names=["b"],
        source="""
        const uint lane = thread_index_in_simdgroup;
        const uint first = (thread_position_in_grid.x >> 5) * 2;
        float accum[2][M] = {};
        for (uint pos=lane*8; pos<K; pos+=256) {
            float activations[M][8];
            float offset[M] = {};
            for (uint v=0; v<M; ++v) {
                for (uint j=0; j<8; ++j) {
                    float x = float(a[v*K+pos+j]);
                    activations[v][j] = x;
                    offset[v] += x;
                }
            }
            for (uint i=0; i<2; ++i) {
                const uint at = (first+i)*K+pos;
                const uint h=upper[at>>3];
                uint l=0;
                if constexpr (!PROPOSE) l=lower[at>>3];
                const uint e=((h&0x0f0f0f0fu)<<4)|(l&0x0f0f0f0fu);
                const uint o=(h&0xf0f0f0f0u)|((l>>4)&0x0f0f0f0fu);
                const float s = scale[at>>5], z = bias[at>>5];
                float sums[M] = {};
                for (uint j=0; j<8; ++j) {
                    float value;
                    if constexpr (PROPOSE) value=float((h>>(4*j)) & 15u);
                    else value = float((((j&1) ? o : e) >> ((j>>1)*8)) & 255u);
                    for(uint v=0; v<M; ++v) sums[v] += value*activations[v][j];
                }
                for(uint v=0; v<M; ++v) {
                    if constexpr (PROPOSE)
                        accum[i][v] += (16.f*s)*sums[v]+offset[v]*(z+7.5f*s);
                    else
                        accum[i][v] += s*sums[v]+offset[v]*z;
                }
            }
        }
        for(uint i=0; i<2; ++i) {
            for(uint v=0; v<M; ++v) {
                float sum=simd_sum(accum[i][v]);
                if(lane==0) b[v*N+first+i]=half(sum);
            }
        }
        """,
    )


def _layout(x, weights):
    if x.ndim != 3 or x.shape[0] != 1 or x.dtype != mx.float16:
        raise ValueError("Expected an FP16 row batch")
    _, m, k = x.shape
    n = len(weights[0])
    if (
        not n
        or n % 4
        or k % 256
        or not k
        or not 1 <= m <= 4
        or len(weights) != 4
        or any(t.shape != (n, k // 8) or t.dtype != mx.uint32 for t in weights[:2])
        or any(t.shape != (n, k // 32) or t.dtype != mx.float16 for t in weights[2:])
    ):
        raise ValueError("Inconsistent byte planes")
    return n, m, k


def apply(x, weights, proposal=False):
    n, m, k = _layout(x, weights)
    return _multiply()(
        inputs=[x, *weights],
        template=[("K", k), ("N", n), ("M", m), ("PROPOSE", int(proposal))],
        grid=(16 * n, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(1, m, n)],
        output_dtypes=[mx.float16],
    )[0]


@lru_cache(maxsize=1)
def _wide():
    # MLX 0.33 uses 8 lanes per affine output for a two-position prefix
    # on Apple GPU generation 15 and later. A single-row sum here would
    # already perturb all the subsequent KV entries.
    return mx.fast.metal_kernel(
        name="svx_plane_first_pair",
        input_names=["x", "hi", "lo", "scale", "bias"],
        output_names=["y"],
        source="""
            const uint n = thread_position_in_grid.x >> 3;
            const uint lane = thread_index_in_simdgroup & 7;
            float accum[2] = {};
            for (uint k = lane * 32; k < K; k += 256) {
                const uint base = n * K + k;
                const float s = scale[base >> 5], z = bias[base >> 5];
                #pragma clang loop unroll(full)
                for (uint d = 0; d < 32; d += 8) {
                    const uint p = (base + d) >> 3;
                    const uint h = hi[p], l = lo[p];
                    float tile[2] = {};
                    #pragma clang loop unroll(full)
                    for (uint i = 0; i < 8; ++i) {
                        const uint q = (((h >> (4*i)) & 15) << 4) | ((l >> (4*i)) & 15);
                        const float w = s * float(q) + z;
                        tile[0] += float(x[k + d + i]) * w;
                        tile[1] += float(x[K + k + d + i]) * w;
                    }
                    accum[0] += tile[0];
                    accum[1] += tile[1];
                }
            }
            for (uint v = 0; v < 2; ++v) {
                float value = accum[v];
                value += simd_shuffle_down(value, 4);
                value += simd_shuffle_down(value, 2);
                value += simd_shuffle_down(value, 1);
                if (lane == 0) y[v*N+n] = half(value);
            }
        """,
    )


def prefix(x, weights):
    if len(weights) == 1:
        return _linear(x, weights)
    n, m, k = _layout(x, weights)
    family = mx.device_info()["architecture"]
    if m == 1 or family.startswith(("applegpu_g13", "applegpu_g14")):
        return apply(x, weights)
    if m != 2:
        raise ValueError("The depth prefix must have exactly two positions")
    return _wide()(
        inputs=[x, *weights],
        template=[("K", k), ("N", n)],
        grid=(n * 8, 1, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, 2, n)],
        output_dtypes=[mx.float16],
    )[0]


def high(x, w):
    return _linear(x, w) if len(w) == 1 else apply(x, w, True)


class PlaneNetwork(VoiceTransformer):
    @classmethod
    def share(cls, original, layers):
        net = object.__new__(cls)
        net.__dict__.update(vars(original))
        net.layers = layers
        return net

    def _block(self, *args, **kwargs):
        kwargs.setdefault("project", prefix)
        return super()._block(*args, **kwargs)


class ProposalNetwork(PlaneNetwork):
    def _block(self, *args, **kwargs):
        kwargs.setdefault("project", high)
        return super()._block(*args, **kwargs)
