"""双路引导单步推理。只共享投影权重的读取，不共享指令、旋转位置或 KV 写入。"""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx


@lru_cache(maxsize=1)
def _kernel():
    return mx.fast.metal_kernel(
        name="svx_breeze_pair",
        input_names=["x", "w"],
        output_names=["y"],
        source="""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y * R;
        float a[2][R] = {};
        for (uint i=lane*4; i<K; i+=128) {
            float4 xb[2];
            for (ushort b=0; b<2; b++)
                xb[b] = float4(*reinterpret_cast<const device bfloat4 *>(x+b*K+i));
            for (ushort r=0; r<R; r++) {
                float4 v = float4(*reinterpret_cast<const device bfloat4 *>(w+(row+r)*K+i));
                for (ushort b=0; b<2; b++) {
                    a[b][r] += xb[b][0]*v[0];
                    a[b][r] += xb[b][1]*v[1];
                    a[b][r] += xb[b][2]*v[2];
                    a[b][r] += xb[b][3]*v[3];
                }
            }
        }
        for (ushort b=0; b<2; b++)
            for (ushort r=0; r<R; r++) {
                float t = a[b][r];
                #pragma clang loop unroll(full)
                for (ushort s=16; s>=1; s>>=1)
                    t += simd_shuffle_down(t,s);
                if (lane==0) y[b*N+row+r]=bfloat(t);
            }
        """,
    )


def paired_matvec(x, weight):
    """复用同一块 BF16 权重，分别按单行 GEMV 的顺序进行 FP32 累加。"""
    if (
        x.shape[:2] != (2, 1)
        or x.ndim != 3
        or weight.ndim != 2
        or x.dtype != mx.bfloat16
        or weight.dtype != x.dtype
    ):
        raise ValueError("Breeze 双路推理需要两条 BF16 单步输入及稠密权重")
    n, k = weight.shape
    if k != x.shape[-1] or not k or not n or k % 128 or n % 16 or n * k > 1 << 32:
        raise ValueError("Breeze 双路投影维度不匹配")
    r = 4
    return _kernel()(
        inputs=[x, weight],
        template=[("K", k), ("N", n), ("R", r)],
        output_shapes=[(2, 1, n)],
        output_dtypes=[mx.bfloat16],
        grid=(32, n // r, 1),
        threadgroup=(32, 4, 1),
    )[0]


def step(model, x, offsets, caches, masks):
    updated = [[], []]
    for i, layer in enumerate(model.layers):
        pre, (qkv,), qn, kn, (out,), post, (gate,), (down,) = layer
        fused = paired_matvec(mx.fast.rms_norm(x, pre, model.eps), qkv)
        rows = []
        for b in range(2):
            y, k, v = model._attention(
                fused[b : b + 1], qn, kn, offsets[b], caches[b][2 * i : 2 * i + 2], masks[b]
            )
            rows.append(y)
            updated[b].extend((k, v))
        x = x + paired_matvec(mx.concatenate(rows), out)
        z = paired_matvec(mx.fast.rms_norm(x, post, model.eps), gate)
        x = x + paired_matvec(model.activation(z), down)
    h = mx.fast.rms_norm(x, model.norm, model.eps)
    logits = mx.concatenate([model.logits(h[i : i + 1]) for i in range(2)])
    return h, logits, updated


def can_pair(model):
    """GGUF、量化与查表投影继续调用各自的实现。"""
    return (
        model.backbone
        and model.dtype == mx.bfloat16
        and bool(model.layers)
        and all(len(layer[i]) == 1 for layer in model.layers for i in (1, 4, 6, 7))
    )
