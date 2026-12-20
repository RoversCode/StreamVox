"""Direct Metal execution of the lossless FP16 dictionary format.

The 12-bit fields are addresses, not approximations of the weight. Each
simdgroup follows project_half's reduction order, including its 4-wide
float dot products. No full-sized FP16 projection is materialised.
"""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import numpy as np
import mlx.core as mx

from .checkpoint import load_component
from .qwen_depth import QwenDepth
from .qwen_lora import PredictorAdapters
from .voice_transformer import VoiceTransformer, _swiglu
from ...assets.bfloat import BFloatTable


@lru_cache(maxsize=1)
def _lookup():
    return mx.fast.metal_kernel(
        name="streamvox_indexed_half",
        input_names=["x", "lo", "hi", "table"],
        output_names=["y"],
        source="""
        const uint lane=thread_index_in_simdgroup;
        const uint n=thread_position_in_grid.y*2;
        float accum[M][2]={};
        for (uint k=lane*4;k<K;k+=128) {
            float4 rows[M];
            for (uint m=0;m<M;++m)
                rows[m]=*reinterpret_cast<const device float4*>(x+m*K+k);
            for (uint r=0;r<2;++r) {
                uint pos=((n+r)*K+k)>>2;
                uint p=lo[pos], q=hi[pos];
                uint4 low=(uint4(p)>>uint4(0,8,16,24)) & 255u;
                uint4 high=(uint4(q)>>uint4(0,4,8,12)) & 15u;
                uint4 idx=(low|(high<<8))+((pos>>16)<<12);
                const float4 weight(table[idx.x],table[idx.y],table[idx.z],table[idx.w]);
                for (uint m=0;m<M;++m)
                    accum[m][r]+=dot(rows[m],weight);
            }
        }
        for (uint m=0;m<M;++m) for (uint r=0;r<2;++r){
            float v=simd_sum(accum[m][r]);
            if (lane==0) y[m*N+n+r]=v;
        }
        """,
    )


def validate(weights, n, k):
    low, high, table = weights
    if (
        not n
        or not k
        or n % 8
        or k % 128
        or (n * k) % (1 << 18)
        or low.shape != (n, k // 4)
        or high.shape != low.shape
        or table.shape != (n * k >> 18, 4096)
        or (low.dtype, high.dtype, table.dtype) != (mx.uint32, mx.uint16, mx.float16)
    ):
        raise ValueError("Invalid Qwen predictor dictionary")


def project(x, weights):
    k = x.shape[-1]
    m = x.size // k
    n = weights[0].shape[0]
    validate(weights, n, k)
    if m not in (1, 2) or x.dtype != mx.float32:
        raise ValueError("Expected one or two FP32 inputs")
    return _lookup()(
        inputs=[x, *weights],
        template=[("K", k), ("N", n), ("M", m)],
        grid=(32, n // 2, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[mx.float32],
    )[0]


def embedding_view(t):
    """Map only the stored NPY payload. Each selected row is converted inside the frame graph."""
    data = t.raw if isinstance(t, BFloatTable) else t
    dtype = mx.bfloat16 if isinstance(t, BFloatTable) else mx.float16
    if (
        data.shape != (2048, 1024)
        or data.dtype != (np.uint16 if dtype == mx.bfloat16 else np.float16)
        or not isinstance(data, np.memmap)
        or not data.flags.c_contiguous
    ):
        raise ValueError("Invalid indexed predictor embedding")
    mapped = np.memmap(data.filename, dtype=np.uint8, mode="c")
    start = int(data.offset)
    if start + data.nbytes != mapped.size:
        raise ValueError("Inconsistent embedding length")
    try:
        base = mx.from_dlpack(mapped, copy=False)
    except (BufferError, RuntimeError, ValueError):
        base = mx.array(mapped)
    return base[start:].view(dtype).reshape(data.shape)


class IndexedDepth(QwenDepth):
    """Native F16 predictor and adaptor binding. No duplicate llama.cpp model or KV context."""

    n_layer = 5
    n_embd = n_embd_inp = n_embd_out = 1024

    def __init__(self, path: Path, assets, *, max_bytes):
        state = load_component(path, "qwen_predictor", {"layers", "norm", "output"})
        self.layers = state["layers"]
        self.norm = state["norm"]
        self.output = state["output"]
        if (
            len(self.layers) != self.n_layer
            or self.norm.shape != (1024,)
            or self.norm.dtype != mx.float32
            or self.output.shape != (15 * 2048, 1024)
            or self.output.dtype != mx.float16
        ):
            raise ValueError("Unexpected Qwen predictor geometry")
        self.embedding = [embedding_view(row) for row in assets.emb_tables_1024[1:]]
        if len(self.embedding) != 15:
            raise ValueError("Expected fifteen projected embedding tables")
        self.parts = {}
        for i, layer in enumerate(self.layers):
            if len(layer) != 8 or any(
                layer[idx].shape != (width,) or layer[idx].dtype != mx.float32
                for idx, width in ((0, 1024), (2, 128), (3, 128), (5, 1024))
            ):
                raise ValueError("Invalid Qwen predictor norms")
            for j, k, spans in (
                (1, 1024, (("attn_q", 2048), ("attn_k", 1024), ("attn_v", 1024))),
                (4, 2048, (("attn_output", 1024),)),
                (6, 1024, (("ffn_gate", 3072), ("ffn_up", 3072))),
                (7, 3072, (("ffn_down", 1024),)),
            ):
                validate(layer[j], sum(s for _, s in spans), k)
                self.parts[id(layer[j])] = [(f"blk.{i}.{name}", width) for name, width in spans]
        self.adapters = PredictorAdapters(max_bytes)
        self.activation = mx.compile(_swiglu)
        self._params = self._compiled = None
        mx.eval(self.embedding)

    def _project(self, x, w):
        y = project(x, w)
        if not self.adapters.active:
            return y
        parts = self.parts[id(w)]
        if not any(name in self.adapters.active for name, _ in parts):
            return y
        blocks = []
        start = 0
        for name, width in parts:
            blocks.append(self.adapters.apply(name, x, y[..., start : start + width]))
            start += width
        return mx.concatenate(blocks, axis=-1)

    def _block(self, *args, **kwargs):
        return VoiceTransformer._block(self, *args, **kwargs, project=self._project)

    def _scores(self, hidden, j):
        return self.adapters.apply("output", hidden, super()._scores(hidden, j), start=j * 2048)

    def _next_embedding(self, j, code):
        row = self.embedding[j][code].reshape(1, 1, 1024)
        # Match the F16 predictor export even for subnormal BF16 values.
        return row.astype(mx.float16).astype(mx.float32)

    @property
    def adapter_fingerprint(self):
        return self.adapters.fingerprint

    def mount_adapters(self, mounts):
        if self.adapters.mount(mounts):
            self._params = self._compiled = None

    def unmount_adapters(self):
        self.mount_adapters(())

    def reset_frame(self):
        # The full cache is local to each call of the compiled frame.
        pass

    def close(self):
        self.parts.clear()
        self.adapters.clear()
        super().close()
