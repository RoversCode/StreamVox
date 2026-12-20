"""Direct Metal execution of the lossless FP16 and BF16 dictionaries.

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
from .qwen_lora import QwenAdapters, projections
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
                float4 weight;
                if constexpr (RAW) {
                    uint4 bits=uint4(table[idx.x],table[idx.y],table[idx.z],table[idx.w]);
                    weight=as_type<float4>(bits<<16);
                } else {
                    weight=float4(table[idx.x],table[idx.y],table[idx.z],table[idx.w]);
                }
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
        or (low.dtype, high.dtype) != (mx.uint32, mx.uint16)
        or table.dtype not in (mx.float16, mx.uint16)
    ):
        raise ValueError("Invalid Qwen predictor dictionary")


def project(x, weights):
    k = x.shape[-1]
    m = x.size // k
    n = weights[0].shape[0]
    validate(weights, n, k)
    if m > 2 and x.dtype == mx.float32 and weights[2].dtype == mx.uint16:
        return _prefill(x, weights)
    if m not in (1, 2) or x.dtype != mx.float32:
        raise ValueError("Expected one or two FP32 inputs")
    return _lookup()(
        inputs=[x, *weights],
        template=[("K", k), ("N", n), ("M", m), ("RAW", int(weights[2].dtype == mx.uint16))],
        grid=(32, n // 2, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(*x.shape[:-1], n)],
        output_dtypes=[mx.float32],
    )[0]


def embedding_view(t):
    """Map only the stored NPY payload. Each selected row is converted inside the frame graph."""
    data = t.raw if isinstance(t, BFloatTable) else t
    dtype = (
        mx.bfloat16 if isinstance(t, BFloatTable) else (mx.float32 if data.dtype == np.float32 else mx.float16)
    )
    if (
        data.shape != (2048, 1024)
        or data.dtype
        != (np.uint16 if dtype == mx.bfloat16 else (np.float32 if dtype == mx.float32 else np.float16))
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


class IndexedProjections:
    def _configure(self, state, stage, max_bytes):
        self.layers = state["layers"]
        self.norm = state["norm"]
        self.output = state["output"]
        head = 3072 if stage == "talker" else 15 * 2048
        self.raw = isinstance(self.output, (tuple, list))
        if self.raw:
            validate(self.output, head, self.width)
            if self.output[2].dtype != mx.uint16:
                raise ValueError("Expected original BF16 outputs")
        elif stage != "predictor" or self.output.shape != (head, self.width) or self.output.dtype != mx.float16:
            raise ValueError("Unexpected Qwen output projection")
        if (
            len(self.layers) != self.n_layer
            or self.norm.shape != (self.width,)
            or self.norm.dtype != mx.float32
        ):
            raise ValueError("Unexpected Qwen layer count or model width")
        self.parts = {}
        for i, layer in enumerate(self.layers):
            if len(layer) != 8 or any(
                layer[j].shape != (d,) or layer[j].dtype != mx.float32
                for j, d in ((0, self.width), (2, 128), (3, 128), (5, self.width))
            ):
                raise ValueError("Invalid Qwen normalization")
            for j, k, spans in projections(self.width):
                validate(layer[j], sum(n for _, n in spans), k)
                if self.raw != (layer[j][2].dtype == mx.uint16):
                    raise ValueError("Different Qwen layer and output precision")
                self.parts[id(layer[j])] = [(f"blk.{i}.{name}", width) for name, width in spans]
        self.adapters = QwenAdapters(max_bytes, stage=stage, width=self.width)
        self.activation = mx.compile(_swiglu)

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

    @property
    def adapter_fingerprint(self):
        return self.adapters.fingerprint

    def unmount_adapters(self):
        self.mount_adapters(())

    def close(self):
        self.parts.clear()
        self.adapters.clear()
        super().close()


class IndexedDepth(IndexedProjections, QwenDepth):
    """Native five-layer predictor with no duplicate GGUF model or KV context."""

    n_layer = 5
    n_embd = n_embd_inp = n_embd_out = 1024

    def __init__(self, path: Path, assets, *, max_bytes):
        state = load_component(path, "qwen_predictor", {"layers", "norm", "output"})
        self._configure(state, "predictor", max_bytes)
        self.embedding = [embedding_view(t) for t in assets.emb_tables_1024[1:]]
        if len(self.embedding) != 15:
            raise ValueError("Expected fifteen projected embedding tables")
        self._params = self._compiled = None
        mx.eval(self.embedding)

    def _scores(self, hidden, j):
        if self.raw:
            low, high, book = self.output
            at = j * 2048
            # Each codebook has eight independent 262144-value blocks.
            values = project(hidden, (low[at : at + 2048], high[at : at + 2048], book[8 * j : 8 * j + 8]))
        else:
            values = super()._scores(hidden, j)
        return self.adapters.apply("output", hidden, values, start=j * 2048)

    def _next_embedding(self, j, code):
        row = self.embedding[j][code].reshape(1, 1, 1024)
        if not self.raw:
            row = row.astype(mx.float16)
        return row.astype(mx.float32)

    def mount_adapters(self, mounts):
        if self.adapters.mount(mounts):
            self._params = self._compiled = None

    def reset_frame(self):
        # The complete history belongs to one compiled frame.
        pass


@lru_cache(maxsize=1)
def _tile():
    return mx.fast.metal_kernel(
        name="streamvox_prefill_dictionary",
        input_names=["x", "lo", "hi", "book"],
        output_names=["y"],
        header="#include <metal_simdgroup_matrix>\n",
        source="""
        // Each SIMD group computes eight output channels. A lane owns
        // two adjacent values of an 8 by 8 Apple matrix fragment.
        const uint col=thread_position_in_grid.x/32*8;
        const uint row=thread_position_in_grid.y*8*T;
        const uint lane=thread_index_in_simdgroup;
        const uint out=col+((lane>>1)&3)+((lane>>2)&4);
        const uint ki=((lane>>1)&4)+2*(lane&1);
        simdgroup_float8x8 sums[T];
        for (uint t=0; t<T; ++t)
            sums[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for (uint k=0; k<K; k+=8) {
            const uint at=(out*K+k+ki)>>2;
            uint low=lo[at]>>((ki&2)*8), upper=hi[at]>>((ki&2)*4);
            const uint base=(at>>16)<<12;
            uint a=book[base+(low&255)+((upper&15)<<8)];
            uint b=book[base+((low>>8)&255)+((upper&240)<<4)];
            simdgroup_float8x8 w;
            w.thread_elements()[0]=as_type<float>(a<<16);
            w.thread_elements()[1]=as_type<float>(b<<16);
            for (uint t=0;t<T;t++){
                simdgroup_float8x8 input;
                simdgroup_load(input,x+(row+8*t)*K+k,K,ulong2(0,0),true);
                simdgroup_multiply_accumulate(sums[t],w,input,sums[t]);
            }
        }
        for(uint t=0;t<T;t++)
            simdgroup_store(sums[t],y+(row+8*t)*N+col,N,ulong2(0,0),true);
        """,
    )


def _prefill(x, weights):
    n = weights[0].shape[0]
    k = x.shape[-1]
    m = x.size // k
    t = 1 if m <= 8 else (2 if m <= 16 else (4 if m <= 32 else 8))
    count = (m + t * 8 - 1) // (t * 8)
    rows = count * t * 8
    a = x.reshape(m, k)
    if rows != m:
        a = mx.pad(a, [(0, rows - m), (0, 0)])
    result = _tile()(
        inputs=[a, *weights],
        template=[("N", n), ("K", k), ("T", t)],
        grid=(4 * n, count, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, n)],
        output_dtypes=[mx.float32],
    )[0]
    return result[:m].reshape(*x.shape[:-1], n)
