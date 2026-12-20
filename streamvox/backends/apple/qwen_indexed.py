"""Direct Metal execution of the lossless FP16 and BF16 dictionaries.

The 12-bit fields are addresses, not approximations of the weight. Each
simdgroup follows project_half's reduction order, including its 4-wide
float dot products. No full-sized FP16 projection is materialised.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import mlx.core as mx

from .checkpoint import load_component
from .indexed import project_f32
from .qwen_depth import QwenDepth
from .qwen_lora import QwenAdapters, projections
from .voice_transformer import VoiceTransformer, _swiglu
from ...assets.bfloat import BFloatTable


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
    validate(weights, weights[0].shape[0], x.shape[-1])
    return project_f32(x, weights, 16)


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
