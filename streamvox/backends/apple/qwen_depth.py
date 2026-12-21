"""Map the original F16 GGUF once and run a complete Qwen code frame on Metal.

The physical order is set by the offline exporter. llama.cpp still sees all of
the individual tensors so existing predictor LoRAs work on the same file.
"""

from __future__ import annotations

from pathlib import Path

import gguf
import mlx.core as mx
import numpy as np

from .sampling import sample
from .precise import project_half
from .voice_transformer import VoiceTransformer, _swiglu


def _joined(base, tensors, names, shape):
    start = position = tensors[names[0]].data_offset
    for key in names:
        item = tensors[key]
        if (
            item.data_offset != position
            or item.data.ndim != 2
            or item.data.shape[1] != shape[1]
            or item.data.dtype != np.float16
        ):
            raise ValueError(f"Noncontiguous F16 predictor projection: {key}")
        position += item.data.nbytes
    if position - start != shape[0] * shape[1] * 2 or start < 0 or position > base.size:
        raise ValueError(f"Inconsistent GGUF span: {names[0]}")
    return base[start:position].view(mx.float16).reshape(shape)


def _read(path):
    reader = gguf.GGUFReader(path)
    stamp = reader.fields.get("streamvox.apple.fused_predictor")
    if stamp is None or stamp.contents() != 1:
        raise ValueError("Missing GGUF Apple predictor layout")
    tensors = {t.name: t for t in reader.tensors}
    if len(tensors) != 58 or len(reader.tensors) != 58:
        raise ValueError("Unexpected predictor tensor count")
    return tensors


def embedding_views(path):
    """Projected input rows for the LoRA fallback share the deployed GGUF."""
    data = _read(path)["token_embd.weight"].data
    if data.dtype != np.float16 or data.shape != (15 * 2048, 1024):
        raise ValueError("Expected fifteen projection tables")
    return data.reshape(15, 2048, 1024)


class QwenDepth(VoiceTransformer):
    width = 1024
    n_heads = 16
    n_kv = 8
    eps = 1e-6
    traditional = False
    rotary_base = 1e6
    rotary_freqs = None
    output_q8 = None

    def __init__(self, path: Path):
        tensors = _read(path)
        mapped = np.memmap(path, mode="c", dtype=np.uint8)
        try:
            base = mx.from_dlpack(mapped, copy=False)
        except (ValueError, RuntimeError, BufferError):
            base = mx.array(mapped)

        def norm(name, width=1024):
            x = tensors[name + ".weight"].data
            if x.shape != (width,) or x.dtype != np.float32:
                raise ValueError(f"Invalid normalization: {name}")
            return mx.array(x, dtype=mx.float32)

        def layer(i):
            prefix = f"blk.{i}."

            def weights(n, k, *names):
                keys = [prefix + key + ".weight" for key in names]
                return (_joined(base, tensors, keys, (n, k)),)

            return (
                norm(prefix + "attn_norm"),
                weights(4096, 1024, "attn_q", "attn_k", "attn_v"),
                norm(prefix + "attn_q_norm", 128),
                norm(prefix + "attn_k_norm", 128),
                weights(1024, 2048, "attn_output"),
                norm(prefix + "ffn_norm"),
                weights(6144, 1024, "ffn_gate", "ffn_up"),
                weights(1024, 3072, "ffn_down"),
            )

        self.norm = norm("output_norm")
        self.embedding = _joined(base, tensors, ["token_embd.weight"], (15 * 2048, 1024))
        self.output = _joined(base, tensors, ["output.weight"], (15 * 2048, 1024))
        self.layers = [layer(i) for i in range(5)]
        self.activation = mx.compile(_swiglu)
        mx.eval(self.layers, self.norm, self.embedding, self.output)
        self._params = self._compiled = None

    def _block(self, *args, **kwargs):
        # In the third FFN, real SwiGLU activations exceed the FP16 range.
        return super()._block(*args, **kwargs, project=lambda x, w: project_half(x, w[0]))

    def _scores(self, hidden, j):
        return project_half(hidden, self.output[j * 2048 : (j + 1) * 2048])

    def _next_embedding(self, j, code):
        return self.embedding[2048 * j + code].reshape(1, 1, 1024).astype(mx.float32)

    def _compile(self, temperature, k, p):
        def step(prefill, random):
            cache = None
            codes = []
            x = prefill
            for j in range(15):
                hidden, cache = self.forward(x, 0 if j == 0 else j + 1, cache)
                scores = self._scores(hidden, j)
                code = sample(scores, random[j], k, p, temperature)
                codes.append(mx.where(mx.all(mx.isfinite(scores)), code, -1))
                if j < 14:
                    x = self._next_embedding(j, code)
            return mx.stack(codes)

        return mx.compile(step)

    def frame(self, prefill, sampler, parameters):
        temperature = parameters.temperature if parameters.do_sample else 0.0
        key = (temperature, parameters.top_k, parameters.top_p)
        if self._params != key:
            self._compiled = self._compile(*key)
            self._params = key
        draws = sampler.rng.random(15).astype("f") if temperature > 0 else np.zeros(15, "f")
        result = np.asarray(
            self._compiled(mx.array(prefill, dtype=mx.float32), mx.array(draws)), dtype=np.int64
        )
        if result.min() < 0:
            raise RuntimeError("Qwen3 Predictor 出现非有限值")
        return result

    def close(self):
        self._compiled = self._params = None
        super().close()
