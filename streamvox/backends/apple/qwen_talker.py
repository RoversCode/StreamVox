"""Causal MLX Qwen3-TTS Talker for the pinned BF16 checkpoints.

Text and acoustic prompts use the same 1-D position in every rotary plane.
Retain a single read-only speaker prefix. Generated suffixes, including a
cancelled utterance, never become part of the next request.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import mlx.core as mx

from .checkpoint import load_component
from .prefix import PrefixState
from .qwen_indexed import IndexedProjections, project
from .voice_transformer import VoiceTransformer


class IndexedTalker(IndexedProjections, PrefixState, VoiceTransformer):
    n_heads = 16
    n_kv = 8
    n_layer = 28
    vocab_size = 3072
    eps = 1e-6
    traditional = False
    rotary_base = 1e6
    rotary_freqs = None
    output_q8 = None

    def __init__(self, path: Path, width: int, *, max_bytes: int, n_ctx: int):
        if width not in (1024, 2048) or n_ctx <= 0:
            raise ValueError("Invalid Qwen Talker configuration")
        self.width = self.n_embd = self.n_embd_inp = self.n_embd_out = width
        self.n_ctx = n_ctx
        state = load_component(path, "qwen_talker", {"layers", "norm", "output"})
        self._configure(state, "talker", max_bytes)
        self._compiled = mx.compile(self._one)
        self.invalidate_all()

    def _snapshot_prefix(self):
        return self._position, self._cache

    def _restore_prefix(self, seq_ids):
        self._position, self._cache = (self._prefix_len, self._prefix) if seq_ids else (0, None)

    def mount_adapters(self, mounts):
        if self.adapters.mount(mounts):
            self.invalidate_all()
            self._compiled = mx.compile(self._one)

    def _scores(self, h):
        return self.adapters.apply("output", h, project(h, self.output))

    def _one(self, x, offset, past, valid):
        h, updated = self.forward(x, offset, past, valid)
        return h, self._scores(h), updated

    def _decode(self, data, start, *, single, extract_logits, extract_embeddings):
        n = len(data)
        if start != self._position or n <= 0 or data.shape != (n, self.width) or start + n > self.n_ctx:
            raise ValueError("Inconsistent Qwen Talker input or cache position")
        if single:
            if n != 1 or self._cache is None:
                raise ValueError("Expected a cached single-position Qwen decode")
            if start == self._cache[0].shape[2]:
                padding = min(128 - start % 128, self.n_ctx - start)
                self._cache = [mx.pad(v, [(0, 0), (0, 0), (0, padding), (0, 0)]) for v in self._cache]
            x = mx.array(data[None], dtype=mx.float32)
            offset = mx.array(start)
            valid = mx.arange(self._cache[0].shape[2]) <= offset
            h, logits, self._cache = self._compiled(x, offset, self._cache, valid)
        else:
            if self._cache is not None and self._cache[0].shape[2] != start:
                raise ValueError("Expected an unpadded prompt cache")
            for i in range(0, n, 128):
                x = mx.array(data[None, i : i + 128], dtype=mx.float32)
                h, self._cache = self.forward(x, start + i, self._cache)
                if i + 128 < n:
                    mx.eval(self._cache)
            logits = self._scores(h) if extract_logits else None
        mx.eval(h, self._cache, [] if logits is None else logits)
        self._position += n
        return (
            np.asarray(logits[0]) if extract_logits else None,
            np.asarray(h[0]) if extract_embeddings else None,
        )

    def prefill_embeddings(self, embeddings, *, start_positions, seq_ids, **kwargs):
        if len(embeddings) != 1 or len(start_positions) != 1 or tuple(seq_ids) != (0,):
            raise ValueError("Qwen Talker needs a single prompt")
        return self._decode(embeddings[0], start_positions[0], single=False, **kwargs)

    def step_embeddings(self, embeddings, *, positions, seq_ids, **kwargs):
        if len(positions) != 1 or tuple(seq_ids) != (0,):
            raise ValueError("Qwen Talker needs a single input")
        return self._decode(embeddings, positions[0], single=True, **kwargs)

    def close(self):
        self.invalidate_all()
        self._compiled = None
        super().close()
