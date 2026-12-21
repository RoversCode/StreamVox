"""GGUF LoRA support for the native Qwen3 Talker and code predictor.

The predictor receives externally assembled embeddings. Only its projections
and the selected output rows are evaluated. LoRA is applied in FP32 without
merging it into either the dictionary or the immutable base weights.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path
import math

import gguf
import numpy as np
import mlx.core as mx

from ...assets.verified_files import cached_sha256
from ...assets.voice_bundle import compute_adapter_fingerprint
from ..llama.lora import AdapterKey
from .precise import product


def projections(width):
    """Ordered output rows for QKV, attention output, gate/up and down."""
    return (
        (1, width, (("attn_q", 2048), ("attn_k", 1024), ("attn_v", 1024))),
        (4, 2048, (("attn_output", width),)),
        (6, width, (("ffn_gate", 3 * width), ("ffn_up", 3 * width))),
        (7, 3 * width, (("ffn_down", width),)),
    )


def shapes(stage, width):
    if stage not in {"predictor", "talker"} or width not in {1024, 2048}:
        raise ValueError("Unsupported Qwen stage")
    depth = 5 if stage == "predictor" else 28
    result = {
        f"blk.{i}.{name}": (n, k)
        for i in range(depth)
        for _, k, parts in projections(width)
        for name, n in parts
    }
    result["output"] = (15 * 2048 if stage == "predictor" else 3072, width)
    return result


def _floats(t):
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        y = gguf.dequantize(t.data, t.tensor_type)
    elif t.tensor_type in (gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.F32):
        y = t.data
    else:
        raise ValueError("Use FP32, FP16 or BF16 LoRA matrices")
    if y.ndim != 2 or not np.isfinite(y).all():
        raise ValueError("Invalid LoRA matrix")
    return np.ascontiguousarray(y, dtype=np.float32)


def _load(path, stage, expected):
    reader = gguf.GGUFReader(path)

    def metadata(key, default=None):
        entry = reader.fields.get(key)
        return default if entry is None else entry.contents()

    if (
        metadata("general.type") != "adapter"
        or metadata("general.architecture") != ("qwen3" if stage == "predictor" else "qwen3vl")
        or metadata("adapter.type") != "lora"
        or "adapter.alora.invocation_tokens" in reader.fields
    ):
        raise ValueError("Expected a matching Qwen3 GGUF LoRA adapter")
    alpha = float(metadata("adapter.lora.alpha", 0.0))
    if not math.isfinite(alpha):
        raise ValueError("Invalid LoRA alpha")
    tensors = {}
    for t in reader.tensors:
        name, _, kind = t.name.partition(".weight.lora_")
        pair = tensors.setdefault(name, {})
        if name not in expected or kind not in ("a", "b") or kind in pair:
            raise ValueError(f"Unsupported Qwen adapter target {t.name}")
        pair[kind] = _floats(t)
    result = {}
    for key, pair in tensors.items():
        if set(pair) != {"a", "b"}:
            raise ValueError(f"Incomplete LoRA pair {key}")
        a, b = pair["a"], pair["b"]
        rank = a.shape[0]
        if rank <= 0 or b.shape[1] != rank or (b.shape[0], a.shape[1]) != expected[key]:
            raise ValueError(f"Wrong LoRA dimensions {key}")
        result[key] = mx.array(a.T.copy()), mx.array(b.T.copy()), alpha / rank if alpha else 1.0
    if not result:
        raise ValueError("Empty GGUF LoRA")
    return result


class QwenAdapters:
    """Only manipulated inside Qwen's serialized request/adapter lifecycle."""

    def __init__(self, max_bytes, *, stage="predictor", width=1024):
        self.stage = stage
        self.shapes = shapes(stage, width)
        self.limit = max_bytes
        self.total_bytes = 0
        self.items = OrderedDict()
        self.fingerprint = "base"
        self.active = {}

    def __len__(self):
        return len(self.items)

    def get_or_load(self, key: AdapterKey, path: Path):
        if key.stage_id != self.stage or cached_sha256(path) != key.sha256:
            raise ValueError("Qwen adapter ID or file digest mismatch")
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key][0]
        loaded = _load(path, self.stage, self.shapes)
        size = sum(a.nbytes + b.nbytes for a, b, _ in loaded.values())
        if cached_sha256(path) != key.sha256:
            raise ValueError("Adapter changed while opening it")
        self.items[key] = (loaded, size)
        self.total_bytes += size
        while self.total_bytes > self.limit and len(self.items) > 1:
            self.evict(next(iter(self.items)))
        return loaded

    def mount(self, mounts):
        selected = tuple(
            m for m in mounts if m.stage_id == self.stage and m.format == "gguf_lora" and round(m.scale, 4)
        )
        if not all(math.isfinite(m.scale) for m in selected):
            raise ValueError("Invalid LoRA scale")
        fingerprint = compute_adapter_fingerprint(selected)
        if fingerprint == self.fingerprint:
            return False
        active = {}
        for mount in selected:
            key = AdapterKey(mount.stage_id, mount.adapter_id, mount.sha256)
            for name, (a, b, scale) in self.get_or_load(key, mount.path).items():
                active.setdefault(name, []).append((a, b, float(mount.scale) * scale))
        self.active = active
        self.fingerprint = fingerprint
        return True

    def apply(self, key, x, original, *, start=0):
        for a, b, scale in self.active.get(key, ()):
            original = original + product(product(x, a), b[:, start : start + original.shape[-1]]) * scale
        return original

    def evict(self, key):
        item = self.items.pop(key, None)
        if item is None:
            return False
        self.total_bytes -= item[1]
        return True

    def clear(self):
        self.mount(())
        self.items.clear()
        self.total_bytes = 0
