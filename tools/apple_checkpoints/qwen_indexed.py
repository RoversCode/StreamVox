"""Lossless block dictionaries for Qwen's Talker and code predictor.

Store either original BF16 patterns or the existing F16 GGUF export values. No
calibration or choice of representative points. Sorting the distinct bit
patterns also preserves both signs of zero and makes the layout canonical.
"""

from __future__ import annotations

import numpy as np

BLOCK = 1 << 18
SYMBOLS = 4096


def decode(low, high, dictionary):
    """Independent offline bit-pattern check. Never used when loading the model."""
    if low.dtype != np.uint32 or high.dtype != np.uint16 or dictionary.dtype not in (np.float16, np.uint16):
        raise ValueError("Unexpected lookup storage type")
    if (
        low.ndim != 2
        or high.shape != low.shape
        or 4 * low.size % BLOCK
        or dictionary.shape != (low.size * 4 // BLOCK, SYMBOLS)
    ):
        raise ValueError("Unexpected lookup geometry")
    shift = np.arange(0, 16, 4, dtype="u2")
    upper = ((high.reshape(-1, 1) >> shift) & 15) << 8
    indices = low.view("u1").reshape(-1, 4).astype("u2") | upper
    return np.take_along_axis(dictionary, indices.reshape(-1, BLOCK), axis=1).reshape(len(low), -1)


def encode(weight):
    if (
        weight.dtype not in (np.float16, np.uint16)
        or weight.ndim != 2
        or not weight.size
        or weight.size % BLOCK
        or weight.shape[1] % 128
        or weight.shape[0] % 8
        or (weight.dtype == np.uint16 and ((weight & 0x7F80) == 0x7F80).any())
        or (weight.dtype == np.float16 and not np.isfinite(weight).all())
    ):
        raise ValueError("Expected complete, finite half-precision predictor blocks")
    words = np.ascontiguousarray(weight).view("<u2").reshape(-1, BLOCK)
    choices = np.zeros((len(words), SYMBOLS), dtype="<u2")
    indices = np.empty_like(words)
    mapping = np.empty(1 << 16, dtype="<u2")
    for i, block in enumerate(words):
        used = np.flatnonzero(np.bincount(block))
        if len(used) > SYMBOLS:
            raise ValueError("More than 4096 unique 16-bit patterns. Use the uncompressed export.")
        choices[i, : len(used)] = used
        mapping[used] = np.arange(len(used), dtype="<u2")
        indices[i] = mapping[block]
    codes = indices.reshape(len(weight), -1, 4)
    low = (codes & 255).astype("u1").view("<u4").reshape(len(weight), -1)
    shifts = np.arange(0, 16, 4, dtype="u2")
    high = np.bitwise_or.reduce((codes >> 8) << shifts, axis=-1)
    packed = low, high, choices.view(weight.dtype)
    if not np.array_equal(decode(*packed).view("u2"), weight.view("u2")):
        raise ValueError("Predictor dictionary changed a 16-bit pattern")
    return packed


def pack_network(builder, source, *, predictor: bool, bfloat: bool):
    import mlx.core as mx
    from .qwen import source_name

    def read(name):
        return source.numpy(source_name(name + ".weight", predictor))

    def raw(name):
        tensor = source.raw(name)
        if tensor.dtype != np.uint16:
            raise ValueError("Expected a pinned BF16 Qwen matrix")
        return tensor

    def indexed(x):
        return tuple(mx.array(t) for t in encode(x))

    def layer(i):
        def norm(field):
            return mx.array(read(f"blk.{i}.{field}"), dtype=mx.float32)

        def matrices(*fields):
            if bfloat:
                blocks = [raw(source_name(f"blk.{i}.{key}.weight", predictor)) for key in fields]
                return indexed(np.concatenate(blocks))
            original = np.concatenate([read(f"blk.{i}.{key}") for key in fields])
            return indexed(original.astype("f2"))

        return (
            norm("attn_norm"),
            matrices("attn_q", "attn_k", "attn_v"),
            norm("attn_q_norm"),
            norm("attn_k_norm"),
            matrices("attn_output"),
            norm("ffn_norm"),
            matrices("ffn_gate", "ffn_up"),
            matrices("ffn_down"),
        )

    if predictor:
        heads = [f"talker.code_predictor.lm_head.{i}.weight" for i in range(15)]
        output = (
            indexed(np.concatenate([raw(key) for key in heads]))
            if bfloat
            else mx.array(np.concatenate([source.numpy(key).astype("f2") for key in heads]))
        )
    else:
        output = indexed(raw("talker.codec_head.weight"))
    state = dict(
        norm=mx.array(read("output_norm"), dtype=mx.float32),
        layers=[layer(i) for i in range(5)] if predictor else (layer(i) for i in range(28)),
        output=output,
    )
    builder.pack(
        "qwen_predictor" if predictor else "qwen_talker",
        state,
        {"precision": "BF16" if bfloat else "FP16", "dictionary": "uint12-le", "block": BLOCK},
    )
