"""Lossless block dictionaries for Qwen's Talker and code predictor.

Store either original BF16 patterns or the existing F16 GGUF export values. No
calibration or choice of representative points. Sorting the distinct bit
patterns also preserves both signs of zero and makes the layout canonical.
"""

from __future__ import annotations

import numpy as np

from .dictionary import BLOCK, decode as decode, encode as encode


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
