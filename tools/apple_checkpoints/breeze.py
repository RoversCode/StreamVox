"""Offline T5Gemma2 dual attention and audio prefix tables."""

import mlx.core as mx
import numpy as np

from .voice import table, index_bfloat


def frontend(b, src, mode, *, mimi=False, index_text=False):
    if not mimi:
        b.reuse("audio_encoder.onnx")
    for name in ["tokenizer.json", "config.json", "codec_metadata.json"]:
        b.reuse(name)
    table(b.ckpt / "breeze_lookup.npy", src, "text_encoder.embed_tokens.weight")
    table(b.ckpt / "breeze_audio.npy", src, "depth_decoder.model.embed_tokens.weight")
    projection = src.numpy("depth_decoder.model.inputs_embeds_projector.weight").T
    np.save(b.ckpt / "breeze_conditioner.npy", np.ascontiguousarray(projection), allow_pickle=False)
    dtype = {"bf16": mx.bfloat16, "fp32": mx.float32}.get(mode, mx.float16)

    def blocks():
        for i in range(26):

            def read(name):
                return src.array(f"text_encoder.layers.{i}.{name}.weight", dtype)

            # Gemma2 norm scales are offsets from one. Apply this once in float32.
            def scale(name):
                return src.array(f"text_encoder.layers.{i}.{name}.weight", mx.float32) + 1

            qkv = mx.concatenate([read(f"self_attn.{c}_proj") for c in "qkv"])
            gate_up = mx.concatenate([read(f"mlp.{c}_proj") for c in ("gate", "up")])
            values = (
                scale("pre_self_attn_layernorm"),
                index_bfloat(qkv) if index_text else mx.contiguous(qkv.T),
                scale("self_attn.q_norm"),
                scale("self_attn.k_norm"),
                index_bfloat(read("self_attn.o_proj"))
                if index_text
                else mx.contiguous(read("self_attn.o_proj").T),
                scale("post_self_attn_layernorm"),
                scale("pre_feedforward_layernorm"),
                index_bfloat(gate_up) if index_text else (gate_up,),
                index_bfloat(read("mlp.down_proj")) if index_text else (read("mlp.down_proj"),),
                scale("post_feedforward_layernorm"),
            )
            mx.eval(values)
            yield values

    state = dict(
        special=src.array("text_encoder.embed_tokens.eoi_embedding", mx.float32),
        layers=blocks(),
        final_norm=src.array("text_encoder.norm.weight", mx.float32) + 1,
        projection=mx.contiguous(src.array("text_encoder_proj.weight", mx.float32 if index_text else dtype).T),
    )
    b.pack(
        "breeze_text",
        state,
        {"model": "T5Gemma2", "dtype": "BF16 indexed / FP32" if index_text else str(dtype), "norm": "FP32"},
    )
