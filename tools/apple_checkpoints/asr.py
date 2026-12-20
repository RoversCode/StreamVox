"""Assemble Qwen3-ASR from the original BF16 audio tower and existing F16 llama.cpp decoder."""

import mlx.core as mx

from streamvox.backends.apple.qwen_asr import _FRONTEND
from streamvox.backends.apple.weights import read_weights
from .reader import Tensors


def convert(b, original):
    src = Tensors(original, b.sources["upstream"])

    def get(k):
        return src.array("thinker.audio_tower." + k, mx.float16)

    def projection(k):
        return mx.contiguous(get(k + ".weight").T)

    b.reuse("qwen3_asr_llm.f16.gguf")
    # Derived positional constant from the pinned FP16 graph, not a learned parameter.
    lookup, _ = read_weights(b.base / "qwen3_asr_encoder_frontend.fp16.onnx", _FRONTEND)
    conv = [
        (mx.contiguous(get(f"conv2d{i}.weight").transpose(0, 2, 3, 1)), get(f"conv2d{i}.bias"))
        for i in range(1, 4)
    ]
    b.pack(
        "asr_front",
        dict(conv=conv, projection=projection("conv_out"), position=lookup["unsqueeze_1"]),
        {"position": _FRONTEND, "layout": "NHWC"},
    )
    mats, w = [], {}
    for j in range(18):
        prefix = f"layers.{j}."
        attention = prefix + "self_attn."
        qkv = [attention + x + "_proj" for x in "qkv"]
        mats.append(mx.concatenate([projection(key) for key in qkv], axis=1))
        w[attention + "qkv.bias"] = mx.concatenate([get(key + ".bias") for key in qkv])
        for key in (attention + "out_proj", prefix + "fc1", prefix + "fc2"):
            mats.append(projection(key))
            w[key + ".bias"] = get(key + ".bias")
        for norm in ("self_attn_layer_norm", "final_layer_norm"):
            for kind in ("weight", "bias"):
                key = prefix + norm + "." + kind
                w[key] = get(key)
        mx.eval(w, mats)
    for key in ("proj1", "proj2"):
        mats.append(projection(key))
        w[key + ".bias"] = get(key + ".bias")
    for kind in ("weight", "bias"):
        w["ln_post." + kind] = get("ln_post." + kind)
    b.pack("asr_back", dict(matrices=mats, weights=w), {"layout": "fused QKV", "blocks": 18})
    b.finish({"encoder": "FP16/FP32", "decoder": "GGUF F16"})
