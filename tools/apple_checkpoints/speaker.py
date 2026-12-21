"""Pack ECAPA-TDNN directly from the two pinned Qwen3-TTS Base snapshots."""

from __future__ import annotations

import mlx.core as mx
import numpy as np


def packed(src):
    config = src.config["speaker_encoder_config"]
    weights = {}
    for key in sorted(src.names):
        if not key.startswith("speaker_encoder."):
            continue
        value = src.raw(key)
        if value.dtype != np.uint16 or not np.isfinite(src.numpy(key)).all():
            raise ValueError(f"Expected original finite BF16 {key}")
        if key.endswith(".weight"):
            c, n, k = value.shape
            if k not in (1, 3, 5):
                raise ValueError(f"Unsupported speaker convolution {key}")
            value = value.transpose(2, 1, 0).reshape(k * n, c)
        elif not key.endswith(".bias") or value.ndim != 1:
            raise ValueError(f"Unexpected speaker parameter {key}")
        weights[key.removeprefix("speaker_encoder.")] = mx.array(np.ascontiguousarray(value)).view(mx.bfloat16)
    if (
        len(weights) != 76
        or config["sample_rate"] != 24000
        or config["enc_dim"] not in (1024, 2048)
        or weights["fc.weight"].shape != (3072, config["enc_dim"])
    ):
        raise ValueError("Unexpected speaker encoder topology")
    mx.eval(weights)
    return weights


def pack_speaker(b, src):
    b.pack(
        "speaker_encoder",
        {"w": packed(src)},
        {
            "sha256": src.pin["files"]["model.safetensors"]["sha256"],
            "dtype": "bfloat16",
            "sample_rate": 24000,
            "embedding": src.config["speaker_encoder_config"]["enc_dim"],
        },
    )
