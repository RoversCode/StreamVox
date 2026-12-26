"""Collect projection input energies using only the model and fixed non-personal text.

Calibration runs once at export. No reference recordings, voice files, text from
requests, audio or intermediate samples are written into the derived checkpoint.
"""

from __future__ import annotations

import gc
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

from ..assets.bfloat import open_table
from ..backends.apple.breeze_backbone import BreezeBackbone
from ..backends.apple.breeze_depth import BreezeDepth
from ..backends.apple.breeze_text import BreezeTextEncoder
from ..backends.apple.precise import product
from ..backends.apple.voice_transformer import _linear
from ..families.breeze.templates import build_target_embeddings
from ..stages.sampler import SamplingParams, UnifiedSampler

_TEXTS = (
    "沿着河边往前走，过了桥就能看见那家书店。",
    "别忘了带上水和钥匙，晚上可能会有风。",
    "周末的音乐会改在星期六七点十五分开始。",
    "请先打开 Calendar，再点右上角的小图标。",
    "What should we bring to the picnic on Sunday?",
    "People were gathering outside the museum as the sun came up.",
)


def importance(x):
    """A tempered second moment prevents isolated peaks dominating whole groups."""
    energy = mx.mean(mx.square(x.astype(mx.float32).reshape(-1, x.shape[-1])), axis=0)
    return mx.maximum(energy / mx.maximum(mx.mean(energy), 1e-20), 1e-5) ** 0.8


def _measure(model, examples):
    stats = []
    length = max(len(x) for x in examples)
    values = np.stack([np.pad(x, [(0, length - len(x)), (0, 0)]) for x in examples])
    x = mx.array(values, dtype=model.dtype)
    valid = mx.array(
        np.concatenate([np.arange(len(v), dtype="i") + i * length for i, v in enumerate(examples)])
    )

    def observe(y, w):
        stats.append(importance(y.reshape(-1, y.shape[-1])[valid]))
        return _linear(y, w)

    for layer in model.layers:
        x, _, _ = model._block(x, layer, 0, project=observe)
        mx.eval(x, stats[-4:])
    return [tuple(stats[i : i + 4]) for i in range(0, len(stats), 4)]


def measure(ckpt: Path, worker):
    """Run the two BF16 stages without a vocoder, then replay the captured inputs in parallel."""
    tokenizer = Tokenizer.from_file(str(ckpt / "tokenizer.json"))
    text = BreezeTextEncoder(ckpt / "breeze_text.mlx.json", worker)
    try:
        prompts = [
            build_target_embeddings(
                tokenizer=tokenizer, text_encoder=text, text=sentence, instructions=[""], hidden_size=2048
            )[0]
            for sentence in _TEXTS
        ]
    finally:
        text.close()
    del text, tokenizer
    gc.collect()
    table = open_table(ckpt / "breeze_audio.npy", shape=(16 * 2051, 2048))
    offsets = np.arange(16) * 2051
    params = SamplingParams(repetition_penalty=1.1, suppressed_tokens=(2048, 2049, 2050))
    acoustic = SamplingParams()
    backbone = BreezeBackbone(ckpt / "breeze_backbone.mlx.json", 512, worker)
    depth = BreezeDepth(ckpt / "breeze_depth.mlx.json")
    examples, frames = [], []
    try:
        for i, prompt in enumerate(prompts):
            sampler = UnifiedSampler(seed=413 + i)
            history = set()
            backbone.invalidate_all()
            inputs = [prompt]
            offset = 0
            for _ in range(16):
                hidden, logits = backbone._advance(0, offset, inputs[-1][None])
                offset += len(inputs[-1])
                first = sampler.sample(logits, params, history_set=history)
                if first == 2051:
                    break
                history.add(first)
                codes = depth.frame(hidden[None], first, sampler, acoustic)
                condition = product(mx.array(hidden[None]), depth.conditioner)
                emb = depth.model.embedding[mx.array(codes[:-1] + offsets[:-1])]
                frames.append(np.array(mx.concatenate([condition, emb.astype(mx.float32)])))
                inputs.append(table[codes + offsets].sum(axis=0, dtype=np.float32)[None])
            examples.append(np.concatenate(inputs))
        if not frames:
            raise ValueError("Breeze 校准未产生语音帧")
        return {
            "breeze_backbone": _measure(backbone.model, examples),
            "breeze_depth": _measure(depth.model, frames),
        }
    finally:
        depth.close()
        backbone.close()
