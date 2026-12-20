"""在单个 Metal 图中生成 Breeze TTS 2 每帧的其余 15 个声学码。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import is_checkpoint
from .precise import product
from .voice_transformer import VoiceTransformer

_VOCAB = 2051
_CODES = 2048
_DEPTH = 15


def depth_probabilities(scores, temperature, top_k, top_p, cfg):
    """复现 StreamVox 对普通与带条件引导的深度分支使用的两种筛选顺序。"""
    scores = scores / temperature
    if cfg:
        probs = mx.softmax(scores, precise=True)
        if 0 < top_k < scores.size:
            threshold = mx.min(mx.topk(probs, top_k))
            high, tied = probs > threshold, probs == threshold
            # 引导路径仅保留精确的 k 个候选，并列按词表编号补足。
            keep = high | (tied & (mx.cumsum(tied.astype(mx.int32)) <= top_k - mx.sum(high)))
            probs = mx.where(keep, probs, 0)
            probs = probs / mx.sum(probs)
        if top_p < 1:
            order = mx.argsort(-probs)
            keep = mx.concatenate([mx.array([True]), mx.cumsum(probs[order][:-1]) <= top_p])
            probs = mx.where(keep[mx.argsort(order)], probs, 0)
            probs = probs / mx.sum(probs)
        return probs
    if 0 < top_k < scores.size:
        threshold = mx.min(mx.topk(scores, top_k))
        scores = mx.where(scores < threshold, -mx.inf, scores)
    if top_p < 1:
        order = mx.argsort(scores)
        probs = mx.softmax(scores[order], precise=True)
        keep = mx.concatenate([mx.cumsum(probs[:-1]) > (1 - top_p), mx.array([True])])
        scores = mx.where(keep[mx.argsort(order)], scores, -mx.inf)
    return mx.softmax(scores, precise=True)


class BreezeDepth:
    def __init__(self, path: Path):
        self.model = VoiceTransformer(path)
        self.conditioner = None
        if is_checkpoint(path):
            self.conditioner = mx.load(str(path.with_name("breeze_conditioner.npy")))
            if self.conditioner.shape != (2048, 1024) or self.conditioner.dtype != mx.float32:
                raise ValueError("Breeze 深度投影不符")
            mx.eval(self.conditioner)
        self._compiled = self._params = None

    def reset_frame(self):
        # KV 仅在单帧内部共享，不会在不同轮次或不同帧间复用。
        pass

    def close(self):
        self._compiled = None
        self.conditioner = None
        self.model.close()

    def _compile(self, sample, top_k, top_p, temperature):
        def frame(hidden, first, uniform, scale):
            if self.conditioner is not None:
                hidden = product(hidden, self.conditioner)
            hidden = hidden.astype(self.model.dtype)
            batch = hidden.shape[0]
            step = first
            cache = None
            codes = [first]
            for j in range(_DEPTH):
                emb = self.model.embedding[step + j * _VOCAB]
                x = mx.broadcast_to(emb, (batch, 1, self.model.width))
                if j == 0:
                    x = mx.concatenate([hidden[:, None, :], x], axis=1)
                h, cache = self.model.forward(x, 0 if j == 0 else j + 1, cache)
                # 每一级只读所属的 2048 个合法候选，跳过三个保留符号。
                logits = self.model.logits(h, start=j * _VOCAB, count=_CODES)
                scores = logits[0] if batch == 1 else logits[1] + scale * (logits[0] - logits[1])
                if sample:
                    probs = depth_probabilities(scores, temperature, top_k, top_p, batch > 1)
                    cumulative = mx.cumsum(probs)
                    index = mx.sum(cumulative <= uniform[j] * cumulative[-1])
                    step = mx.minimum(index, _CODES - 1).astype(mx.int32)
                else:
                    step = mx.argmax(scores).astype(mx.int32)
                codes.append(step)
            return mx.stack(codes)

        return mx.compile(frame)

    def frame(self, hidden, first, sampler, parameters):
        params = (
            parameters.do_sample and parameters.temperature > 0,
            parameters.top_k,
            parameters.top_p,
            parameters.temperature,
        )
        if self._params != params:
            self._compiled = self._compile(*params)
            self._params = params
        draws = sampler.rng.random(_DEPTH).astype("f") if params[0] else np.zeros(_DEPTH, "f")
        codes = self._compiled(
            mx.array(hidden),
            mx.array(first, dtype=mx.int32),
            mx.array(draws),
            mx.array(parameters.cfg_scale, dtype=mx.float32),
        )
        return np.asarray(codes, dtype=np.int64)
