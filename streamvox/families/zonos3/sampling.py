"""ZONOS3 独立采样与延迟码本重排，遵循 Zyphra 的 v2 生成约定。"""

from __future__ import annotations

from collections import deque

import numpy as np

CODEBOOKS = 10
EOS = 4096
PAD = 4097
TEXT_PAD = 8196


def exponential(rng, shape, columns=None):
    """与发布版的 CPU 指数分布采样顺序一致，每次使用两个 32 位 MT19937 输出。"""
    # 即使只保留 top-k，也消耗完整随机序列，保证后续各帧使用原先的随机数。
    words = rng.randint(0, 2**32, size=(*shape, 2), dtype=np.uint32)
    if columns is not None:
        words = words[np.arange(CODEBOOKS)[:, None], columns]
    mantissa = ((words[..., 0].astype(np.uint64) & 0x1FFFFF) << 32) | words[..., 1]
    return (-np.log1p(-(mantissa / 2**53))).astype(np.float32)


def sample(logits, history, options, rng, *, block_stop: int):
    """每行独立进行重复惩罚、top-k / top-p / min-p 和指数竞赛采样。"""
    scores = np.array(logits, dtype=np.float32, copy=True, order="C")
    scores[:, PAD] = -np.inf
    scores[np.arange(CODEBOOKS) > -block_stop, EOS] = -np.inf
    window = options["repetition_window"]
    penalty = options["repetition_penalty"]
    if window and penalty > 1 and len(history):
        recent = history[-window:, : options["repetition_codebooks"]].T
        books, offsets = np.nonzero((recent >= 0) & (recent < EOS))
        index = (books, recent[books, offsets])
        prev = scores[index]
        scores[index] = np.where(prev > 0, prev / penalty, prev * penalty)
    if not options["temperature"]:
        return scores.argmax(axis=-1).astype(np.int32)

    scores /= max(options["temperature"], 1e-6)
    k = options["top_k"] or EOS
    columns = None
    if k < scores.shape[1]:
        threshold = np.partition(scores, -k, axis=1)[:, -k, None]
        if k <= 512:
            # 每行至少有 k 项达到阈值。若有并列项溢出，保留完整分布。
            active = np.flatnonzero(scores >= threshold)
            if active.size == CODEBOOKS * k:
                columns = (active % scores.shape[1]).reshape(CODEBOOKS, k)
        if columns is None:
            scores[scores < threshold] = -np.inf
    if columns is None:
        prob = np.exp(scores - scores.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
    else:
        # 只对有效候选求指数。还原完整形状归一化，保留原先的求和顺序。
        values = scores.ravel()[active].reshape(CODEBOOKS, k)
        prob = np.exp(values - values.max(axis=1, keepdims=True))
        scores.fill(0)
        scores.ravel()[active] = prob.ravel()
        total = scores.sum(axis=1, keepdims=True)
        prob /= total
    if 0 < options["top_p"] < 1:
        order = np.argsort(-prob, axis=1)
        ranked = np.take_along_axis(prob, order, axis=1)
        discard = np.cumsum(ranked, axis=1) - ranked > options["top_p"]
        if columns is not None and np.any(
            (ranked[:, 1:] == ranked[:, :-1]) & (discard[:, 1:] != discard[:, :-1])
        ):
            # 并列概率恰好跨过 top-p 边界时沿用完整排序的顺序。
            columns = None
            prob = scores / total
            order = np.argsort(-prob, axis=1)
            ranked = np.take_along_axis(prob, order, axis=1)
            discard = np.cumsum(ranked, axis=1) - ranked > options["top_p"]
        ranked[discard] = 0
        np.put_along_axis(prob, order, ranked, axis=1)
    if options["min_p"]:
        prob[prob < options["min_p"] * prob.max(axis=1, keepdims=True)] = 0
    noise = exponential(rng, scores.shape, columns)
    chosen = np.argmax(prob / np.maximum(noise, np.finfo(np.float32).tiny), axis=1)
    if columns is not None:
        chosen = columns[np.arange(CODEBOOKS), chosen]
    return chosen.astype(np.int32)


class Undelay:
    """第 r 行的第 j 列属于第 r-j 帧，EOS 也必须按列还原真实位置。"""

    def __init__(self):
        self.rows = deque(maxlen=CODEBOOKS)
        self.count = 0
        self.end = None
        self.finished = False

    def push(self, row):
        if self.finished:
            raise RuntimeError("码本已经结束")
        self.rows.append(row)
        cols = np.flatnonzero(row == EOS)
        if len(cols):
            end = self.count - int(cols[-1])
            self.end = end if self.end is None else min(self.end, end)
        self.count += 1
        index = self.count - CODEBOOKS
        self.finished = self.end is not None and index + 1 >= self.end
        if index < 0 or (self.end is not None and index >= self.end):
            return None
        return np.array([line[i] for i, line in enumerate(self.rows)], dtype=np.int32)


class PartialFrames:
    """前 k 个码本齐备后即可解码。首包使用当时所有已知列，之后可切回完整帧。"""

    def __init__(self, rows, *, codebooks, first, first_only):
        self.data = np.full((rows, CODEBOOKS), -1, np.int32)
        self.columns = np.arange(CODEBOOKS)
        self.count = self.emitted = 0
        self.limit = rows
        self.codebooks, self.first, self.first_only = codebooks, first, first_only
        self.finished = False

    def push(self, row):
        i = self.count
        self.count += 1
        cols = self.columns[: i + 1]
        ids = row[: len(cols)]
        for stop in np.flatnonzero(ids == EOS):
            self.limit = min(self.limit, i - int(stop))
        self.data[i - cols, cols] = np.where(ids < EOS, ids, -1)
        k = CODEBOOKS if self.emitted and self.first_only else self.codebooks
        ready = min(self.count + 1 - k, self.limit)
        if not self.emitted and ready < min(self.first, self.limit):
            return ()
        if ready <= self.emitted:
            self.finished = self.emitted >= self.limit
            return ()
        values = self.data[self.emitted : ready].copy()
        if np.any(values[:, 0] < 0):
            raise ValueError("语义码本缺失")
        self.emitted = ready
        self.finished = ready >= self.limit
        return values
