"""Breeze Qwen3 主干。单路对话和双路指令都有独立的上下文。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .prefix import PrefixState
from .voice_transformer import VoiceTransformer


class BreezeBackbone(PrefixState):
    max_sequences = 2

    def __init__(self, path: Path, n_ctx: int, worker):
        self.worker = worker
        self.n_ctx = n_ctx
        self.model = VoiceTransformer(path)
        self.invalidate_all()
        self._step = mx.compile(self._decode_one)
        from .breeze_cfg import can_pair, step

        # 只有两个同时解码的条件分支会执行这张图。单路对话不需要额外计算。
        self._paired = (
            mx.compile(lambda x, ofs, caches, valid: step(self.model, x, ofs, caches, valid))
            if can_pair(self.model)
            else None
        )

    def reserve_ctx(self, total_capacity):
        # Runtime 传入两路上下文总容量。真正的 KV 页逐步申请。
        if total_capacity > self.n_ctx * self.max_sequences:
            raise ValueError("Breeze 请求超出当前上下文")

    def _snapshot_prefix(self):
        return self._positions[0], self._cache[0]

    def _restore_prefix(self, seq_ids):
        self._cache = [self._prefix if i in seq_ids else None for i in range(self.max_sequences)]
        self._positions = [self._prefix_len if i in seq_ids else 0 for i in range(self.max_sequences)]

    def close(self):
        self._step = self._paired = None
        self.invalidate_all()
        self.worker.call(self.model.close)

    def _decode_one(self, x, offset, cache, mask):
        h, updated = self.model.forward(x, offset, cache, mask)
        return h, self.model.logits(h), updated

    def _page(self, cache, position):
        capacity = cache[0].shape[2]
        if position == capacity:
            end = min((position // 128 + 1) * 128, self.n_ctx)
            pads = [(0, 0), (0, 0), (0, end - position), (0, 0)]
            cache = [mx.pad(k, pads) for k in cache]
        offset = mx.array(position)
        valid = mx.arange(cache[0].shape[2]) <= offset
        return cache, offset, valid

    def _decode_two(self, embeddings, positions, extract_logits, extract_embeddings):
        if tuple(positions) != tuple(self._positions) or not all(0 <= p < self.n_ctx for p in positions):
            raise ValueError("Breeze 双路输入超出当前上下文")
        pages = [self._page(self._cache[i], pos) for i, pos in enumerate(positions)]
        caches, offsets, masks = zip(*pages, strict=True)
        x = mx.array(embeddings[:, None, :], dtype=self.model.dtype)
        h, logits, updated = self._paired(x, offsets, caches, masks)
        h = h[:, 0].astype(mx.float32)
        mx.eval(h, logits, updated)
        self._cache = updated
        self._positions = [p + 1 for p in positions]
        return (np.asarray(logits) if extract_logits else None, np.asarray(h) if extract_embeddings else None)

    def _advance(self, seq, position, data):
        n = data.shape[1]
        if position != self._positions[seq] or n < 1 or position + n > self.n_ctx:
            raise ValueError("Breeze 主干输入超出当前上下文")
        cache = self._cache[seq]
        if cache is not None and n == 1:
            cache, offset, valid = self._page(cache, position)
            x = mx.array(data).astype(self.model.dtype)
            h, logits, cache = self._step(x, offset, cache, valid)
        else:
            if cache is not None:
                cache = [k[:, :, :position] for k in cache]
            for start in range(0, n, 256):
                x = mx.array(data[:, start : start + 256]).astype(self.model.dtype)
                h, cache = self.model.forward(x, position + start, cache)
                if start + 256 < n:
                    mx.eval(cache)
            logits = self.model.logits(h)
        mx.eval(h, logits, cache)
        self._cache[seq] = cache
        self._positions[seq] += n
        return np.asarray(h[0, 0].astype(mx.float32)), np.asarray(logits[0])

    def _decode(self, embeddings, positions, seq_ids, extract_logits, extract_embeddings):
        # 两条指令长度可以不同，不能补零后共用 RoPE 位置。
        rows = [
            self._advance(seq, pos, row[None])
            for row, seq, pos in zip(embeddings, seq_ids, positions, strict=True)
        ]
        hidden, logits = zip(*rows, strict=True)
        return (np.stack(logits) if extract_logits else None, np.stack(hidden) if extract_embeddings else None)

    def prefill_embeddings(self, embeddings, *, start_positions, seq_ids, **kwargs):
        return self.worker.call(self._decode, embeddings, start_positions, seq_ids, **kwargs)

    def step_embeddings(self, embeddings, *, positions, seq_ids, **kwargs):
        if self._paired is not None and tuple(seq_ids) == (0, 1) and all(c is not None for c in self._cache):
            return self.worker.call(self._decode_two, embeddings, positions, **kwargs)
        return self.worker.call(self._decode, embeddings[:, None, :], positions, seq_ids, **kwargs)
