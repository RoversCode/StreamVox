"""BF16 mmap 查表。不需要为少量文本标记把整个词表转换或搬到设备上。"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class BFloatTable:
    """保留原始 BF16 的高 16 位，按索引无损展开到 FP32。"""

    def __init__(self, raw: np.memmap):
        self.raw = raw
        self.shape = raw.shape

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, key):
        bits = self.raw[key].astype(np.uint32)
        return np.left_shift(bits, np.uint32(16), out=bits).view(np.float32)


def open_table(path: Path, *, shape=None):
    """加载原始浮点表或 Apple 离线打包的 16 位存储。"""
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    if data.ndim != 2 or (shape is not None and data.shape != shape):
        raise ValueError(f"查表维度不符 {path.name}")
    if data.dtype == np.dtype("<u2"):
        return BFloatTable(data)
    if data.dtype not in (np.float16, np.float32):
        raise ValueError(f"查表权重类型不符 {path.name}")
    return data
