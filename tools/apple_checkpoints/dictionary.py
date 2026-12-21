"""Canonical per-block mappings from original 16-bit patterns to 12-bit addresses."""

from __future__ import annotations

import numpy as np

BLOCK = 1 << 18
SYMBOLS = 4096


class DictionaryOverflow(ValueError):
    """Cannot represent all distinct bit patterns at this block size."""


def _validate_block(block):
    if block not in (1 << 18, 1 << 17, 1 << 16, 1 << 15):
        raise ValueError("Invalid block size")


def subdivide(weight):
    """Choose the largest supported dictionary span for this matrix, or fail."""
    if weight.dtype != np.uint16:
        raise ValueError("Expected BF16 source bits")
    for block in (1 << 18, 1 << 17, 1 << 16, 1 << 15):
        if weight.size % block:
            continue
        try:
            return encode(weight, block=block)
        except DictionaryOverflow:
            continue
    raise DictionaryOverflow("Too many unique values for a compact reversible mapping")


def decode(low, high, dictionary, *, block=BLOCK):
    """Independent offline bit-pattern check. Never used when loading the model."""
    _validate_block(block)
    if low.dtype != np.uint32 or high.dtype != np.uint16 or dictionary.dtype not in (np.float16, np.uint16):
        raise ValueError("Unexpected lookup storage type")
    if (
        low.ndim != 2
        or high.shape != low.shape
        or 4 * low.size % block
        or dictionary.shape != (low.size * 4 // block, SYMBOLS)
    ):
        raise ValueError("Unexpected lookup geometry")
    shift = np.arange(0, 16, 4, dtype="u2")
    upper = ((high.reshape(-1, 1) >> shift) & 15) << 8
    indices = low.view("u1").reshape(-1, 4).astype("u2") | upper
    return np.take_along_axis(dictionary, indices.reshape(-1, block), axis=1).reshape(len(low), -1)


def encode(weight, *, block=BLOCK):
    _validate_block(block)
    if (
        weight.dtype not in (np.float16, np.uint16)
        or weight.ndim != 2
        or not weight.size
        or weight.size % block
        or weight.shape[1] % 128
        or weight.shape[0] % 8
        or (weight.dtype == np.uint16 and ((weight & 0x7F80) == 0x7F80).any())
        or (weight.dtype == np.float16 and not np.isfinite(weight).all())
    ):
        raise ValueError("Expected complete, finite half-precision projection blocks")
    words = np.ascontiguousarray(weight).view("<u2").reshape(-1, block)
    choices = np.zeros((len(words), SYMBOLS), dtype="<u2")
    indices = np.empty_like(words)
    mapping = np.empty(1 << 16, dtype="<u2")
    for i, group in enumerate(words):
        used = np.flatnonzero(np.bincount(group))
        if len(used) > SYMBOLS:
            raise DictionaryOverflow("More than 4096 unique 16-bit patterns. Use the uncompressed export.")
        choices[i, : len(used)] = used
        mapping[used] = np.arange(len(used), dtype="<u2")
        indices[i] = mapping[group]
    codes = indices.reshape(len(weight), -1, 4)
    low = (codes & 255).astype("u1").view("<u4").reshape(len(weight), -1)
    shifts = np.arange(0, 16, 4, dtype="u2")
    high = np.bitwise_or.reduce((codes >> 8) << shifts, axis=-1)
    packed = low, high, choices.view(weight.dtype)
    if not np.array_equal(decode(*packed, block=block).view("u2"), weight.view("u2")):
        raise ValueError("Dictionary changed a 16-bit pattern")
    return packed
