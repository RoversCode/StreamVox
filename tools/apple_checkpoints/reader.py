"""Read only the layer being converted from upstream safetensors, preserving BF16 bits."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import struct

import numpy as np

from .export import verified_weight


class Tensors:
    def __init__(self, src: Path, pin: dict):
        self.pin = pin
        self.names = {}
        self.config = json.loads(verified_weight(src, pin, "config.json").read_bytes())
        for filename in pin["files"]:
            if "/" in filename or not filename.endswith(".safetensors"):
                continue
            path = verified_weight(src, pin, filename)
            with path.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                if n > 16 << 20:
                    raise ValueError("Unexpected header")
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            for name, row in header.items():
                start, end = row["data_offsets"]
                dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I64": "<i8", "I32": "<i4"}[row["dtype"]]
                shape = tuple(row["shape"])
                if (
                    name in self.names
                    or not 0 <= start <= end <= path.stat().st_size - n - 8
                    or math.prod(shape) * np.dtype(dtype).itemsize != end - start
                ):
                    raise ValueError(f"Invalid tensor {name}")
                self.names[name] = (path, dtype, shape, n + 8 + start)
        index = "model.safetensors.index.json"
        if index in pin["files"]:
            expected = json.loads(verified_weight(src, pin, index).read_bytes())["weight_map"]
            if {k: v[0].name for k, v in self.names.items()} != expected:
                raise ValueError("Index mismatch")

    def raw(self, name):
        path, dtype, shape, offset = self.names[name]
        return np.memmap(path, mode="r", shape=shape, dtype=dtype, offset=offset)

    def numpy(self, name, index=slice(None)):
        values = self.raw(name)[index]
        if values.dtype == np.uint16:
            return (values.astype(np.uint32) << 16).view(np.float32)
        return values.astype(np.float32, copy=False)

    def array(self, name, dtype=None):
        import mlx.core as mx

        path, dt, shape, offset = self.names[name]
        with path.open("rb", buffering=0) as fd:
            data = os.pread(fd.fileno(), math.prod(shape) * np.dtype(dt).itemsize, offset)
        x = mx.array(np.frombuffer(data, dtype=dt).reshape(shape))
        if dt == "<u2":
            x = x.view(mx.bfloat16)
        return x.astype(dtype) if dtype else x
