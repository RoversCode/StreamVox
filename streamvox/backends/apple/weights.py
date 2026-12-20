"""从已固定摘要的 ONNX 读取原始权重，避免生成第二份模型或将整张图复制到内存。"""

from __future__ import annotations

import math
import mmap
import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...assets.verified_files import cached_sha256 as sha256_file


def _varint(data: mmap.mmap, offset: int, end: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 64, 7):
        if offset >= end:
            break
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            return value, offset
    raise ValueError("ONNX 的整数编码不完整")


def _fields(data: mmap.mmap, start: int, end: int) -> Iterator[tuple[int, int, int, int]]:
    """遍历 protobuf 字段。返回字段号、wire type、值或起始偏移、结束偏移。"""
    while start < end:
        key, start = _varint(data, start, end)
        wire = key & 7
        if wire == 0:
            value, start = _varint(data, start, end)
        elif wire in (1, 5):
            value = start
            start += 8 if wire == 1 else 4
        elif wire == 2:
            size, value = _varint(data, start, end)
            start = value + size
        else:
            raise ValueError("不支持的 ONNX 字段类型")
        if start > end or not (key >> 3):
            raise ValueError("ONNX 字段长度越界")
        yield key >> 3, wire, value, start


@dataclass(frozen=True)
class MatrixSlice:
    """短时参考音编码使用的原精度投影。只在当前层需要时读取。"""

    path: Path
    offset: int
    dtype: np.dtype
    shape: tuple[int, ...]

    def load(self):
        import mlx.core as mx

        with self.path.open("rb", buffering=0) as file:
            data = os.pread(file.fileno(), math.prod(self.shape) * self.dtype.itemsize, self.offset)
        return mx.array(np.frombuffer(data, dtype=self.dtype).reshape(self.shape))


def _tensor(
    data: mmap.mmap,
    start: int,
    end: int,
    *,
    name: str = "",
    fd: int | None = None,
    defer_from: Path | None = None,
):
    """只读取 TensorProto 的 dims、data_type、name、raw_data，跳过非浮点常量。"""
    shape, dtype, raw = [], None, None
    for tag, wire, value, stop in _fields(data, start, end):
        if tag == 1 and wire == 0:
            shape.append(value)
        elif tag == 1 and wire == 2:
            while value < stop:
                dim, value = _varint(data, value, stop)
                shape.append(dim)
        elif tag == 2 and wire == 0:
            dtype = {1: np.float32, 10: np.float16}.get(value)
        elif tag == 8 and wire == 2:
            name = name or data[value:stop].decode()
        elif tag == 9 and wire == 2:
            raw = value, stop - value
    if dtype is None or raw is None:
        return None
    offset, length = raw
    count = math.prod(shape)
    if not name or count * np.dtype(dtype).itemsize != length:
        raise ValueError(f"ONNX 权重维度无效：{name}")
    if defer_from is not None and name.startswith("onnx::MatMul_") and len(shape) == 2:
        return name, MatrixSlice(defer_from, offset, np.dtype(dtype), tuple(shape))
    if fd is not None and length >= 256 * 1024:
        return name, np.frombuffer(os.pread(fd, length, offset), dtype=dtype, count=count).reshape(shape)
    return name, np.frombuffer(data, dtype=dtype, count=count, offset=offset).reshape(shape)


def read_weights(
    path: Path,
    sha256: str,
    *,
    constants: frozenset[str] = frozenset(),
    pack_projections: bool = False,
    half_precision: bool = False,
    defer_projections: bool = False,
) -> tuple[dict, list[str]]:
    """仅处理与已实现网络完全对应的文件。MLX 持有独立权重，映射在加载后关闭。"""
    import mlx.core as mx

    arrays, matmuls = {}, []
    if sha256_file(path) != sha256:
        raise ValueError(f"模型版本与 Apple 推理实现不匹配：{path.name}")
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        # ModelProto.graph = 7，GraphProto.node = 1，GraphProto.initializer = 5。
        graph = next((item for item in _fields(data, 0, len(data)) if item[:2] == (7, 2)), None)
        if graph is None:
            raise ValueError("ONNX 缺少计算图")
        for tag, wire, start, end in _fields(data, *graph[2:]):
            if wire != 2:
                continue
            if tag == 5:
                tensor = _tensor(
                    data, start, end, fd=file.fileno(), defer_from=path if defer_projections else None
                )
                if tensor is not None:
                    name, value = tensor
                    if isinstance(value, MatrixSlice):
                        arrays[name] = value
                        continue
                    # 仅在每个 FP32 值的低 16 位均为零时压缩。这个逐位检查也涵盖负零。
                    if (
                        pack_projections
                        and name.startswith("onnx::MatMul_")
                        and value.ndim == 2
                        and value.dtype == np.float32
                        and value.size >= 256 * 1024
                    ):
                        bits = value.view(np.uint16).reshape(*value.shape, 2)
                        if not bits[..., 0].any():
                            arrays[name] = mx.array(bits[..., 1]).view(mx.bfloat16)
                        else:
                            arrays[name] = mx.array(value)
                        del bits
                    elif half_precision:
                        arrays[name] = mx.array(value).astype(mx.float16)
                        if value.size >= 256 * 1024:
                            mx.eval(arrays[name])
                    else:
                        arrays[name] = mx.array(value)
                    del tensor, value
            elif tag == 1:
                inputs, op, output, attributes = [], b"", "", []
                for field, kind, a, b in _fields(data, start, end):
                    if field == 1 and kind == 2:
                        inputs.append(data[a:b].decode())
                    elif field == 2 and kind == 2 and constants:
                        output = data[a:b].decode()
                    elif field == 4 and kind == 2:
                        op = data[a:b]
                    elif field == 5 and kind == 2 and constants:
                        attributes.append((a, b))
                # 常量节点中的 AttributeProto.t 承载固定的时间频率和旋转位置表。
                if op == b"Constant" and output in constants:
                    for begin, stop in attributes:
                        for key, wt, a, b in _fields(data, begin, stop):
                            if key == 5 and wt == 2:
                                tensor = _tensor(data, a, b, name=output)
                                if tensor is not None:
                                    arrays[output] = mx.array(tensor[1])
                                    del tensor
                if op == b"MatMul" and len(inputs) == 2:
                    matmuls.append(inputs[1])
    return arrays, [name for name in matmuls if name in arrays]
