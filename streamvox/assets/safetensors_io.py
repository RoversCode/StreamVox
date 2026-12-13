"""零第三方依赖的 Safetensors v1 读写实现，支持零拷贝 memmap 与原子落盘。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import struct
from typing import Any, Mapping
from uuid import uuid4

import numpy as np

# 单个 safetensors 头部上限（100 MiB），防止损坏或恶意文件诱导巨额内存分配。
MAX_HEADER_BYTES = 100 * 1024 * 1024
_HEADER_LEN_STRUCT = struct.Struct("<Q")

_SAFETENSORS_TO_NUMPY_DTYPE: dict[str, np.dtype[Any]] = {
    "F64": np.dtype("<f8"),
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "BF16": np.dtype("<u2"),
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U64": np.dtype("<u8"),
    "U32": np.dtype("<u4"),
    "U16": np.dtype("<u2"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("bool"),
}

_NUMPY_TO_SAFETENSORS_DTYPE: dict[np.dtype[Any], str] = {
    np.dtype("float64"): "F64",
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("int16"): "I16",
    np.dtype("int8"): "I8",
    np.dtype("uint64"): "U64",
    np.dtype("uint32"): "U32",
    np.dtype("uint16"): "U16",
    np.dtype("uint8"): "U8",
    np.dtype("bool"): "BOOL",
}


class SafetensorsError(ValueError):
    """Safetensors 文件格式非法、头校验失败或张量元信息不一致时抛出。"""


def _dtype_to_safetensors_code(dtype: np.dtype[Any], *, is_bf16: bool = False) -> str:
    """将 NumPy dtype 映射为标准 Safetensors dtype 标识。"""
    normalized = np.dtype(dtype).newbyteorder("=")
    if is_bf16:
        if normalized != np.dtype("uint16"):
            raise SafetensorsError(f"BF16 透传张量必须使用 uint16 存储，实际为 {normalized}")
        return "BF16"
    code = _NUMPY_TO_SAFETENSORS_DTYPE.get(normalized)
    if code is None:
        raise SafetensorsError(f"不支持序列化为 Safetensors 的数据类型：{normalized}")
    return code


def _parse_header_bytes(header_bytes: bytes, data_size: int) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """解析并严格校验 Safetensors JSON 头部。"""
    try:
        raw_header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SafetensorsError(f"Safetensors 头部 JSON 损坏：{exc}") from exc

    if not isinstance(raw_header, dict):
        raise SafetensorsError("Safetensors 头部必须是 JSON 对象")

    metadata: dict[str, str] = {}
    raw_meta = raw_header.get("__metadata__")
    if raw_meta is not None:
        if not isinstance(raw_meta, dict):
            raise SafetensorsError("Safetensors __metadata__ 必须是字符串字典")
        for key, value in raw_meta.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SafetensorsError("Safetensors __metadata__ 仅允许字符串键值")
            metadata[key] = value

    tensors_meta: dict[str, dict[str, Any]] = {}
    occupied_spans: list[tuple[int, int, str]] = []
    for name, info in raw_header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name:
            raise SafetensorsError("Safetensors 张量名称必须是非空字符串")
        if not isinstance(info, dict):
            raise SafetensorsError(f"张量 {name!r} 的头部描述必须是对象")

        dtype_name = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if not isinstance(dtype_name, str) or dtype_name not in _SAFETENSORS_TO_NUMPY_DTYPE:
            raise SafetensorsError(f"张量 {name!r} 使用了不支持的 dtype：{dtype_name!r}")
        if not isinstance(shape, list) or any(not isinstance(dim, int) or isinstance(dim, bool) or dim < 0 for dim in shape):
            raise SafetensorsError(f"张量 {name!r} 的 shape 非法：{shape!r}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(not isinstance(pos, int) or isinstance(pos, bool) for pos in offsets)
        ):
            raise SafetensorsError(f"张量 {name!r} 的 data_offsets 非法：{offsets!r}")

        start, end = offsets[0], offsets[1]
        if start < 0 or end < start or end > data_size:
            raise SafetensorsError(f"张量 {name!r} 的偏移越界：[{start}, {end})，数据区大小为 {data_size}")

        np_dtype = _SAFETENSORS_TO_NUMPY_DTYPE[dtype_name]
        element_count = 1
        for dim in shape:
            element_count *= dim
        expected_bytes = element_count * np_dtype.itemsize
        if end - start != expected_bytes:
            raise SafetensorsError(
                f"张量 {name!r} 字节长度与 shape 不符：偏移差 {end - start}，期望 {expected_bytes}"
            )

        tensors_meta[name] = {
            "dtype": dtype_name,
            "shape": tuple(shape),
            "data_offsets": (start, end),
        }
        if end > start:
            occupied_spans.append((start, end, name))

    # 校验非空张量区间互不重叠，避免损坏文件造成跨张量脏读。
    occupied_spans.sort(key=lambda item: item[0])
    for idx in range(1, len(occupied_spans)):
        prev_start, prev_end, prev_name = occupied_spans[idx - 1]
        curr_start, _curr_end, curr_name = occupied_spans[idx]
        if curr_start < prev_end:
            raise SafetensorsError(
                f"张量数据区间重叠：{prev_name!r} [{prev_start}, {prev_end}) 与 {curr_name!r} 起点 {curr_start}"
            )

    return tensors_meta, metadata


def read_safetensors_header(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """只读解析 Safetensors 文件头，不加载张量数据体。

    Args:
        path: Safetensors 文件路径。

    Returns:
        返回 `(tensors_meta, metadata)`；其中 `tensors_meta` 包含每个张量的 `dtype`、`shape` 与 `data_offsets`。

    Raises:
        FileNotFoundError: 文件不存在。
        SafetensorsError: 文件截断、头超限或元信息非法。
    """
    target = Path(path)
    file_size = target.stat().st_size
    if file_size < _HEADER_LEN_STRUCT.size:
        raise SafetensorsError(f"Safetensors 文件过短，缺少头部长度字段：{target}")

    with target.open("rb") as handle:
        (header_len,) = _HEADER_LEN_STRUCT.unpack(handle.read(_HEADER_LEN_STRUCT.size))
        if header_len == 0 or header_len > MAX_HEADER_BYTES:
            raise SafetensorsError(f"Safetensors 头部长度非法：{header_len}")
        data_start = _HEADER_LEN_STRUCT.size + header_len
        if data_start > file_size:
            raise SafetensorsError(f"Safetensors 头部超出文件大小：{data_start} > {file_size}")
        header_bytes = handle.read(header_len)

    return _parse_header_bytes(header_bytes, data_size=file_size - data_start)


def save_safetensors(
    path: str | Path,
    tensors: Mapping[str, np.ndarray],
    *,
    metadata: Mapping[str, str] | None = None,
    bf16_keys: set[str] | frozenset[str] | None = None,
) -> Path:
    """将张量字典按 Safetensors v1 规范原子写入磁盘。

    Args:
        path: 目标文件路径，父目录不存在时自动创建。
        tensors: 张量名到 NumPy 数组的映射。
        metadata: 可选字符串元数据，写入 `__metadata__` 字段。
        bf16_keys: 可选集合，指定以 `uint16` 原始位表示的 `BF16` 张量名。

    Returns:
        返回最终写入的绝对文件路径。

    Raises:
        SafetensorsError: 张量名、数据类型或元数据不合法。
    """
    if not isinstance(tensors, Mapping):
        raise SafetensorsError("tensors 必须是映射类型")

    bf16_set = frozenset(bf16_keys or ())
    header: dict[str, Any] = {}
    if metadata is not None:
        normalized_meta: dict[str, str] = {}
        for key, value in metadata.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise SafetensorsError("metadata 仅允许字符串键值")
            normalized_meta[key] = value
        if normalized_meta:
            header["__metadata__"] = normalized_meta

    ordered_buffers: list[bytes] = []
    offset = 0
    for name in sorted(tensors):
        if not isinstance(name, str) or not name or name == "__metadata__":
            raise SafetensorsError(f"非法的张量名称：{name!r}")
        raw_array = tensors[name]
        if not isinstance(raw_array, np.ndarray):
            raw_array = np.asarray(raw_array)
        code = _dtype_to_safetensors_code(raw_array.dtype, is_bf16=name in bf16_set)
        target_dtype = _SAFETENSORS_TO_NUMPY_DTYPE[code]
        normalized_array = np.asarray(raw_array, dtype=target_dtype)
        payload = normalized_array.tobytes(order="C")
        end = offset + len(payload)
        header[name] = {
            "dtype": code,
            "shape": list(normalized_array.shape),
            "data_offsets": [offset, end],
        }
        if payload:
            ordered_buffers.append(payload)
        offset = end

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # 头部按 8 字节对齐补空格，确保数据区起点满足常见 SIMD/mmap 对齐要求。
    pad_len = (-len(header_bytes)) % 8
    if pad_len:
        header_bytes += b" " * pad_len

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        with tmp_path.open("wb") as handle:
            handle.write(_HEADER_LEN_STRUCT.pack(len(header_bytes)))
            handle.write(header_bytes)
            for chunk in ordered_buffers:
                handle.write(chunk)
            handle.flush()
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def load_safetensors(
    path: str | Path,
    *,
    mmap: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """读取 Safetensors v1 文件，可选通过 memmap 零拷贝映射数据区。

    Args:
        path: 待读取的 Safetensors 文件路径。
        mmap: 为 True 时对非空数据区使用只读 `np.memmap` 视图；为 False 时读入独立内存数组并立即关闭文件句柄。

    Returns:
        返回 `(tensors, metadata)` 元组；其中 `BF16` 张量按 `uint16` 原始小端位返回。

    Raises:
        FileNotFoundError: 文件不存在。
        SafetensorsError: 文件头或张量数据区不合法。
    """
    target = Path(path)
    file_size = target.stat().st_size
    if file_size < _HEADER_LEN_STRUCT.size:
        raise SafetensorsError(f"Safetensors 文件过短，缺少头部长度字段：{target}")

    with target.open("rb") as handle:
        (header_len,) = _HEADER_LEN_STRUCT.unpack(handle.read(_HEADER_LEN_STRUCT.size))
        if header_len == 0 or header_len > MAX_HEADER_BYTES:
            raise SafetensorsError(f"Safetensors 头部长度非法：{header_len}")
        data_start = _HEADER_LEN_STRUCT.size + header_len
        if data_start > file_size:
            raise SafetensorsError(f"Safetensors 头部超出文件大小：{data_start} > {file_size}")
        header_bytes = handle.read(header_len)
        data_size = file_size - data_start
        tensors_meta, metadata = _parse_header_bytes(header_bytes, data_size=data_size)

        if not mmap:
            raw_data = handle.read(data_size)
            if len(raw_data) != data_size:
                raise SafetensorsError(f"Safetensors 数据区被截断：{target}")
            tensors: dict[str, np.ndarray] = {}
            for name, info in tensors_meta.items():
                np_dtype = _SAFETENSORS_TO_NUMPY_DTYPE[info["dtype"]]
                shape = info["shape"]
                start, end = info["data_offsets"]
                if start == end:
                    tensors[name] = np.empty(shape, dtype=np_dtype)
                    continue
                tensors[name] = np.frombuffer(raw_data, dtype=np_dtype, count=(end - start) // np_dtype.itemsize, offset=start).reshape(shape).copy()
            return tensors, metadata

    # mmap 模式只建立一次底层只读映射，再按张量偏移切片视图，避免大包内打开过多映射句柄。
    mapped: np.memmap[Any, Any] | None = None
    if data_size > 0:
        mapped = np.memmap(target, mode="r", dtype=np.uint8, offset=data_start, shape=(data_size,))

    tensors = {}
    for name, info in tensors_meta.items():
        np_dtype = _SAFETENSORS_TO_NUMPY_DTYPE[info["dtype"]]
        shape = info["shape"]
        start, end = info["data_offsets"]
        if start == end or mapped is None:
            tensors[name] = np.empty(shape, dtype=np_dtype)
            continue
        view = mapped[start:end].view(np_dtype).reshape(shape)
        tensors[name] = view
    return tensors, metadata
