"""StreamVox 最大效果离线资产转换工具集（零额外第三方依赖）。

本包仅依赖标准库、`numpy` 与 `gguf`（可选在 `--verify` 门禁中使用 `onnxruntime` 与
`llama.dll`），直接基于本机已下载模型包执行离线转换，无需重新下载上游 PyTorch 权重。
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

# HuggingFace Safetensors v1 dtype 字符串与 NumPy dtype 的标准双向映射。
_NUMPY_TO_SAFETENSORS_DTYPE: dict[np.dtype, str] = {
    np.dtype("float32"): "F32",
    np.dtype("float16"): "F16",
    np.dtype("float64"): "F64",
    np.dtype("int64"): "I64",
    np.dtype("int32"): "I32",
    np.dtype("int16"): "I16",
    np.dtype("int8"): "I8",
    np.dtype("uint16"): "U16",
    np.dtype("uint8"): "U8",
    np.dtype("bool"): "BOOL",
}

_SAFETENSORS_TO_NUMPY_DTYPE: dict[str, np.dtype] = {
    "F32": np.dtype("<f4"),
    "F16": np.dtype("<f2"),
    "F64": np.dtype("<f8"),
    "BF16": np.dtype("<u2"),  # NumPy 无原生 BF16，按原始小端 uint16 位模式零损透传。
    "I64": np.dtype("<i8"),
    "I32": np.dtype("<i4"),
    "I16": np.dtype("<i2"),
    "I8": np.dtype("i1"),
    "U16": np.dtype("<u2"),
    "U8": np.dtype("u1"),
    "BOOL": np.dtype("bool"),
}

_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """计算本地文件的 SHA256 十六进制摘要。

    Args:
        path: 待计算摘要的文件路径。

    Returns:
        64 位小写十六进制 SHA256 字符串。
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_safetensors(
    path: Path,
    tensors: dict[str, np.ndarray],
    *,
    metadata: dict[str, str] | None = None,
    bf16_keys: set[str] | None = None,
) -> None:
    """以零依赖方式原子写出标准 HuggingFace Safetensors v1 文件。

    Args:
        path: 目标 `.safetensors` 文件路径。
        tensors: 张量名称到 NumPy 数组的映射。
        metadata: 可选字符串元信息字典，写入 `__metadata__` 字段。
        bf16_keys: 指定以 `BF16` 类型标记的 `uint16` 原始位模式张量名集合。

    Raises:
        ValueError: 存在不支持的数组类型、非法 BF16 数组或空张量名时抛出。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    bf16_set = bf16_keys or set()

    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = {str(key): str(val) for key, val in metadata.items()}

    ordered_buffers: list[bytes] = []
    cursor = 0
    for name in sorted(tensors):
        if not name or name == "__metadata__":
            raise ValueError(f"非法 safetensors 张量名：{name!r}")
        array = np.ascontiguousarray(tensors[name])
        if name in bf16_set:
            if array.dtype != np.uint16:
                raise ValueError(f"BF16 张量必须使用 uint16 原始位模式：{name} ({array.dtype})")
            dtype_tag = "BF16"
            little_endian = array.astype("<u2", copy=False)
        else:
            dtype_tag = _NUMPY_TO_SAFETENSORS_DTYPE.get(array.dtype)
            if dtype_tag is None:
                raise ValueError(f"不支持的 safetensors dtype：{name} ({array.dtype})")
            # Safetensors 规范要求统一小端字节序，跨平台读取行为一致。
            little_endian = array.astype(array.dtype.newbyteorder("<"), copy=False)

        raw = little_endian.tobytes()
        end = cursor + len(raw)
        header[name] = {
            "dtype": dtype_tag,
            "shape": [int(dim) for dim in array.shape],
            "data_offsets": [cursor, end],
        }
        ordered_buffers.append(raw)
        cursor = end

    header_bytes = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    # 原子写入临时文件后再替换，避免中断留下半截权重文件。
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=".st-", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(struct.pack("<Q", len(header_bytes)))
            handle.write(header_bytes)
            for chunk in ordered_buffers:
                if chunk:
                    handle.write(chunk)
        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def load_safetensors(path: Path, *, mmap: bool = False) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """读取标准 HuggingFace Safetensors v1 文件。

    Args:
        path: 源 `.safetensors` 文件路径。
        mmap: 为 True 时基于 `np.memmap` 零拷贝映射文件数据区。

    Returns:
        `(tensors, metadata)` 二元组；`BF16` 张量以 `uint16` 原始位模式返回。

    Raises:
        ValueError: 文件头损坏、越界或包含不支持的 dtype 时抛出。
    """
    source = Path(path)
    file_size = source.stat().st_size
    if file_size < 8:
        raise ValueError(f"safetensors 文件过短：{source}")

    with source.open("rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
            raise ValueError(f"safetensors 头长度非法：{header_len} (file_size={file_size})")
        header = json.loads(handle.read(header_len).decode("utf-8"))

    if not isinstance(header, dict):
        raise ValueError("safetensors 头必须是 JSON 对象。")

    data_base = 8 + header_len
    data_size = file_size - data_base
    raw_meta = header.get("__metadata__", {})
    metadata = {str(k): str(v) for k, v in raw_meta.items()} if isinstance(raw_meta, dict) else {}

    base_view: np.ndarray | bytes
    if mmap and data_size > 0:
        base_view = np.memmap(source, dtype=np.uint8, mode="r", offset=data_base, shape=(data_size,))
    else:
        with source.open("rb") as handle:
            handle.seek(data_base)
            base_view = handle.read(data_size)

    tensors: dict[str, np.ndarray] = {}
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(spec, dict):
            raise ValueError(f"safetensors 张量元数据非法：{name}")
        dtype_tag = str(spec["dtype"])
        np_dtype = _SAFETENSORS_TO_NUMPY_DTYPE.get(dtype_tag)
        if np_dtype is None:
            raise ValueError(f"不支持的 safetensors dtype：{dtype_tag}")
        shape = tuple(int(dim) for dim in spec["shape"])
        start, end = int(spec["data_offsets"][0]), int(spec["data_offsets"][1])
        if start < 0 or end < start or end > data_size:
            raise ValueError(f"safetensors 张量偏移越界：{name} [{start}, {end}) / {data_size}")
        expected_bytes = int(np.prod(shape, dtype=np.int64)) * np_dtype.itemsize if shape else np_dtype.itemsize
        if end - start != expected_bytes:
            raise ValueError(f"safetensors 张量字节长度不匹配：{name} ({end - start} != {expected_bytes})")

        if expected_bytes == 0:
            tensors[name] = np.empty(shape, dtype=np_dtype)
        elif isinstance(base_view, np.ndarray):
            tensors[name] = base_view[start:end].view(np_dtype).reshape(shape)
        else:
            tensors[name] = np.frombuffer(base_view, dtype=np_dtype, count=expected_bytes // np_dtype.itemsize, offset=start).reshape(shape).copy()

    return tensors, metadata


__all__ = [
    "load_safetensors",
    "save_safetensors",
    "sha256_file",
]
