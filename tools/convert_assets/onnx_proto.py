"""纯标准库 ONNX Protobuf 读写与安全图改写工具。

本机发布与验证环境均未安装 `onnx` 第三方包，本模块直接按 ONNX 官方 Protobuf 线格式
实现 `ModelProto / GraphProto / NodeProto / TensorProto / AttributeProto` 的无损往返
解析与序列化，并保留未知字段字节，确保改写外部权重偏移、MatMul BF16 化与 RMSNorm
算子融合时不会丢失原始图元信息。
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

# ONNX TensorProto.DataType 标准枚举值。
TENSOR_FLOAT = 1
TENSOR_UINT8 = 2
TENSOR_INT8 = 3
TENSOR_UINT16 = 4
TENSOR_INT16 = 5
TENSOR_INT32 = 6
TENSOR_INT64 = 7
TENSOR_BOOL = 9
TENSOR_FLOAT16 = 10
TENSOR_DOUBLE = 11
TENSOR_BFLOAT16 = 16

# ONNX TensorProto.DataLocation 标准枚举值。
DATA_LOCATION_DEFAULT = 0
DATA_LOCATION_EXTERNAL = 1

# ONNX AttributeProto.AttributeType 标准枚举值。
ATTR_FLOAT = 1
ATTR_INT = 2
ATTR_STRING = 3
ATTR_TENSOR = 4
ATTR_FLOATS = 6
ATTR_INTS = 7
ATTR_STRINGS = 8

_ONNX_DTYPE_TO_NUMPY: dict[int, np.dtype] = {
    TENSOR_FLOAT: np.dtype("<f4"),
    TENSOR_UINT8: np.dtype("u1"),
    TENSOR_INT8: np.dtype("i1"),
    TENSOR_UINT16: np.dtype("<u2"),
    TENSOR_INT16: np.dtype("<i2"),
    TENSOR_INT32: np.dtype("<i4"),
    TENSOR_INT64: np.dtype("<i8"),
    TENSOR_BOOL: np.dtype("bool"),
    TENSOR_FLOAT16: np.dtype("<f2"),
    TENSOR_DOUBLE: np.dtype("<f8"),
    TENSOR_BFLOAT16: np.dtype("<u2"),
}


def encode_varint(value: int) -> bytes:
    """将整数按 Protobuf 64 位补码无符号 varint 编码。

    Args:
        value: 待编码整数（允许负数，按 Protobuf int64 二进制补码编码）。

    Returns:
        varint 编码字节串。
    """
    unsigned = value & 0xFFFFFFFFFFFFFFFF
    out = bytearray()
    while True:
        chunk = unsigned & 0x7F
        unsigned >>= 7
        if unsigned:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def decode_varint(buf: memoryview | bytes, pos: int) -> tuple[int, int]:
    """从字节缓冲区解码单个 Protobuf varint。

    Args:
        buf: 字节序列或 memoryview。
        pos: 起始字节偏移。

    Returns:
        `(无符号整数值, 下一个字节偏移)`。
    """
    result = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, pos
        shift += 7


def _to_signed_int64(value: int) -> int:
    """将 64 位无符号 varint 还原为有符号 Python 整数。"""
    return value - (1 << 64) if value >= (1 << 63) else value


def _iter_fields(buf: memoryview | bytes, start: int = 0, end: int | None = None):
    """按顺序遍历 Protobuf 消息中的 `(field_num, wire_type, payload, raw_slice)`。"""
    limit = len(buf) if end is None else end
    pos = start
    while pos < limit:
        field_start = pos
        tag, pos = decode_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val, pos = decode_varint(buf, pos)
            yield field_num, wire_type, val, bytes(buf[field_start:pos])
        elif wire_type == 1:
            val = bytes(buf[pos : pos + 8])
            pos += 8
            yield field_num, wire_type, val, bytes(buf[field_start:pos])
        elif wire_type == 2:
            length, pos = decode_varint(buf, pos)
            val = (pos, pos + length)
            pos += length
            yield field_num, wire_type, val, bytes(buf[field_start:pos])
        elif wire_type == 5:
            val = bytes(buf[pos : pos + 4])
            pos += 4
            yield field_num, wire_type, val, bytes(buf[field_start:pos])
        else:
            raise ValueError(f"不支持的 Protobuf wire_type={wire_type} (field={field_num})")


def _pack_varint_field(field_num: int, value: int) -> bytes:
    return encode_varint((field_num << 3) | 0) + encode_varint(value)


def _pack_bytes_field(field_num: int, payload: bytes) -> bytes:
    return encode_varint((field_num << 3) | 2) + encode_varint(len(payload)) + payload


def _pack_str_field(field_num: int, text: str) -> bytes:
    return _pack_bytes_field(field_num, text.encode("utf-8"))


def _pack_float_field(field_num: int, value: float) -> bytes:
    return encode_varint((field_num << 3) | 5) + struct.pack("<f", float(value))


def float32_to_bf16_uint16(array: np.ndarray) -> np.ndarray:
    """按 IEEE-754 Round-To-Nearest-Even 规则将 FP32 数组无损舍入为 BF16 位模式。

    Args:
        array: 任意形状的 FP32 数组（其他浮点类型会先转换为 FP32）。

    Returns:
        同形状的小端 `uint16` 数组，存储精确的 BF16 位表示。
    """
    fp32 = np.ascontiguousarray(array, dtype=np.float32)
    bits = fp32.view(np.uint32)
    is_nan = np.isnan(fp32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x7FFF) + lsb
    rounded = ((bits + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    # NaN 必须强制保持 quiet NaN 语义，防止舍入进位变成 Inf。
    if np.any(is_nan):
        rounded = np.where(is_nan, ((bits >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), rounded)
    return np.ascontiguousarray(rounded, dtype="<u2")


def bf16_uint16_to_float32(array: np.ndarray) -> np.ndarray:
    """将 BF16 原始 `uint16` 位模式精确无损提升为 FP32 数组。

    Args:
        array: 存储 BF16 位模式的 `uint16` 数组。

    Returns:
        同形状的 FP32 数组。
    """
    u16 = np.ascontiguousarray(array, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).copy()


@dataclass
class TensorProtoData:
    """ONNX `TensorProto` 轻量可编辑表示。"""

    name: str = ""
    dims: list[int] = field(default_factory=list)
    data_type: int = TENSOR_FLOAT
    raw_data: bytes = b""
    float_data: list[float] = field(default_factory=list)
    int32_data: list[int] = field(default_factory=list)
    int64_data: list[int] = field(default_factory=list)
    data_location: int = DATA_LOCATION_DEFAULT
    external_data: dict[str, str] = field(default_factory=dict)
    extra_fields: list[bytes] = field(default_factory=list)

    @classmethod
    def from_bytes(cls, buf: memoryview | bytes, start: int = 0, end: int | None = None) -> "TensorProtoData":
        """从 Protobuf 字节区间解析 `TensorProtoData`。

        Args:
            buf: 字节缓冲区。
            start: 起始偏移。
            end: 结束偏移。

        Returns:
            解析后的 `TensorProtoData`。
        """
        tensor = cls()
        for fn, wt, val, raw_field in _iter_fields(buf, start, end):
            if fn == 1:  # dims
                if wt == 0:
                    tensor.dims.append(_to_signed_int64(val))
                elif wt == 2:
                    p = val[0]
                    while p < val[1]:
                        dim, p = decode_varint(buf, p)
                        tensor.dims.append(_to_signed_int64(dim))
            elif fn == 2 and wt == 0:  # data_type
                tensor.data_type = int(val)
            elif fn == 4:  # float_data
                if wt == 5:
                    tensor.float_data.append(struct.unpack("<f", val)[0])
                elif wt == 2:
                    tensor.float_data.extend(np.frombuffer(buf[val[0] : val[1]], dtype="<f4").tolist())
            elif fn == 5:  # int32_data
                if wt == 0:
                    tensor.int32_data.append(_to_signed_int64(val))
                elif wt == 2:
                    p = val[0]
                    while p < val[1]:
                        item, p = decode_varint(buf, p)
                        tensor.int32_data.append(_to_signed_int64(item))
            elif fn == 7:  # int64_data
                if wt == 0:
                    tensor.int64_data.append(_to_signed_int64(val))
                elif wt == 2:
                    p = val[0]
                    while p < val[1]:
                        item, p = decode_varint(buf, p)
                        tensor.int64_data.append(_to_signed_int64(item))
            elif fn == 8 and wt == 2:  # name
                tensor.name = bytes(buf[val[0] : val[1]]).decode("utf-8")
            elif fn == 9 and wt == 2:  # raw_data
                tensor.raw_data = bytes(buf[val[0] : val[1]])
            elif fn == 13 and wt == 2:  # external_data (StringStringEntryProto)
                key, value = "", ""
                for efn, ewt, eval_, _ in _iter_fields(buf, val[0], val[1]):
                    if efn == 1 and ewt == 2:
                        key = bytes(buf[eval_[0] : eval_[1]]).decode("utf-8")
                    elif efn == 2 and ewt == 2:
                        value = bytes(buf[eval_[0] : eval_[1]]).decode("utf-8")
                if key:
                    tensor.external_data[key] = value
            elif fn == 14 and wt == 0:  # data_location
                tensor.data_location = int(val)
            else:
                tensor.extra_fields.append(raw_field)
        return tensor

    def serialize(self) -> bytes:
        """将当前张量序列化为标准 ONNX `TensorProto` 字节串。

        Returns:
            序列化后的二进制字节串。
        """
        parts: list[bytes] = []
        for dim in self.dims:
            parts.append(_pack_varint_field(1, dim))
        if self.data_type:
            parts.append(_pack_varint_field(2, self.data_type))
        if self.float_data:
            parts.append(_pack_bytes_field(4, np.asarray(self.float_data, dtype="<f4").tobytes()))
        if self.int32_data:
            parts.append(_pack_bytes_field(5, b"".join(encode_varint(v) for v in self.int32_data)))
        if self.int64_data:
            parts.append(_pack_bytes_field(7, b"".join(encode_varint(v) for v in self.int64_data)))
        if self.name:
            parts.append(_pack_str_field(8, self.name))
        if self.raw_data:
            parts.append(_pack_bytes_field(9, self.raw_data))
        for key, value in self.external_data.items():
            entry = _pack_str_field(1, key) + _pack_str_field(2, value)
            parts.append(_pack_bytes_field(13, entry))
        if self.data_location:
            parts.append(_pack_varint_field(14, self.data_location))
        parts.extend(self.extra_fields)
        return b"".join(parts)

    def set_external(self, location: str, offset: int, length: int) -> None:
        """将张量切换为外部存储并清除内联字节。

        Args:
            location: 相对模型目录的外部数据路径（POSIX 斜杠）。
            offset: 外部文件起始字节偏移。
            length: 张量字节长度。
        """
        self.raw_data = b""
        self.float_data.clear()
        self.int32_data.clear()
        self.int64_data.clear()
        self.data_location = DATA_LOCATION_EXTERNAL
        self.external_data = {
            "location": str(location).replace("\\", "/"),
            "offset": str(int(offset)),
            "length": str(int(length)),
        }

    def set_inline_bytes(self, raw_bytes: bytes, *, data_type: int, dims: list[int]) -> None:
        """将张量切换为内联 `raw_data` 存储。

        Args:
            raw_bytes: 小端原始字节数据。
            data_type: ONNX `TensorProto.DataType` 枚举值。
            dims: 张量形状列表。
        """
        self.dims = [int(d) for d in dims]
        self.data_type = int(data_type)
        self.raw_data = bytes(raw_bytes)
        self.float_data.clear()
        self.int32_data.clear()
        self.int64_data.clear()
        self.data_location = DATA_LOCATION_DEFAULT
        self.external_data.clear()

    def read_raw_bytes(self, base_dir: Path | None = None) -> bytes:
        """读取张量的原始小端字节内容（自动兼容内联与外部存储）。

        Args:
            base_dir: 模型文件所在目录；解析外部存储时必须提供。

        Returns:
            张量完整原始字节串。

        Raises:
            ValueError: 外部存储缺少 `base_dir` 或文件越界时抛出。
        """
        if self.data_location == DATA_LOCATION_EXTERNAL or self.external_data:
            if base_dir is None:
                raise ValueError(f"读取外部张量需要提供 base_dir：{self.name}")
            location = self.external_data.get("location", "")
            if not location:
                raise ValueError(f"外部张量缺少 location：{self.name}")
            ext_path = (Path(base_dir) / location).resolve()
            offset = int(self.external_data.get("offset", "0"))
            length_text = self.external_data.get("length")
            file_size = ext_path.stat().st_size
            length = file_size - offset if length_text is None else int(length_text)
            if offset < 0 or length < 0 or offset + length > file_size:
                raise ValueError(f"外部张量区间越界：{self.name} ({offset}+{length} > {file_size})")
            with ext_path.open("rb") as handle:
                handle.seek(offset)
                return handle.read(length)

        if self.raw_data:
            return self.raw_data
        if self.float_data:
            return np.asarray(self.float_data, dtype="<f4").tobytes()
        if self.int32_data:
            return np.asarray(self.int32_data, dtype="<i4").tobytes()
        if self.int64_data:
            return np.asarray(self.int64_data, dtype="<i8").tobytes()
        return b""

    def to_numpy(self, base_dir: Path | None = None) -> np.ndarray:
        """将张量解码为 NumPy 数组（BF16 返回小端 `uint16` 位模式）。

        Args:
            base_dir: 外部权重解析基准目录。

        Returns:
            解码后的 NumPy 数组。
        """
        np_dtype = _ONNX_DTYPE_TO_NUMPY.get(self.data_type)
        if np_dtype is None:
            raise ValueError(f"不支持的 ONNX TensorProto data_type={self.data_type} ({self.name})")
        raw = self.read_raw_bytes(base_dir=base_dir)
        shape = tuple(self.dims)
        if not raw and (not shape or any(d == 0 for d in shape)):
            return np.empty(shape, dtype=np_dtype)
        return np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()


@dataclass
class AttributeProtoData:
    """ONNX `AttributeProto` 轻量表示。"""

    name: str = ""
    attr_type: int = 0
    f: float | None = None
    i: int | None = None
    s: bytes | None = None
    t: TensorProtoData | None = None
    floats: list[float] = field(default_factory=list)
    ints: list[int] = field(default_factory=list)
    strings: list[bytes] = field(default_factory=list)
    extra_fields: list[bytes] = field(default_factory=list)

    @classmethod
    def from_bytes(cls, buf: memoryview | bytes, start: int = 0, end: int | None = None) -> "AttributeProtoData":
        """解析 `AttributeProto`。"""
        attr = cls()
        for fn, wt, val, raw_field in _iter_fields(buf, start, end):
            if fn == 1 and wt == 2:
                attr.name = bytes(buf[val[0] : val[1]]).decode("utf-8")
            elif fn == 2 and wt == 5:
                attr.f = struct.unpack("<f", val)[0]
            elif fn == 3 and wt == 0:
                attr.i = _to_signed_int64(val)
            elif fn == 4 and wt == 2:
                attr.s = bytes(buf[val[0] : val[1]])
            elif fn == 5 and wt == 2:
                attr.t = TensorProtoData.from_bytes(buf, val[0], val[1])
            elif fn == 7:  # floats
                if wt == 5:
                    attr.floats.append(struct.unpack("<f", val)[0])
                elif wt == 2:
                    attr.floats.extend(np.frombuffer(buf[val[0] : val[1]], dtype="<f4").tolist())
            elif fn == 8:  # ints
                if wt == 0:
                    attr.ints.append(_to_signed_int64(val))
                elif wt == 2:
                    p = val[0]
                    while p < val[1]:
                        item, p = decode_varint(buf, p)
                        attr.ints.append(_to_signed_int64(item))
            elif fn == 9 and wt == 2:  # strings
                attr.strings.append(bytes(buf[val[0] : val[1]]))
            elif fn == 20 and wt == 0:
                attr.attr_type = int(val)
            else:
                attr.extra_fields.append(raw_field)
        return attr

    def serialize(self) -> bytes:
        """序列化为标准 ONNX `AttributeProto` 字节串。"""
        parts: list[bytes] = []
        if self.name:
            parts.append(_pack_str_field(1, self.name))
        if self.f is not None:
            parts.append(_pack_float_field(2, self.f))
        if self.i is not None:
            parts.append(_pack_varint_field(3, self.i))
        if self.s is not None:
            parts.append(_pack_bytes_field(4, self.s))
        if self.t is not None:
            parts.append(_pack_bytes_field(5, self.t.serialize()))
        if self.floats:
            parts.append(_pack_bytes_field(7, np.asarray(self.floats, dtype="<f4").tobytes()))
        if self.ints:
            parts.append(_pack_bytes_field(8, b"".join(encode_varint(v) for v in self.ints)))
        for item in self.strings:
            parts.append(_pack_bytes_field(9, item))
        if self.attr_type:
            parts.append(_pack_varint_field(20, self.attr_type))
        parts.extend(self.extra_fields)
        return b"".join(parts)

    @classmethod
    def make_int(cls, name: str, value: int) -> "AttributeProtoData":
        """构造整型属性。"""
        return cls(name=name, attr_type=ATTR_INT, i=int(value))

    @classmethod
    def make_float(cls, name: str, value: float) -> "AttributeProtoData":
        """构造浮点属性。"""
        return cls(name=name, attr_type=ATTR_FLOAT, f=float(value))

    @classmethod
    def make_ints(cls, name: str, values: list[int]) -> "AttributeProtoData":
        """构造整型数组属性。"""
        return cls(name=name, attr_type=ATTR_INTS, ints=[int(v) for v in values])


@dataclass
class NodeProtoData:
    """ONNX `NodeProto` 轻量可编辑表示。"""

    op_type: str = ""
    name: str = ""
    domain: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    attributes: list[AttributeProtoData] = field(default_factory=list)
    extra_fields: list[bytes] = field(default_factory=list)

    @classmethod
    def from_bytes(cls, buf: memoryview | bytes, start: int = 0, end: int | None = None) -> "NodeProtoData":
        """解析 `NodeProto`。"""
        node = cls()
        for fn, wt, val, raw_field in _iter_fields(buf, start, end):
            if fn == 1 and wt == 2:
                node.inputs.append(bytes(buf[val[0] : val[1]]).decode("utf-8"))
            elif fn == 2 and wt == 2:
                node.outputs.append(bytes(buf[val[0] : val[1]]).decode("utf-8"))
            elif fn == 3 and wt == 2:
                node.name = bytes(buf[val[0] : val[1]]).decode("utf-8")
            elif fn == 4 and wt == 2:
                node.op_type = bytes(buf[val[0] : val[1]]).decode("utf-8")
            elif fn == 5 and wt == 2:
                node.attributes.append(AttributeProtoData.from_bytes(buf, val[0], val[1]))
            elif fn == 7 and wt == 2:
                node.domain = bytes(buf[val[0] : val[1]]).decode("utf-8")
            else:
                node.extra_fields.append(raw_field)
        return node

    def serialize(self) -> bytes:
        """序列化为标准 ONNX `NodeProto` 字节串。"""
        parts: list[bytes] = []
        for inp in self.inputs:
            parts.append(_pack_str_field(1, inp))
        for out in self.outputs:
            parts.append(_pack_str_field(2, out))
        if self.name:
            parts.append(_pack_str_field(3, self.name))
        if self.op_type:
            parts.append(_pack_str_field(4, self.op_type))
        for attr in self.attributes:
            parts.append(_pack_bytes_field(5, attr.serialize()))
        if self.domain:
            parts.append(_pack_str_field(7, self.domain))
        parts.extend(self.extra_fields)
        return b"".join(parts)

    def get_attr(self, name: str) -> AttributeProtoData | None:
        """按名称查询节点属性。"""
        for attr in self.attributes:
            if attr.name == name:
                return attr
        return None


@dataclass
class GraphProtoData:
    """ONNX `GraphProto` 轻量可编辑表示。"""

    name: str = ""
    nodes: list[NodeProtoData] = field(default_factory=list)
    initializers: list[TensorProtoData] = field(default_factory=list)
    raw_inputs: list[bytes] = field(default_factory=list)
    raw_outputs: list[bytes] = field(default_factory=list)
    raw_value_infos: list[bytes] = field(default_factory=list)
    extra_fields: list[bytes] = field(default_factory=list)

    @classmethod
    def from_bytes(cls, buf: memoryview | bytes, start: int = 0, end: int | None = None) -> "GraphProtoData":
        """解析 `GraphProto`。"""
        graph = cls()
        for fn, wt, val, raw_field in _iter_fields(buf, start, end):
            if fn == 1 and wt == 2:
                graph.nodes.append(NodeProtoData.from_bytes(buf, val[0], val[1]))
            elif fn == 2 and wt == 2:
                graph.name = bytes(buf[val[0] : val[1]]).decode("utf-8")
            elif fn == 5 and wt == 2:
                graph.initializers.append(TensorProtoData.from_bytes(buf, val[0], val[1]))
            elif fn == 11 and wt == 2:
                graph.raw_inputs.append(raw_field)
            elif fn == 12 and wt == 2:
                graph.raw_outputs.append(raw_field)
            elif fn == 13 and wt == 2:
                graph.raw_value_infos.append(raw_field)
            else:
                graph.extra_fields.append(raw_field)
        return graph

    def serialize(self) -> bytes:
        """序列化为标准 ONNX `GraphProto` 字节串。"""
        parts: list[bytes] = []
        for node in self.nodes:
            parts.append(_pack_bytes_field(1, node.serialize()))
        if self.name:
            parts.append(_pack_str_field(2, self.name))
        for init in self.initializers:
            parts.append(_pack_bytes_field(5, init.serialize()))
        parts.extend(self.raw_inputs)
        parts.extend(self.raw_outputs)
        parts.extend(self.raw_value_infos)
        parts.extend(self.extra_fields)
        return b"".join(parts)

    def initializer_map(self) -> dict[str, TensorProtoData]:
        """构建张量名到 initializer 的查找字典。"""
        return {item.name: item for item in self.initializers}

    def output_names(self) -> set[str]:
        """提取图级输出张量名称集合（用于剪枝与 Cast 消除保护）。"""
        names: set[str] = set()
        for raw_field in self.raw_outputs:
            for _, _, val, _ in _iter_fields(raw_field):
                for vfn, vwt, vval, _ in _iter_fields(raw_field, val[0], val[1]):
                    if vfn == 1 and vwt == 2:
                        names.add(raw_field[vval[0] : vval[1]].decode("utf-8"))
        return names

    def input_names(self) -> set[str]:
        """提取图级输入张量名称集合。"""
        names: set[str] = set()
        for raw_field in self.raw_inputs:
            for _, _, val, _ in _iter_fields(raw_field):
                for vfn, vwt, vval, _ in _iter_fields(raw_field, val[0], val[1]):
                    if vfn == 1 and vwt == 2:
                        names.add(raw_field[vval[0] : vval[1]].decode("utf-8"))
        return names


@dataclass
class ModelProtoData:
    """ONNX `ModelProto` 轻量可编辑表示。"""

    ir_version: int = 9
    opset_imports: list[tuple[str, int]] = field(default_factory=list)
    graph: GraphProtoData = field(default_factory=GraphProtoData)
    extra_fields: list[bytes] = field(default_factory=list)

    @classmethod
    def from_bytes(cls, data: bytes) -> "ModelProtoData":
        """从完整 ONNX 字节流解析 `ModelProtoData`。"""
        buf = memoryview(data)
        model = cls()
        for fn, wt, val, raw_field in _iter_fields(buf, 0, len(buf)):
            if fn == 1 and wt == 0:
                model.ir_version = int(val)
            elif fn == 7 and wt == 2:
                model.graph = GraphProtoData.from_bytes(buf, val[0], val[1])
            elif fn == 8 and wt == 2:
                domain, version = "", 0
                for ofn, owt, oval, _ in _iter_fields(buf, val[0], val[1]):
                    if ofn == 1 and owt == 2:
                        domain = bytes(buf[oval[0] : oval[1]]).decode("utf-8")
                    elif ofn == 2 and owt == 0:
                        version = int(oval)
                model.opset_imports.append((domain, version))
            else:
                model.extra_fields.append(raw_field)
        return model

    def serialize(self) -> bytes:
        """序列化为标准 ONNX `ModelProto` 字节串。"""
        parts: list[bytes] = []
        if self.ir_version:
            parts.append(_pack_varint_field(1, self.ir_version))
        for domain, version in self.opset_imports:
            entry = (_pack_str_field(1, domain) if domain else b"") + _pack_varint_field(2, version)
            parts.append(_pack_bytes_field(8, entry))
        parts.append(_pack_bytes_field(7, self.graph.serialize()))
        parts.extend(self.extra_fields)
        return b"".join(parts)

    def ensure_opset(self, domain: str, version: int) -> None:
        """确保模型声明了目标 opset 域，避免添加自定义算子时缺域报错。"""
        for existing_domain, _ in self.opset_imports:
            if existing_domain == domain:
                return
        self.opset_imports.append((domain, int(version)))


def load_onnx_model(path: Path) -> ModelProtoData:
    """从磁盘读取 ONNX 模型结构（不主动加载外部权重内容）。

    Args:
        path: 源 `.onnx` 文件路径。

    Returns:
        解析后的 `ModelProtoData`。
    """
    return ModelProtoData.from_bytes(Path(path).read_bytes())


def save_onnx_model(model: ModelProtoData, path: Path) -> None:
    """原子写出 ONNX 模型到磁盘。

    Args:
        model: 已编辑的 `ModelProtoData`。
        path: 目标 `.onnx` 文件路径。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = model.serialize()
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=".onnx-", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def make_value_info_bytes(name: str, elem_type: int, dims: list[int | str], *, field_num: int = 11) -> bytes:
    """构造 ONNX `ValueInfoProto` 的完整带标签字段字节，供测试与图构造复用。

    Args:
        name: 张量名称。
        elem_type: ONNX `TensorProto.DataType` 枚举值。
        dims: 维度列表（整数或符号名）。
        field_num: `11` 表示图输入，`12` 表示图输出，`13` 表示中间 `value_info`。

    Returns:
        可直接写入 `GraphProtoData.raw_inputs/raw_outputs` 的 Protobuf 字段字节。
    """
    dim_entries: list[bytes] = []
    for dim in dims:
        if isinstance(dim, int):
            dim_entries.append(_pack_bytes_field(1, _pack_varint_field(1, dim)))
        else:
            dim_entries.append(_pack_bytes_field(1, _pack_str_field(2, str(dim))))
    tensor_type = _pack_varint_field(1, elem_type) + _pack_bytes_field(2, b"".join(dim_entries))
    type_proto = _pack_bytes_field(1, tensor_type)
    value_info = _pack_str_field(1, name) + _pack_bytes_field(2, type_proto)
    return _pack_bytes_field(field_num, value_info)


def resolve_identity_aliases(graph: GraphProtoData) -> dict[str, str]:
    """收集图中所有 `Identity` 节点的别名映射。

    Args:
        graph: ONNX 图表示。

    Returns:
        `output_name -> input_name` 映射字典。
    """
    aliases: dict[str, str] = {}
    for node in graph.nodes:
        if node.op_type == "Identity" and node.inputs and node.outputs:
            aliases[node.outputs[0]] = node.inputs[0]
    return aliases


def read_constant_array(
    graph: GraphProtoData,
    name: str,
    *,
    base_dir: Path | None = None,
    init_map: dict[str, TensorProtoData] | None = None,
    const_nodes: dict[str, NodeProtoData] | None = None,
) -> np.ndarray | None:
    """读取指定张量名对应的常量数组（兼容 initializer 与 `Constant` 节点）。

    Args:
        graph: ONNX 图表示。
        name: 张量名。
        base_dir: 外部权重解析目录。
        init_map: 可选预构建的 initializer 映射以加速重复查询。
        const_nodes: 可选预构建的 `Constant` 节点输出映射。

    Returns:
        成功解析时返回 NumPy 数组，否则返回 None。
    """
    resolved_inits = init_map if init_map is not None else graph.initializer_map()
    if name in resolved_inits:
        return resolved_inits[name].to_numpy(base_dir=base_dir)
    resolved_consts = (
        const_nodes
        if const_nodes is not None
        else {node.outputs[0]: node for node in graph.nodes if node.op_type == "Constant" and node.outputs}
    )
    const_node = resolved_consts.get(name)
    if const_node is None:
        return None
    val_attr = const_node.get_attr("value")
    if val_attr is not None and val_attr.t is not None:
        return val_attr.t.to_numpy(base_dir=base_dir)
    return None


def _is_last_axis(axes: list[int] | np.ndarray) -> bool:
    """判断归约轴是否仅作用于最后一维（`-1`）。"""
    values = [int(v) for v in np.asarray(axes).reshape(-1).tolist()]
    return values == [-1]


def _scalar_float(array: np.ndarray | None) -> float | None:
    """将单元素常量数组提取为 Python float。"""
    if array is None or array.size != 1:
        return None
    return float(array.reshape(-1)[0])


def _store_bf16_payload(
    tensor: TensorProtoData,
    bf16_raw: bytes,
    dims: list[int],
    external_sink: list[tuple[TensorProtoData, bytes]] | None,
) -> None:
    """将 BF16 权重字节写入外部收集列表或内联到张量对象。"""
    tensor.data_type = TENSOR_BFLOAT16
    if external_sink is not None:
        external_sink.append((tensor, bf16_raw))
        return
    tensor.set_inline_bytes(bf16_raw, data_type=TENSOR_BFLOAT16, dims=dims)


def replace_rmsnorm_with_simplified_layernorm(
    graph: GraphProtoData,
    *,
    base_dir: Path | None = None,
    target_bf16: bool = False,
    external_sink: list[tuple[TensorProtoData, bytes]] | None = None,
) -> int:
    """将手写 5 算子 RMSNorm 子图替换为默认域 `""` 的 `SimplifiedLayerNormalization`。

    业务意图：
    - 实测 ORT 1.21.1 CUDA EP 中 `ReduceMean(BF16)` 报 `NOT_IMPLEMENTED`，而默认域
      `""`（非 `com.microsoft`）的 `SimplifiedLayerNormalization` 原生支持 FP32/FP16/BF16。
    - 同时兼容 opset 17（`ReduceMean` 使用 `axes` 属性）与 opset 18（`ReduceMean` 使用
      第 2 输入张量），完整覆盖 VoxCPM2 `locdit`/`locenc` 与 Breeze `text_encoder_trunk`。

    Args:
        graph: 待原地改写的 ONNX 图。
        base_dir: 读取外部权重时的目录。
        target_bf16: 为 True 时在 `SimplifiedLayerNormalization` 外包 BF16 Cast 并将 1D
            scale 权重转为 BF16；为 False 时保持 FP32。
        external_sink: 可选外部数据收集器；非空时新生成的 BF16 scale 写入外部文件。

    Returns:
        成功融合替换的 RMSNorm 子图数量。
    """
    init_map = graph.initializer_map()
    const_nodes = {n.outputs[0]: n for n in graph.nodes if n.op_type == "Constant" and n.outputs}
    producer: dict[str, NodeProtoData] = {}
    consumers: dict[str, list[NodeProtoData]] = {}
    for node in graph.nodes:
        for out in node.outputs:
            producer[out] = node
        for inp in node.inputs:
            consumers.setdefault(inp, []).append(node)

    graph_outputs = graph.output_names()
    nodes_to_remove: set[int] = set()
    replacements: dict[int, list[NodeProtoData]] = {}
    node_index = {id(n): idx for idx, n in enumerate(graph.nodes)}
    converted_scales: dict[str, str] = {}
    fused_count = 0

    for idx, rm_node in enumerate(graph.nodes):
        if rm_node.op_type != "ReduceMean" or not rm_node.inputs or not rm_node.outputs:
            continue
        keepdims_attr = rm_node.get_attr("keepdims")
        if keepdims_attr is not None and keepdims_attr.i == 0:
            continue

        # 兼容 opset 17（axes 属性）与 opset 18（第 2 输入常量）。
        if len(rm_node.inputs) >= 2:
            axes_arr = read_constant_array(graph, rm_node.inputs[1], base_dir=base_dir, init_map=init_map, const_nodes=const_nodes)
            if axes_arr is None or not _is_last_axis(axes_arr):
                continue
        else:
            axes_attr = rm_node.get_attr("axes")
            if axes_attr is None or not _is_last_axis(axes_attr.ints):
                continue

        pow_node = producer.get(rm_node.inputs[0])
        if pow_node is None or pow_node.op_type != "Pow" or len(pow_node.inputs) != 2:
            continue
        exp_val = _scalar_float(
            read_constant_array(graph, pow_node.inputs[1], base_dir=base_dir, init_map=init_map, const_nodes=const_nodes)
        )
        if exp_val is None or abs(exp_val - 2.0) > 1e-6:
            continue

        x_norm_in = pow_node.inputs[0]
        # 追踪 ReduceMean -> Add(eps) -> Sqrt -> Div(1, sqrt) -> Mul(x, inv_rms)。
        rm_cons = consumers.get(rm_node.outputs[0], [])
        if len(rm_cons) != 1 or rm_cons[0].op_type != "Add":
            continue
        add_node = rm_cons[0]
        eps_name = add_node.inputs[1] if add_node.inputs[0] == rm_node.outputs[0] else add_node.inputs[0]
        eps_val = _scalar_float(
            read_constant_array(graph, eps_name, base_dir=base_dir, init_map=init_map, const_nodes=const_nodes)
        )
        if eps_val is None or eps_val <= 0.0:
            continue

        add_cons = consumers.get(add_node.outputs[0], [])
        if len(add_cons) != 1 or add_cons[0].op_type != "Sqrt":
            continue
        sqrt_node = add_cons[0]

        sqrt_cons = consumers.get(sqrt_node.outputs[0], [])
        if len(sqrt_cons) != 1:
            continue
        inv_node = sqrt_cons[0]
        if inv_node.op_type == "Div" and len(inv_node.inputs) == 2 and inv_node.inputs[1] == sqrt_node.outputs[0]:
            one_val = _scalar_float(
                read_constant_array(graph, inv_node.inputs[0], base_dir=base_dir, init_map=init_map, const_nodes=const_nodes)
            )
            if one_val is None or abs(one_val - 1.0) > 1e-6:
                continue
        elif inv_node.op_type != "Reciprocal":
            continue

        inv_cons = consumers.get(inv_node.outputs[0], [])
        if len(inv_cons) != 1 or inv_cons[0].op_type != "Mul":
            continue
        mul_x_node = inv_cons[0]
        if x_norm_in not in mul_x_node.inputs:
            continue

        # 兼容可选的尾随 Cast（如 VoxCPM2 在 Mul 之后有 Cast_1 再乘 scale 权重）。
        tail_tensor = mul_x_node.outputs[0]
        optional_cast_out: NodeProtoData | None = None
        tail_cons = consumers.get(tail_tensor, [])
        if len(tail_cons) == 1 and tail_cons[0].op_type == "Cast" and tail_tensor not in graph_outputs:
            optional_cast_out = tail_cons[0]
            tail_tensor = optional_cast_out.outputs[0]
            tail_cons = consumers.get(tail_tensor, [])
        if len(tail_cons) != 1 or tail_cons[0].op_type != "Mul":
            continue

        mul_scale_node = tail_cons[0]
        scale_name = mul_scale_node.inputs[1] if mul_scale_node.inputs[0] == tail_tensor else mul_scale_node.inputs[0]
        scale_init = init_map.get(scale_name)
        if scale_init is None or scale_init.data_type != TENSOR_FLOAT or len(scale_init.dims) != 1:
            continue

        # 向前回溯单消费者无副作用 FP32 Cast，减少图内多余 Cast 链。
        effective_input = x_norm_in
        cast_chain_to_drop: list[NodeProtoData] = []
        while True:
            prev = producer.get(effective_input)
            if prev is None or prev.op_type != "Cast":
                break
            to_attr = prev.get_attr("to")
            if to_attr is None or to_attr.i != TENSOR_FLOAT:
                break
            prev_cons = consumers.get(prev.outputs[0], [])
            # 仅当该 Cast 只服务当前 Pow + Mul(x, inv_rms) 或下一级 Cast 时才安全折叠。
            allowed = {id(pow_node), id(mul_x_node)} | {id(n) for n in cast_chain_to_drop}
            if prev.outputs[0] in graph_outputs or any(id(c) not in allowed for c in prev_cons):
                break
            cast_chain_to_drop.append(prev)
            effective_input = prev.inputs[0]

        out_name = mul_scale_node.outputs[0]
        prefix = f"{mul_scale_node.name or f'rmsnorm_{fused_count}'}"

        if target_bf16:
            bf16_scale_name = converted_scales.get(scale_name)
            if bf16_scale_name is None:
                scale_arr = scale_init.to_numpy(base_dir=base_dir)
                bf16_raw = float32_to_bf16_uint16(scale_arr).tobytes()
                bf16_scale_name = f"{scale_name}__bf16"
                bf16_tensor = TensorProtoData(name=bf16_scale_name, dims=list(scale_init.dims), data_type=TENSOR_BFLOAT16)
                _store_bf16_payload(bf16_tensor, bf16_raw, list(scale_init.dims), external_sink)
                graph.initializers.append(bf16_tensor)
                init_map[bf16_scale_name] = bf16_tensor
                converted_scales[scale_name] = bf16_scale_name

            in_bf16 = f"{prefix}__in_bf16"
            out_bf16 = f"{prefix}__out_bf16"
            new_nodes = [
                NodeProtoData(
                    op_type="Cast",
                    name=f"{prefix}__cast_in_bf16",
                    inputs=[effective_input],
                    outputs=[in_bf16],
                    attributes=[AttributeProtoData.make_int("to", TENSOR_BFLOAT16)],
                ),
                NodeProtoData(
                    op_type="SimplifiedLayerNormalization",
                    name=f"{prefix}__simplified_ln",
                    domain="",
                    inputs=[in_bf16, bf16_scale_name],
                    outputs=[out_bf16],
                    attributes=[
                        AttributeProtoData.make_int("axis", -1),
                        AttributeProtoData.make_float("epsilon", eps_val),
                    ],
                ),
                NodeProtoData(
                    op_type="Cast",
                    name=f"{prefix}__cast_out_fp32",
                    inputs=[out_bf16],
                    outputs=[out_name],
                    attributes=[AttributeProtoData.make_int("to", TENSOR_FLOAT)],
                ),
            ]
        else:
            new_nodes = [
                NodeProtoData(
                    op_type="SimplifiedLayerNormalization",
                    name=f"{prefix}__simplified_ln",
                    domain="",
                    inputs=[effective_input, scale_name],
                    outputs=[out_name],
                    attributes=[
                        AttributeProtoData.make_int("axis", -1),
                        AttributeProtoData.make_float("epsilon", eps_val),
                    ],
                )
            ]

        drop_nodes = [pow_node, rm_node, add_node, sqrt_node, inv_node, mul_x_node, mul_scale_node, *cast_chain_to_drop]
        if optional_cast_out is not None:
            drop_nodes.append(optional_cast_out)
        for item in drop_nodes:
            nodes_to_remove.add(node_index[id(item)])
        replacements[node_index[id(mul_scale_node)]] = new_nodes
        fused_count += 1

    if fused_count == 0:
        return 0

    rebuilt: list[NodeProtoData] = []
    for idx, node in enumerate(graph.nodes):
        if idx in replacements:
            rebuilt.extend(replacements[idx])
            continue
        if idx in nodes_to_remove:
            continue
        rebuilt.append(node)
    graph.nodes = rebuilt
    _prune_unused_constants_and_initializers(graph)
    return fused_count


def convert_matmul_weights_to_bf16(
    graph: GraphProtoData,
    *,
    base_dir: Path | None = None,
    min_elements: int = 1024,
    external_sink: list[tuple[TensorProtoData, bytes]] | None = None,
) -> int:
    """将白名单 FP32 `MatMul` 权重转换为 BF16 并在边界插入 `Cast`。

    业务意图：
    - 严守 ORT 1.21.1 CUDA EP 实测白名单：仅转换 `MatMul` 权重，绝不碰 `Conv` /
      `ConvTranspose` / `ReduceMean` / `Gemm` / `Softmax` / `MultiHeadAttention`。
    - 转换后的边界 Cast 由 `eliminate_redundant_casts` 消除相邻逆操作。

    Args:
        graph: 待原地改写的 ONNX 图。
        base_dir: 外部权重解析目录。
        min_elements: 权重最小元素数门槛，避免转换微小标量/向量得不偿失。
        external_sink: 若非空，将转换后的 BF16 权重追加至外部权重收集列表而非内联写入。

    Returns:
        已转换为 BF16 的 `MatMul` 节点数。
    """
    init_map = graph.initializer_map()
    # 统计每个 initializer 的消费者算子类型，确保只转换被 MatMul 使用的权重。
    init_consumers: dict[str, set[str]] = {}
    for node in graph.nodes:
        for inp in node.inputs:
            if inp in init_map:
                init_consumers.setdefault(inp, set()).add(node.op_type)

    converted_weights: dict[str, str] = {}
    rebuilt: list[NodeProtoData] = []
    converted_nodes = 0

    for idx, node in enumerate(graph.nodes):
        if node.op_type != "MatMul" or len(node.inputs) != 2 or len(node.outputs) != 1:
            rebuilt.append(node)
            continue

        lhs, rhs = node.inputs
        weight_side: int | None = None
        if rhs in init_map and init_map[rhs].data_type == TENSOR_FLOAT and len(init_map[rhs].dims) >= 2:
            weight_side = 1
        elif lhs in init_map and init_map[lhs].data_type == TENSOR_FLOAT and len(init_map[lhs].dims) >= 2:
            weight_side = 0
        if weight_side is None:
            rebuilt.append(node)
            continue

        weight_name = node.inputs[weight_side]
        weight_init = init_map[weight_name]
        if int(np.prod(weight_init.dims, dtype=np.int64)) < int(min_elements):
            rebuilt.append(node)
            continue

        bf16_weight_name = converted_weights.get(weight_name)
        if bf16_weight_name is None:
            weight_arr = weight_init.to_numpy(base_dir=base_dir)
            bf16_raw = float32_to_bf16_uint16(weight_arr).tobytes()
            only_matmul = init_consumers.get(weight_name, set()) == {"MatMul"}
            if only_matmul:
                # 若仅被 MatMul 使用，直接原地替换该 initializer，避免旧 FP32 权重滞留文件。
                bf16_weight_name = weight_name
                _store_bf16_payload(weight_init, bf16_raw, list(weight_init.dims), external_sink)
            else:
                bf16_weight_name = f"{weight_name}__bf16"
                new_init = TensorProtoData(name=bf16_weight_name, dims=list(weight_init.dims), data_type=TENSOR_BFLOAT16)
                _store_bf16_payload(new_init, bf16_raw, list(weight_init.dims), external_sink)
                graph.initializers.append(new_init)
                init_map[bf16_weight_name] = new_init
            converted_weights[weight_name] = bf16_weight_name

        act_name = node.inputs[1 - weight_side]
        out_name = node.outputs[0]
        tag = node.name or f"matmul_{idx}"
        act_bf16 = f"{tag}__act_bf16"
        out_bf16 = f"{tag}__out_bf16"
        mm_inputs = [act_bf16, bf16_weight_name] if weight_side == 1 else [bf16_weight_name, act_bf16]

        rebuilt.append(
            NodeProtoData(
                op_type="Cast",
                name=f"{tag}__cast_in_bf16",
                inputs=[act_name],
                outputs=[act_bf16],
                attributes=[AttributeProtoData.make_int("to", TENSOR_BFLOAT16)],
            )
        )
        rebuilt.append(
            NodeProtoData(
                op_type="MatMul",
                name=node.name,
                domain=node.domain,
                inputs=mm_inputs,
                outputs=[out_bf16],
                attributes=node.attributes,
                extra_fields=node.extra_fields,
            )
        )
        rebuilt.append(
            NodeProtoData(
                op_type="Cast",
                name=f"{tag}__cast_out_fp32",
                inputs=[out_bf16],
                outputs=[out_name],
                attributes=[AttributeProtoData.make_int("to", TENSOR_FLOAT)],
            )
        )
        converted_nodes += 1

    graph.nodes = rebuilt
    return converted_nodes


def eliminate_redundant_casts(graph: GraphProtoData) -> int:
    """消除相邻的 `Cast(BF16->FP32) -> Cast(FP32->BF16)` 往返冗余转换。

    Args:
        graph: 待原地简化的 ONNX 图。

    Returns:
        被消除的冗余 Cast 节点数量。
    """
    graph_outputs = graph.output_names()
    producer: dict[str, NodeProtoData] = {out: n for n in graph.nodes for out in n.outputs}
    consumers: dict[str, list[NodeProtoData]] = {}
    for node in graph.nodes:
        for inp in node.inputs:
            consumers.setdefault(inp, []).append(node)

    # 仅处理由 BF16 产生并转 FP32 的 Cast 节点（按名称后缀或上游类型为 BF16 识别）。
    bf16_tensors: set[str] = {init.name for init in graph.initializers if init.data_type == TENSOR_BFLOAT16}
    for node in graph.nodes:
        if node.op_type == "Cast":
            to_attr = node.get_attr("to")
            if to_attr is not None and to_attr.i == TENSOR_BFLOAT16 and node.outputs:
                bf16_tensors.add(node.outputs[0])
        elif node.op_type in {"MatMul", "SimplifiedLayerNormalization"}:
            if any(inp in bf16_tensors for inp in node.inputs) and node.outputs:
                bf16_tensors.add(node.outputs[0])

    rewire: dict[str, str] = {}
    drop_ids: set[int] = set()
    for node in graph.nodes:
        if node.op_type != "Cast" or not node.inputs or not node.outputs:
            continue
        to_attr = node.get_attr("to")
        if to_attr is None or to_attr.i != TENSOR_BFLOAT16:
            continue
        if node.outputs[0] in graph_outputs:
            continue
        prev = producer.get(node.inputs[0])
        if prev is None or prev.op_type != "Cast" or not prev.inputs:
            continue
        prev_to = prev.get_attr("to")
        if prev_to is None or prev_to.i != TENSOR_FLOAT:
            continue
        if prev.inputs[0] not in bf16_tensors:
            continue
        # 把下游 Cast(FP32->BF16) 直接改线到上游 BF16 张量。
        rewire[node.outputs[0]] = prev.inputs[0]
        drop_ids.add(id(node))

    if not drop_ids:
        return 0

    def _resolve_rewire(name: str) -> str:
        """沿相邻消除链做带防环保护的传递解析，避免多跳 Cast 链遗留悬空张量名。"""
        seen: set[str] = set()
        cur = name
        while cur in rewire and cur not in seen:
            seen.add(cur)
            cur = rewire[cur]
        return cur

    for node in graph.nodes:
        if id(node) in drop_ids:
            continue
        node.inputs = [_resolve_rewire(inp) for inp in node.inputs]

    # 若上游 Cast(BF16->FP32) 已无任何消费者且非图输出，一并清理。
    used_inputs = {inp for node in graph.nodes if id(node) not in drop_ids for inp in node.inputs} | graph_outputs
    for node in graph.nodes:
        if id(node) in drop_ids or node.op_type != "Cast" or not node.outputs:
            continue
        if node.outputs[0] not in used_inputs:
            drop_ids.add(id(node))

    removed = len(drop_ids)
    graph.nodes = [node for node in graph.nodes if id(node) not in drop_ids]
    return removed


def _prune_unused_constants_and_initializers(graph: GraphProtoData) -> None:
    """清理图改写后不再被任何节点或图输出引用的 `Constant` 节点与 initializer。"""
    graph_outputs = graph.output_names()
    changed = True
    while changed:
        used = {inp for node in graph.nodes for inp in node.inputs} | graph_outputs
        kept_nodes = [
            node
            for node in graph.nodes
            if node.op_type != "Constant" or any(out in used for out in node.outputs)
        ]
        changed = len(kept_nodes) != len(graph.nodes)
        graph.nodes = kept_nodes

    used_all = {inp for node in graph.nodes for inp in node.inputs} | graph_outputs
    graph.initializers = [init for init in graph.initializers if init.name in used_all]


def write_external_data_blob(
    entries: list[tuple[TensorProtoData, bytes]],
    output_data_path: Path,
    *,
    relative_location: str,
    alignment: int = 64,
) -> int:
    """将一批张量按字节对齐顺序写入单个外部数据文件并回填外部偏移元数据。

    Args:
        entries: `(TensorProtoData, raw_bytes)` 列表。
        output_data_path: 输出外部数据文件的绝对路径。
        relative_location: 写入 ONNX `external_data.location` 的相对路径。
        alignment: 起始偏移对齐字节数，默认 64 字节以利于 DMA/SIMD 映射。

    Returns:
        最终外部数据文件总字节数。
    """
    target = Path(output_data_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    offset = 0
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=".extdata-", suffix=".tmp", delete=False) as handle:
            temp_path = Path(handle.name)
            for tensor, raw in entries:
                if alignment > 1:
                    pad = (-offset) % alignment
                    if pad:
                        handle.write(b"\x00" * pad)
                        offset += pad
                handle.write(raw)
                tensor.set_external(relative_location, offset, len(raw))
                offset += len(raw)
        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return offset
