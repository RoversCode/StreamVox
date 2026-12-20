"""分片 MLX 权重。只反序列化描述张量布局所需的容器，不加载模型仓库中的代码。"""

from __future__ import annotations

from collections.abc import Iterator
from itertools import count
import json
import math
import os
from pathlib import Path
from typing import Any

from ...assets.verified_files import cached_sha256

FORMAT = "streamvox.apple.1"
SUFFIX = ".mlx.json"


def is_checkpoint(path: Path | str) -> bool:
    return str(path).endswith(SUFFIX)


def save_component(
    path: Path,
    component: str,
    state: dict[str, Any],
    *,
    provenance: dict,
    shard_bytes: int = 256 << 20,
    verify=None,
) -> None:
    """供离线导出工具调用。各分片按执行顺序写入，索引最后提交。"""
    import mlx.core as mx

    path = Path(path)
    if not is_checkpoint(path) or shard_bytes <= 0:
        raise ValueError("无效的原生权重目标")
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    shards, pending, seen = [], {}, {}
    keys = count()
    size = 0

    def flush():
        nonlocal size
        if not pending:
            return
        filename = path.name.removesuffix(SUFFIX) + f"-{len(shards):04}.safetensors"
        file = path.parent / filename
        if file.exists():
            raise FileExistsError(file)
        mx.save_safetensors(str(file), pending, metadata={"component": component, "format": FORMAT})
        if verify is not None and not verify(pending, mx.load(str(file))):
            raise ValueError(f"原生分片回读不一致 {filename}")
        shards.append({"file": filename, "size": file.stat().st_size, "sha256": cached_sha256(file)})
        pending.clear()
        size = 0

    def encode(x):
        nonlocal size
        if isinstance(x, mx.array):
            if id(x) not in seen:
                if size + x.nbytes > shard_bytes:
                    flush()
                key = f"t{next(keys)}"
                seen[id(x)] = key
                pending[key] = x
                size += x.nbytes
            return seen[id(x)]
        if x is None:
            return None
        if isinstance(x, Iterator):
            # 逐层构建。生成器释放旧层之后 Python 可以复用对象地址，
            # 因此每层独立去重，键序号则在整个组件内单调递增。
            items = []
            for item in x:
                seen.clear()
                items.append(encode(item))
            seen.clear()
            return ["list", items]
        if isinstance(x, (list, tuple)):
            return [type(x).__name__, [encode(i) for i in x]]
        if isinstance(x, dict) and all(isinstance(k, str) for k in x):
            return ["dict", {k: encode(v) for k, v in x.items()}]
        raise TypeError(f"不支持的权重对象 {type(x)}")

    layout = encode(state)
    flush()
    if not shards:
        raise ValueError("缺少张量")
    payload = {
        "format": FORMAT,
        "component": component,
        "provenance": provenance,
        "layout": layout,
        "shards": shards,
    }
    with path.open("x", encoding="utf-8") as out:
        json.dump(payload, out, ensure_ascii=False, separators=(",", ":"), sort_keys=True, allow_nan=False)
        out.write("\n")


def mapped_tensors(path: Path):
    """只映射一次完整的 safetensors 分片。写时复制，权重不占额外的匿名换页空间。"""
    import mlx.core as mx
    import numpy as np

    dtypes = {
        "F16": mx.float16,
        "BF16": mx.bfloat16,
        "F32": mx.float32,
        "I32": mx.int32,
        "I64": mx.int64,
        "U32": mx.uint32,
        "U16": mx.uint16,
        "U8": mx.uint8,
        "I8": mx.int8,
    }
    with path.open("rb") as file:
        total = os.fstat(file.fileno()).st_size
        size = int.from_bytes(file.read(8), "little")
        if size < 2 or size > min(16 << 20, total - 8):
            raise ValueError("分片头大小无效")
        header = json.loads(file.read(size))
        if not isinstance(header, dict):
            raise ValueError("分片描述无效")
        meta = header.pop("__metadata__", {})
        layout = []
        for key, value in header.items():
            if not isinstance(value, dict) or value.get("dtype") not in dtypes:
                raise ValueError("未知的原生张量")
            dtype = dtypes[value["dtype"]]
            shape = value.get("shape")
            span = value.get("data_offsets")
            if (
                not isinstance(shape, list)
                or len(shape) > 12
                or not isinstance(span, list)
                or len(span) != 2
                or any(type(v) is not int or v < 0 or v > total for v in shape + span)
            ):
                raise ValueError("分片张量形状无效")
            begin, end = span
            if end - begin != math.prod(shape) * dtype.size or end + 8 + size > total:
                raise ValueError("分片张量越界")
            layout.append((begin, end, key, dtype, shape))
        layout.sort()
        pos = 0
        for begin, end, *_ in layout:
            if begin != pos:
                raise ValueError("分片布局不连续")
            pos = end
        if not pos or pos + 8 + size != total:
            raise ValueError("分片长度不符")
        # numpy ReadOnly 映射不支持 DLPack。ACCESS_COPY 仍然只以 rb 打开文件。
        raw = np.memmap(file, mode="c", dtype=np.uint8, shape=(total,))
        try:
            base = mx.from_dlpack(raw, copy=False)
        except (ValueError, RuntimeError, BufferError):
            # 首批系统不支持把文件映射交给 Metal，仍只读原生分片，不在这里转换。
            return mx.load(str(path), return_metadata=True)
    offset = 8 + size
    values = {k: base[offset + a : offset + b].view(dtype).reshape(shape) for a, b, k, dtype, shape in layout}
    return values, meta


def load_component(path: Path | str, component: str, keys: set[str]) -> dict:
    """按索引直接映射已打包的 MLX 张量。禁止路径跳转和未声明张量。"""
    import mlx.core as mx

    path = Path(path)
    if not is_checkpoint(path) or path.is_symlink() or path.stat().st_size > 16 << 20:
        raise ValueError("无效的原生索引")
    index = json.loads(path.read_bytes())
    if index.get("format") != FORMAT or index.get("component") != component:
        raise ValueError("原生检查点组件或版本不匹配")
    shards = index["shards"]
    if not isinstance(shards, list) or not 1 <= len(shards) <= 1024:
        raise ValueError("分片数量不符")
    tensors = {}
    for number, item in enumerate(shards):
        name = path.name.removesuffix(SUFFIX) + f"-{number:04}.safetensors"
        if item.get("file") != name:
            raise ValueError("分片路径或顺序不符")
        piece = path.parent / name
        if (
            not piece.is_file()
            or piece.is_symlink()
            or piece.stat().st_size != item["size"]
            or cached_sha256(piece) != item["sha256"]
        ):
            raise ValueError(f"原生分片校验失败 {name}")
        values, meta = mapped_tensors(piece)
        if meta.get("format") != FORMAT or meta.get("component") != component or tensors.keys() & values.keys():
            raise ValueError(f"原生分片标记不符或张量重复 {name}")
        tensors.update(values)

    used = set()

    def decode(node, depth=0):
        if depth > 16:
            raise ValueError("布局嵌套过深")
        if node is None:
            return None
        if isinstance(node, str) and node in tensors:
            used.add(node)
            return tensors[node]
        if isinstance(node, list) and len(node) == 2:
            name, children = node
            if name == "dict" and isinstance(children, dict):
                return {k: decode(v, depth + 1) for k, v in children.items()}
            if name in ("list", "tuple") and isinstance(children, list):
                result = [decode(v, depth + 1) for v in children]
                return tuple(result) if name == "tuple" else result
        raise ValueError("无效的权重布局")

    state = decode(index["layout"])
    if not isinstance(state, dict) or set(state) != keys or used != tensors.keys():
        raise ValueError(f"原生权重字段不符 {component}")
    # mx.load 会把文件读取放在当前线程的惰性 CPU 队列上。交给另一个
    # Metal 声码器线程前先确保 IO 完成，避免跨线程引用不存在的队列。
    mx.eval(tensors)
    return state
