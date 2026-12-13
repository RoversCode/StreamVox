"""Breeze-TTS-2 零散外部权重打包与 ModelBundle v2 清单生成工具。

业务意图：
- 原始 Breeze-TTS-2 资产包在 `ckpt/text_encoder.weights/` 下分散存放 290 个外部张量文件
  （约 3.82 GB），在 Windows NTFS 上带来大量小文件 open/stat 与校验开销；同时包内混杂
  非运行期大文件（如 456 MB 批处理 `ckpt/decoder.onnx`、39.8 MB `ckpt/q8-validation.json`）。
- 本工具采用流式低内存拷贝（峰值内存 < 100 MB）：
  1. 将 `text_encoder.embed_tokens.weight` 打包为连续 `ckpt/text_encoder_embed.bin`，
     并同步重写 `ckpt/text_encoder_lookup.json` 与 `ckpt/text_encoder_lookup.onnx`；
  2. 将 `text_encoder_trunk.onnx` 引用的 289 个外部权重按 64 字节对齐顺序合并为单个
     `ckpt/text_encoder_trunk.data`，并重写全部外部张量 `location/offset/length`；
  3. 其余未改动大文件以硬链接（跨盘自动回退复制）无损迁入输出目录，跳过非运行期冗余文件；
  4. 生成带 `schema_version=2` 与 `role`/`asset_role` 的 ModelBundle v2 `manifest.json`，
     并支持逐张量 SHA256 字节等价门禁校验。
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from . import sha256_file
from .onnx_proto import DATA_LOCATION_EXTERNAL, TensorProtoData, load_onnx_model, save_onnx_model

_CHUNK_BYTES = 4 * 1024 * 1024

# 非运行期冗余资产清单（默认跳过不打入运行包；启用 include_offline_assets 时标记 offline_only）。
OFFLINE_ONLY_RELPATHS: frozenset[str] = frozenset(
    {
        "ckpt/decoder.onnx",
        "ckpt/text_encoder.onnx",
        "ckpt/q8-validation.json",
        "ckpt/export-report.json",
        "ckpt/source-export-report.json",
    }
)

_LICENSE_FILENAMES: frozenset[str] = frozenset(
    {
        "LICENSE",
        "MODEL_LICENSE",
        "NOTICE",
        "README.md",
        "UPSTREAM_README.md",
    }
)

# 根目录非运行期仓库描述文件（与 ModelBundle v2 NON_RUNTIME_MANIFEST_ASSET_NAMES 对齐）。
_NON_RUNTIME_METADATA_NAMES: frozenset[str] = frozenset({"configuration.json"})

# 禁止迁入或写入 manifest.json 的瞬态校验票据与临时文件。
_TRANSIENT_FILENAMES: frozenset[str] = frozenset({".streamvox_verified.json"})


def _is_transient_relpath(rel_posix: str) -> bool:
    """判断相对路径是否为校验票据或临时文件，避免污染输出包与 manifest.json。"""
    name = Path(rel_posix).name
    return name in _TRANSIENT_FILENAMES or name.endswith(".tmp")


def _is_external_tensor(tensor: TensorProtoData) -> bool:
    """判断 ONNX initializer 是否采用外部权重存储。"""
    return tensor.data_location == DATA_LOCATION_EXTERNAL or bool(tensor.external_data)


def _resolve_external_slice(base_dir: Path, external_data: dict[str, str]) -> tuple[Path, int, int]:
    """解析 ONNX `external_data` 指向的 `(文件路径, offset, length)`。"""
    location = external_data.get("location", "")
    if not location:
        raise ValueError("外部张量缺少 location 字段。")
    ext_path = (base_dir / location).resolve()
    if not ext_path.is_file():
        raise FileNotFoundError(f"外部权重文件不存在：{ext_path}")
    file_size = ext_path.stat().st_size
    offset = int(external_data.get("offset", "0"))
    length_raw = external_data.get("length")
    length = file_size - offset if length_raw is None else int(length_raw)
    if offset < 0 or length < 0 or offset + length > file_size:
        raise ValueError(f"外部权重区间越界：{ext_path} [{offset}, {offset + length}) / {file_size}")
    return ext_path, offset, length


def _sha256_slice(path: Path, offset: int, length: int) -> str:
    """流式计算文件指定字节区间的 SHA256 摘要。"""
    digest = hashlib.sha256()
    remaining = length
    with path.open("rb") as handle:
        handle.seek(offset)
        while remaining > 0:
            block = handle.read(min(_CHUNK_BYTES, remaining))
            if not block:
                raise IOError(f"提前读到文件末尾：{path} (剩余 {remaining} 字节)")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _stream_copy_slice(src_path: Path, offset: int, length: int, dst_handle: Any) -> str:
    """将源文件指定区间流式写入目标文件句柄并返回该区间 SHA256。"""
    digest = hashlib.sha256()
    remaining = length
    with src_path.open("rb") as src_handle:
        src_handle.seek(offset)
        while remaining > 0:
            block = src_handle.read(min(_CHUNK_BYTES, remaining))
            if not block:
                raise IOError(f"流式拷贝提前遇到 EOF：{src_path}")
            dst_handle.write(block)
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def _link_or_copy(src: Path, dst: Path) -> None:
    """优先使用同盘硬链接避免重复拷贝 GB 级权重，跨卷失败时自动回退文件复制。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _classify_asset_role(rel_posix: str) -> tuple[str, str | None, str | None]:
    """依据相对路径推断 ModelBundle v2 的 `(role, stage, variant)`。"""
    if rel_posix in OFFLINE_ONLY_RELPATHS:
        return "offline_only", None, None
    name = Path(rel_posix).name
    if rel_posix in _NON_RUNTIME_METADATA_NAMES or name in _NON_RUNTIME_METADATA_NAMES:
        return "offline_only", None, None
    if rel_posix in _LICENSE_FILENAMES or name in _LICENSE_FILENAMES:
        return "license", None, None
    if name.endswith(".cuda_bf16.onnx") or name.endswith(".cuda_bf16.data"):
        return "optional_cuda", _infer_breeze_stage(name), "cuda_bf16"
    if rel_posix.startswith("ckpt/"):
        stage = _infer_breeze_stage(name)
        return "runtime_required", stage, "default"
    return "runtime_required", None, None


def _infer_breeze_stage(filename: str) -> str | None:
    """为 Breeze `ckpt/` 内运行期资产标注所属阶段名。"""
    if filename.startswith("backbone"):
        return "backbone"
    if filename.startswith("depth"):
        return "depth"
    if filename.startswith("text_encoder"):
        return "text_encoder"
    if filename.startswith("decoder"):
        return "vocoder"
    if filename.startswith("audio_"):
        return "prompt_encoder"
    if "tokenizer" in filename or filename in {"special_tokens_map.json", "config.json", "codec_metadata.json"}:
        return "tokenizer"
    return None


def verify_packed_breeze_bundle(source_dir: Path, output_dir: Path) -> dict[str, Any]:
    """逐张量校验打包后的 Breeze 资产与原始 290 个零散外部权重字节完全等价。

    Args:
        source_dir: 原始 Breeze 模型包根目录（含 `ckpt/text_encoder.weights/`）。
        output_dir: 打包输出目录（含 `ckpt/text_encoder_embed.bin`、`ckpt/text_encoder_trunk.data`）。

    Returns:
        校验结果摘要（包含已校验嵌入/主干张量数、总字节数与 `passed`）。

    Raises:
        RuntimeError: 任意张量 SHA256、形状、偏移或 `manifest.json` 校验失败时抛出。
    """
    src_root = Path(source_dir).resolve()
    dst_root = Path(output_dir).resolve()
    src_ckpt = src_root / "ckpt"
    dst_ckpt = dst_root / "ckpt"

    # 1. 校验 text_encoder_embed.bin 与原始 embed_tokens 外部权重字节等价。
    src_lookup = json.loads((src_ckpt / "text_encoder_lookup.json").read_text(encoding="utf-8"))
    dst_lookup = json.loads((dst_ckpt / "text_encoder_lookup.json").read_text(encoding="utf-8"))
    src_emb_spec = src_lookup["embedding"]
    dst_emb_spec = dst_lookup["embedding"]

    src_emb_path, src_emb_off, src_emb_len = _resolve_external_slice(
        src_ckpt,
        {
            "location": str(src_emb_spec["location"]),
            "offset": str(src_emb_spec.get("offset", 0)),
            "length": str(src_emb_spec["length"]),
        },
    )
    dst_emb_path, dst_emb_off, dst_emb_len = _resolve_external_slice(
        dst_ckpt,
        {
            "location": str(dst_emb_spec["location"]),
            "offset": str(dst_emb_spec.get("offset", 0)),
            "length": str(dst_emb_spec["length"]),
        },
    )
    if src_emb_len != dst_emb_len:
        raise RuntimeError(f"embed 字节长度不匹配：{src_emb_len} != {dst_emb_len}")
    src_emb_sha = _sha256_slice(src_emb_path, src_emb_off, src_emb_len)
    dst_emb_sha = _sha256_slice(dst_emb_path, dst_emb_off, dst_emb_len)
    if src_emb_sha != dst_emb_sha:
        raise RuntimeError(f"embed SHA256 不一致：{src_emb_sha} != {dst_emb_sha}")

    dst_lookup_onnx = dst_ckpt / "text_encoder_lookup.onnx"
    if dst_lookup_onnx.is_file():
        lookup_model = load_onnx_model(dst_lookup_onnx)
        for init in lookup_model.graph.initializers:
            if not _is_external_tensor(init):
                continue
            bad_loc = init.external_data.get("location") != "text_encoder_embed.bin"
            bad_span = int(init.external_data.get("offset", "-1")) != 0 or int(init.external_data.get("length", "-1")) != dst_emb_len
            if bad_loc or bad_span:
                raise RuntimeError(f"text_encoder_lookup.onnx 外部引用异常：{init.external_data}")

    # 2. 逐张量校验 text_encoder_trunk.onnx 中全部外部权重 SHA256 完全一致。
    src_trunk = load_onnx_model(src_ckpt / "text_encoder_trunk.onnx")
    dst_trunk = load_onnx_model(dst_ckpt / "text_encoder_trunk.onnx")
    dst_init_map = dst_trunk.graph.initializer_map()

    checked_trunk = 0
    total_trunk_bytes = 0
    for src_init in src_trunk.graph.initializers:
        if not _is_external_tensor(src_init):
            continue
        dst_init = dst_init_map.get(src_init.name)
        if dst_init is None:
            raise RuntimeError(f"打包后的 text_encoder_trunk.onnx 缺少张量：{src_init.name}")
        if dst_init.dims != src_init.dims or dst_init.data_type != src_init.data_type:
            raise RuntimeError(f"张量元信息变化：{src_init.name}")
        if dst_init.external_data.get("location") != "text_encoder_trunk.data":
            raise RuntimeError(f"张量未指向 text_encoder_trunk.data：{src_init.name} -> {dst_init.external_data}")

        src_p, src_off, src_len = _resolve_external_slice(src_ckpt, src_init.external_data)
        dst_p, dst_off, dst_len = _resolve_external_slice(dst_ckpt, dst_init.external_data)
        if src_len != dst_len:
            raise RuntimeError(f"张量长度不一致：{src_init.name} ({src_len} != {dst_len})")
        if _sha256_slice(src_p, src_off, src_len) != _sha256_slice(dst_p, dst_off, dst_len):
            raise RuntimeError(f"张量内容 SHA256 不一致：{src_init.name}")
        checked_trunk += 1
        total_trunk_bytes += dst_len

    # 3. 校验 ModelBundle v2 manifest.json 结构与关键文件存在性。
    manifest = json.loads((dst_root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 2:
        raise RuntimeError(f"manifest.json schema_version 应为 2，实际：{manifest.get('schema_version')}")
    asset_paths = {item["path"]: item for item in manifest.get("assets", [])}
    for required_path in (
        "ckpt/text_encoder_embed.bin",
        "ckpt/text_encoder_trunk.data",
        "ckpt/text_encoder_trunk.onnx",
        "ckpt/text_encoder_lookup.json",
    ):
        entry = asset_paths.get(required_path)
        if entry is None or entry.get("role") != "runtime_required" or entry.get("asset_role") != "runtime_required":
            raise RuntimeError(f"manifest.json 缺少或错误标记核心资产：{required_path}")
        if not (dst_root / required_path).is_file():
            raise RuntimeError(f"核心资产文件缺失：{dst_root / required_path}")
    if any("text_encoder.weights/" in path for path in asset_paths):
        raise RuntimeError("manifest.json 仍残留旧 text_encoder.weights/ 条目。")

    return {
        "verified_embed_tensors": 1,
        "verified_embed_bytes": dst_emb_len,
        "verified_trunk_tensors": checked_trunk,
        "verified_trunk_bytes": total_trunk_bytes,
        "verified_total_tensors": 1 + checked_trunk,
        "passed": True,
    }


def pack_breeze_bundle(
    source_dir: Path,
    output_dir: Path,
    *,
    include_offline_assets: bool = False,
    alignment: int = 64,
    verify: bool = False,
    max_workers: int = 4,
) -> dict[str, Any]:
    """合并 Breeze-TTS-2 的 290 个零散权重并输出 ModelBundle v2 目录。

    Args:
        source_dir: 原始 Breeze 模型包目录（含 `ckpt/` 与 `ckpt/text_encoder.weights/`）。
        output_dir: 打包输出目录（绝不可与源目录相同或互为父子目录）。
        include_offline_assets: 为 False（默认）时跳过非运行期 `decoder.onnx`/`q8-validation.json`
            等冗余文件；为 True 时硬链接保留并在 `manifest.json` 标记 `role="offline_only"`。
        alignment: `text_encoder_trunk.data` 内相邻张量的字节对齐粒度（默认 64B）。
        verify: 为 True 时逐张量对拍 290 个权重的 SHA256 字节等价性。
        max_workers: 生成 `manifest.json` 时并行计算 SHA256 的线程数。

    Returns:
        包含打包统计、文件清单与可选 `verification` 报告的字典。

    Raises:
        ValueError: 源目录与输出目录重叠或缺少 `ckpt/` 时抛出。
    """
    src_root = Path(source_dir).resolve()
    dst_root = Path(output_dir).resolve()
    if src_root == dst_root or src_root in dst_root.parents or dst_root in src_root.parents:
        raise ValueError(f"输出目录不可与源目录重合或嵌套：src={src_root}, dst={dst_root}")

    src_ckpt = src_root / "ckpt"
    if not src_ckpt.is_dir():
        raise ValueError(f"源目录缺少 ckpt/ 子目录：{src_root}")
    dst_ckpt = dst_root / "ckpt"
    dst_ckpt.mkdir(parents=True, exist_ok=True)

    # 读取源 manifest（若存在），复用 model/adapter/sources 及未改动硬链接文件的元数据参考。
    src_manifest_path = src_root / "manifest.json"
    src_manifest = json.loads(src_manifest_path.read_text(encoding="utf-8")) if src_manifest_path.is_file() else {}

    # 1. 流式打包 text_encoder_embed.bin 并更新 lookup JSON / ONNX。
    lookup_json_path = src_ckpt / "text_encoder_lookup.json"
    if not lookup_json_path.is_file():
        raise FileNotFoundError(f"缺少 {lookup_json_path}")
    lookup_cfg = json.loads(lookup_json_path.read_text(encoding="utf-8"))
    emb_cfg = dict(lookup_cfg["embedding"])
    src_emb_path, src_emb_off, src_emb_len = _resolve_external_slice(
        src_ckpt,
        {
            "location": str(emb_cfg["location"]),
            "offset": str(emb_cfg.get("offset", 0)),
            "length": str(emb_cfg["length"]),
        },
    )
    dst_embed_bin = dst_ckpt / "text_encoder_embed.bin"
    temp_embed: Path | None = None
    try:
        with NamedTemporaryFile(dir=dst_ckpt, prefix=".embed-", suffix=".bin.tmp", delete=False) as handle:
            temp_embed = Path(handle.name)
            embed_sha = _stream_copy_slice(src_emb_path, src_emb_off, src_emb_len, handle)
        os.replace(temp_embed, dst_embed_bin)
        temp_embed = None
    finally:
        if temp_embed is not None:
            temp_embed.unlink(missing_ok=True)

    new_lookup = dict(lookup_cfg)
    new_lookup["embedding"] = {
        **emb_cfg,
        "location": "text_encoder_embed.bin",
        "offset": 0,
        "length": src_emb_len,
    }
    (dst_ckpt / "text_encoder_lookup.json").write_text(
        json.dumps(new_lookup, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    src_lookup_onnx = src_ckpt / "text_encoder_lookup.onnx"
    if src_lookup_onnx.is_file():
        lookup_model = load_onnx_model(src_lookup_onnx)
        for init in lookup_model.graph.initializers:
            if _is_external_tensor(init):
                init.set_external("text_encoder_embed.bin", 0, src_emb_len)
        save_onnx_model(lookup_model, dst_ckpt / "text_encoder_lookup.onnx")

    # 2. 流式打包 text_encoder_trunk.onnx 引用的全部外部权重为单个 64B 对齐的 text_encoder_trunk.data。
    trunk_model = load_onnx_model(src_ckpt / "text_encoder_trunk.onnx")
    dst_trunk_data = dst_ckpt / "text_encoder_trunk.data"
    trunk_tensor_count = 0
    temp_trunk: Path | None = None
    trunk_offset = 0
    try:
        with NamedTemporaryFile(dir=dst_ckpt, prefix=".trunk-", suffix=".data.tmp", delete=False) as handle:
            temp_trunk = Path(handle.name)
            for init in trunk_model.graph.initializers:
                if not _is_external_tensor(init):
                    continue
                ext_path, ext_off, ext_len = _resolve_external_slice(src_ckpt, init.external_data)
                if alignment > 1:
                    pad = (-trunk_offset) % alignment
                    if pad:
                        handle.write(b"\x00" * pad)
                        trunk_offset += pad
                _stream_copy_slice(ext_path, ext_off, ext_len, handle)
                init.set_external("text_encoder_trunk.data", trunk_offset, ext_len)
                trunk_offset += ext_len
                trunk_tensor_count += 1
        os.replace(temp_trunk, dst_trunk_data)
        temp_trunk = None
    finally:
        if temp_trunk is not None:
            temp_trunk.unlink(missing_ok=True)
    save_onnx_model(trunk_model, dst_ckpt / "text_encoder_trunk.onnx")

    # 3. 迁入其余非散装文件，默认跳过非运行期大文件。
    rewritten_relpaths = {
        "manifest.json",
        "ckpt/text_encoder_lookup.json",
        "ckpt/text_encoder_lookup.onnx",
        "ckpt/text_encoder_trunk.onnx",
        "ckpt/text_encoder_embed.bin",
        "ckpt/text_encoder_trunk.data",
    }
    skipped_offline: list[str] = []
    for src_file in sorted(src_root.rglob("*")):
        if not src_file.is_file():
            continue
        rel = src_file.relative_to(src_root).as_posix()
        if rel.startswith("ckpt/text_encoder.weights/") or rel in rewritten_relpaths or _is_transient_relpath(rel):
            continue
        if rel in OFFLINE_ONLY_RELPATHS and not include_offline_assets:
            skipped_offline.append(rel)
            continue
        _link_or_copy(src_file, dst_root / rel)

    # 4. 并发计算输出包全部文件 SHA256 并写出 ModelBundle v2 manifest.json。
    all_output_files = sorted(
        rel
        for path in dst_root.rglob("*")
        if path.is_file()
        for rel in (path.relative_to(dst_root).as_posix(),)
        if rel != "manifest.json" and not _is_transient_relpath(rel)
    )
    precomputed = {"ckpt/text_encoder_embed.bin": embed_sha}

    def _hash_one(rel_path: str) -> tuple[str, str]:
        if rel_path in precomputed:
            return rel_path, precomputed[rel_path]
        return rel_path, sha256_file(dst_root / rel_path)

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        hashes = dict(pool.map(_hash_one, all_output_files))

    assets: list[dict[str, Any]] = []
    for rel_path in all_output_files:
        role, stage, variant = _classify_asset_role(rel_path)
        entry: dict[str, Any] = {
            "path": rel_path,
            "sha256": hashes[rel_path],
            "size": (dst_root / rel_path).stat().st_size,
            "role": role,
            "asset_role": role,
        }
        if stage is not None:
            entry["stage"] = stage
        if variant is not None:
            entry["variant"] = variant
        assets.append(entry)

    manifest_v2: dict[str, Any] = {
        "schema_version": 2,
        "model": src_manifest.get("model", "breeze-tts-2-gguf"),
        "adapter": src_manifest.get("adapter", "breeze-tts-2-gguf"),
        "sources": src_manifest.get("sources", ["local"]),
        "derived_from": str(src_root.name),
        "skipped_offline_assets": skipped_offline,
        "assets": assets,
    }
    (dst_root / "manifest.json").write_text(
        json.dumps(manifest_v2, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "source_dir": str(src_root),
        "output_dir": str(dst_root),
        "embed_bytes": src_emb_len,
        "embed_sha256": embed_sha,
        "trunk_tensor_count": trunk_tensor_count,
        "trunk_data_bytes": trunk_offset,
        "total_packed_tensors": 1 + trunk_tensor_count,
        "skipped_offline_assets": skipped_offline,
        "manifest_asset_count": len(assets),
    }

    if verify:
        summary["verification"] = verify_packed_breeze_bundle(src_root, dst_root)

    return summary
