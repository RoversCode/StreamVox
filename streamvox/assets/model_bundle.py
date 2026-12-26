"""模型目录（ModelBundle v2）清单解析、并行/快速完整性校验与可选变体探测。"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
from uuid import uuid4

from ..utils.log import logger
from ..utils.performance import timed_block
from .verified_files import checked_sha256

MANIFEST_FILENAME = "manifest.json"
FAST_VERIFY_TICKET_FILENAME = ".streamvox_verified.json"
FAST_VERIFY_TICKET_SCHEMA_VERSION = 1
MODEL_BUNDLE_SCHEMA_VERSION = 2

# 仓库说明与许可文件不参与推理计算，远端展示文案变化不应阻断本地启动。
NON_RUNTIME_MANIFEST_ASSET_NAMES: frozenset[str] = frozenset({
    "LICENSE",
    "NOTICE",
    "README.md",
    "configuration.json",
})

# 兼容旧版 v1 清单：Breeze 等历史包将离线声码器与验证报告列入了 assets 但运行期从不读取。
KNOWN_OFFLINE_RELATIVE_PATHS: frozenset[str] = frozenset({
    "ckpt/decoder.onnx",
    "ckpt/q8-validation.json",
})

# 运行期按需可选激活的资产角色（缺失时允许跳过，不阻断主路径）。
OPTIONAL_RUNTIME_ASSET_ROLES: frozenset[str] = frozenset({
    "runtime_optional",
    "optional_cuda",
})

# 运行期必需或按需激活的资产角色。
RUNTIME_ASSET_ROLES: frozenset[str] = frozenset({
    "runtime",
    "runtime_required",
}) | OPTIONAL_RUNTIME_ASSET_ROLES

# 明确不参与运行期启动校验的离线/审计/许可角色。
SKIPPED_ASSET_ROLES: frozenset[str] = frozenset({
    "offline_only",
    "audit",
    "legacy_offline",
    "license",
})

ALL_ASSET_ROLES: frozenset[str] = RUNTIME_ASSET_ROLES | SKIPPED_ASSET_ROLES


class ModelBundleError(Exception):
    """模型清单缺失、路径越界、角色非法或完整性校验失败时抛出。"""


@dataclass(frozen=True, slots=True)
class AssetEntry:
    """描述模型清单中的单条资产声明。"""

    path: str
    sha256: str
    size: int | None = None
    role: str = "runtime_required"
    stage: str | None = None
    variant: str = "default"


@dataclass(slots=True)
class BundleValidationResult:
    """本地模型目录校验结果与可选优化变体索引。"""

    model: str
    manifest_path: Path
    asset_paths: list[Path]
    schema_version: int = 1
    compat_fingerprint: str = ""
    fast_verified: bool = False
    skipped_assets: list[str] = field(default_factory=list)
    variants: dict[str, Path] = field(default_factory=dict)


def sha256_file(path: str | Path) -> str:
    """以流式读取方式重新计算整个文件的 SHA256。"""
    return checked_sha256(path)


def normalize_safe_relative_path(raw_path: str | Path) -> str:
    """校验并规范化清单内的相对 POSIX 路径，严格阻止路径穿越。

    Args:
        raw_path: 清单中声明的相对路径。

    Returns:
        返回规范化后的 POSIX 相对路径。

    Raises:
        ModelBundleError: 路径为空、包含反斜杠/冒号、绝对路径或包含 `..` 时抛出。
    """
    text = str(raw_path).strip()
    if not text:
        raise ModelBundleError("模型清单资产路径不能为空")
    if "\\" in text or ":" in text:
        raise ModelBundleError(f"模型清单路径包含非法分隔符或盘符：{text!r}")
    parsed = PurePosixPath(text)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ModelBundleError(f"模型清单路径存在越界风险：{text!r}")
    normalized = parsed.as_posix()
    if normalized in {"", "."}:
        raise ModelBundleError(f"模型清单路径无效：{text!r}")
    return normalized


def manifest_path_for(model_dir: str | Path) -> Path:
    """返回指定模型目录下的 `manifest.json` 路径。

    Args:
        model_dir: 本地模型目录。

    Returns:
        返回 `manifest.json` 路径对象。
    """
    return Path(model_dir) / MANIFEST_FILENAME


def load_local_manifest(model_dir: str | Path) -> dict[str, Any]:
    """读取本地模型目录中的 `manifest.json`。

    Args:
        model_dir: 本地模型目录。

    Returns:
        返回解析后的清单字典。

    Raises:
        ModelBundleError: 清单文件缺失或 JSON 格式非法。
    """
    path = manifest_path_for(model_dir)
    if not path.exists():
        raise ModelBundleError(f"missing model manifest: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelBundleError(f"invalid model manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModelBundleError(f"model manifest must be a JSON object: {path}")
    return payload


def extract_asset_role(asset: Mapping[str, Any]) -> str | None:
    """从清单资产条目提取显式角色声明（兼容 `role` 与 `asset_role` 字段名）。

    Args:
        asset: 清单中的单个资产字典。

    Returns:
        返回规范化后的角色名；未声明时返回 None。

    Raises:
        ModelBundleError: 声明了未知或非字符串角色。
    """
    raw_role = asset.get("role", asset.get("asset_role"))
    if raw_role is None:
        return None
    if not isinstance(raw_role, str) or not raw_role.strip():
        raise ModelBundleError(f"invalid asset role in manifest: {raw_role!r}")
    normalized = raw_role.strip().lower()
    if normalized not in ALL_ASSET_ROLES:
        raise ModelBundleError(f"unsupported asset role in manifest: {normalized!r}")
    return normalized


def is_runtime_manifest_asset(asset: str | Path | Mapping[str, Any]) -> bool:
    """判断清单条目是否属于运行期参与校验的模型资产。

    支持旧版 `str | Path` 传参以及 v2 资产字典；显式声明 `offline_only`/`audit`/`legacy_offline`/`license`
    或命中已知离线验证路径时直接跳过，避免无意义的大文件 SHA256 开销。

    Args:
        asset: 相对路径字符串/Path，或包含 `path` 及可选 `role`/`asset_role` 的清单条目。

    Returns:
        返回 True 表示运行期必须校验；返回 False 表示跳过。
    """
    if isinstance(asset, Mapping):
        raw_path = asset.get("path", "")
        role = extract_asset_role(asset)
    else:
        raw_path = asset
        role = None

    normalized_path = str(raw_path).replace("\\", "/").strip()
    if not normalized_path:
        return False

    if role is not None:
        return role in RUNTIME_ASSET_ROLES

    if normalized_path in NON_RUNTIME_MANIFEST_ASSET_NAMES:
        return False
    if normalized_path in KNOWN_OFFLINE_RELATIVE_PATHS:
        return False
    return normalized_path.startswith("ckpt/")


def _collect_manifest_variants(root: Path, manifest: Mapping[str, Any]) -> dict[str, Path]:
    """从清单显式声明的可选角色或非默认变体中收集存在的本地文件。"""
    variants: dict[str, Path] = {}
    for item in manifest.get("assets", []):
        if not isinstance(item, Mapping):
            continue
        raw_path = item.get("path")
        if not isinstance(raw_path, str):
            continue
        role = extract_asset_role(item)
        variant_tag = item.get("variant")
        is_optional_role = role in OPTIONAL_RUNTIME_ASSET_ROLES
        is_named_variant = isinstance(variant_tag, str) and variant_tag not in {"", "default"}
        if not (is_optional_role or is_named_variant):
            continue
        rel = normalize_safe_relative_path(raw_path)
        candidate = (root / rel).resolve()
        if candidate.is_relative_to(root) and candidate.is_file():
            variants[rel] = candidate
    return variants


def discover_optional_variants(
    model_dir: str | Path,
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """探测模型目录中可用的可选加速变体资产（如 CUDA BF16、拆头权重、MOSS starcoder2 GGUF）。

    Args:
        model_dir: 模型根目录。
        manifest: 可选已解析的清单字典，用于优先识别显式声明的 `optional_cuda`/`runtime_optional` 资产。

    Returns:
        返回变体相对 POSIX 路径到绝对路径的映射字典。
    """
    root = Path(model_dir).expanduser().resolve()
    variants = _collect_manifest_variants(root, manifest) if manifest is not None else {}

    ckpt_dir = root / "ckpt"
    if not ckpt_dir.is_dir():
        return variants

    # 自动发现标准离线转换工具产出的旁路优化文件，对存量清单保持零侵入。
    patterns = (
        "*.cuda_bf16.onnx",
        "*_split_heads*",
        "*_subset_head*",
        "*starcoder2*.gguf",
        "global*.gguf",
        "local*.gguf",
    )
    for pattern in patterns:
        for candidate in sorted(ckpt_dir.rglob(pattern)):
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if not resolved.is_relative_to(root):
                continue
            rel = resolved.relative_to(root).as_posix()
            variants.setdefault(rel, resolved)
    return variants


def _load_fast_verify_ticket(
    *,
    root: Path,
    model: str,
    manifest_sha256: str,
    entries: Sequence[tuple[str, Path, str]],
) -> bool:
    """检查本地快速校验票据是否与当前清单和所有运行期资产状态完全吻合。"""
    ticket_path = root / FAST_VERIFY_TICKET_FILENAME
    if not ticket_path.is_file():
        return False
    try:
        ticket = json.loads(ticket_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False

    if (
        not isinstance(ticket, dict)
        or ticket.get("schema_version") != FAST_VERIFY_TICKET_SCHEMA_VERSION
        or ticket.get("model") != model
        or ticket.get("manifest_sha256") != manifest_sha256
    ):
        return False

    recorded_files = ticket.get("files")
    if not isinstance(recorded_files, dict) or len(recorded_files) != len(entries):
        return False

    for rel_path, file_path, expected_sha in entries:
        info = recorded_files.get(rel_path)
        if not isinstance(info, dict):
            return False
        try:
            stat = file_path.stat()
        except OSError:
            return False
        if (
            info.get("size") != stat.st_size
            or info.get("mtime_ns") != stat.st_mtime_ns
            or info.get("sha256") != expected_sha
        ):
            return False
    return True


def _write_fast_verify_ticket(
    *,
    root: Path,
    model: str,
    manifest_sha256: str,
    entries: Sequence[tuple[str, Path, str]],
) -> None:
    """在全量 SHA256 校验通过后原子写入本地快速校验票据。"""
    files_payload: dict[str, dict[str, Any]] = {}
    for rel_path, file_path, expected_sha in entries:
        stat = file_path.stat()
        files_payload[rel_path] = {
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": expected_sha,
        }
    ticket = {
        "schema_version": FAST_VERIFY_TICKET_SCHEMA_VERSION,
        "model": model,
        "manifest_sha256": manifest_sha256,
        "files": files_payload,
    }
    target = root / FAST_VERIFY_TICKET_FILENAME
    tmp_path = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json.dumps(ticket, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError:
        # 只读模型挂载目录写票据失败不应阻断已通过完整 SHA256 的推理启动。
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _verify_active_entries(
    *,
    root: Path,
    model: str,
    manifest_path: Path,
    entries: Sequence[tuple[str, Path, str]],
    fast_verify: bool,
    max_workers: int,
) -> bool:
    """执行快速票据命中检查或并发全量 SHA256 校验，返回是否命中快速票据。"""
    if not entries:
        return False
    manifest_sha = sha256_file(manifest_path) if fast_verify else ""
    if fast_verify and _load_fast_verify_ticket(
        root=root,
        model=model,
        manifest_sha256=manifest_sha,
        entries=entries,
    ):
        return True

    def _verify_one(entry: tuple[str, Path, str]) -> None:
        _rel, path, expected = entry
        if sha256_file(path) != expected:
            raise ModelBundleError(f"sha256 mismatch for model asset: {path.name}")

    worker_count = max(1, min(int(max_workers), len(entries)))
    if worker_count == 1:
        for item in entries:
            _verify_one(item)
    else:
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="sv-hash") as pool:
            futures = [pool.submit(_verify_one, item) for item in entries]
            for future in futures:
                future.result()

    if fast_verify:
        _write_fast_verify_ticket(
            root=root,
            model=model,
            manifest_sha256=manifest_sha,
            entries=entries,
        )
    return False


def validate_local_bundle(
    model_dir: str | Path,
    model: str,
    verify_model_sha256: bool = True,
    *,
    fast_verify: bool = False,
    max_workers: int = 4,
) -> BundleValidationResult:
    """校验本地模型 bundle 的清单、路径安全边界与运行期资产完整性。

    Args:
        model_dir: 本地模型 bundle 根目录。
        model: 调用方期望加载的模型名称。
        verify_model_sha256: 是否校验每个运行期资产的 SHA256 摘要。
        fast_verify: 开启后若本地校验票据与清单及文件 `(size, mtime_ns)` 完全一致则跳过重算。
        max_workers: 并行计算 SHA256 的最大工作线程数。

    Returns:
        返回 `BundleValidationResult`，包含已校验资产路径、跳过列表与可选变体索引。

    Raises:
        ModelBundleError: 清单缺失、模型不匹配、路径越界、资产缺失或摘要不匹配。
    """
    logger.info(f"[{model}] 正在验证模型文件....")
    root = Path(model_dir).expanduser().resolve()
    manifest_path = manifest_path_for(root)
    manifest = load_local_manifest(root)

    from ..variants import family_id, manifest_id

    try:
        installed = manifest_id(manifest)
    except ValueError as error:
        raise ModelBundleError("local model manifest does not match requested model") from error
    # Stage loaders use the shared family while callers can also verify a specific installation.
    if model not in (installed, family_id(installed)):
        raise ModelBundleError("local model manifest does not match requested model")

    raw_assets = manifest.get("assets", [])
    if not isinstance(raw_assets, list):
        raise ModelBundleError("manifest assets field must be a list")

    active_entries: list[tuple[str, Path, str]] = []
    skipped_assets: list[str] = []
    for asset in raw_assets:
        if not isinstance(asset, Mapping):
            raise ModelBundleError("manifest asset entry must be an object")
        rel_path = normalize_safe_relative_path(asset.get("path", ""))
        if not is_runtime_manifest_asset(asset):
            skipped_assets.append(rel_path)
            continue
        file_path = (root / rel_path).resolve()
        if not file_path.is_relative_to(root):
            raise ModelBundleError(f"model asset escapes bundle root: {rel_path}")
        if not file_path.is_file():
            role = extract_asset_role(asset)
            # 显式标记为 optional 的变体缺失时允许跳过，不阻断默认主路径。
            if role in OPTIONAL_RUNTIME_ASSET_ROLES:
                skipped_assets.append(rel_path)
                continue
            raise ModelBundleError(f"missing model asset: {file_path}")
        expected_sha = asset.get("sha256", "")
        if verify_model_sha256 and (not isinstance(expected_sha, str) or len(expected_sha) != 64):
            raise ModelBundleError(f"invalid sha256 in manifest for asset: {rel_path}")
        active_entries.append((rel_path, file_path, str(expected_sha)))

    fast_verified = False
    with timed_block(f"[{model}]: 模型验证成功"):
        if verify_model_sha256:
            fast_verified = _verify_active_entries(
                root=root,
                model=model,
                manifest_path=manifest_path,
                entries=active_entries,
                fast_verify=fast_verify,
                max_workers=max_workers,
            )

    schema_version = int(manifest.get("schema_version", 1))
    compat_fingerprint = str(manifest.get("compat_fingerprint", ""))
    variants = discover_optional_variants(root, manifest=manifest)
    return BundleValidationResult(
        model=model,
        manifest_path=manifest_path,
        asset_paths=[entry[1] for entry in active_entries],
        schema_version=schema_version,
        compat_fingerprint=compat_fingerprint,
        fast_verified=fast_verified,
        skipped_assets=skipped_assets,
        variants=variants,
    )


def build_local_manifest(
    model: str,
    root_dir: str | Path,
    asset_paths: Sequence[str | Path],
    sources: list[str] | None = None,
    adapter: str | None = None,
    *,
    schema_version: int = MODEL_BUNDLE_SCHEMA_VERSION,
    compat_fingerprint: str | None = None,
    derived_from: str | None = None,
    asset_roles: Mapping[str, str] | None = None,
    asset_stages: Mapping[str, str] | None = None,
    asset_variants: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """基于本地资产列表构建 ModelBundle 清单字典。

    Args:
        model: 注册模型名。
        root_dir: 模型根目录。
        asset_paths: 需要纳入清单的文件路径序列。
        sources: 资产来源列表，默认 `["local"]`。
        adapter: 适配器/家族类名，默认使用模型名。
        schema_version: 清单版本号，默认 v2。
        compat_fingerprint: 可选底座架构兼容性指纹（供 LoRA VoiceBundle 校验）。
        derived_from: 若为 L3 静态融合模型，记录源底座标识。
        asset_roles: 相对路径到资产角色（`runtime_required`/`offline_only`/`optional_cuda` 等）的映射。
        asset_stages: 相对路径到逻辑 stage 名（如 `backbone`/`depth`）的映射。
        asset_variants: 相对路径到变体名（如 `default`/`cuda_bf16`）的映射。

    Returns:
        返回按路径排序的清单字典。
    """
    root = Path(root_dir).expanduser().resolve()
    roles_map = dict(asset_roles or {})
    stages_map = dict(asset_stages or {})
    variants_map = dict(asset_variants or {})

    assets: list[dict[str, Any]] = []
    for raw_asset in asset_paths:
        path = Path(raw_asset).expanduser().resolve()
        if not path.is_relative_to(root):
            raise ModelBundleError(f"资产文件不在模型根目录内：{path}")
        rel_path = normalize_safe_relative_path(path.relative_to(root).as_posix())
        entry: dict[str, Any] = {
            "path": rel_path,
            "sha256": sha256_file(path),
        }
        if schema_version >= 2:
            entry["size"] = path.stat().st_size
            role = roles_map.get(rel_path)
            if role is None:
                if rel_path in KNOWN_OFFLINE_RELATIVE_PATHS:
                    role = "offline_only"
                elif rel_path in NON_RUNTIME_MANIFEST_ASSET_NAMES or not rel_path.startswith("ckpt/"):
                    role = "license"
                else:
                    role = "runtime_required"
            if role not in ALL_ASSET_ROLES:
                raise ModelBundleError(f"不支持的资产角色：{role!r}")
            entry["role"] = role
            if rel_path in stages_map:
                entry["stage"] = stages_map[rel_path]
            if rel_path in variants_map:
                entry["variant"] = variants_map[rel_path]
        assets.append(entry)

    manifest: dict[str, Any] = {
        "model": model,
        "sources": sources or ["local"],
        "adapter": adapter or model,
        "assets": sorted(assets, key=lambda item: item["path"]),
    }
    if schema_version >= 2:
        manifest["schema_version"] = int(schema_version)
        if compat_fingerprint is not None:
            manifest["compat_fingerprint"] = str(compat_fingerprint)
        if derived_from is not None:
            manifest["derived_from"] = str(derived_from)
    return manifest


def write_local_manifest(
    model: str,
    root_dir: str | Path,
    asset_paths: Sequence[str | Path],
    sources: list[str] | None = None,
    adapter: str | None = None,
    *,
    schema_version: int = MODEL_BUNDLE_SCHEMA_VERSION,
    compat_fingerprint: str | None = None,
    derived_from: str | None = None,
    asset_roles: Mapping[str, str] | None = None,
    asset_stages: Mapping[str, str] | None = None,
    asset_variants: Mapping[str, str] | None = None,
) -> Path:
    """生成并原子写入本地 `manifest.json`。

    Args:
        model: 注册模型名。
        root_dir: 模型根目录。
        asset_paths: 资产文件列表。
        sources: 来源列表。
        adapter: 适配器/家族名。
        schema_version: 清单版本号。
        compat_fingerprint: 可选底座兼容性指纹。
        derived_from: 可选源底座标识。
        asset_roles: 可选资产角色映射。
        asset_stages: 可选资产 stage 映射。
        asset_variants: 可选资产变体映射。

    Returns:
        返回写入后的 `manifest.json` 路径。
    """
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest = build_local_manifest(
        model=model,
        root_dir=root,
        asset_paths=asset_paths,
        sources=sources,
        adapter=adapter,
        schema_version=schema_version,
        compat_fingerprint=compat_fingerprint,
        derived_from=derived_from,
        asset_roles=asset_roles,
        asset_stages=asset_stages,
        asset_variants=asset_variants,
    )
    target = manifest_path_for(root)
    tmp_path = target.with_name(f".{target.name}.{uuid4().hex}.tmp")
    try:
        tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return target


def build_parser() -> argparse.ArgumentParser:
    """构建 `streamvox-model-manifest` 命令行参数解析器。

    Returns:
        返回配置好的 `ArgumentParser`。
    """
    parser = argparse.ArgumentParser(description="生成 StreamVox 本地模型清单（manifest.json）。")
    parser.add_argument("--model", required=True, help="注册模型名。")
    parser.add_argument("--root-dir", required=True, help="模型根目录。")
    parser.add_argument("--asset", action="append", required=True, help="运行期必需资产路径，可重复指定。")
    parser.add_argument("--offline-asset", action="append", default=[], help="非运行期离线资产路径（标为 offline_only）。")
    parser.add_argument("--source", action="append", help="清单来源标签，默认 local。")
    parser.add_argument("--adapter", help="适配器或家族名称。")
    parser.add_argument("--compat-fingerprint", help="底座架构兼容性指纹。")
    parser.add_argument("--derived-from", help="L3 静态融合模型的源底座标识。")
    parser.add_argument("--schema-version", type=int, default=MODEL_BUNDLE_SCHEMA_VERSION, help="清单 schema 版本（1 或 2）。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：生成本地 `manifest.json` 文件。

    Args:
        argv: 可选参数列表，省略时读取 `sys.argv[1:]`。

    Returns:
        成功时返回退出码 0。
    """
    args = build_parser().parse_args(argv)
    root = Path(args.root_dir).expanduser().resolve()
    all_assets = list(args.asset) + list(args.offline_asset)
    roles: dict[str, str] = {}
    for offline_path in args.offline_asset:
        rel = normalize_safe_relative_path(Path(offline_path).expanduser().resolve().relative_to(root).as_posix())
        roles[rel] = "offline_only"

    path = write_local_manifest(
        model=args.model,
        root_dir=root,
        asset_paths=all_assets,
        sources=args.source,
        adapter=args.adapter,
        schema_version=args.schema_version,
        compat_fingerprint=args.compat_fingerprint,
        derived_from=args.derived_from,
        asset_roles=roles,
    )
    print(f"wrote {path}")
    return 0


def apple_components(bundle: BundleValidationResult, root: Path, *names: str, enabled: bool) -> dict[str, Path]:
    """只解析本次验证清单显式登记的原生组件，禁止混装和跨平台误读。"""
    declared = set(bundle.asset_paths)
    components = {name: root / f"{name}.mlx.json" for name in names}
    if not any(path in declared for path in components.values()):
        return {}
    if not enabled:
        raise ModelBundleError("此模型为 Apple Silicon 专用包，请使用默认的 Metal 模式或选择通用模型目录。")
    for name, path in components.items():
        if path not in declared or path.is_symlink() or path.stat().st_size > 16 << 20:
            raise ModelBundleError(f"原生检查点缺少组件 {name}")
        header = json.loads(path.read_bytes())
        if header.get("format") != "streamvox.apple.1" or header.get("component") != name:
            raise ModelBundleError(f"原生组件版本不符 {name}")
        pieces = header.get("shards")
        if not isinstance(pieces, list) or not 1 <= len(pieces) <= 1024:
            raise ModelBundleError(f"无效的原生分片索引 {name}")
        for idx, row in enumerate(pieces):
            filename = f"{name}-{idx:04}.safetensors"
            if row.get("file") != filename or root / filename not in declared:
                raise ModelBundleError(f"未列入模型清单的分片 {filename}")
    return components


if __name__ == "__main__":
    raise SystemExit(main())
