"""模型资产下载、完整性校验与原子发布流水线。"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any, Sequence
from uuid import uuid4

from ..variants import canonical_model_id, family_id, manifest_id
from .manifests import DEFAULT_MODELSCOPE_REPOS
from .model_bundle import (
    OPTIONAL_RUNTIME_ASSET_ROLES,
    extract_asset_role,
    is_runtime_manifest_asset,
    load_local_manifest,
    normalize_safe_relative_path,
    sha256_file,
    write_local_manifest,
)


@dataclass(slots=True)
class DownloadResult:
    """模型下载并原子发布后的结果摘要。"""

    model: str
    target_dir: Path
    downloaded_files: list[Path]


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    """描述一次模型下载任务的当前阶段与字节/文件进度。"""

    model: str
    phase: str
    completed_bytes: int
    total_bytes: int | None
    current_file: str | None = None
    files_completed: int = 0
    files_total: int | None = None

    @property
    def fraction(self) -> float | None:
        """返回 0.0 到 1.0 之间的进度比例；总字节数未知时返回 None。"""
        if self.total_bytes is None or self.total_bytes <= 0:
            return None
        return min(1.0, max(0.0, self.completed_bytes / self.total_bytes))


class DownloadCancelled(RuntimeError):
    """用户在安全检查点取消模型下载时抛出。"""


ProgressCallback = Callable[[DownloadProgress], None]


def download_model(
    model: str,
    source: str = "modelscope",
    target: str | Path = "./ckpts",
    *,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Any | None = None,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
    expected_manifest_sha256: str | None = None,
    variant: str = "auto",
    local_snapshot: str | Path | None = None,
    include_reference_encoder: bool = False,
    include_presets: bool = False,
) -> DownloadResult:
    """下载 StreamVox 模型 bundle，全量校验后原子发布至目标目录。

    Args:
        model: 注册模型名。
        source: 下载源标识，当前仅支持 `modelscope`。
        target: 模型保存根目录，最终落盘路径为 `<target>/<安装 ID>`。实时版单独存放。
        progress_callback: 可选阶段进度回调。
        cancel_event: 可选线程事件，置位后在安全边界取消并保留下载缓存。
        cache_dir: 可选持久下载缓存目录，省略时为 `<target>/.streamvox-download-cache`。
        revision: 固定版本下载使用的完整 40 位 Git 提交哈希。
        expected_manifest_sha256: 固定版本下载使用的预期远端清单 64 位 SHA256。
        variant: auto 按设备选择，original 明确使用原版，apple 固定 Mac 检查点，realtime 单独安装特化版，universal 恢复通用包。
        local_snapshot: 已预下载的 Apple 模型或原始 ZONOS3 / Ming 模型目录，仅安装 SDK 固定的文件。
        include_reference_encoder: 为 ZONOS3 预取原声参考编码器，约 5.20 GiB。
        include_presets: 为 ZONOS3 预取全部预设声纹和参考码，不下载原始录音。

    Returns:
        返回 `DownloadResult`，包含发布后的目录与运行资产路径列表。

    Raises:
        ValueError: 下载源不支持、模型无映射、固定版本参数不成对或清单校验失败。
        DownloadCancelled: 下载在安全边界被取消。
    """
    if source != "modelscope":
        raise ValueError(f"unsupported download source: {source}")
    if (revision is None) != (expected_manifest_sha256 is None):
        raise ValueError("固定版本下载必须同时提供 revision 和 expected_manifest_sha256")

    from .apple import choose
    from . import upstream

    model = canonical_model_id(model)
    if not isinstance(include_reference_encoder, bool) or not isinstance(include_presets, bool):
        raise TypeError("可选下载开关必须是布尔值")
    if (include_presets or include_reference_encoder) and model != "zonos3-mini-gguf":
        raise ValueError("原声参考编码器和预设下载仅适用于 ZONOS3")
    if model in upstream.FILES:
        if variant not in {"auto", "original", "universal"}:
            raise ValueError(f"模型 {model} 不支持版本 {variant}")
        pin = upstream.checkpoint(model)
        if revision is not None and (revision, expected_manifest_sha256) != (pin["revision"], pin["manifest_sha256"]):
            raise ValueError("指定版本与 SDK 固定的上游文件不匹配")
    else:
        pin = choose(model, variant, revision, expected_manifest_sha256)
    if variant == "realtime":
        # All cache, lock, repair and publish paths use the variant ID, never the family alias.
        from ..variants import select_id

        model = select_id(model, variant)
        if not pin or pin["model_id"] != model:
            raise ValueError("实时版与指定的固定检查点不匹配")
    if not pin and family_id(model) != model:
        raise ValueError("未找到兼容此版本的 Apple 检查点，请核对设备、版本及 Metal 支持")
    if local_snapshot is not None and not pin:
        raise ValueError("离线安装仅支持 SDK 已登记的 Apple 检查点")
    repo_id = DEFAULT_MODELSCOPE_REPOS.get(model)
    if pin:
        repo_id = pin["repository"]
        revision = pin["revision"]
        expected_manifest_sha256 = pin["manifest_sha256"]
    if repo_id is None:
        raise ValueError(f"no default modelscope repo configured for model: {model}")
    target_root = Path(target).expanduser().resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    from contextlib import nullcontext
    from .apple_install import installation

    target_dir = target_root / model
    if pin and target_dir.is_symlink():
        raise ValueError("不支持将固定版本模型安装到符号链接")
    _check_cancelled(cancel_event)
    download_cache_root = (
        Path(cache_dir).expanduser().resolve()
        if cache_dir is not None
        else target_root / ".streamvox-download-cache"
    )
    download_cache_dir = download_cache_root / modelscope_safe_name(model)
    if pin and (download_cache_root.is_symlink() or download_cache_dir.is_symlink()):
        raise ValueError("模型缓存目录不能是符号链接")
    download_cache_dir.mkdir(parents=True, exist_ok=True)

    lock = installation(download_cache_dir, lambda: _check_cancelled(cancel_event)) if pin else nullcontext()
    extras = include_reference_encoder or include_presets

    def base_progress(event):
        if not extras or event.phase != "complete":
            _emit_progress(progress_callback, event)

    with lock:
        result = _install(
            model=model, target_dir=target_dir, pin=pin, download_cache_dir=download_cache_dir, repo_id=repo_id,
            progress_callback=base_progress if extras else progress_callback, cancel_event=cancel_event,
            revision=revision, expected_manifest_sha256=expected_manifest_sha256, local_snapshot=local_snapshot,
        )
        if extras:
            from .zonos3 import ENCODERS, FILES, ensure

            names = list(ENCODERS) if include_reference_encoder else []
            if include_presets:
                names.extend(n for n in FILES if n not in ENCODERS)

            def report(done, total, name, files, count):
                _emit_progress(
                    progress_callback, DownloadProgress(model, "optional", done, total, name, files, count)
                )

            result.downloaded_files.extend(
                ensure(
                    result.target_dir / "ckpt", names, local_snapshot=local_snapshot,
                    check=lambda: _check_cancelled(cancel_event), report=report,
                )
            )
            total = pin["size_bytes"] + sum(FILES[name][0] for name in names)
            _emit_progress(progress_callback, DownloadProgress(model, "complete", total, total))
        return result


def _install(*, model, target_dir, pin, download_cache_dir, repo_id, progress_callback,
             cancel_event, revision, expected_manifest_sha256, local_snapshot):
    target_root = target_dir.parent
    _check_cancelled(cancel_event)
    check = (lambda: _check_cancelled(cancel_event)) if cancel_event is not None else None
    if pin and _installed(target_dir, pin, check_cancelled=check):
        _emit_progress(progress_callback, DownloadProgress(
            model=model, phase="complete", completed_bytes=pin["size_bytes"], total_bytes=pin["size_bytes"],
        ))
        recorded = load_local_manifest(target_dir)
        return DownloadResult(model=model, target_dir=target_dir, downloaded_files=[
            target_dir / item["path"] for item in recorded["assets"] if is_runtime_manifest_asset(item)
        ])

    _check_cancelled(cancel_event)
    _emit_progress(
        progress_callback,
        DownloadProgress(model=model, phase="download", completed_bytes=0, total_bytes=None),
    )

    sdk_manifest = pin.get("manifest") if pin else None
    if local_snapshot is not None:
        downloaded_root = Path(local_snapshot).expanduser()
        if downloaded_root.is_symlink() or not downloaded_root.is_dir():
            raise ValueError("离线模型目录无效")
        if sdk_manifest is not None and (downloaded_root / "ckpt").is_dir():
            sdk_manifest = None  # 也允许迁移已安装的 ModelBundle。
        if sdk_manifest is None and not _installed(downloaded_root, pin, check_cancelled=check):
            raise ValueError("离线模型与 SDK 固定清单不匹配")
    elif revision is not None:
        from .pinned_download import download_pinned_snapshot

        def _report(completed: int, total: int, current: str, count: int, all_files: int) -> None:
            _emit_progress(
                progress_callback,
                DownloadProgress(
                    model=model,
                    phase="download",
                    completed_bytes=completed,
                    total_bytes=total,
                    current_file=current,
                    files_completed=count,
                    files_total=all_files,
                ),
            )

        assert expected_manifest_sha256 is not None
        if sdk_manifest is not None:
            from .upstream import download_snapshot
            downloaded_root = download_snapshot(
                pin, download_cache_dir, target_dir, lambda: _check_cancelled(cancel_event), _report,
            )
        else:
            downloaded_root = download_pinned_snapshot(
                repository=repo_id,
                revision=revision,
                expected_manifest_sha256=expected_manifest_sha256,
                cache_dir=download_cache_dir,
                report=_report,
                check_cancelled=lambda: _check_cancelled(cancel_event),
                **({"previous_dir": target_dir, "pinned_files": pin["files"]} if pin else {}),
            )
    else:
        snapshot_download = _resolve_modelscope_snapshot_download()
        downloaded_root = Path(snapshot_download(repo_id=repo_id, cache_dir=str(download_cache_dir))).resolve()

    _check_cancelled(cancel_event)
    # 校验全部通过前仅写入隐藏暂存目录，保证已有正式目录不被破坏。
    publish_dir = target_root / f".{modelscope_safe_name(model)}.publish-{uuid4().hex}"
    try:
        _copy_downloaded_repo(
            downloaded_root=downloaded_root,
            sdk_manifest=sdk_manifest,
            link_files=bool(pin) and local_snapshot is None,
            pinned_files=pin["files"] if pin else None,
            target_dir=publish_dir,
            model=model,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        manifest = load_manifest(model_dir=publish_dir, model=model, source="modelscope")
        downloaded_files = _resolve_manifest_assets(
            target_dir=publish_dir,
            manifest=manifest,
            model=model,
            parallel=bool(pin),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        if revision is None:
            asset_roles: dict[str, str] = {}
            asset_stages: dict[str, str] = {}
            asset_variants: dict[str, str] = {}
            for entry in manifest.get("assets", []):
                if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                    continue
                rel = normalize_safe_relative_path(entry["path"])
                role = extract_asset_role(entry)
                if role is not None:
                    asset_roles[rel] = role
                if isinstance(entry.get("stage"), str) and entry["stage"].strip():
                    asset_stages[rel] = entry["stage"].strip()
                if isinstance(entry.get("variant"), str) and entry["variant"].strip():
                    asset_variants[rel] = entry["variant"].strip()
            write_local_manifest(
                model=model,
                root_dir=publish_dir,
                asset_paths=downloaded_files,
                sources=_merge_manifest_sources(manifest=manifest, source="modelscope"),
                adapter=manifest.get("adapter", model),
                schema_version=int(manifest.get("schema_version", 2)),
                compat_fingerprint=manifest.get("compat_fingerprint"),
                derived_from=manifest.get("derived_from"),
                asset_roles=asset_roles or None,
                asset_stages=asset_stages or None,
                asset_variants=asset_variants or None,
            )
        _check_cancelled(cancel_event)
        _emit_progress(
            progress_callback,
            DownloadProgress(model=model, phase="publish", completed_bytes=1, total_bytes=1),
        )
        if pin and not _installed(publish_dir, pin, recheck=False, check_cancelled=check):
            raise ValueError("模型包含缺失或未匹配的固定文件")
        swapped = False
        if pin:
            from .apple_install import preserve_local_files, swap_directories

            preserve_local_files(target_dir, publish_dir, lambda: _check_cancelled(cancel_event))
            _check_cancelled(cancel_event)
            swapped = swap_directories(publish_dir, target_dir)
        if not swapped:
            _atomic_publish(source_dir=publish_dir, target_dir=target_dir)
        if pin and local_snapshot is None:
            # 只有发布完成后才回收可续传的专用快照。其它版本的缓存不受影响。
            expected = download_cache_dir / revision / expected_manifest_sha256
            if downloaded_root == expected and not expected.is_symlink():
                shutil.rmtree(expected, ignore_errors=True)
        _emit_progress(
            progress_callback,
            DownloadProgress(model=model, phase="complete", completed_bytes=1, total_bytes=1),
        )
        published_files = [target_dir / path.relative_to(publish_dir) for path in downloaded_files]
        return DownloadResult(model=model, target_dir=target_dir, downloaded_files=published_files)
    finally:
        if publish_dir.exists():
            shutil.rmtree(publish_dir, ignore_errors=True)


def _installed(directory: Path, pin: dict, *, recheck: bool = True,
               check_cancelled: Callable[[], None] | None = None) -> bool:
    """对固定版本核对文件和清单。已完成发布前全量校验时不再次遍历数 GB 权重。"""
    manifest = directory / "manifest.json"
    if (not manifest.is_file() or directory.is_symlink() or manifest.is_symlink()
            or sha256_file(manifest) != pin["manifest_sha256"]):
        return False
    from .verified_files import file_digests
    files = []
    for item in pin["files"]:
        path = directory / normalize_safe_relative_path(item["path"])
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(directory.resolve())
                or path.stat().st_size != item["size_bytes"]):
            return False
        files.append(path)
    verified = file_digests(files, use_cached=not recheck, check_cancelled=check_cancelled)
    return verified == [item["sha256"] for item in pin["files"]]


def load_manifest(model_dir: str | Path, model: str, source: str) -> dict[str, Any]:
    """加载并校验待发布目录中的模型清单。

    Args:
        model_dir: 待校验目录。
        model: 期望模型名。
        source: 当前下载来源标识。

    Returns:
        返回校验通过的清单字典。
    """
    manifest = load_local_manifest(model_dir)
    if manifest_id(manifest) != model:
        raise ValueError("manifest model mismatch")
    if not _manifest_supports_source(manifest=manifest, source=source):
        raise ValueError(f"manifest does not support source: {source}")
    for asset in manifest.get("assets", []):
        raw_path = asset.get("path")
        digest = asset.get("sha256")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise ValueError("manifest asset is missing a valid path")
        normalize_safe_relative_path(raw_path)
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"manifest asset {raw_path!r} is missing a valid sha256")
    return manifest


def _manifest_supports_source(*, manifest: dict[str, Any], source: str) -> bool:
    """判断远端清单声明的来源集合是否兼容当前下载通道。"""
    manifest_sources = {
        item for item in manifest.get("sources", []) if isinstance(item, str) and item.strip()
    }
    if source in manifest_sources:
        return True
    # 远端仓库清单常仅声明 local 表示可作本地目录加载，ModelScope 搬运链路可接受。
    return source == "modelscope" and "local" in manifest_sources


def _merge_manifest_sources(*, manifest: dict[str, Any], source: str) -> list[str]:
    """合并远端来源与本次实际下载来源。"""
    sources = {
        item for item in manifest.get("sources", []) if isinstance(item, str) and item.strip()
    }
    sources.add(source)
    sources.add("local")
    return sorted(sources)


def _verify_sha256(path: Path, expected_sha256: str) -> None:
    """分块校验单个资产文件的 SHA256 摘要。"""
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"sha256 mismatch for {path.name}")


def _resolve_modelscope_snapshot_download() -> Any:
    """懒加载 ModelScope SDK 快照下载入口，兼容不同版本导入路径。"""
    try:
        from modelscope import snapshot_download
    except (ImportError, ModuleNotFoundError):
        try:
            from modelscope.hub.snapshot_download import snapshot_download
        except Exception as exc:
            raise ImportError("modelscope SDK is required for automatic modelscope downloads") from exc
    return snapshot_download


def _copy_downloaded_repo(
    *,
    downloaded_root: Path,
    sdk_manifest: bytes | None = None,
    link_files: bool = False,
    pinned_files: list[dict] | None = None,
    target_dir: Path,
    model: str,
    progress_callback: ProgressCallback | None,
    cancel_event: Any | None,
) -> None:
    """将已下载快照完整复制到隐藏暂存目录并上报复制进度。"""
    target_dir.mkdir(parents=True, exist_ok=True)
    if pinned_files is not None:
        paths = [normalize_safe_relative_path(row["path"]) for row in pinned_files]
        if sdk_manifest is not None:
            (target_dir / "manifest.json").write_bytes(sdk_manifest)
            paths = [path.removeprefix("ckpt/") for path in paths]
        else:
            paths.append("manifest.json")
        source_files = [downloaded_root / path for path in sorted(paths)]
        for path in source_files:
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(downloaded_root.resolve()):
                raise ValueError(f"缺失模型文件或路径越界：{path.name}")
    else:
        source_files = [path for path in sorted(downloaded_root.rglob("*")) if path.is_file()]
    total_bytes = sum(path.stat().st_size for path in source_files)
    completed_bytes = 0
    for index, source_path in enumerate(source_files, start=1):
        _check_cancelled(cancel_event)
        relative_path = source_path.relative_to(downloaded_root)
        if sdk_manifest is not None and relative_path.name != "LICENSE":
            relative_path = Path("ckpt") / relative_path
        destination = target_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if pinned_files is not None:
            if source_path.is_symlink() or not source_path.resolve().is_relative_to(downloaded_root.resolve()):
                raise ValueError("下载缓存包含越界链接")
        if link_files:
            try:
                os.link(source_path, destination)
            except OSError:
                shutil.copy2(source_path, destination)
        elif pinned_files is not None:
            from .apple_install import _private_copy

            _private_copy(source_path, destination)
        else:
            shutil.copy2(source_path, destination)
        completed_bytes += source_path.stat().st_size
        _emit_progress(
            progress_callback,
            DownloadProgress(
                model=model,
                phase="copy",
                completed_bytes=completed_bytes,
                total_bytes=total_bytes,
                current_file=relative_path.as_posix(),
                files_completed=index,
                files_total=len(source_files),
            ),
        )


def _resolve_manifest_assets(
    *,
    target_dir: Path,
    manifest: dict[str, Any],
    model: str | None = None,
    parallel: bool = False,
    progress_callback: ProgressCallback | None = None,
    cancel_event: Any | None = None,
) -> list[Path]:
    """逐项核对清单中的运行期资产存在性与 SHA256。"""
    root = target_dir.resolve()
    runtime_assets = [asset for asset in manifest.get("assets", []) if is_runtime_manifest_asset(asset)]
    resolved_entries: list[tuple[str, Path, str]] = []
    for asset in runtime_assets:
        rel_path = normalize_safe_relative_path(asset["path"])
        local_path = (root / rel_path).resolve()
        if not local_path.is_relative_to(root):
            raise ValueError(f"manifest asset escapes target directory: {rel_path}")
        if not local_path.is_file():
            # 与 ModelBundle v2 启动校验保持一致：可选优化变体尚未发布时允许跳过。
            if extract_asset_role(asset) in OPTIONAL_RUNTIME_ASSET_ROLES:
                continue
            raise FileNotFoundError(f"missing manifest asset after modelscope download: {local_path}")
        resolved_entries.append((rel_path, local_path, asset["sha256"]))

    total_bytes = sum(local_path.stat().st_size for _rel, local_path, _sha in resolved_entries)
    completed_bytes = 0
    assets: list[Path] = []
    digests = None
    if parallel:
        from .verified_files import file_digests

        digests = file_digests(
            [path for _, path, _ in resolved_entries],
            check_cancelled=(lambda: _check_cancelled(cancel_event)) if cancel_event is not None else None,
        )
    for rel_path, local_path, expected_sha in resolved_entries:
        _check_cancelled(cancel_event)
        if digests is None:
            _verify_sha256(local_path, expected_sha)
        elif digests[len(assets)] != expected_sha:
            raise ValueError(f"sha256 mismatch for {local_path.name}")
        assets.append(local_path)
        completed_bytes += local_path.stat().st_size
        if model is not None:
            _emit_progress(
                progress_callback,
                DownloadProgress(
                    model=model,
                    phase="verify",
                    completed_bytes=completed_bytes,
                    total_bytes=total_bytes,
                    current_file=rel_path,
                    files_completed=len(assets),
                    files_total=len(resolved_entries),
                ),
            )
    return assets


def _check_cancelled(cancel_event: Any | None) -> None:
    """在安全边界检查取消状态，避免留下损坏的正式目录。"""
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelled("model download cancelled")


def _emit_progress(callback: ProgressCallback | None, progress: DownloadProgress) -> None:
    """将进度事件安全分发给调用方回调。"""
    if callback is not None:
        callback(progress)


def _atomic_publish(*, source_dir: Path, target_dir: Path) -> None:
    """将隐藏暂存目录原子切换为正式目录，异常时尽量恢复旧版本。"""
    backup_dir = target_dir.with_name(f".{target_dir.name}.previous-{uuid4().hex}")
    moved_existing = False
    try:
        if target_dir.exists():
            os.replace(target_dir, backup_dir)
            moved_existing = True
        os.replace(source_dir, target_dir)
    except Exception:
        if moved_existing and not target_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def modelscope_safe_name(model: str) -> str:
    """将模型名转换为安全的目录片段。"""
    return model.replace("/", "_")


def build_parser() -> argparse.ArgumentParser:
    """构建模型下载命令行解析器。"""
    parser = argparse.ArgumentParser(description="下载 StreamVox 模型资产。")
    parser.add_argument("--model", required=True)
    parser.add_argument("--source", default="modelscope")
    parser.add_argument("--target", default="./ckpts")
    parser.add_argument("--revision")
    parser.add_argument("--local-snapshot", type=Path, help="从本地的固定版本原始仓库或模型目录离线安装。")
    parser.add_argument(
        "--variant", choices=("auto", "original", "apple", "realtime", "universal"), default="auto",
        help="auto 按设备选择，original 选择原版，realtime 单独安装 Breeze 的 Apple Silicon 实时版。"
             "apple 和 universal 分别指定 Apple 原生包和通用包。",
    )
    parser.add_argument("--include-reference-encoder", action="store_true", help="预取 ZONOS3 原声参考编码器（约 5.20 GiB）。")
    parser.add_argument("--include-presets", action="store_true", help="预取 ZONOS3 的 27 个预设音色。")
    parser.add_argument("--expected-manifest-sha256")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行下载入口。"""
    args = build_parser().parse_args(argv)
    result = download_model(
        model=args.model,
        source=args.source,
        target=args.target,
        local_snapshot=args.local_snapshot,
        include_reference_encoder=args.include_reference_encoder,
        include_presets=args.include_presets,
        revision=args.revision,
        variant=args.variant,
        expected_manifest_sha256=args.expected_manifest_sha256,
    )
    print(f"downloaded {len(result.downloaded_files)} files into {result.target_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
