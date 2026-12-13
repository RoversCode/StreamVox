"""标准化自定义音色包（VoiceBundle v2）：统一承载 L1 克隆、L2 多阶段 LoRA 与混合音色资产。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any, Literal, Mapping, Sequence
from uuid import uuid4

import numpy as np
import soundfile as sf

from .model_bundle import normalize_safe_relative_path, sha256_file
from .safetensors_io import load_safetensors, save_safetensors

VOICE_MANIFEST_FILENAME = "voice_manifest.json"
VOICE_BUNDLE_SCHEMA_VERSION = 2

VoiceKind = Literal["prompt", "lora", "hybrid"]
AdapterFormat = Literal["gguf_lora", "onnx_adapter", "onnx_fixed_slot", "soft_embedding"]

VALID_VOICE_KINDS: frozenset[str] = frozenset({"prompt", "lora", "hybrid"})
VALID_ADAPTER_FORMATS: frozenset[str] = frozenset({
    "gguf_lora",
    "onnx_adapter",
    "onnx_fixed_slot",
    "soft_embedding",
})


class VoiceBundleError(Exception):
    """音色包格式损坏、底座不兼容、路径越界或摘要校验失败时抛出。"""


@dataclass(frozen=True, slots=True)
class MountedAdapter:
    """单个挂载到逻辑 Stage 的已解析 LoRA/适配器资产。"""

    adapter_id: str
    stage_id: str
    format: AdapterFormat
    path: Path
    sha256: str
    scale: float = 1.0


def compute_adapter_fingerprint(mounts: Sequence[MountedAdapter]) -> str:
    """确定性计算当前激活适配器组合指纹，用于 KV Cache 跨音色防污染隔离。

    自动忽略四舍五入后缩放为 0 的无效挂载（含 `0.0` 与 `-0.0`），确保与运行时跳过零权重 LoRA 的行为完全一致。

    Args:
        mounts: 当前处于激活状态的适配器挂载序列。

    Returns:
        无有效非零适配器时固定返回 `"base"`；否则返回排序归一化后的 64 位 SHA256。
    """
    if not mounts:
        return "base"
    canonical = sorted(
        (mount.stage_id, mount.sha256, f"{round(float(mount.scale), 4):.4f}")
        for mount in mounts
        if round(float(mount.scale), 4) != 0.0
    )
    if not canonical:
        return "base"
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class VoiceReference:
    """公开查询用的单条参考音频冷资产（与流式推理热路径物理隔离）。"""

    audio: np.ndarray
    audio_sha256: str
    index: int = 0
    prompt_text: str | None = None


@dataclass(frozen=True, slots=True)
class AdapterMount:
    """面向用户公开 API 的多 LoRA 挂载与叠加声明。"""

    voice_id: str | Path
    scale: float = 1.0
    stages: tuple[str, ...] | None = None


@dataclass(slots=True)
class VoiceProfile:
    """StreamVox 一等公民音色资产对象，统一表达 L1、L2 与 L2+L1 混合音色。"""

    voice_id: str
    model: str
    kind: VoiceKind
    sample_rate: int
    bundle_dir: Path | None = None
    prompt_arrays: dict[str, np.ndarray] = field(default_factory=dict)
    prompt_meta: dict[str, Any] = field(default_factory=dict)
    adapters: tuple[MountedAdapter, ...] = ()
    trigger_slot: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    references: tuple[VoiceReference, ...] = ()
    base_compat_fingerprint: str = ""
    default_scale: float = 1.0

    def without_references(self) -> "VoiceProfile":
        """返回剥离冷参考音频波形后的热路径副本，避免内存缓存长期驻留原始 WAV。"""
        return VoiceProfile(
            voice_id=self.voice_id,
            model=self.model,
            kind=self.kind,
            sample_rate=self.sample_rate,
            bundle_dir=self.bundle_dir,
            prompt_arrays=dict(self.prompt_arrays),
            prompt_meta=dict(self.prompt_meta),
            adapters=self.adapters,
            trigger_slot=self.trigger_slot,
            metadata=dict(self.metadata),
            references=(),
            base_compat_fingerprint=self.base_compat_fingerprint,
            default_scale=self.default_scale,
        )


def voice_manifest_path_for(bundle_dir: str | Path) -> Path:
    """返回音色包根目录下的 `voice_manifest.json` 路径。"""
    return Path(bundle_dir) / VOICE_MANIFEST_FILENAME


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _is_valid_sha256(value: object) -> bool:
    """判断给定值是否为标准 64 位小写十六进制 SHA256 字符串。"""
    return isinstance(value, str) and bool(_SHA256_PATTERN.match(value))


def _verify_optional_sha256(path: Path, raw_sha: object, *, label: str) -> None:
    """校验可选摘要字段：仅当字段为 None 时跳过，非 None 必须为合法 64 位 hex 且与文件内容一致。"""
    if raw_sha is None:
        return
    if not _is_valid_sha256(raw_sha):
        raise VoiceBundleError(f"{label} 摘要格式非法：{raw_sha!r}")
    if sha256_file(path) != raw_sha:
        raise VoiceBundleError(f"{label} SHA256 校验失败")


def validate_voice_id(voice_id: str) -> str:
    """校验音色标识，统一供 VoiceBundle 与 VoiceStore 共用。

    Args:
        voice_id: 待校验的音色标识。

    Returns:
        返回去除首尾空白后的安全音色标识。

    Raises:
        TypeError: `voice_id` 不是字符串。
        VoiceBundleError: `voice_id` 为空串或包含路径穿越/非法字符。
    """
    if not isinstance(voice_id, str):
        raise TypeError("voice_id 必须是字符串")
    cleaned = voice_id.strip()
    if not cleaned:
        raise VoiceBundleError("voice_id 不能为空字符串")
    if any(token in cleaned for token in ("/", "\\", ":", "\x00")) or ".." in cleaned or cleaned in {".", ".."}:
        raise VoiceBundleError(f"voice_id 包含非法路径字符：{voice_id!r}")
    return cleaned


def _resolve_bundle_subpath(root: Path, raw_rel_path: str) -> tuple[str, Path]:
    """将清单内相对路径安全解析为位于 bundle 根目录内的绝对路径。"""
    try:
        rel = normalize_safe_relative_path(raw_rel_path)
    except Exception as exc:
        raise VoiceBundleError(f"音色包清单路径非法：{raw_rel_path!r}") from exc
    resolved = (root / rel).resolve()
    if not resolved.is_relative_to(root):
        raise VoiceBundleError(f"音色包路径越界：{raw_rel_path!r}")
    return rel, resolved


def _validate_profile_before_save(profile: VoiceProfile) -> None:
    """保存音色包前执行完整性与类型契约校验。"""
    validate_voice_id(profile.voice_id)
    if not isinstance(profile.model, str) or not profile.model.strip():
        raise VoiceBundleError("profile.model 必须是非空字符串")
    if profile.kind not in VALID_VOICE_KINDS:
        raise VoiceBundleError(f"不支持的音色类型：{profile.kind!r}")
    if not isinstance(profile.sample_rate, int) or isinstance(profile.sample_rate, bool) or profile.sample_rate <= 0:
        raise VoiceBundleError("profile.sample_rate 必须是正整数")
    if isinstance(profile.default_scale, bool) or not isinstance(profile.default_scale, (int, float)) or not math.isfinite(profile.default_scale):
        raise VoiceBundleError("profile.default_scale 必须是有限实数")

    has_prompt = bool(profile.prompt_arrays or profile.prompt_meta)
    has_adapters = bool(profile.adapters)
    if profile.kind == "lora" and not has_adapters:
        raise VoiceBundleError("kind='lora' 的音色包至少需要一个适配器文件")
    if profile.kind == "prompt" and has_adapters:
        raise VoiceBundleError("kind='prompt' 的纯参考音色包不能携带 LoRA 适配器，请改用 kind='hybrid'")
    if profile.kind == "prompt" and not (has_prompt or profile.references):
        raise VoiceBundleError("kind='prompt' 的音色包缺少提示特征与参考资料")
    if profile.kind == "hybrid" and (not has_adapters or not has_prompt):
        raise VoiceBundleError("kind='hybrid' 的混合音色包必须同时包含适配器与提示特征")

    for adapter in profile.adapters:
        if adapter.format not in VALID_ADAPTER_FORMATS:
            raise VoiceBundleError(f"不支持的适配器格式：{adapter.format!r}")
        if not adapter.stage_id.strip():
            raise VoiceBundleError("适配器 stage_id 不能为空")
        if not Path(adapter.path).is_file():
            raise VoiceBundleError(f"适配器文件不存在：{adapter.path}")
        if not math.isfinite(adapter.scale):
            raise VoiceBundleError(f"适配器 {adapter.stage_id!r} 的 scale 必须是有限实数")


def _atomic_replace_directory(*, staging_dir: Path, target_dir: Path, overwrite: bool) -> None:
    """将隐藏暂存音色目录原子切换至目标位置，失败时恢复原有目录。"""
    if target_dir.exists() and not overwrite:
        raise FileExistsError(f"音色包目录已存在：{target_dir}")
    backup_dir = target_dir.with_name(f".{target_dir.name}.backup-{uuid4().hex}")
    moved_existing = False
    try:
        if target_dir.exists():
            os.replace(target_dir, backup_dir)
            moved_existing = True
        os.replace(staging_dir, target_dir)
    except Exception:
        if moved_existing and not target_dir.exists() and backup_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def save_voice_bundle(
    bundle_dir: str | Path,
    profile: VoiceProfile,
    *,
    overwrite: bool = False,
) -> Path:
    """将 `VoiceProfile` 按 VoiceBundle v2 规范原子写入目录。

    热特征以零拷贝 Safetensors 保存在 `prompt/features.safetensors`，冷参考音频以无损 float32 WAV
    独立保存在 `references/`，实现推理热路径与查询冷数据的物理隔离。

    Args:
        bundle_dir: 目标音色包目录。
        profile: 待持久化的音色资产。
        overwrite: 目标目录已存在时是否允许覆盖。

    Returns:
        返回发布后的音色包目录绝对路径。

    Raises:
        FileExistsError: 目标已存在且 `overwrite=False`。
        VoiceBundleError: 音色资产校验失败。
    """
    _validate_profile_before_save(profile)
    target_dir = Path(bundle_dir).expanduser().resolve()
    if target_dir.exists() and not overwrite:
        raise FileExistsError(f"音色包目录已存在：{target_dir}")

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = target_dir.parent / f".{target_dir.name}.staging-{uuid4().hex}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        manifest_adapters: list[dict[str, Any]] = []
        if profile.adapters:
            adapters_dir = staging_dir / "adapters"
            adapters_dir.mkdir(parents=True, exist_ok=True)
            used_names: set[str] = set()
            for idx, adapter in enumerate(profile.adapters):
                src_path = Path(adapter.path).expanduser().resolve()
                base_name = src_path.name
                candidate_name = base_name if base_name not in used_names else f"{adapter.stage_id}_{idx}_{base_name}"
                used_names.add(candidate_name)
                dst_path = adapters_dir / candidate_name
                shutil.copy2(src_path, dst_path)
                digest = sha256_file(dst_path)
                rel_path = f"adapters/{candidate_name}"
                manifest_adapters.append({
                    "adapter_id": adapter.adapter_id or f"{profile.voice_id}:{adapter.stage_id}",
                    "stage": adapter.stage_id,
                    "format": adapter.format,
                    "path": rel_path,
                    "default_scale": float(adapter.scale),
                    "sha256": digest,
                })

        prompt_section: dict[str, Any] | None = None
        if profile.prompt_arrays or profile.prompt_meta:
            prompt_dir = staging_dir / "prompt"
            prompt_dir.mkdir(parents=True, exist_ok=True)
            features_path = prompt_dir / "features.safetensors"
            save_safetensors(
                features_path,
                profile.prompt_arrays,
                metadata={"voice_id": profile.voice_id, "model": profile.model},
            )
            meta_path = prompt_dir / "prompt_meta.json"
            meta_path.write_text(
                json.dumps(profile.prompt_meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            prompt_section = {
                "features_path": "prompt/features.safetensors",
                "meta_path": "prompt/prompt_meta.json",
                "features_sha256": sha256_file(features_path),
                "meta_sha256": sha256_file(meta_path),
            }

        manifest_references: list[dict[str, Any]] = []
        if profile.references:
            refs_dir = staging_dir / "references"
            refs_dir.mkdir(parents=True, exist_ok=True)
            sorted_refs = sorted(profile.references, key=lambda item: item.index)
            for ref in sorted_refs:
                waveform = np.ascontiguousarray(ref.audio, dtype=np.float32).reshape(-1)
                if waveform.size == 0 or not np.isfinite(waveform).all():
                    raise VoiceBundleError(f"参考音频 index={ref.index} 为空或包含非有限值")
                wav_rel = f"references/ref_{int(ref.index)}.wav"
                wav_path = staging_dir / wav_rel
                # 使用 IEEE FLOAT WAV 保证单声道 float32 参考波形无损往返，避免 16-bit PCM 量化误差破坏哈希。
                sf.write(str(wav_path), waveform, int(profile.sample_rate), subtype="FLOAT")
                manifest_references.append({
                    "index": int(ref.index),
                    "path": wav_rel,
                    "audio_sha256": ref.audio_sha256,
                    "file_sha256": sha256_file(wav_path),
                    "prompt_text": ref.prompt_text,
                })
            (refs_dir / "references.json").write_text(
                json.dumps(manifest_references, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        manifest: dict[str, Any] = {
            "schema_version": VOICE_BUNDLE_SCHEMA_VERSION,
            "voice_id": profile.voice_id,
            "kind": profile.kind,
            "base_model": profile.model,
            "base_compat_fingerprint": profile.base_compat_fingerprint,
            "sample_rate": int(profile.sample_rate),
            "default_scale": float(profile.default_scale),
            "trigger_slot": profile.trigger_slot,
            "adapters": manifest_adapters,
            "prompt": prompt_section,
            "references": manifest_references,
            "metadata": {str(k): str(v) for k, v in profile.metadata.items()},
        }
        voice_manifest_path_for(staging_dir).write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        _atomic_replace_directory(staging_dir=staging_dir, target_dir=target_dir, overwrite=overwrite)
        return target_dir
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def load_voice_references(
    bundle_dir: str | Path,
    manifest: Mapping[str, Any],
    *,
    verify_sha256: bool = False,
) -> tuple[VoiceReference, ...]:
    """按需从音色包冷数据目录 `references/` 加载原始参考音频波形。

    Args:
        bundle_dir: 音色包根目录。
        manifest: 已解析的 `voice_manifest.json` 字典。
        verify_sha256: 是否核对音频文件磁盘 SHA256。

    Returns:
        按 `index` 排序的 `VoiceReference` 元组。
    """
    root = Path(bundle_dir).expanduser().resolve()
    raw_refs = manifest.get("references") or []
    if not isinstance(raw_refs, list):
        raise VoiceBundleError("voice_manifest.json 中的 references 必须是列表")

    references: list[VoiceReference] = []
    for entry in raw_refs:
        if not isinstance(entry, Mapping):
            raise VoiceBundleError("references 条目必须是对象")
        _rel, wav_path = _resolve_bundle_subpath(root, str(entry.get("path", "")))
        if not wav_path.is_file():
            raise VoiceBundleError(f"缺少参考音频冷资产：{wav_path}")
        if verify_sha256:
            _verify_optional_sha256(wav_path, entry.get("file_sha256"), label=f"参考音频 {wav_path.name}")
        waveform, _sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        audio = np.ascontiguousarray(waveform, dtype=np.float32).reshape(-1)
        prompt_text = entry.get("prompt_text")
        if prompt_text is not None and not isinstance(prompt_text, str):
            raise VoiceBundleError("references[*].prompt_text 必须是字符串或 null")
        references.append(
            VoiceReference(
                audio=audio,
                audio_sha256=str(entry.get("audio_sha256", "")),
                index=int(entry.get("index", len(references))),
                prompt_text=prompt_text,
            )
        )
    return tuple(sorted(references, key=lambda item: item.index))


def _validate_adapter_entries(
    root: Path,
    manifest: Mapping[str, Any],
    *,
    kind: str,
    verify_sha256: bool,
) -> None:
    """校验音色包清单中的适配器条目结构、路径边界、缩放参数与 SHA256。"""
    raw_adapters = manifest.get("adapters") or []
    if not isinstance(raw_adapters, list):
        raise VoiceBundleError("adapters 字段必须是列表")
    if kind in {"lora", "hybrid"} and not raw_adapters:
        raise VoiceBundleError(f"kind={kind!r} 的音色包缺少 adapters 条目")
    if kind == "prompt" and raw_adapters:
        raise VoiceBundleError("kind='prompt' 的音色包不应包含 adapters")

    for entry in raw_adapters:
        if not isinstance(entry, Mapping):
            raise VoiceBundleError("adapters 条目必须是对象")
        fmt = entry.get("format")
        if fmt not in VALID_ADAPTER_FORMATS:
            raise VoiceBundleError(f"不支持的适配器格式：{fmt!r}")
        stage = entry.get("stage")
        if not isinstance(stage, str) or not stage.strip():
            raise VoiceBundleError("adapters 条目缺少有效的 stage")
        _rel, adapter_path = _resolve_bundle_subpath(root, str(entry.get("path", "")))
        if not adapter_path.is_file():
            raise VoiceBundleError(f"缺少适配器资产文件：{adapter_path}")
        raw_scale = entry.get("default_scale", manifest.get("default_scale", 1.0))
        if isinstance(raw_scale, bool) or not isinstance(raw_scale, (int, float)) or not math.isfinite(raw_scale):
            raise VoiceBundleError(f"适配器 {stage!r} 的 default_scale 非法：{raw_scale!r}")

        expected_sha = entry.get("sha256")
        if expected_sha is not None and not _is_valid_sha256(expected_sha):
            raise VoiceBundleError(f"适配器 {stage!r} 的 sha256 格式非法：{expected_sha!r}")
        if not verify_sha256:
            continue
        if expected_sha is None:
            raise VoiceBundleError(f"适配器 {stage!r} 缺少有效 SHA256")
        if sha256_file(adapter_path) != expected_sha:
            raise VoiceBundleError(f"适配器文件 SHA256 校验失败：{adapter_path.name}")


def _validate_prompt_section(
    root: Path,
    prompt_section: Any,
    *,
    kind: str,
    verify_sha256: bool,
) -> None:
    """校验音色包清单中的热提示资产区块（卫语句拉平嵌套）。"""
    if prompt_section is None:
        if kind == "hybrid":
            raise VoiceBundleError("kind='hybrid' 的音色包缺少 prompt 字段")
        return
    if not isinstance(prompt_section, Mapping):
        raise VoiceBundleError("prompt 字段必须是对象或 null")

    _rel_f, feat_path = _resolve_bundle_subpath(root, str(prompt_section.get("features_path", "")))
    _rel_m, meta_path = _resolve_bundle_subpath(root, str(prompt_section.get("meta_path", "")))
    if not feat_path.is_file() or not meta_path.is_file():
        raise VoiceBundleError(f"缺少提示热资产文件：{feat_path} 或 {meta_path}")
    if not verify_sha256:
        return

    expected_feat_sha = prompt_section.get("features_sha256")
    if not _is_valid_sha256(expected_feat_sha):
        raise VoiceBundleError("prompt.features_sha256 缺失或非法")
    if sha256_file(feat_path) != expected_feat_sha:
        raise VoiceBundleError("prompt/features.safetensors SHA256 校验失败")
    _verify_optional_sha256(meta_path, prompt_section.get("meta_sha256"), label="prompt/prompt_meta.json")


def validate_voice_bundle(
    bundle_dir: str | Path,
    *,
    expected_model: str | None = None,
    expected_compat_fingerprint: str | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """校验本地 VoiceBundle v2 的结构、底座兼容性指纹与文件完整性。

    Args:
        bundle_dir: 音色包根目录。
        expected_model: 可选期望的底座模型名。
        expected_compat_fingerprint: 可选期望的底座架构兼容性指纹。
        verify_sha256: 是否校验适配器与热特征文件的 SHA256 摘要。

    Returns:
        校验通过后返回解析后的 `voice_manifest.json` 字典。

    Raises:
        VoiceBundleError: 清单缺失、版本非法、底座/指纹不匹配、路径越界或摘要不匹配。
    """
    root = Path(bundle_dir).expanduser().resolve()
    manifest_path = voice_manifest_path_for(root)
    if not manifest_path.is_file():
        raise VoiceBundleError(f"缺少音色包清单：{manifest_path}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VoiceBundleError(f"音色包清单 JSON 无效：{exc}") from exc

    if not isinstance(manifest, dict):
        raise VoiceBundleError("voice_manifest.json 必须是 JSON 对象")
    if manifest.get("schema_version") != VOICE_BUNDLE_SCHEMA_VERSION:
        raise VoiceBundleError(
            f"不支持的 VoiceBundle schema_version：{manifest.get('schema_version')!r}，期望 {VOICE_BUNDLE_SCHEMA_VERSION}"
        )

    raw_voice_id = manifest.get("voice_id")
    if not isinstance(raw_voice_id, str):
        raise VoiceBundleError("voice_manifest.json 缺少有效的 voice_id")
    validate_voice_id(raw_voice_id)

    kind = manifest.get("kind")
    if kind not in VALID_VOICE_KINDS:
        raise VoiceBundleError(f"不支持的 VoiceBundle kind：{kind!r}")

    base_model = manifest.get("base_model")
    if not isinstance(base_model, str) or not base_model.strip():
        raise VoiceBundleError("voice_manifest.json 缺少有效的 base_model")
    if expected_model is not None and base_model != expected_model:
        raise VoiceBundleError(f"音色包底座模型不匹配：期望 {expected_model!r}，实际 {base_model!r}")

    bundle_fp = str(manifest.get("base_compat_fingerprint", "") or "")
    if expected_compat_fingerprint:
        if kind in {"lora", "hybrid"} and not bundle_fp:
            raise VoiceBundleError("LoRA/混合音色包缺少 base_compat_fingerprint，无法安全挂载")
        if bundle_fp and bundle_fp != expected_compat_fingerprint:
            raise VoiceBundleError(
                f"音色包底座兼容性指纹不匹配：期望 {expected_compat_fingerprint!r}，实际 {bundle_fp!r}"
            )

    sample_rate = manifest.get("sample_rate")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise VoiceBundleError(f"无效的 sample_rate：{sample_rate!r}")

    _validate_adapter_entries(root, manifest, kind=kind, verify_sha256=verify_sha256)
    prompt_section = manifest.get("prompt")
    _validate_prompt_section(root, prompt_section, kind=kind, verify_sha256=verify_sha256)

    # 即使热加载跳过 WAV 波形读取，也在校验阶段阻止 references 字段里的路径穿越或失联条目。
    raw_refs = manifest.get("references") or []
    if not isinstance(raw_refs, list):
        raise VoiceBundleError("references 字段必须是列表")
    for ref_entry in raw_refs:
        if not isinstance(ref_entry, Mapping):
            raise VoiceBundleError("references 条目必须是对象")
        _rel_ref, ref_path = _resolve_bundle_subpath(root, str(ref_entry.get("path", "")))
        if not ref_path.is_file():
            raise VoiceBundleError(f"缺少参考音频冷资产：{ref_path}")

    if kind == "prompt" and prompt_section is None and not raw_refs:
        raise VoiceBundleError("kind='prompt' 的音色包缺少 prompt 与 references")

    return manifest


def load_voice_bundle(
    bundle_dir: str | Path,
    *,
    expected_model: str | None = None,
    expected_compat_fingerprint: str | None = None,
    verify_sha256: bool = True,
    include_references: bool = False,
    mmap_features: bool = False,
) -> VoiceProfile:
    """加载并验证本地 VoiceBundle v2 为内存态 `VoiceProfile`。

    Args:
        bundle_dir: 音色包根目录。
        expected_model: 可选期望底座模型名。
        expected_compat_fingerprint: 可选期望底座兼容性指纹。
        verify_sha256: 是否执行文件 SHA256 完整性校验。
        include_references: 为 False 时仅加载推理热资产，完全跳过冷参考 WAV 读取。
        mmap_features: 是否以零拷贝 memmap 模式映射 `prompt/features.safetensors`。

    Returns:
        返回可直接供运行时消费的 `VoiceProfile`。
    """
    root = Path(bundle_dir).expanduser().resolve()
    manifest = validate_voice_bundle(
        root,
        expected_model=expected_model,
        expected_compat_fingerprint=expected_compat_fingerprint,
        verify_sha256=verify_sha256,
    )

    voice_id = str(manifest["voice_id"])
    adapters: list[MountedAdapter] = []
    for entry in manifest.get("adapters") or []:
        _rel, adapter_path = _resolve_bundle_subpath(root, str(entry["path"]))
        raw_sha = entry.get("sha256")
        # 无论 verify_sha256 开关与否，始终保证 MountedAdapter.sha256 为标准 64 位 hex，避免污染 KV 指纹。
        resolved_sha = raw_sha if _is_valid_sha256(raw_sha) else sha256_file(adapter_path)
        adapters.append(
            MountedAdapter(
                adapter_id=str(entry.get("adapter_id") or f"{voice_id}:{entry['stage']}"),
                stage_id=str(entry["stage"]),
                format=entry["format"],
                path=adapter_path,
                sha256=resolved_sha,
                scale=float(entry.get("default_scale", manifest.get("default_scale", 1.0))),
            )
        )

    prompt_arrays: dict[str, np.ndarray] = {}
    prompt_meta: dict[str, Any] = {}
    prompt_section = manifest.get("prompt")
    if isinstance(prompt_section, Mapping):
        _rel_f, feat_path = _resolve_bundle_subpath(root, str(prompt_section["features_path"]))
        _rel_m, meta_path = _resolve_bundle_subpath(root, str(prompt_section["meta_path"]))
        prompt_arrays, _st_meta = load_safetensors(feat_path, mmap=mmap_features)
        parsed_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(parsed_meta, dict):
            raise VoiceBundleError("prompt_meta.json 必须是 JSON 对象")
        prompt_meta = parsed_meta

    references: tuple[VoiceReference, ...] = ()
    if include_references:
        references = load_voice_references(root, manifest, verify_sha256=verify_sha256)

    raw_metadata = manifest.get("metadata") or {}
    metadata = {str(k): str(v) for k, v in raw_metadata.items()} if isinstance(raw_metadata, Mapping) else {}
    return VoiceProfile(
        voice_id=voice_id,
        model=str(manifest["base_model"]),
        kind=manifest["kind"],
        sample_rate=int(manifest["sample_rate"]),
        bundle_dir=root,
        prompt_arrays=prompt_arrays,
        prompt_meta=prompt_meta,
        adapters=tuple(adapters),
        trigger_slot=manifest.get("trigger_slot"),
        metadata=metadata,
        references=references,
        base_compat_fingerprint=str(manifest.get("base_compat_fingerprint", "") or ""),
        default_scale=float(manifest.get("default_scale", 1.0)),
    )


def _parse_cli_adapter_spec(raw: str, *, voice_id: str, default_scale: float) -> MountedAdapter:
    """解析 CLI `--adapter` 规格，兼容 Windows 盘符路径（`stage:format:path[@scale]`）。"""
    parts = raw.split(":", 2)
    if len(parts) != 3:
        raise ValueError(f"非法 --adapter 参数，期望格式为 stage:format:path[@scale]：{raw!r}")
    stage_id, fmt, path_and_scale = parts[0].strip(), parts[1].strip(), parts[2].strip()
    if fmt not in VALID_ADAPTER_FORMATS:
        raise ValueError(f"不支持的适配器格式：{fmt!r}")

    scale = default_scale
    raw_path = path_and_scale
    if "@" in path_and_scale:
        candidate_path, candidate_scale = path_and_scale.rsplit("@", 1)
        try:
            scale = float(candidate_scale)
            raw_path = candidate_path
        except ValueError:
            raw_path = path_and_scale

    adapter_path = Path(raw_path).expanduser().resolve()
    if not adapter_path.is_file():
        raise FileNotFoundError(f"适配器文件不存在：{adapter_path}")
    return MountedAdapter(
        adapter_id=f"{voice_id}:{stage_id}",
        stage_id=stage_id,
        format=fmt,  # type: ignore[arg-type]
        path=adapter_path,
        sha256=sha256_file(adapter_path),
        scale=scale,
    )


def build_parser() -> argparse.ArgumentParser:
    """构建 `streamvox-voice` 命令行参数解析器（支持 `pack` 与 `verify`）。"""
    parser = argparse.ArgumentParser(description="StreamVox VoiceBundle v2 打包与校验工具。")
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_cmd = subparsers.add_parser("verify", help="校验本地 VoiceBundle 目录完整性与底座兼容性。")
    verify_cmd.add_argument("bundle_dir", type=Path, help="VoiceBundle 根目录。")
    verify_cmd.add_argument("--model", help="期望的底座模型名。")
    verify_cmd.add_argument("--compat-fingerprint", help="期望的底座兼容性指纹。")
    verify_cmd.add_argument("--no-sha256", action="store_true", help="跳过 SHA256 内容校验，仅核对结构与文件存在。")

    pack_cmd = subparsers.add_parser("pack", help="将 LoRA 适配器与可选提示资产打包为标准 VoiceBundle v2。")
    pack_cmd.add_argument("--output", required=True, type=Path, help="输出 VoiceBundle 目录。")
    pack_cmd.add_argument("--voice-id", required=True, help="音色唯一标识。")
    pack_cmd.add_argument("--base-model", required=True, help="目标底座模型名。")
    pack_cmd.add_argument("--sample-rate", required=True, type=int, help="目标模型输出采样率（Hz）。")
    pack_cmd.add_argument("--kind", choices=("lora", "hybrid", "prompt"), default="lora", help="音色包类型。")
    pack_cmd.add_argument("--compat-fingerprint", default="", help="底座模型兼容性指纹。")
    pack_cmd.add_argument("--default-scale", type=float, default=1.0, help="默认 LoRA 融合缩放系数。")
    pack_cmd.add_argument("--trigger-slot", help="可选触发说话人槽位，例如 Breeze 的 [S1]。")
    pack_cmd.add_argument(
        "--adapter",
        action="append",
        default=[],
        help="适配器条目，格式 stage:format:path[@scale]，可重复指定。",
    )
    pack_cmd.add_argument("--features-file", type=Path, help="可选热提示特征 Safetensors 文件。")
    pack_cmd.add_argument("--prompt-meta-json", default="{}", help="可选提示元数据 JSON 字符串。")
    pack_cmd.add_argument("--overwrite", action="store_true", help="覆盖已存在的输出目录。")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """`streamvox-voice` 命令行入口。

    Args:
        argv: 可选参数列表，省略时从 `sys.argv[1:]` 解析。

    Returns:
        成功时返回 0。
    """
    args = build_parser().parse_args(argv)
    if args.command == "verify":
        manifest = validate_voice_bundle(
            args.bundle_dir,
            expected_model=args.model,
            expected_compat_fingerprint=args.compat_fingerprint,
            verify_sha256=not args.no_sha256,
        )
        print(f"verified voice={manifest['voice_id']} kind={manifest['kind']} model={manifest['base_model']}")
        return 0

    adapters = tuple(
        _parse_cli_adapter_spec(item, voice_id=args.voice_id, default_scale=args.default_scale)
        for item in args.adapter
    )
    prompt_arrays: dict[str, np.ndarray] = {}
    if args.features_file is not None:
        prompt_arrays, _ = load_safetensors(args.features_file, mmap=False)
    prompt_meta = json.loads(args.prompt_meta_json)
    if not isinstance(prompt_meta, dict):
        raise ValueError("--prompt-meta-json 必须是 JSON 对象")

    profile = VoiceProfile(
        voice_id=args.voice_id,
        model=args.base_model,
        kind=args.kind,
        sample_rate=args.sample_rate,
        prompt_arrays=prompt_arrays,
        prompt_meta=prompt_meta,
        adapters=adapters,
        trigger_slot=args.trigger_slot,
        base_compat_fingerprint=args.compat_fingerprint,
        default_scale=args.default_scale,
    )
    out = save_voice_bundle(args.output, profile, overwrite=args.overwrite)
    print(f"packed {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
