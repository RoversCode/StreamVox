"""统一音色仓库（VoiceStore）：磁盘 VoiceBundle v2 管理 + 进程内热 LRU 缓存。"""

from __future__ import annotations

from collections import OrderedDict
import json
import os
from pathlib import Path
import shutil
from threading import RLock
from typing import Sequence
from uuid import uuid4

from ..paths import get_streamvox_home
from ..utils.log import logger
from .voice_bundle import (
    VOICE_MANIFEST_FILENAME,
    VoiceBundleError,
    VoiceProfile,
    load_voice_bundle,
    load_voice_references,
    save_voice_bundle,
    validate_voice_bundle,
    voice_manifest_path_for,
)

EXTERNAL_REGISTRY_FILENAME = ".registry.json"


class VoiceStore:
    """按底座模型隔离管理本地 VoiceBundle，并通过进程内 LRU 消除热路径磁盘重复读取。

    热缓存中仅驻留剥离冷参考波形后的 `VoiceProfile`；仅当调用方显式请求
    `include_references=True` 时才按需从磁盘读取 `references/*.wav`。
    """

    def __init__(
        self,
        model: str,
        *,
        root_dir: Path | None = None,
        memory_cache_size: int = 32,
    ) -> None:
        """初始化指定模型的音色存储仓库。

        Args:
            model: 底座注册模型名，用于隔离不同模型的音色目录。
            root_dir: 可选音色根目录，默认使用 `<STREAMVOX_HOME>/voices`。
            memory_cache_size: 进程内 LRU 热缓存容量；设为 0 表示禁用内存缓存。
        """
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model 必须是非空字符串")
        if not isinstance(memory_cache_size, int) or isinstance(memory_cache_size, bool) or memory_cache_size < 0:
            raise ValueError("memory_cache_size 必须是非负整数")

        self.model = model.strip()
        self.base_dir = Path(root_dir).expanduser().resolve() if root_dir is not None else (get_streamvox_home() / "voices")
        self.model_dir = self.base_dir / self._sanitize_model(self.model)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache_size = memory_cache_size
        self._lock = RLock()
        self._memory_cache: OrderedDict[str, VoiceProfile] = OrderedDict()
        self._external_bundles: dict[str, Path] = self._load_external_registry()

    def list_ids(self) -> list[str]:
        """返回当前模型下所有已持久化或已注册的音色标识（按字典序）。"""
        with self._lock:
            voice_ids: set[str] = set()
            if self.model_dir.is_dir():
                for child in self.model_dir.iterdir():
                    if child.is_dir() and voice_manifest_path_for(child).is_file():
                        voice_ids.add(child.name)
            for voice_id, ext_dir in list(self._external_bundles.items()):
                if voice_manifest_path_for(ext_dir).is_file():
                    voice_ids.add(voice_id)
            return sorted(voice_ids)

    def exists(self, voice_id: str) -> bool:
        """判断指定音色标识是否存在于托管目录或外部注册索引中。"""
        cleaned_id = self._validate_voice_id(voice_id)
        with self._lock:
            return self._resolve_bundle_dir(cleaned_id) is not None

    def save_profile(self, profile: VoiceProfile, *, overwrite: bool = False) -> Path:
        """将音色资产持久化为受管 VoiceBundle，并刷新进程内热缓存。

        Args:
            profile: 待保存的音色资产，其 `model` 必须与当前仓库一致。
            overwrite: 是否覆盖已存在的同名托管音色。

        Returns:
            返回保存后的音色包目录路径。

        Raises:
            VoiceBundleError: 模型名不匹配或音色标识非法。
            FileExistsError: 同名音色已存在且 `overwrite=False`。
        """
        if profile.model != self.model:
            raise VoiceBundleError(f"音色模型不匹配：仓库为 {self.model!r}，资产为 {profile.model!r}")
        voice_id = self._validate_voice_id(profile.voice_id)

        with self._lock:
            if not overwrite and self.exists(voice_id):
                raise FileExistsError(f"音色 {voice_id!r} 已存在于模型 {self.model!r} 中")
            target_dir = self._managed_dir(voice_id)
            saved_dir = save_voice_bundle(target_dir, profile, overwrite=overwrite)
            # 若原先注册为外部目录，保存受管版本后清除外部引用避免双源歧义。
            if voice_id in self._external_bundles:
                self._external_bundles.pop(voice_id, None)
                self._save_external_registry()
            hot_profile = load_voice_bundle(
                saved_dir,
                expected_model=self.model,
                verify_sha256=False,
                include_references=False,
                mmap_features=False,
            )
            self._put_memory_cache(voice_id, hot_profile)
            logger.info("已保存音色包 voice_id=%s 至 %s", voice_id, saved_dir)
            return saved_dir

    def register_bundle(
        self,
        bundle_dir: str | Path,
        *,
        voice_id: str | None = None,
        expected_compat_fingerprint: str | None = None,
        verify_sha256: bool = True,
        copy_to_store: bool = False,
        overwrite: bool = False,
    ) -> VoiceProfile:
        """校验并注册本地 VoiceBundle（支持原位引用或复制到受管仓库）。

        Args:
            bundle_dir: 待注册的本地音色包目录。
            voice_id: 可选覆盖注册名；省略时沿用 `voice_manifest.json` 内的 `voice_id`。
            expected_compat_fingerprint: 可选底座架构兼容性指纹。
            verify_sha256: 是否校验包内文件 SHA256。
            copy_to_store: 为 True 时复制到受管目录；为 False 时仅记录外部路径索引，避免拷贝大 LoRA 文件。
            overwrite: 目标 `voice_id` 已存在时是否允许覆盖替换。

        Returns:
            返回已加载热态特征的 `VoiceProfile`。
        """
        source_dir = Path(bundle_dir).expanduser().resolve()
        loaded = load_voice_bundle(
            source_dir,
            expected_model=self.model,
            expected_compat_fingerprint=expected_compat_fingerprint,
            verify_sha256=verify_sha256,
            include_references=False,
            mmap_features=False,
        )
        effective_id = self._validate_voice_id(voice_id if voice_id is not None else loaded.voice_id)

        with self._lock:
            existing_dir = self._resolve_bundle_dir(effective_id)
            if existing_dir is not None and not overwrite and existing_dir != source_dir:
                raise FileExistsError(f"音色 {effective_id!r} 已注册，设置 overwrite=True 以替换")

            if copy_to_store:
                target_dir = self._managed_dir(effective_id)
                loaded_for_copy = load_voice_bundle(
                    source_dir,
                    expected_model=self.model,
                    expected_compat_fingerprint=expected_compat_fingerprint,
                    verify_sha256=False,
                    include_references=True,
                    mmap_features=False,
                )
                loaded_for_copy.voice_id = effective_id
                saved_dir = save_voice_bundle(target_dir, loaded_for_copy, overwrite=True)
                self._external_bundles.pop(effective_id, None)
                self._save_external_registry()
                hot_profile = load_voice_bundle(
                    saved_dir,
                    expected_model=self.model,
                    verify_sha256=False,
                    include_references=False,
                    mmap_features=False,
                )
            else:
                self._external_bundles[effective_id] = source_dir
                self._save_external_registry()
                loaded.voice_id = effective_id
                hot_profile = loaded.without_references()

            self._put_memory_cache(effective_id, hot_profile)
            return hot_profile

    def get(
        self,
        voice_id: str,
        *,
        include_references: bool = False,
        verify_sha256: bool = False,
    ) -> VoiceProfile | None:
        """按音色标识获取 `VoiceProfile`；热路径默认零磁盘 I/O 命中进程内 LRU。

        Args:
            voice_id: 音色标识。
            include_references: 为 True 时按需从磁盘读取冷参考 WAV 波形；不会污染热缓存。
            verify_sha256: 为 True 时强制从磁盘重新校验摘要。

        Returns:
            命中时返回 `VoiceProfile`，不存在时返回 None。
        """
        cleaned_id = self._validate_voice_id(voice_id)
        with self._lock:
            if not verify_sha256 and cleaned_id in self._memory_cache:
                self._memory_cache.move_to_end(cleaned_id)
                hot = self._memory_cache[cleaned_id]
                if not include_references:
                    return hot
                if hot.bundle_dir is None:
                    return hot
                manifest = validate_voice_bundle(
                    hot.bundle_dir,
                    expected_model=self.model,
                    verify_sha256=False,
                )
                refs = load_voice_references(hot.bundle_dir, manifest, verify_sha256=False)
                return VoiceProfile(
                    voice_id=hot.voice_id,
                    model=hot.model,
                    kind=hot.kind,
                    sample_rate=hot.sample_rate,
                    bundle_dir=hot.bundle_dir,
                    prompt_arrays=dict(hot.prompt_arrays),
                    prompt_meta=dict(hot.prompt_meta),
                    adapters=hot.adapters,
                    trigger_slot=hot.trigger_slot,
                    metadata=dict(hot.metadata),
                    references=refs,
                    base_compat_fingerprint=hot.base_compat_fingerprint,
                    default_scale=hot.default_scale,
                )

            bundle_dir = self._resolve_bundle_dir(cleaned_id)
            if bundle_dir is None:
                return None

            profile = load_voice_bundle(
                bundle_dir,
                expected_model=self.model,
                verify_sha256=verify_sha256,
                include_references=include_references,
                mmap_features=False,
            )
            profile.voice_id = cleaned_id
            # 热缓存始终仅保存剥离 WAV 后的精简热资产，控制内存占用。
            self._put_memory_cache(cleaned_id, profile.without_references())
            return profile

    def delete(self, voice_ids: str | Sequence[str]) -> list[str]:
        """删除一个或多个音色（外部注册项仅解除索引，绝不误删用户源目录）。

        Args:
            voice_ids: 单个音色名或音色名序列。

        Returns:
            返回实际被删除或解除注册的音色名列表。
        """
        if isinstance(voice_ids, str):
            targets = [voice_ids]
        elif isinstance(voice_ids, Sequence):
            targets = list(voice_ids)
        else:
            raise TypeError("voice_ids 必须是字符串或字符串序列")

        deleted: list[str] = []
        with self._lock:
            registry_dirty = False
            for raw_id in targets:
                cleaned_id = self._validate_voice_id(raw_id)
                removed = False
                self._memory_cache.pop(cleaned_id, None)
                if cleaned_id in self._external_bundles:
                    self._external_bundles.pop(cleaned_id, None)
                    registry_dirty = True
                    removed = True
                managed_dir = self._managed_dir(cleaned_id)
                if managed_dir.exists():
                    shutil.rmtree(managed_dir)
                    removed = True
                if removed:
                    deleted.append(cleaned_id)
            if registry_dirty:
                self._save_external_registry()
        return deleted

    def clear_memory_cache(self) -> None:
        """清空进程内热缓存，不影响磁盘持久化资产。"""
        with self._lock:
            self._memory_cache.clear()

    @property
    def cached_voice_ids(self) -> tuple[str, ...]:
        """按 LRU 顺序（最久未用在前、最近使用在后）返回当前内存缓存中的音色标识。"""
        with self._lock:
            return tuple(self._memory_cache.keys())

    def _put_memory_cache(self, voice_id: str, profile: VoiceProfile) -> None:
        """向 LRU 热缓存写入条目，超出容量时淘汰最久未使用的条目。"""
        if self.memory_cache_size <= 0:
            return
        hot = profile.without_references()
        if voice_id in self._memory_cache:
            self._memory_cache.move_to_end(voice_id)
        self._memory_cache[voice_id] = hot
        while len(self._memory_cache) > self.memory_cache_size:
            self._memory_cache.popitem(last=False)

    def _resolve_bundle_dir(self, voice_id: str) -> Path | None:
        """查找音色对应的有效目录，优先托管目录，其次外部注册目录。"""
        managed = self._managed_dir(voice_id)
        if voice_manifest_path_for(managed).is_file():
            return managed
        external = self._external_bundles.get(voice_id)
        if external is not None and voice_manifest_path_for(external).is_file():
            return external
        return None

    def _managed_dir(self, voice_id: str) -> Path:
        """计算受管音色在当前模型目录下的存储路径。"""
        target = (self.model_dir / voice_id).resolve()
        if not target.is_relative_to(self.model_dir.resolve()):
            raise VoiceBundleError(f"音色存储路径越界：{voice_id!r}")
        return target

    def _registry_path(self) -> Path:
        return self.model_dir / EXTERNAL_REGISTRY_FILENAME

    def _load_external_registry(self) -> dict[str, Path]:
        """加载持久化的外部 VoiceBundle 引用索引。"""
        reg_path = self._registry_path()
        if not reg_path.is_file():
            return {}
        try:
            raw = json.loads(reg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, dict):
            return {}
        mapping: dict[str, Path] = {}
        for key, value in raw.items():
            if isinstance(key, str) and isinstance(value, str) and value.strip():
                mapping[key] = Path(value).expanduser().resolve()
        return mapping

    def _save_external_registry(self) -> None:
        """原子写回外部 VoiceBundle 引用索引。"""
        reg_path = self._registry_path()
        payload = {key: str(path) for key, path in sorted(self._external_bundles.items())}
        tmp_path = reg_path.with_name(f".{reg_path.name}.{uuid4().hex}.tmp")
        try:
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, reg_path)
        except BaseException:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    @staticmethod
    def _sanitize_model(model: str) -> str:
        return model.replace("/", "_").replace("\\", "_").replace(" ", "_")

    @staticmethod
    def _validate_voice_id(voice_id: str) -> str:
        if not isinstance(voice_id, str) or not voice_id.strip():
            raise TypeError("voice_id 必须是非空字符串")
        cleaned = voice_id.strip()
        if any(token in cleaned for token in ("/", "\\", ":", "\x00")) or ".." in cleaned or cleaned in {".", ".."}:
            raise VoiceBundleError(f"voice_id 包含非法路径字符：{voice_id!r}")
        return cleaned
