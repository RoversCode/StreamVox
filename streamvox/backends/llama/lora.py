"""同底模多说话人 GGUF LoRA 原生句柄与 LRU 适配器池。"""

from __future__ import annotations

from collections import OrderedDict
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .runtime import LlamaModel


@dataclass(frozen=True, slots=True)
class AdapterKey:
    """适配器池全局唯一缓存键。"""

    stage_id: str
    adapter_id: str
    sha256: str


def _read_adapter_metadata(api: object, handle: int) -> dict[str, str]:
    """读取 GGUF LoRA 适配器头部的全部键值元数据。"""
    count = int(api.llama_adapter_meta_count(handle))  # type: ignore[attr-defined]
    if count <= 0:
        return {}
    metadata: dict[str, str] = {}
    key_buf = ct.create_string_buffer(256)
    val_buf = ct.create_string_buffer(512)
    for index in range(count):
        key_len = int(
            api.llama_adapter_meta_key_by_index(handle, index, key_buf, len(key_buf))  # type: ignore[attr-defined]
        )
        if key_len < 0:
            continue
        if key_len >= len(key_buf):
            key_buf = ct.create_string_buffer(key_len + 1)
            api.llama_adapter_meta_key_by_index(handle, index, key_buf, len(key_buf))  # type: ignore[attr-defined]
        val_len = int(
            api.llama_adapter_meta_val_str_by_index(handle, index, val_buf, len(val_buf))  # type: ignore[attr-defined]
        )
        if val_len < 0:
            continue
        if val_len >= len(val_buf):
            val_buf = ct.create_string_buffer(val_len + 1)
            api.llama_adapter_meta_val_str_by_index(handle, index, val_buf, len(val_buf))  # type: ignore[attr-defined]
        key_text = key_buf.value.decode("utf-8", errors="replace")
        val_text = val_buf.value.decode("utf-8", errors="replace")
        metadata[key_text] = val_text
    return metadata


class GgufAdapterHandle:
    """绑定到特定 ``LlamaModel`` 的原生 ``llama_adapter_lora*`` 句柄。"""

    def __init__(self, *, key: AdapterKey, model: LlamaModel, path: Path) -> None:
        if not model.handle:
            raise RuntimeError("底座 LlamaModel 已关闭，无法加载 GGUF LoRA 适配器。")
        resolved = Path(path).resolve(strict=True)
        self.key = key
        self.path = resolved
        self.size_bytes = int(resolved.stat().st_size)
        self._api = model.api
        self._lock = RLock()
        self._closed = False

        raw = self._api.llama_adapter_lora_init(model.handle, str(resolved).encode("utf-8"))
        if not raw:
            raise RuntimeError(f"llama.cpp 加载 GGUF LoRA 失败：{resolved}")
        self.handle = int(raw)
        self.metadata = _read_adapter_metadata(self._api, self.handle)

    def close(self) -> None:
        """释放原生 ``llama_adapter_lora*`` 句柄，允许幂等重复调用。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self.handle
            self.handle = 0
            if handle:
                self._api.llama_adapter_lora_free(handle)


class GgufAdapterPool:
    """同底模多说话人 GGUF LoRA 句柄 LRU 池，支持零重载底座热切换。"""

    def __init__(self, model: LlamaModel, *, max_bytes: int = 512 * 1024 * 1024) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes 必须为正整数。")
        self._model = model
        self._max_bytes = int(max_bytes)
        self._lock = RLock()
        self._entries: OrderedDict[AdapterKey, GgufAdapterHandle] = OrderedDict()
        self._total_bytes = 0

    @property
    def total_bytes(self) -> int:
        """返回当前常驻池内的适配器总文件字节数。"""
        with self._lock:
            return self._total_bytes

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get_or_load(self, key: AdapterKey, path: Path) -> GgufAdapterHandle:
        """从 LRU 池命中或按需加载指定 GGUF LoRA 句柄。

        Args:
            key: 适配器唯一缓存键。
            path: ``.lora.gguf`` 文件路径。

        Returns:
            已加载且未关闭的 ``GgufAdapterHandle``。
        """
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                self._entries.move_to_end(key)
                return existing

            handle = GgufAdapterHandle(key=key, model=self._model, path=path)
            self._entries[key] = handle
            self._total_bytes += handle.size_bytes
            self._evict_if_needed(protected=key)
            return handle

    def _evict_if_needed(self, *, protected: AdapterKey) -> None:
        """超出字节预算时按 LRU 顺序淘汰最久未使用的非保护条目。"""
        while self._total_bytes > self._max_bytes and len(self._entries) > 1:
            oldest_key = next(iter(self._entries))
            if oldest_key == protected:
                break
            entry = self._entries.pop(oldest_key)
            self._total_bytes -= entry.size_bytes
            entry.close()

    def evict(self, key: AdapterKey) -> bool:
        """按缓存键显式淘汰并释放单个适配器句柄。

        Args:
            key: 目标适配器缓存键。

        Returns:
            命中并释放返回 True，未命中返回 False。
        """
        with self._lock:
            entry = self._entries.pop(key, None)
            if entry is None:
                return False
            self._total_bytes -= entry.size_bytes
            entry.close()
            return True

    def clear(self) -> None:
        """释放池内全部 LoRA 句柄；必须在关联上下文 ``clear_adapters()`` 后、``LlamaModel.close()`` 前调用。"""
        with self._lock:
            while self._entries:
                _, entry = self._entries.popitem(last=False)
                entry.close()
            self._total_bytes = 0


__all__ = [
    "AdapterKey",
    "GgufAdapterHandle",
    "GgufAdapterPool",
]
