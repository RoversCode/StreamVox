"""保持编译、预填充和逐帧推理使用同一线程的 Metal 流。"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import ParamSpec, TypeVar

from . import require_metal

_Args = ParamSpec("_Args")
_Result = TypeVar("_Result")


class MetalCache:
    """只在有 MLX 引擎运行期间限制空闲缓存，关闭时恢复宿主原来的设置。"""

    _lock = threading.Lock()
    _active = 0
    _original = 0
    _limit = 64 << 20

    def __init__(self):
        self._closed = False
        self._mx = require_metal()
        with self._lock:
            if not MetalCache._active:
                previous = self._mx.set_cache_limit(self._limit)
                MetalCache._original = previous
                if previous < self._limit:
                    self._mx.set_cache_limit(previous)
            MetalCache._active += 1

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            MetalCache._active -= 1
            if not MetalCache._active:
                # 宿主若在运行期间主动调整过上限，应优先保留其新值。
                previous = self._mx.set_cache_limit(self._original)
                if previous != min(self._original, self._limit):
                    self._mx.set_cache_limit(previous)


class InferenceThread:
    def __init__(self, model: str):
        self._owner = None
        self._cache = MetalCache()
        self._pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix=f"mlx-{model}", initializer=self._setup
        )

    def _setup(self) -> None:
        self._owner = threading.current_thread()

    @property
    def executor(self) -> ThreadPoolExecutor:
        return self._pool

    @property
    def is_owner(self) -> bool:
        return self._owner is threading.current_thread()

    def call(self, fn: Callable[_Args, _Result], *args: _Args.args, **kwargs: _Args.kwargs) -> _Result:
        if self.is_owner:
            return fn(*args, **kwargs)
        return self._pool.submit(fn, *args, **kwargs).result()

    def close(self) -> None:
        self._pool.shutdown(wait=not self.is_owner)
        self._cache.close()
