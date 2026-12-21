"""提供纯状态机流式分块调度器，统一支持首包、稳态与 tail-aware 提前触发策略。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ChunkPolicy:
    """统一描述流式帧聚合策略。

    业务意图：
    - 常规稳态使用 ``steady_frames``（如 Breeze=2、Qwen3=12、S2-Pro=21、VoxCPM2=1）；
    - 首包允许独立设置 ``first_chunk_frames`` 以压缩首包等待（如 Breeze=1）；
    - 当声码器已预热残留尾帧时（如 S2-Pro ``decoder_tail_codes`` 含 16 帧），设置
      ``initial_buffered_frames=16`` 使首包仅需再等 ``max(1, 21 - 16) = 5`` 帧即刻触发，
      比特级无损消除首包多等 16 帧的延迟浪费。

    Args:
        steady_frames: 稳态每块聚合的帧数，必须为正整数。
        first_chunk_frames: 首包聚合的目标总帧数；为 None 时沿用 ``steady_frames``。
        initial_buffered_frames: 声码器内部在本次请求前已缓冲的尾帧数，默认为 0。
        second_chunk_frames: 可选的过渡块帧数，为长句开头留出播放余量。
        second_chunk_count: 首包后连续使用过渡块的次数，默认只用于第二块。
    """

    steady_frames: int
    first_chunk_frames: int | None = None
    initial_buffered_frames: int = 0
    second_chunk_frames: int | None = None
    second_chunk_count: int = 1

    def __post_init__(self) -> None:
        """校验分块阈值的合法性，防止布尔值或非正数破坏流式状态机。"""
        if isinstance(self.steady_frames, bool) or not isinstance(self.steady_frames, int) or self.steady_frames <= 0:
            raise ValueError("steady_frames 必须为正整数。")
        for field in ("first_chunk_frames", "second_chunk_frames"):
            count = getattr(self, field)
            if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count <= 0):
                raise ValueError(f"{field} 必须为正整数或 None。")
        if type(self.second_chunk_count) is not int or self.second_chunk_count <= 0:
            raise ValueError("second_chunk_count 必须为正整数。")
        if (
            isinstance(self.initial_buffered_frames, bool)
            or not isinstance(self.initial_buffered_frames, int)
            or self.initial_buffered_frames < 0
        ):
            raise ValueError("initial_buffered_frames 必须为非负整数。")

    @property
    def first_trigger_frames(self) -> int:
        """计算首包在收到多少新帧时应当触发解码。"""
        target = self.steady_frames if self.first_chunk_frames is None else self.first_chunk_frames
        return max(1, target - self.initial_buffered_frames)


class ChunkScheduler:
    """无 I/O 纯状态机帧分块调度器。

    Args:
        policy: 分块触发策略。
    """

    def __init__(self, policy: ChunkPolicy) -> None:
        self.policy = policy
        self._buffer: list[np.ndarray] = []
        self._first_emitted = False
        self._emitted_chunks = 0
        self._emitted_frames = 0

    @property
    def current_threshold(self) -> int:
        """返回下一块触发所需的帧数阈值。"""
        if not self._first_emitted:
            return self.policy.first_trigger_frames
        if self._emitted_chunks <= self.policy.second_chunk_count and self.policy.second_chunk_frames is not None:
            return self.policy.second_chunk_frames
        return self.policy.steady_frames

    @property
    def pending_count(self) -> int:
        """返回当前缓冲区中尚未发射的帧数。"""
        return len(self._buffer)

    @property
    def emitted_chunks(self) -> int:
        """返回已发射的总块数。"""
        return self._emitted_chunks

    @property
    def emitted_frames(self) -> int:
        """返回已发射的总帧数。"""
        return self._emitted_frames

    @property
    def first_emitted(self) -> bool:
        """返回是否已经发射过首块。"""
        return self._first_emitted

    def push_frame(self, frame: np.ndarray) -> np.ndarray | None:
        """压入单帧码本或隐空间张量；凑满当前阈值时沿第 0 维堆叠返回。

        Args:
            frame: 单帧数组（如 ``[16]`` 码本向量或 ``[P, D]`` 隐空间 patch）。

        Returns:
            达到阈值时返回堆叠后的连续块 ``[T, ...]``；未达到阈值时返回 ``None``。
        """
        self._buffer.append(np.asarray(frame))
        if len(self._buffer) < self.current_threshold:
            return None
        return self._emit_buffer()

    def flush(self) -> np.ndarray | None:
        """将缓冲区剩余尾帧堆叠发射；缓冲区为空时返回 ``None``。"""
        if not self._buffer:
            return None
        return self._emit_buffer()

    def reset(self) -> None:
        """清空缓冲并重置状态机，供同一策略复用。"""
        self._buffer.clear()
        self._first_emitted = False
        self._emitted_chunks = 0
        self._emitted_frames = 0

    def _emit_buffer(self) -> np.ndarray:
        """将当前缓存帧打包为连续数组并推进状态计数。"""
        chunk = np.ascontiguousarray(np.stack(self._buffer, axis=0))
        frame_count = len(self._buffer)
        self._buffer.clear()
        self._first_emitted = True
        self._emitted_chunks += 1
        self._emitted_frames += frame_count
        return chunk
