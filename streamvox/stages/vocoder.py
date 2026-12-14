"""定义有状态流式声码器统一契约，供所有模型家族与流水线调度器共享。"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class StreamingVocoderStage(Protocol):
    """有状态流式声码器统一协议。

    线程安全契约：
    由 ``UnifiedStreamingPipeline`` 的唯一持久 Vocoder 工作线程串行调用
    ``warmup`` / ``reset`` / ``decode_chunk`` / ``close``，保证 CUDA Graph 线程亲和性。
    """

    sample_rate: int

    def warmup(self) -> None:
        """在唯一持久工作线程上完成声码器预热与可选 CUDA Graph 捕获。"""
        ...

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """在每次合成请求开始前重置声码器内部状态，或载入预热后的参考初始状态。

        Args:
            initial_state: 可选的初始状态字典；为空时按全零状态初始化（CUDA 下走 ``memset_async``）。
        """
        ...

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """解码单个连续码本块或隐空间 patch 块。

        Args:
            codes_or_latent: 当前待解码的一批帧（形状由具体模型声码器约定）。
            frame_offset: 当前块首帧在本次请求中的绝对帧序号。
            is_final: 是否为本次请求的最后一块（用于带 lookahead 窗口的声码器吐出尾部采样点）。

        Returns:
            单声道 ``float32`` PCM 波形一维数组；若仍在攒 lookahead 可返回空数组。
        """
        ...

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """导出当前声码器内部状态的主机独立副本，仅用于 ``create_voice`` 预热持久化。"""
        ...

    def close(self) -> None:
        """幂等释放声码器持有的推理会话、设备缓冲与流资源。"""
        ...
