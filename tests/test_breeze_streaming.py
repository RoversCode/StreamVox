"""验证统一双流异步流水线（UnifiedStreamingPipeline）的帧顺序、线程亲和性、零状态重置与取消排空。"""

from __future__ import annotations

from threading import Event, Thread, current_thread

import numpy as np
import pytest

from streamvox.pipeline.chunking import ChunkPolicy
from streamvox.pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline


class FakeVocoder:
    """在唯一持久 Vocoder 线程中运行并记录状态复位、帧偏移与音频副本隔离。"""

    sample_rate = 24000

    def __init__(self, *, gate: Event | None = None, fail_offset: int | None = None) -> None:
        self.gate = gate
        self.fail_offset = fail_offset
        self.started = Event()
        self.finished = Event()
        self.shared_audio = np.zeros((3,), dtype=np.float32)
        self.calls: list[dict[str, object]] = []
        self.workers: set[Thread] = set()
        self.reset_count = 0
        self.closed = False
        self._carry = 0.0

    def warmup(self) -> None:
        self.workers.add(current_thread())

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        self.workers.add(current_thread())
        self.reset_count += 1
        self._carry = 0.0 if initial_state is None else float(initial_state["carry"].item())

    def decode_chunk(self, codes: np.ndarray, *, frame_offset: int, is_final: bool = False) -> np.ndarray:
        self.workers.add(current_thread())
        self.started.set()
        try:
            if self.gate is not None:
                assert self.gate.wait(5), "假声码器没有收到继续执行信号。"
            if frame_offset == self.fail_offset:
                raise ValueError("模拟声码器失败。")
            self.calls.append({"codes": codes.copy(), "frame_offset": frame_offset, "is_final": is_final})
            value = self._carry + float(codes.sum()) + frame_offset
            self._carry = value
            self.shared_audio[:] = [value, float(frame_offset), 1.0 if is_final else 0.0]
            return self.shared_audio.copy()
        finally:
            self.finished.set()

    def snapshot_state(self) -> dict[str, np.ndarray]:
        return {"carry": np.asarray([self._carry], dtype=np.float32)}

    def close(self) -> None:
        self.workers.add(current_thread())
        self.closed = True


def test_frames_preserve_order_copies_and_single_worker_thread() -> None:
    """流式块严格保序、输出独立副本且全程在唯一持久 Vocoder 线程执行。"""
    vocoder = FakeVocoder()
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    try:
        pipeline.warmup_vocoder()

        def producer(token: CancellationToken):
            for idx in range(3):
                if token.is_cancelled:
                    return
                yield np.full((16,), idx + 1, dtype=np.int64)

        outputs = list(
            pipeline.run_stream(
                frame_producer=producer,
                chunk_policy=ChunkPolicy(steady_frames=1),
            )
        )
        assert len(outputs) == 3
        for idx, audio in enumerate(outputs):
            assert audio.dtype == np.float32
            assert not np.shares_memory(audio, vocoder.shared_audio)
            assert audio[1] == float(idx)
        assert len(vocoder.workers) == 1 and current_thread() not in vocoder.workers
    finally:
        pipeline.close()
    assert vocoder.closed is True


def test_new_request_reusing_pipeline_resets_to_zero_state() -> None:
    """复用同一流水线发起第二次请求时，声码器状态自动归零且不重建工作线程。"""
    vocoder = FakeVocoder()
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    try:
        def single_frame(val: int):
            def _produce(_token: CancellationToken):
                yield np.full((16,), val, dtype=np.int64)
            return _produce

        first = list(pipeline.run_stream(frame_producer=single_frame(1), chunk_policy=ChunkPolicy(steady_frames=1)))
        second = list(pipeline.run_stream(frame_producer=single_frame(0), chunk_policy=ChunkPolicy(steady_frames=1)))
        assert first[0][0] == 16.0
        assert second[0][0] == 0.0
        assert vocoder.reset_count == 2
        assert len(vocoder.workers) == 1
    finally:
        pipeline.close()


def test_worker_failure_propagates_cleanly() -> None:
    """后台 Vocoder 解码异常必须原样传播给消费方并安全结束流水线。"""
    vocoder = FakeVocoder(fail_offset=0)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    try:
        def producer(token: CancellationToken):
            for _ in range(3):
                if token.is_cancelled:
                    return
                yield np.zeros((16,), dtype=np.int64)

        with pytest.raises(ValueError, match="模拟声码器失败"):
            list(pipeline.run_stream(frame_producer=producer, chunk_policy=ChunkPolicy(steady_frames=1)))
    finally:
        pipeline.close()


def test_early_close_cancels_producer_and_drains_inflight_chunk() -> None:
    """提前关闭流式生成器时立刻取消 Producer 并排空在途声码器任务。"""
    gate = Event()
    vocoder = FakeVocoder(gate=gate)
    pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2)
    cancelled_seen = Event()

    def producer(token: CancellationToken):
        for idx in range(5):
            if token.is_cancelled:
                cancelled_seen.set()
                return
            yield np.full((16,), idx, dtype=np.int64)

    stream = pipeline.run_stream(frame_producer=producer, chunk_policy=ChunkPolicy(steady_frames=1))
    close_finished = Event()

    def consume_one_then_close():
        try:
            next(stream)
        finally:
            stream.close()
            close_finished.set()

    runner = Thread(target=consume_one_then_close)
    try:
        runner.start()
        assert vocoder.started.wait(5)
        gate.set()
        runner.join(timeout=5)
        assert close_finished.is_set()
        assert vocoder.finished.is_set()
    finally:
        gate.set()
        pipeline.close()
