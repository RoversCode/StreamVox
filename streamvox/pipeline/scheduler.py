"""提供单进程双线程双流异步流式流水线，彻底取代跨进程 multiprocessing(spawn) Worker。"""

from __future__ import annotations

from collections import deque
from concurrent.futures import Executor, Future, ThreadPoolExecutor, wait
import threading
import time
from typing import Callable, Iterator

import numpy as np

from ..stages.vocoder import StreamingVocoderStage
from .chunking import ChunkPolicy, ChunkScheduler
from .telemetry import StreamTelemetry


class CancellationToken:
    """线程安全取消令牌，用于在提前关闭生成器或发生异常时即刻中止生产循环。"""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        """发出取消信号（幂等）。"""
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        """返回当前令牌是否已被取消。"""
        return self._event.is_set()


class UnifiedStreamingPipeline:
    """跨 5 大模型家族共享的同进程异步流式流水线调度器。

    架构设计：
    1. **零跨进程 IPC**：废弃 Qwen3/S2-Pro/VoxCPM2 各自维护的 ``multiprocessing(spawn)``
       子进程与命名管道 pickle，消除双 CUDA Context 显存浪费与 ``if __name__ == "__main__"`` 束缚；
    2. **双流真并行**：主线程执行 Producer（AR/Depth/DiT，CUDA Stream 0），唯一持久单线程
       ``ThreadPoolExecutor(1)`` 独占执行 ``vocoder``（CUDA Stream 1 + 固定 CUDA Graph 线程亲和性）；
    3. **有界背压与零死锁取消**：通过 ``max_inflight_chunks`` 限制在途解码块数量，避免消费慢时
       内存无限膨胀；首块生成即收割以压低 TTFB；正常结束、提前 ``.close()`` 或任意一侧异常均严格
       排空在途 Vocoder 任务后再返回，防止设备缓冲竞态与状态污染。

    Args:
        vocoder: 实现 ``StreamingVocoderStage`` 协议的流式声码器。
        max_inflight_chunks: 允许同时排入 Vocoder 线程的最大在途块数，默认 2（双缓冲重叠）。
        thread_name_prefix: 持久声码器工作线程的名称前缀。
        frame_executor: 模型持有的单线程执行器。提供时可在当前块解码期间预取一帧。
        prefetch_first_chunk: 首包解码时是否同时计算下一帧。关闭可避免首包抢占同一块 GPU。
    """

    def __init__(
        self,
        vocoder: StreamingVocoderStage,
        *,
        max_inflight_chunks: int = 2,
        thread_name_prefix: str = "streamvox-vocoder",
        frame_executor: Executor | None = None,
        prefetch_first_chunk: bool = True,
    ) -> None:
        if isinstance(max_inflight_chunks, bool) or not isinstance(max_inflight_chunks, int) or max_inflight_chunks <= 0:
            raise ValueError("max_inflight_chunks 必须为正整数。")
        self.vocoder = vocoder
        self._frame_executor = frame_executor
        self._prefetch_first_chunk = prefetch_first_chunk
        self.max_inflight_chunks = max_inflight_chunks
        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=thread_name_prefix,
        )
        self._stream_lock = threading.Lock()
        self._closed = False

    def warmup_vocoder(self) -> None:
        """在唯一持久 Vocoder 工作线程中完成声码器预热与 CUDA Graph 捕获。"""
        self._ensure_open()
        assert self._executor is not None
        self._executor.submit(self.vocoder.warmup).result()

    def snapshot_vocoder_state(self) -> dict[str, np.ndarray]:
        """在唯一持久 Vocoder 工作线程中安全导出当前声码器状态快照（供 ``create_voice`` 预热用）。"""
        self._ensure_open()
        assert self._executor is not None
        return self._executor.submit(self.vocoder.snapshot_state).result()

    def prewarm_vocoder(
        self,
        codes_or_latent: np.ndarray,
        *,
        initial_state: dict[str, np.ndarray] | None = None,
        is_final: bool = True,
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """在持久 Vocoder 线程上使用参考编码预热声码器并返回音频与热态快照。

        Args:
            codes_or_latent: 参考音频编码块。
            initial_state: 可选初始状态。
            is_final: 预热调用是否传递 ``is_final`` 标记。

        Returns:
            ``(audio, state_snapshot)`` 二元组。
        """
        self._ensure_open()
        assert self._executor is not None

        def _task() -> tuple[np.ndarray, dict[str, np.ndarray]]:
            self.vocoder.reset(initial_state)
            audio = np.asarray(
                self.vocoder.decode_chunk(codes_or_latent, frame_offset=0, is_final=is_final),
                dtype=np.float32,
            )
            return audio, self.vocoder.snapshot_state()

        with self._stream_lock:
            self._ensure_open()
            return self._executor.submit(_task).result()

    def run_stream(
        self,
        *,
        frame_producer: Callable[[CancellationToken], Iterator[np.ndarray]],
        chunk_policy: ChunkPolicy,
        initial_vocoder_state: dict[str, np.ndarray] | None = None,
        telemetry: StreamTelemetry | None = None,
        emit_empty_final_flush: bool = False,
        stream_started_at: float | None = None,
    ) -> Iterator[np.ndarray]:
        """启动双流异步流式合成并逐块产出 ``float32`` PCM 音频。

        Args:
            frame_producer: 接收 ``CancellationToken`` 并逐帧产出码本/隐空间张量的生产者工厂。
            chunk_policy: 首包/稳态/tail-aware 分块策略。
            initial_vocoder_state: 可选声码器预热状态；为空时走零初始化。
            telemetry: 可选结构化埋点对象；传入后会原位填充耗时与吞吐指标。
            emit_empty_final_flush: 帧数恰好整除块大小时是否再向声码器发送一次空块 ``is_final=True``
                （适用于含 lookahead 延迟的声码器，如 Qwen3 StatefulDecoder）。
            stream_started_at: 可选 ``time.perf_counter()`` 起始时间戳，用于精确统计含 Prefill 的 TTFB。

        Yields:
            非空的 ``float32`` 连续 PCM 音频块数组。
        """
        self._ensure_open()
        if not self._stream_lock.acquire(blocking=False):
            raise RuntimeError("UnifiedStreamingPipeline 当前已有活动流式请求，禁止并发重入。")

        token = CancellationToken()
        scheduler = ChunkScheduler(chunk_policy)
        inflight: deque[Future[tuple[np.ndarray, float]]] = deque()
        producer_iter: Iterator[np.ndarray] | None = None
        prefetched: Future[tuple[np.ndarray | None, float]] | None = None
        start_time = time.perf_counter() if stream_started_at is None else float(stream_started_at)
        first_chunk_recorded = False
        total_samples = 0
        total_ar_s = 0.0
        total_vocoder_s = 0.0
        frames_generated = 0
        chunks_emitted = 0
        sample_rate = max(1, int(self.vocoder.sample_rate))

        try:
            self._ensure_open()
            assert self._executor is not None
            reset_failed = threading.Event()

            def _reset_job() -> None:
                try:
                    self.vocoder.reset(initial_vocoder_state)
                except BaseException:
                    reset_failed.set()
                    raise

            # 单线程执行器严格 FIFO：先排入 reset，再排入首个 decode_chunk；若 reset 失败则后续 decode 自动跳过。
            reset_future: Future[None] = self._executor.submit(_reset_job)
            producer_iter = iter(frame_producer(token))
            submitted_frame_offset = 0
            last_frame_shape: tuple[int, ...] | None = None
            last_frame_dtype: np.dtype | None = None

            def _submit_decode(chunk_arr: np.ndarray, offset: int, is_final: bool) -> None:
                assert self._executor is not None
                # 复制为独立连续块，避免生产侧复用帧缓冲导致并发写脏读。
                payload = np.array(chunk_arr, copy=True, order="C")

                def _decode_job() -> tuple[np.ndarray, float]:
                    if reset_failed.is_set() or token.is_cancelled:
                        return np.empty((0,), dtype=np.float32), 0.0
                    t0 = time.perf_counter()
                    pcm = self.vocoder.decode_chunk(payload, frame_offset=offset, is_final=is_final)
                    dt = time.perf_counter() - t0
                    return np.ascontiguousarray(pcm, dtype=np.float32), dt

                inflight.append(self._executor.submit(_decode_job))

            def _harvest_one() -> np.ndarray | None:
                nonlocal first_chunk_recorded, total_samples, total_vocoder_s, chunks_emitted
                # reset 在单线程 FIFO 中必先于一切 decode_job 完成，直接检验可确保 reset 异常绝不被吞或误解码。
                reset_future.result()
                pcm, dt = inflight.popleft().result()
                total_vocoder_s += dt
                if pcm.size == 0:
                    return None
                if not first_chunk_recorded:
                    first_chunk_recorded = True
                    if telemetry is not None:
                        telemetry.first_chunk_ms = (time.perf_counter() - start_time) * 1000.0
                total_samples += int(pcm.size)
                chunks_emitted += 1
                return pcm

            def _next_frame() -> tuple[np.ndarray | None, float]:
                assert producer_iter is not None
                started = time.perf_counter()
                item = next(producer_iter, None)
                return item, time.perf_counter() - started

            while not token.is_cancelled:
                if self._frame_executor is None:
                    frame, elapsed = _next_frame()
                else:
                    if prefetched is None:
                        prefetched = self._frame_executor.submit(_next_frame)
                    frame, elapsed = prefetched.result()
                    prefetched = None
                total_ar_s += elapsed
                if frame is None:
                    break

                frame_arr = np.asarray(frame)
                last_frame_shape = frame_arr.shape
                last_frame_dtype = frame_arr.dtype
                frames_generated += 1

                was_first = not scheduler.first_emitted
                chunk = scheduler.push_frame(frame_arr)
                if chunk is None:
                    continue

                chunk_len = int(chunk.shape[0])
                _submit_decode(chunk, submitted_frame_offset, False)
                submitted_frame_offset += chunk_len
                if (
                    self._frame_executor is not None
                    and (self._prefetch_first_chunk or not was_first)
                    and not token.is_cancelled
                ):
                    # 整块已经复制，可以安全地让生成器复用其工作缓冲。预取只允许一帧。
                    prefetched = self._frame_executor.submit(_next_frame)

                # 首块凑齐立刻收割并产出，把 TTFB 压缩到单块最小延迟；稳态保持双流并发重叠。
                if was_first or len(inflight) >= self.max_inflight_chunks:
                    audio = _harvest_one()
                    if audio is not None:
                        yield audio

            # 正常结束且未取消：刷出剩余尾帧或按需发送空尾部 flush 触发 lookahead 输出。
            if not token.is_cancelled:
                final_chunk = self._build_final_chunk(
                    scheduler=scheduler,
                    emit_empty_final_flush=emit_empty_final_flush,
                    frames_generated=frames_generated,
                    last_frame_shape=last_frame_shape,
                    last_frame_dtype=last_frame_dtype,
                )
                if final_chunk is not None:
                    _submit_decode(final_chunk, submitted_frame_offset, True)
                    submitted_frame_offset += int(final_chunk.shape[0])

                # 确保 reset 阶段异常即使在零帧情况下也会正确上抛。
                reset_future.result()
                while inflight:
                    audio = _harvest_one()
                    if audio is not None:
                        yield audio
        finally:
            token.cancel()
            if prefetched is not None:
                prefetched.cancel()
                wait([prefetched])
            if producer_iter is not None:
                close_producer = getattr(producer_iter, "close", None)
                if callable(close_producer):
                    try:
                        if self._frame_executor is None:
                            close_producer()
                        else:
                            self._frame_executor.submit(close_producer).result()
                    except Exception:
                        pass
            # 先尝试取消尚未开始执行的排队解码任务，避免早停浪费重型 Vocoder 算力，再等待在途任务排空。
            pending_futures = []
            if "reset_future" in locals():
                pending_futures.append(reset_future)
            for fut in inflight:
                fut.cancel()
                pending_futures.append(fut)
            if pending_futures:
                wait(pending_futures)
            inflight.clear()

            if telemetry is not None:
                telemetry.total_ms = (time.perf_counter() - start_time) * 1000.0
                telemetry.ar_ms = total_ar_s * 1000.0
                telemetry.vocoder_ms = total_vocoder_s * 1000.0
                telemetry.frames_generated = frames_generated
                telemetry.chunks_emitted = chunks_emitted
                telemetry.audio_seconds = total_samples / float(sample_rate)

            self._stream_lock.release()

    @staticmethod
    def _build_final_chunk(
        *,
        scheduler: ChunkScheduler,
        emit_empty_final_flush: bool,
        frames_generated: int,
        last_frame_shape: tuple[int, ...] | None,
        last_frame_dtype: np.dtype | None,
    ) -> np.ndarray | None:
        """汇总流末尾剩余尾帧，或在启用 lookahead 刷新时构造零帧终结块。"""
        tail = scheduler.flush()
        if tail is not None:
            return tail
        if not emit_empty_final_flush or frames_generated <= 0:
            return None
        if last_frame_shape is None or last_frame_dtype is None:
            return None
        return np.empty((0, *last_frame_shape), dtype=last_frame_dtype)

    def close(self) -> None:
        """幂等关闭流水线：等待在途任务结束后在持久 Vocoder 线程关闭声码器并退出线程池。"""
        if self._closed:
            return
        if not self._stream_lock.acquire(blocking=False):
            raise RuntimeError("UnifiedStreamingPipeline 仍有活动请求，请先关闭音频生成器再关闭流水线。")
        try:
            self._closed = True
            executor = self._executor
            self._executor = None
            if executor is not None:
                try:
                    executor.submit(self.vocoder.close).result()
                finally:
                    executor.shutdown(wait=True)
        finally:
            self._stream_lock.release()

    def _ensure_open(self) -> None:
        """拒绝对已关闭流水线发起新操作。"""
        if self._closed or self._executor is None:
            raise RuntimeError("UnifiedStreamingPipeline 已关闭。")
