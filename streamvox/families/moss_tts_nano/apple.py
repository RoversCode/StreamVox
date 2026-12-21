"""MOSS on one Metal stream. Only completed frames cross the host boundary."""

from __future__ import annotations

from dataclasses import asdict
import time

import numpy as np

from ...backends.apple import check_no_adapters
from ...backends.apple.inference_thread import InferenceThread
from ...backends.apple.moss_native import MossNetwork
from .gguf_runner import MossGenerationOptions


class MossAppleRunner:
    """在专用的 MLX 线程上分段生成完整的 16 路声码。"""

    active_adapter_ids = ()

    def __init__(self, path, config):
        self.worker = InferenceThread("moss")
        self.config = config
        self.rng = np.random.default_rng(1234)
        try:
            self.net = self.worker.call(MossNetwork, path)
        except BaseException:
            self.worker.close()
            raise

    def mount_adapters(self, mounts):
        """原生权重无法挂载 GGUF LoRA，在请求开始前明确拒绝。"""
        check_no_adapters(mounts)

    preload_adapters = mount_adapters

    def evict_adapter(self, voice_id):
        """移除角色时连同其只读前缀一起释放。"""
        self.worker.call(self.net.invalidate)

    def _step(self, opts):
        uniforms = self.rng.random(17).astype(np.float32) if opts.do_sample else np.zeros(17, dtype="f")
        frame = self.net.generate(uniforms, opts)
        if frame is None:
            # Only the slot draw was consumed on EOS. Keep segmented requests reproducible.
            if opts.do_sample:
                self.rng.bit_generator.advance(-16)
            return None
        return np.asarray(frame, dtype=np.int32).copy()

    def generate_frames(self, request, *, options, cancel_token=None, telemetry=None):
        """使用已核对的参考前缀预填充，流式产出可取消的音频帧。"""
        if len(request.full_rows) + options.max_new_frames > 32768:
            raise ValueError("MOSS 超出原始 32768 上下文")
        if options.seed is not None:
            self.rng = np.random.default_rng(options.seed)
        t = time.perf_counter()
        try:
            hit = self.worker.call(self.net.begin, request)
            if telemetry is not None:
                telemetry.prefix_cache_hit = hit
                telemetry.prefill_ms += (time.perf_counter() - t) * 1000.0
            for _ in range(options.max_new_frames):
                if cancel_token is not None and cancel_token.is_cancelled:
                    return
                frame = self.worker.call(self._step, options)
                if frame is None:
                    return
                yield frame
        finally:
            self.worker.call(self.net.reset)

    def warmup(self, warmup_request):
        """执行与生产路径一致的首帧计算，恢复随机状态并丢弃预热前缀。"""
        params = asdict(self.config.sample)
        params.pop("sample_mode")
        options = MossGenerationOptions(max_new_frames=1, **params)
        saved = self.rng.bit_generator.state
        try:
            return list(self.generate_frames(warmup_request, options=options))
        finally:
            self.rng.bit_generator.state = saved
            self.worker.call(self.net.invalidate)

    def close(self):
        """在模型所属的线程上释放权重和已编译的图。"""
        if self.net is not None:
            try:
                self.worker.call(self.net.close)
            finally:
                self.net = None
                self.worker.close()
