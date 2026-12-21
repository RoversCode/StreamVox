"""定义零反射结构化流式性能埋点数据结构。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class StreamTelemetry:
    """记录单次流式合成请求的结构化性能指标（零对象图反射，零热路径 I/O）。

    Args:
        prefill_ms: 参考与目标文本预填充阶段耗时（毫秒）。
        first_chunk_ms: 从启动流到首块有效音频产出的端到端延迟（毫秒，TTFB）。
        total_ms: 整次流式请求的总耗时（毫秒）。
        audio_seconds: 本次请求累计产出的音频时长（秒）。
        frames_generated: 主干自回归/扩散累计生成的帧数。
        chunks_emitted: 累计向调用方产出的非空音频块数量。
        ar_ms: 生产者（AR/Depth/DiT）累计执行耗时（毫秒）。
        vocoder_ms: 声码器线程累计解码耗时（毫秒）。
        prefix_cache_hit: 本次请求是否命中了 KV 前缀缓存。
        active_adapters: 本次请求实际激活的适配器标识元组。
        packet_schedule_ms: 已知的计划分包时长，最后一项重复到句尾。空元组表示未知。
    """

    prefill_ms: float = 0.0
    first_chunk_ms: float = 0.0
    total_ms: float = 0.0
    audio_seconds: float = 0.0
    frames_generated: int = 0
    chunks_emitted: int = 0
    ar_ms: float = 0.0
    vocoder_ms: float = 0.0
    prefix_cache_hit: bool = False
    active_adapters: tuple[str, ...] = ()
    packet_schedule_ms: tuple[float, ...] = ()

    @property
    def rtf(self) -> float:
        """计算实时率（Real-Time Factor）；无音频输出时返回 0.0。"""
        if self.audio_seconds <= 0.0:
            return 0.0
        return (self.total_ms / 1000.0) / self.audio_seconds

    def to_dict(self) -> dict[str, object]:
        """导出可 JSON 序列化的性能摘要字典。"""
        return {
            "prefill_ms": self.prefill_ms,
            "first_chunk_ms": self.first_chunk_ms,
            "total_ms": self.total_ms,
            "audio_seconds": self.audio_seconds,
            "rtf": self.rtf,
            "frames_generated": self.frames_generated,
            "chunks_emitted": self.chunks_emitted,
            "ar_ms": self.ar_ms,
            "vocoder_ms": self.vocoder_ms,
            "prefix_cache_hit": self.prefix_cache_hit,
            "active_adapters": list(self.active_adapters),
            "packet_schedule_ms": list(self.packet_schedule_ms),
        }
