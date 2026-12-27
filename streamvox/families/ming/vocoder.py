"""因果 AudioVAE 解码器。线性插值只留最后一个输入点，重叠相加只留末窗。"""

from __future__ import annotations

import numpy as np

from .transformer import Qwen


class Interpolator:
    def __init__(self, xp):
        self.xp = xp
        self.last = None

    def push(self, x, final):
        xp = self.xp
        start = 0
        if self.last is not None:
            x = xp.concatenate([self.last, x], axis=0)
            start = 2
        if not len(x):
            return x
        self.last = x[-1:]
        # align_corners=False。下一个点未知时仅延后两帧，结束时复制右边界。
        stop = 4 * len(x) - (0 if final else 2)
        times = (xp.arange(start, stop, dtype=xp.float32) + 0.5) * 0.25 - 0.5
        indices = xp.floor(times).astype(xp.int32)
        t = (times - indices.astype(xp.float32))[:, None]
        y = x.astype(xp.float32)
        a = y[xp.clip(indices, 0, len(x) - 1)]
        b = y[xp.clip(indices + 1, 0, len(x) - 1)]
        return (a * (1.0 - t) + b * t).astype(x.dtype)


class OverlapAdd:
    def __init__(self, window):
        self.window = window
        self.hop = len(window) // 4
        self.skip = (len(window) - self.hop) // 2
        self.tail = np.zeros((2, 2 * self.skip), dtype=np.float32)

    def push(self, frames, final):
        valid = len(frames) * self.hop
        buf = np.zeros((2, valid + self.tail.shape[1]), dtype=np.float32)
        buf[:, : self.tail.shape[1]] = self.tail
        squared = self.window**2
        for i, frame in enumerate(frames):
            section = buf[:, i * self.hop : i * self.hop + len(self.window)]
            section[0] += frame * self.window
            section[1] += squared
        self.tail = buf[:, valid:].copy()
        stop = valid + (self.tail.shape[1] // 2 if final else 0)
        start = min(self.skip, stop)
        self.skip -= start
        wave, envelope = buf[:, start:stop]
        return wave / np.maximum(envelope, 1e-11)


class SilenceTail:
    """按 100 ms 检测句尾。先发出 300 ms，句中再次开口时原样补回剩余停顿。"""

    frame = 4410
    keep = 3 * frame

    def __init__(self):
        self.pending = np.empty(0, np.float32)
        self.partial = np.empty(0, np.float32)
        self.seen = self.sent = self.active_end = self.silent = 0

    @property
    def exhausted(self):
        # 仅处理 stop head 未触发且模型持续生成近乎数字零的情况。
        return self.active_end > 0 and self.silent >= 20

    def push(self, pcm, final=False):
        if not pcm.size and not final:
            return pcm
        analysis = np.concatenate((self.partial, pcm)) if self.partial.size else pcm
        size = len(analysis) // self.frame * self.frame
        for frame in analysis[:size].reshape(-1, self.frame):
            self.seen += self.frame
            amp = np.abs(frame)
            if amp.mean() > 1e-3:
                self.active_end = self.seen
            self.silent = self.silent + 1 if amp.max() < 2e-4 else 0
        self.partial = analysis[size:].copy()
        if final and self.partial.size and np.abs(self.partial).mean() > 1e-3:
            self.active_end = self.seen + len(self.partial)
        data = np.concatenate((self.pending, pcm)) if self.pending.size else pcm
        n = min(len(data), self.active_end + self.keep - self.sent)
        self.sent += n
        self.pending = data[n:].copy()
        return data[:n]


class MingVocoder:
    sample_rate = 44100

    def __init__(self, weights):
        self.w = weights
        self.decoder = Qwen(weights, "audio.decoder.decoder", window=64)
        self.window = weights.as_numpy(weights["audio.decoder.head.istft.window"])

    def reset(self, initial_state=None):
        if initial_state and set(initial_state) != {"trim_silence"}:
            raise ValueError("Ming 仅支持从句首解码")
        self.silence = SilenceTail() if initial_state and initial_state["trim_silence"] else None
        self.state = {}
        self.interp = Interpolator(self.w.xp)
        self.ola = OverlapAdd(self.window)

    def _spectrum(self, x):
        y = self.decoder(x[None], self.state)
        return self.w.linear("audio.decoder.head.out", y)[0]

    def decode_chunk(self, codes_or_latent, *, frame_offset, is_final=False):
        pcm = self._decode(codes_or_latent, is_final)
        return self.silence.push(pcm, is_final) if self.silence is not None else pcm

    def _decode(self, codes_or_latent, is_final):
        w, xp = self.w, self.w.xp
        if len(codes_or_latent):
            x = w.linear("audio.decoder.fc1", xp.array(codes_or_latent, dtype=w.dtype))
        else:
            x = xp.zeros((0, 896), dtype=w.dtype)
        x = self.interp.push(x, is_final)
        if not len(x):
            return self.ola.push([], is_final)
        mag, phase = xp.split(self._spectrum(x), 2, axis=-1)
        amp = xp.minimum(xp.exp(mag), 100.0)
        spec = amp * (xp.cos(phase) + 1j * xp.sin(phase))
        frames = np.fft.irfft(np.asarray(spec), n=len(self.window), axis=1).astype(np.float32)
        return self.ola.push(frames, is_final)

    def warmup(self):
        self.reset()
        if self.w.metal:
            self.decode_chunk(np.zeros((2, 64), np.float32), frame_offset=0, is_final=True)
            self.reset()

    def snapshot_state(self):
        return {}

    def close(self):
        self.state = self.interp = self.ola = self.silence = None
