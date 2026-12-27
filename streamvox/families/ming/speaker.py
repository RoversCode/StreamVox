"""CAMPPlus 使用的 16 kHz、80 维 Kaldi log-mel 特征。"""

from functools import lru_cache

import numpy as np

from ...backends.ort import OrtSessionConfig, OrtSessionFactory


@lru_cache(maxsize=1)
def _filters():
    def mel(hz):
        return 1127.0 * np.log1p(hz / 700.0)

    frequencies = mel(np.arange(257, dtype=np.float32) * (16000 / 512))
    edges = np.linspace(mel(20.0), mel(8000.0), 82, dtype=np.float32)[:, None]
    rising = (frequencies - edges[:-2]) / (edges[1:-1] - edges[:-2])
    falling = (edges[2:] - frequencies) / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(rising, falling)), (np.hanning(400) ** 0.85).astype(np.float32)


def fbank(pcm: np.ndarray) -> np.ndarray:
    from scipy.fft import rfft

    if len(pcm) < 400:
        raise ValueError("参考音频不足一个 25 ms 分析窗口")
    filters, window = _filters()
    frames = np.lib.stride_tricks.sliding_window_view(pcm, 400)[::160]
    frames = frames - frames.mean(axis=1, keepdims=True)
    frames[:, 1:] -= 0.97 * frames[:, :-1]
    frames[:, 0] *= 0.03
    fft = rfft(frames * window, n=512, axis=-1)
    power = fft.real**2 + fft.imag**2
    feat = np.log(np.maximum(power @ filters.T, np.finfo(np.float32).eps))
    return (feat - feat.mean(0, keepdims=True)).astype(np.float32)


class SpeakerEncoder:
    def __init__(self, path):
        self.session = OrtSessionFactory.create(path, OrtSessionConfig(backend="cpu", intra_op_threads=2))
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, pcm):
        return self.session.run(None, {self.input_name: fbank(pcm)[None]})[0].reshape(-1)
