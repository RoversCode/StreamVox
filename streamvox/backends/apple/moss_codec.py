"""Full FP32 MOSS Audio Tokenizer Nano, 48 kHz stereo and 16 independent codebooks."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from .checkpoint import load_component
from .precise import product

_SHAPE = ((4, 500), (2, 800), (2, 1200), (4, 1600))
_FIELDS = {"encoder", "decoder", "books", "input", "output", "down", "up"}


def patch(x, n):
    b, t, d = x.shape
    return x.reshape(b, t // n, n, d).transpose(0, 1, 3, 2).reshape(b, t // n, d * n)


def unpatch(x, n):
    b, t, d = x.shape
    return x.reshape(b, t, d // n, n).transpose(0, 1, 3, 2).reshape(b, t * n, d // n)


def attention_mask(n, context, start):
    age = mx.arange(n)[:, None] + context - mx.arange(context + n)[None, :]
    return (age >= 0) & (age < context) & (age <= start + mx.arange(n)[:, None])


def validate_codes(codes):
    data = np.asarray(codes)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if (
        data.ndim != 2
        or data.shape[1] != 16
        or data.dtype.kind not in "iu"
        or data.size
        and (data.min() < 0 or data.max() >= 1024)
    ):
        raise ValueError("MOSS 音频码需为 [帧数,16] 且每个值在 0 到 1023 之间")
    return data.astype(np.int32, copy=False)


def _state(reverse):
    sizes = [(1, 4, ctx, 64) for count, ctx in (_SHAPE[::-1] if reverse else _SHAPE) for _ in range(count)]
    return [(mx.zeros(s), mx.zeros(s)) for s in sizes]


def _affine(x, w):
    return product(x, w[0]) + w[1]


def _stage(x, stage, prior, start):
    w, layers, after = stage
    x = product(x, w)
    n = x.shape[1]
    context = prior[0][0].shape[2]
    mask = attention_mask(n, context, start)
    updated = []

    def heads(v):
        return v.reshape(1, n, 4, 64).transpose(0, 2, 1, 3)

    def rotate(v):
        return mx.fast.rope(heads(v), 64, traditional=True, base=10000.0, scale=1.0, offset=start)

    for (norm, qkv, out, a, norm2, up, down, b), (pk, pv) in zip(layers, prior, strict=True):
        y = mx.fast.layer_norm(x, *norm, 1e-5)
        q, k, v = mx.split(product(y, qkv), 3, axis=-1)
        k = mx.concatenate([pk, rotate(k)], axis=2)
        v = mx.concatenate([pv, heads(v)], axis=2)
        scores = product(rotate(q), k.swapaxes(-1, -2)) * 0.125
        z = product(mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1, precise=True), v)
        updated.append((mx.contiguous(k[:, :, n:]), mx.contiguous(v[:, :, n:])))
        x = x + product(z.transpose(0, 2, 1, 3).reshape(1, n, 256), out) * a
        h = product(mx.fast.layer_norm(x, *norm2, 1e-5), up)
        x = x + product(h * (1 + mx.erf(h * (2**-0.5))) * 0.5, down) * b
    return product(x, after), updated


def _network(x, net, cache, offset, *, encoder):
    cursor = 0
    updated = []
    for i, stage in enumerate(net):
        count = len(stage[1])
        factor = (4, 2, 2, 2)[i] if not encoder else (240, 2, 2, 2)[i]
        x = patch(x, factor) if encoder else unpatch(x, factor)
        rate = 32 >> i if encoder else 4 << i
        x, layer_cache = _stage(x, stage, cache[cursor : cursor + count], offset * rate)
        updated.extend(layer_cache)
        cursor += count
    return (patch(x, 4) if encoder else unpatch(x, 240)), updated


def _load(path, side):
    state = load_component(path, "moss_codec", _FIELDS)
    if (
        state["books"].shape != (16, 1024, 8)
        or state["books"].dtype != mx.float32
        or tuple(len(stage[1]) for stage in state[side]) != (4, 2, 2, 4)
    ):
        raise ValueError("MOSS 语音编解码器与模型不匹配")
    return state


class MossEncoder:
    """在 Metal 上提取参考声码。每个录音有独立的局部历史，随用随释放。"""

    providers = ()

    def __init__(self, path):
        state = _load(path, "encoder")
        self.net = state["encoder"]
        self.proj = state["input"]
        self.books = state["books"]
        self.down = state["down"]
        self.up = state["up"]

    def _encode(self, x, cache, pos):
        features, updated = _network(x, self.net, cache, pos, encoder=True)
        residual = _affine(features, self.proj)

        def normalize(t):
            return t / mx.maximum(mx.sqrt(mx.sum(t * t, axis=-1, keepdims=True)), 1.0e-12)

        ids = []
        for i, affine in enumerate(self.down):
            h = _affine(residual, affine)
            a, b = normalize(h), normalize(self.books[i])
            dist = mx.sum(a * a, axis=-1, keepdims=True) - 2 * product(a, b.T) + mx.sum(b * b, axis=-1)
            code = mx.argmin(dist, axis=-1)
            ids.append(code)
            quant = h + (self.books[i, code] - h)
            residual = residual - _affine(quant, (self.up[0][i], self.up[1][i]))
        return mx.stack(ids, axis=-1), updated

    def run(self, feeds, *, keep_outputs_on_device=False):
        y = feeds["waveform"]
        size = int(feeds["input_lengths"][0])
        if y.shape[:2] != (1, 2) or not 0 < size <= y.shape[-1] or not np.isfinite(y).all():
            raise ValueError("MOSS 参考必须是有效的双声道输入")
        # The upstream network zero-pads the input tensor but floor-divides
        # valid lengths. A partial frame is never part of the reference prefix.
        samples = size // 3840 * 3840
        if not samples:
            raise ValueError("参考音频不足一个完整的 80 ms 帧")
        stereo = np.ascontiguousarray(y[0, :, :samples].T)
        padded = stereo.reshape(-1, 7680)
        frames = []
        cache = _state(True)
        for start in range(0, len(padded), 16):
            chunk = mx.array(padded[start : start + 16], dtype=mx.float32).reshape(1, -1, 1)
            ids, cache = self._encode(chunk, cache, mx.array(start))
            mx.eval(ids, cache)
            frames.append(np.asarray(ids, dtype=np.int32))
        return {
            "audio_codes": np.concatenate(frames, axis=1),
            "audio_code_lengths": np.array([len(padded)], "i"),
        }

    def close(self):
        self.net = self.proj = self.books = self.down = self.up = None


class MossDecoder:
    """各层独立保存完整滑窗，只有最终立体声的单声道混合结果传回播放端。"""

    providers = ()
    backend = "mlx"
    sample_rate = 48000
    channels = 2
    num_quantizers = 16
    downsample_rate = 3840

    def __init__(self, path, warmup_sizes=(1, 2, 4)):
        self.path = path
        self.warmup_sizes = tuple(sorted(set(warmup_sizes)))
        self._step = None
        self.cache = None
        self.offset = 0
        self._closed = False

    def _decode(self, ids, prior, offset):
        embeddings = self.books[mx.arange(16)[:, None], ids.T]
        values = product(embeddings, self.up[0]) + self.up[1][:, None, :]
        latent = values[0]
        for i in range(1, 16):
            latent = latent + values[i]
        out, updated = _network(_affine(latent[None], self.proj), self.net, prior, offset, encoder=False)
        return mx.mean(out.reshape(-1, 2), axis=1), updated

    def warmup(self):
        if self._closed:
            raise RuntimeError("MOSS 声码器已关闭")
        if self._step is not None:
            return
        raw = _load(self.path, "decoder")
        self.net = raw["decoder"]
        self.books = raw["books"]
        self.up = raw["up"]
        self.proj = raw["output"]
        self._step = mx.compile(self._decode)
        self.reset()
        for n in self.warmup_sizes:
            self.decode_chunk(np.zeros((n, 16), "i"), frame_offset=self.offset)
        self.reset()

    def reset(self, initial_state=None):
        self.cache = _state(False)
        self.offset = 0
        if initial_state:
            self.offset = int(initial_state["offset"].item())
            restored = []
            for i, (k, v) in enumerate(self.cache):
                key, value = (initial_state[f"{prefix}_{i}"] for prefix in ("k", "v"))
                if key.shape != k.shape or value.shape != v.shape:
                    raise ValueError("MOSS 缓存维度不符")
                restored.append((mx.array(key, dtype=mx.float32), mx.array(value, dtype=mx.float32)))
            self.cache = restored

    def decode_chunk(self, codes_or_latent, *, frame_offset, is_final=False):
        data = validate_codes(codes_or_latent)
        if not data.size:
            return np.empty(0, "f")
        if self._step is None:
            self.warmup()
        rendered = []
        for start in range(0, len(data), 8):
            ids = mx.array(data[start : start + 8])
            wav, self.cache = self._step(ids, self.cache, mx.array(self.offset))
            mx.eval(wav, self.cache)
            self.offset += ids.shape[0]
            rendered.append(np.asarray(wav))
        result = rendered[0] if len(rendered) == 1 else np.concatenate(rendered)
        if len(result) != len(data) * 3840 or not np.isfinite(result).all():
            raise RuntimeError("MOSS 语音输出异常")
        return result

    def snapshot_state(self):
        return {
            "offset": np.array([self.offset], dtype=np.int64),
            **{
                f"{name}_{i}": np.asarray(val).copy()
                for i, pair in enumerate(self.cache)
                for name, val in zip(("k", "v"), pair, strict=True)
            },
        }

    def close(self):
        self._closed = True
        self._step = self.cache = self.net = self.books = self.proj = self.up = None
