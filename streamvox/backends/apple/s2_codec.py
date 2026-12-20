"""在 Apple Silicon 上执行 S2-Pro 的真流式音频解码器。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import is_checkpoint, load_component
from .weights import read_weights
from .precise import projection

_DECODER = "5781be7bb9ed6ddef4a6182dd1cfe416d3cdfe10504fdd752790e31bed05bf84"
_QUANTIZER = "model.quantizer."
_CACHE = "quantizer_post_transformer_"
_MODEL = "model.decoder.model."


def causal_transpose(x, weight, bias, stride, prior):
    """Carry the right-hand overlap *before* bias. One addition per output."""
    b, n, _ = x.shape
    left, right = mx.split(projection(x, weight), 2, axis=-1)
    state = right[:, -1].reshape(b, stride, -1).transpose(0, 2, 1)
    carried = prior.transpose(0, 2, 1).reshape(b, 1, -1)
    samples = left + mx.concatenate([carried, right[:, :-1]], axis=1)
    return samples.reshape(b, n * stride, -1) + bias, state


class S2Codec:
    """保留 S2-Pro 的 128 帧注意力窗口、连续位置和全部卷积历史。

    每帧产生 2048 个采样点。最后不足 21 帧时只计算有效帧，历史由上层会话管理。
    """

    def __init__(self, path):
        if not mx.metal.is_available():
            raise RuntimeError("Metal 不可用")
        self.dtype = mx.float16
        if is_checkpoint(path):
            state = load_component(path, "s2_decoder", {"books", "mats", "rotary", "w"})
            self.books = state["books"]
            self.mats = state["mats"]
            self.rotary = state["rotary"]
            self.w = state["w"]
            if len(self.mats) != 44 or len(self.books) != 10:
                raise ValueError("S2-Pro 解码器的码本或投影不完整")
            self.dtype = self.mats[0].dtype
            if self.dtype not in (mx.float16, mx.float32) or any(a.dtype != self.dtype for a in self.mats):
                raise ValueError("S2-Pro 解码器的投影精度不一致")
        else:
            self._from_onnx(path)
        self._step = mx.compile(self._decode)

    def _from_onnx(self, path):
        w, mat = read_weights(
            Path(path),
            _DECODER,
            constants=frozenset(["/Constant_51_output_0"]),
            half_precision=True,
        )
        # 旋转表取自原始导出图，始终保留 FP32。
        self.rotary = w.pop("/Constant_51_output_0")
        self.mats = [w.pop(name) for name in mat]
        if len(self.mats) != 44:
            raise ValueError("S2 解码器矩阵数量不符 " + str(len(self.mats)))
        # 语义码一路，声学码九路，每个码本对应独立的投影和偏置。
        self.books = []
        for i in range(10):
            name = _QUANTIZER + (
                "semantic_quantizer.quantizers.0." if i == 0 else "quantizer.quantizers." + str(i - 1) + "."
            )
            seq = 4582 if i == 0 else 4589 + (i - 1) * 3
            self.books.append(
                (
                    w.pop(name + "codebook.weight"),
                    w.pop("onnx::Conv_" + str(seq)).squeeze(2).T,
                    w.pop(name + "out_proj.bias"),
                )
            )
        self.w = {}
        for k in list(w):
            v = w.pop(k)
            if v.ndim == 3:
                size = v.shape[0]
                v = v.transpose(0, 2, 1)
                if (".upsample." in k and ".0.conv.weight" in k and not "dwconv" in k) or (
                    k.startswith(_MODEL) and k.count(".block.") == 1 and ".block.1.conv.weight" in k
                ):
                    v = v.reshape(size, -1)
            self.w[k] = mx.contiguous(v)
            if v.size >= 500000:
                mx.eval(self.w[k])
        mx.eval(self.books, self.mats, self.w, self.rotary)

    def close(self):
        self._step = None

    def _transform(self, codes, feeds, out, position, count):
        n = codes.shape[-1]

        def code(i):
            book, matrix, bias = self.books[i]
            return projection(book[mx.minimum(codes[:, i], book.shape[0] - 1)], matrix) + bias

        x = code(1)
        for i in range(2, 10):
            x = x + code(i)
        x = code(0) + x
        rot = self.rotary[mx.arange(n) + position, None]

        def rotate(a):
            a = a.reshape(1, n, 16, 32, 2)
            left = a[..., 0] * rot[..., 0] - a[..., 1] * rot[..., 1]
            right = a[..., 1] * rot[..., 0] + a[..., 0] * rot[..., 1]
            return (
                mx.stack([left, right], axis=-1).astype(self.dtype).reshape(1, n, 16, 64).transpose(0, 2, 1, 3)
            )

        def norm(a, name):
            return mx.fast.rms_norm(a, self.w[name], 1e-5)

        keys = feeds[_CACHE + "k_cache"]
        values = feeds[_CACHE + "v_cache"]
        # 每个查询仅关注左侧已经填充的历史和本窗口截至当前位置的帧。
        mask = mx.arange(128 + n)[None, :]
        ix = mx.arange(n)[:, None]
        mask = (mask >= mx.maximum(ix + 1, 128 - count)) & (mask <= ix + 128)
        ks = []
        vs = []
        for i in range(8):
            layer = _QUANTIZER + f"post_module.layers.{i}."
            y = norm(x, layer + "attention_norm.weight")
            qkv, proj, gate, up, down = self.mats[i * 5 : i * 5 + 5]
            q, k, v = mx.split(projection(y, qkv), 3, axis=-1)
            q = rotate(q)
            k = mx.concatenate([keys[i : i + 1], rotate(k)], axis=2)
            v = mx.concatenate([values[i : i + 1], v.reshape(1, n, 16, 64).transpose(0, 2, 1, 3)], axis=2)
            ks.append(k[:, :, -128:])
            vs.append(v[:, :, -128:])
            z = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            x = (
                x
                + projection(z.transpose(0, 2, 1, 3).reshape(1, n, -1), proj)
                * self.w[layer + "attention_layer_scale.gamma"]
            )
            y = norm(x, layer + "ffn_norm.weight")
            g = projection(y, gate)
            x = (
                x
                + projection(g * mx.sigmoid(g) * projection(y, up), down)
                * self.w[layer + "ffn_layer_scale.gamma"]
            )
        out[_CACHE + "k_cache"] = mx.concatenate(ks)
        out[_CACHE + "v_cache"] = mx.concatenate(vs)
        return norm(x, _QUANTIZER + "post_module.norm.weight")

    def _vocode(self, x, feeds, out):
        w = self.w

        def conv(x, name, key, dilation=1, groups=1):
            layer = w[name + ".weight"]
            h = feeds[key].transpose(0, 2, 1)
            x = mx.concatenate([h, x], axis=1)
            out[key] = mx.contiguous(x[:, -h.shape[1] :].transpose(0, 2, 1))
            return mx.conv1d(x, layer, dilation=dilation, groups=groups) + w[name + ".bias"]

        def up(x, name, stride, key=None):
            b, n, _ = x.shape
            weight, bias = w[name + ".weight"], w[name + ".bias"]
            if key is not None:
                y, out[key] = causal_transpose(x, weight, bias, stride, feeds[key])
                return y
            return projection(x, weight).reshape(b, n * stride, -1) + bias

        def snake(x, name):
            alpha = w[name + ".alpha"]
            z = mx.sin(x * alpha)
            return x + z * z * mx.reciprocal(alpha)

        for i in range(2):
            layer = _QUANTIZER + f"upsample.{i}."
            x = up(x, layer + "0.conv", 2)
            p = layer + "1."
            h = conv(x, p + "dwconv.conv", f"quant_up_convnext_{i}_dwconv", groups=1024)
            h = mx.fast.layer_norm(h, w[p + "norm.weight"], w[p + "norm.bias"], 1e-6)
            h = projection(h, self.mats[40 + i * 2]) + w[p + "pwconv1.bias"]
            h = h * (1 + mx.erf(h / 1.4142135381698608)) * 0.5
            h = projection(h, self.mats[41 + i * 2]) + w[p + "pwconv2.bias"]
            x = x + h * w[p + "gamma"]
        x = conv(x, _MODEL + "0.conv", "decoder_initial_conv")
        for i, s in enumerate([8, 8, 4, 2]):
            layer = _MODEL + f"{i + 1}.block."
            x = up(snake(x, layer + "0"), layer + "1.conv", s, f"decoder_block_{i}_transconv")
            for j, dilation in enumerate((1, 3, 9)):
                r = layer + f"{j + 2}.block."
                y = conv(snake(x, r + "0"), r + "1.conv", f"decoder_block_{i}_residual_{j}_conv_a", dilation)
                x = x + (
                    projection(snake(y, r + "2"), w[r + "3.conv.weight"][:, 0, :].T) + w[r + "3.conv.bias"]
                )
        return mx.tanh(conv(snake(x, _MODEL + "5"), _MODEL + "6.conv", "decoder_final_conv")).transpose(0, 2, 1)

    def _decode(self, codes, history, position, count):
        out = {}
        x = self._transform(codes, history, out, position, count)
        wav = self._vocode(x, history, out)
        return wav.astype(mx.float32), out

    def _overlap_bias(self, i):
        return self.w[_MODEL + f"{i + 1}.block.1.conv.bias"].reshape(1, -1, 1)

    def portable(self, state):
        # The shared ONNX VoiceProfile stores the biased tail. Convert only
        # when crossing that interface, never between native chunks.
        snapshot = dict(state)
        for i in range(4):
            key = f"decoder_block_{i}_transconv"
            if isinstance(state[key], mx.array):
                snapshot[key] = state[key] + self._overlap_bias(i)
        return snapshot

    def run(self, feeds: dict[str, np.ndarray], state=None):
        frames = int(feeds["valid_frames"][0])
        if not 0 < frames <= 21:
            raise ValueError("S2-Pro 解码帧数越界")
        if state is None:
            state = feeds
        position = int(state[_CACHE + "position"][0])
        count = int(state[_CACHE + "cache_len"][0])
        if position < 0 or position + frames > self.rotary.shape[0] or not 0 <= count <= 128:
            raise ValueError("S2-Pro 旋转位置索引超出模型范围")
        # 参考和重置时只上传一份历史。连续合成时保留键值和卷积历史在 Metal 上，
        # 只在导出角色、切回 CPU 或输出 PCM 时转成主机数组。
        history = {
            name: value if isinstance(value, mx.array) else mx.array(value, dtype=self.dtype)
            for name, value in state.items()
            if name not in ("indices_chunk", "valid_frames", _CACHE + "position", _CACHE + "cache_len")
        }
        if position:
            for i in range(4):
                key = f"decoder_block_{i}_transconv"
                if not isinstance(state[key], mx.array):
                    history[key] = history[key] - self._overlap_bias(i)
        codes = mx.array(feeds["indices_chunk"][:, :, :frames], dtype=mx.int32)
        wav, out = self._step(codes, history, mx.array(position), mx.array(count))
        mx.eval(wav, out)
        audio = np.asarray(wav)
        if not np.isfinite(audio).all():
            raise RuntimeError("S2-Pro 解码输出出现非有限值")
        out[_CACHE + "cache_len"] = np.array([min(128, count + frames)], dtype=np.int64)
        out[_CACHE + "position"] = np.array([position + frames], dtype=np.int64)
        return audio, out
