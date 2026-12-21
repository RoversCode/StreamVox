"""通过 Metal 执行两款 Qwen3-TTS 共用的流式解码网络。只接受固定版本的模型。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import is_checkpoint, load_component
from .weights import read_weights
from .precise import projection

_DECODER = "2719584cc7b3cde20a998f31ef2c2de07023e7f13fcf06b43ac9779e6ad44ab2"


def sliding_mask(prior, count):
    """The official decoder attends to the last 72 positions *per query*."""
    distance = mx.arange(prior, prior + count)[:, None] - mx.arange(prior + count)[None, :]
    return (distance >= 0) & (distance < 72)


class QwenCodec:
    """直接读取预打包的码本、8 层因果 Transformer 和 1920 倍采样声码器。

    输入输出包含与 SDK 相同的 72 帧 K/V、4 帧预读和卷积历史，音色文件无需转换。
    由流水线的持久声码器线程独占，流内历史不拷回主机。
    """

    def __init__(self, model: str | Path):
        if not mx.metal.is_available():
            raise RuntimeError("Metal 不可用")
        dtype = mx.float16
        self.dt = dtype
        if is_checkpoint(model):
            state = load_component(model, "qwen_decoder", {"books", "mats", "rotary", "snake", "w"})
            self.books = state["books"]
            self.mats = state["mats"]
            self.rotary = state["rotary"]
            self.snake = state["snake"]
            self.w = state["w"]
            self.dt = self.mats[0].dtype
        else:
            self._from_onnx(model)
        self._predict = mx.compile(self._transform)
        self._synthesize = mx.compile(self._vocode)
        self._causal_decode = mx.compile(self._decode)
        self.reset()

    def _from_onnx(self, model):
        dtype = mx.float16
        w, mat = read_weights(Path(model), _DECODER, constants=frozenset(["onnx::Expand_631"]))
        # 使用导出图中的旋转频率与原始矩阵拓扑顺序。
        self.rotary = w.pop("onnx::Expand_631").reshape(-1).astype(mx.float32)
        self.mats = [w.pop(name).astype(dtype) for name in mat]
        if len(self.mats) != 62:
            raise ValueError("Qwen3-TTS 解码矩阵数量不符")
        # SnakeBeta 每层两组独立参数。先在 FP32 中计算一次指数，避免逐块重复。
        self.snake = []
        for i in [5099] + [5107 + 50 * t + 7 * j for t in range(4) for j in range(7)]:
            ab = [mx.exp(w.pop("onnx::Exp_" + str(i + a)).reshape(-1).astype(mx.float32)) for a in [0, 2]]
            self.snake.append((ab[0].astype(dtype), (1 / (ab[1] + 1.1920928955078125e-07)).astype(dtype)))
        # 由原图的簇频次和向量总和还原码本。参考声码和其余十五路各有一个投影。
        self.books = []
        for i in range(16):
            name = (
                "part1.quantizer.rvq_"
                + ("first.vq.layers.0" if i == 0 else f"rest.vq.layers.{i - 1}")
                + "._codebook."
            )
            n = w.pop(name + "cluster_usage").astype(mx.float32)
            emb = w.pop(name + "embedding_sum").astype(mx.float32) / mx.maximum(
                n[:, None], 1.0013580322265625e-05
            )
            self.books.append(emb.astype(dtype))
        self.w = {}
        for name, val in w.items():
            if val.ndim == 4:
                val = val.squeeze(2).transpose(0, 2, 1).reshape(val.shape[0], -1)
            elif val.ndim == 3:
                val = val.transpose(0, 2, 1)
            val = val.astype(dtype)
            self.w[name] = mx.contiguous(val)
        mx.eval(self.w, self.books, self.snake, self.mats, self.rotary)

    def _dense(self, x, name):
        return projection(x, self.w[name + ".weight"][:, 0, :].T) + self.w[name + ".bias"]

    def _causal(self, x, name, dilation=1, groups=1, context=None):
        k = self.w[name + ".weight"]
        count = dilation * (k.shape[1] - 1)
        if context is not None and name in context[0]:
            x = mx.concatenate([context[0][name], x], axis=1)
        else:
            x = mx.pad(x, ((0, 0), (count, 0), (0, 0)))
        if context is not None:
            context[1][name] = x[:, -count:]
        return mx.conv1d(x, k, dilation=dilation, groups=groups) + self.w[name + ".bias"]

    def _upsample(self, x, name, stride, context=None):
        # 转置卷积的核长恰为步长或其两倍。一次矩阵乘法后把相邻半窗重叠相加，
        # 裁去输出右侧超出的尾部，与原图的 ConvTranspose 和 Slice 等价。
        v = projection(x, self.w[name + ".weight"])
        b, n, _ = v.shape
        bias = self.w[name + ".bias"]
        if v.shape[-1] == 2 * stride * bias.shape[0]:
            left, right = mx.split(v, 2, axis=-1)
            if context is not None:
                context[1][name] = right[:, -1:]
            if context is not None and name in context[0]:
                v = left + mx.concatenate([context[0][name], right[:, :-1]], axis=1)
            else:
                v = left + mx.pad(right[:, :-1], ((0, 0), (1, 0), (0, 0)))
        return v.reshape(b, n * stride, -1) + bias

    def _transform(self, codes, history, keys, values, offset=None):
        # 保持导出图逐个相加的顺序，避免不同规约顺序改变 FP16 结果。
        n = codes.shape[1]
        rest = self.books[1][codes[:, :, 1]]
        for i in range(2, 16):
            rest = rest + self.books[i][codes[:, :, i]]
        first = self.books[0][codes[:, :, 0]]
        emb = projection(first, self.w["part1.quantizer.rvq_first.output_proj.weight"][:, 0, :].T) + projection(
            rest, self.w["part1.quantizer.rvq_rest.output_proj.weight"][:, 0, :].T
        )
        joined = mx.concatenate([history.transpose(0, 2, 1), emb], axis=1)
        pre = joined[:, -2:, :].transpose(0, 2, 1)
        x = self._causal(joined, "part1.pre_conv.conv")[:, -n:]
        x = projection(x, self.mats[0]) + self.w["part2.trans.input_proj.bias"]
        prev = keys[0].shape[2]
        pos = mx.arange(prev, prev + n) if offset is None else offset + mx.arange(n)
        mask = "causal" if offset is None else sliding_mask(prev, n)
        phase = pos[:, None] * self.rotary
        phase = mx.concatenate([phase, phase], -1)
        cos = mx.cos(phase).astype(self.dt)
        sin = mx.sin(phase).astype(self.dt)

        def rotate(x):
            a, b = mx.split(x, 2, axis=-1)
            return x * cos + mx.concatenate([-b, a], axis=-1) * sin

        def norm(x, k):
            return mx.fast.rms_norm(x, self.w[k], 1.0e-5 if offset is not None else 1.0013580322265625e-05)

        ks = []
        vs = []
        for i in range(8):
            layer = f"part2.trans.layers.{i}."
            y = norm(x, layer + "input_layernorm.weight")
            q, k, v, output, gate, up, down = self.mats[1 + i * 7 : 8 + i * 7]
            q, k, v = ((projection(y, a)).reshape(1, n, 16, 64).transpose(0, 2, 1, 3) for a in (q, k, v))
            k = mx.concatenate([keys[i], rotate(k)], axis=2)
            v = mx.concatenate([values[i], v], axis=2)
            ks.append(mx.contiguous(k[:, :, -72:]))
            vs.append(mx.contiguous(v[:, :, -72:]))
            if offset is None:
                k, v = ks[-1], vs[-1]
            y = mx.fast.scaled_dot_product_attention(rotate(q), k, v, scale=0.125, mask=mask)
            x = (
                x
                + (projection(y.transpose(0, 2, 1, 3).reshape(1, n, -1), output))
                * self.w[layer + "self_attn_layer_scale.scale"]
            )
            y = norm(x, layer + "post_attention_layernorm.weight")
            z = projection(y, gate)
            x = (
                x
                + (projection((z * mx.sigmoid(z) * (projection(y, up))), down))
                * self.w[layer + "mlp_layer_scale.scale"]
            )
        x = (
            projection(norm(x, "part2.trans.norm.weight"), self.mats[57])
            + self.w["part2.trans.output_proj.bias"]
        )
        return x, pre, ks, vs

    def _vocode(self, x, context=None):
        for i in range(2):
            name = f"part3.upsample.{i}."
            x = self._upsample(x, name + "0.conv", 2, context=context)
            p = name + "1."
            h = self._causal(x, p + "dwconv.conv", groups=1024, context=context)
            h = mx.fast.layer_norm(h, self.w[p + "norm.weight"], self.w[p + "norm.bias"], 1e-6)
            h = projection(h, self.mats[58 + i * 2]) + self.w[p + "pwconv1.bias"]
            h = h * (1 + mx.erf(h / (2.0**0.5 if context is not None else 1.4140625))) * 0.5
            h = projection(h, self.mats[59 + i * 2]) + self.w[p + "pwconv2.bias"]
            x = x + h * self.w[p + "gamma"]
        x = self._causal(x, "part3.decoder.0.conv", context=context)
        snakes = iter(self.snake)

        def snake(x):
            a, b = next(snakes)
            z = mx.sin(x * a)
            return x + z * z * b

        for i, s in enumerate((8, 5, 4, 3)):
            layer = f"part3.decoder.{i + 1}.block."
            x = self._upsample(snake(x), layer + "1.conv", s, context=context)
            for j, dilation in enumerate((1, 3, 9)):
                r = layer + str(j + 2) + "."
                h = self._causal(snake(x), r + "conv1.conv", dilation, context=context)
                x = x + self._dense(snake(h), r + "conv2.conv")
        return mx.clip(self._causal(snake(x), "part3.decoder.6.conv", context=context), -1, 1)[:, :, 0]

    def _decode(self, codes, pre, keys, values, offset, history):
        x, pre, keys, values = self._transform(codes, pre, keys, values, offset)
        updated = {}
        wav = self._vocode(x, (history, updated))
        return wav, pre, keys, values, x, updated

    def reset(self, initial_state=None):
        self._offset = 0
        self._history = {}
        if initial_state and "apple_frame_position" in initial_state:
            self._offset = int(initial_state["apple_frame_position"].item())
            self._history = {
                k.removeprefix("apple_state_"): mx.array(v, dtype=self.dt)
                for k, v in initial_state.items()
                if k.startswith("apple_state_")
            }
            if len(self._history) != 20 or self._offset < 0:
                raise ValueError("Qwen 声码器历史状态缺失")

    def snapshot(self):
        return {
            "apple_frame_position": np.array([self._offset], dtype=np.int64),
            **{"apple_state_" + k: np.asarray(v).copy() for k, v in self._history.items()},
        }

    def stream(self, feed):
        # A causal convolution never needs future frames. Cache its actual input
        # taps, including the overlap from every transposed convolution.
        def get(k):
            a = feed[k]
            return a.astype(self.dt) if isinstance(a, mx.array) else mx.array(a, dtype=self.dt)

        codes = mx.array(feed["audio_codes"], dtype=mx.int32)
        n = codes.shape[1]
        if n <= 0:
            raise ValueError("Empty causal decoder chunk")
        keys = [get(f"past_key_{i}") for i in range(8)]
        values = [get(f"past_value_{i}") for i in range(8)]
        offset = mx.array(self._offset, dtype=mx.int32)
        wav, pre, keys, values, x, state = self._causal_decode(
            codes, get("pre_conv_history"), keys, values, offset, self._history
        )
        # Retain the standard fields as well so newly enrolled voices are portable.
        latent = mx.concatenate([get("latent_buffer"), x.transpose(0, 2, 1)], axis=2)[:, :, -4:]
        arrays = [wav, pre, latent, latent, *keys, *values]
        mx.eval(arrays, state)
        samples = np.asarray(wav, dtype=np.float32)
        if not np.isfinite(samples).all() or samples.size != n * 1920:
            raise RuntimeError("Qwen3 声码器输出异常")
        self._offset += n
        self._history = state
        return [samples, np.array([n * 1920], dtype=np.int64), *arrays[1:]]

    def close(self):
        self._predict = self._synthesize = self._causal_decode = None
        self.reset()

    def run(self, feed):
        """按原始 ONNX 图的输出顺序返回音频、样本数、历史与 K/V。"""

        def get(k):
            v = feed[k]
            return v if isinstance(v, mx.array) else mx.array(v, dtype=self.dt)

        codes = mx.array(feed["audio_codes"], dtype=mx.int32)
        pre = get("pre_conv_history")
        keys = [get(f"past_key_{i}") for i in range(8)]
        values = [get(f"past_value_{i}") for i in range(8)]
        if codes.shape[1]:
            x, pre, keys, values = self._predict(codes, pre, keys, values)
        else:
            # 整除分块时仍有 4 帧预读区要播放。最后一次不再执行零长度卷积。
            x = mx.zeros((1, 0, 1024), dtype=self.dt)
        out = mx.concatenate([get("latent_buffer").transpose(0, 2, 1), x], axis=1)
        valid = out.shape[1] if bool(feed["is_last"][0]) else max(out.shape[1] - 4, 0)
        latent = out[:, -4:].transpose(0, 2, 1)
        conv = out[:, mx.maximum(mx.arange(valid - 4, valid), 0)].transpose(0, 2, 1)
        history = get("conv_history").transpose(0, 2, 1)
        # 卷积是因果的。预读区本次不播放，下次作为输入，避免再次处理无效尾帧。
        if valid:
            wav = self._synthesize(mx.concatenate([history, out[:, :valid, :]], axis=1))[
                :, history.shape[1] * 1920 :
            ]
        else:
            wav = mx.zeros((1, 0))
        arrays = [a.astype(mx.float16) for a in [wav, pre, latent, conv, *keys, *values]]
        mx.eval(arrays)
        wav, *others = arrays
        wav = np.asarray(wav)
        if not np.isfinite(wav).all():
            raise RuntimeError("Qwen3-TTS 解码出现非有限值")
        return [wav, np.asarray([valid * 1920], dtype=np.int64), *others]
