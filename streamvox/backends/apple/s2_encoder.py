"""从 S2-Pro 的原始 FP32 语音编码器提取参考音色。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import is_checkpoint, load_component
from .precise import product
from .weights import MatrixSlice, read_weights

_SHA = "35193fbcc75713c1ded06a380efd3403bb8a8fe725084c9c6eebc2c22857638d"
_POS = "/encoder/block/block.4/block/block.5/Constant_9_output_0"
_Q = "model.quantizer."
_E = "model.encoder.block."


class S2Encoder:
    """语音经四级因果卷积、两段滑窗注意力和十层残差向量量化生成原始整数声码。"""

    def __init__(self, path: Path):
        if not mx.metal.is_available():
            raise RuntimeError("Metal 不可用")
        self.native = is_checkpoint(path)
        if self.native:
            state=load_component(path,"s2_encoder",{"rotary","mats","w"})
            self.rotary,self.mats,self.w=state["rotary"],state["mats"],state["w"]
            if len(self.mats)!=64 or self.rotary.shape!=(672,32,2):
                raise ValueError("S2-Pro 参考编码器布局错误")
            return
        w, names = read_weights(Path(path), _SHA, constants=frozenset([_POS]), defer_projections=True)
        # 导出模型的上限是 168 帧，前半段的音频特征长度最多为它的四倍。
        self.rotary = mx.array(np.asarray(w.pop(_POS)[:672]))
        self.mats = [w.pop(k) for k in names]
        if len(self.mats) != 64 or not all(isinstance(matrix, MatrixSlice) for matrix in self.mats):
            raise ValueError("S2-Pro 语音编码器矩阵数量不符")
        self.w = {}
        for k in list(w):
            v = w.pop(k)
            if v.ndim == 3:
                v = v.transpose(0, 2, 1)
            self.w[k] = mx.contiguous(v)
            if v.size >= 1_000_000:
                mx.eval(self.w[k])
        mx.eval(self.w, self.rotary)

    def _matrix(self,i):
        m=self.mats[i]
        return m if self.native else m.load()

    def _transform(self, x, name, offset, layers, window):
        n = x.shape[1]
        rot = self.rotary[:n, None]

        def rotate(a):
            a = a.reshape(1, n, 16, 32, 2)
            left = a[..., 0] * rot[..., 0] - a[..., 1] * rot[..., 1]
            right = a[..., 1] * rot[..., 0] + a[..., 0] * rot[..., 1]
            return mx.stack([left, right], axis=-1).reshape(1, n, 16, 64).transpose(0, 2, 1, 3)

        def norm(a, k):
            return mx.fast.rms_norm(a, self.w[k], 1e-5)

        ix = mx.arange(n)
        dist = ix[:, None] - ix[None, :]
        mask = (dist >= 0) & (dist < window)
        for i in range(layers):
            layer = name + f".layers.{i}."
            y = norm(x, layer + "attention_norm.weight")
            qkv, proj, gate, up, down = (self._matrix(offset+i*5+j) for j in range(5))
            q, k, v = mx.split(product(y, qkv), 3, axis=-1)
            q = rotate(q)
            k = rotate(k)
            v = v.reshape(1, n, 16, 64).transpose(0, 2, 1, 3)
            scores = product(q, k.swapaxes(-1, -2)) * 0.125
            z = product(mx.softmax(mx.where(mask, scores, -mx.inf), axis=-1, precise=True), v)
            x = (
                x
                + (product(z.transpose(0, 2, 1, 3).reshape(1, n, -1), proj))
                * self.w[layer + "attention_layer_scale.gamma"]
            )
            y = norm(x, layer + "ffn_norm.weight")
            g = product(y, gate)
            x = x + product(g * mx.sigmoid(g) * product(y, up), down) * self.w[layer + "ffn_layer_scale.gamma"]
            # 码本输入保留原来的 FP32 运算，只让一层的投影同时驻留。
            mx.eval(x)
            del qkv, proj, gate, up, down
        return norm(x, name + ".norm.weight")

    def _features(self, x):
        w = self.w

        def conv(x, name, stride=1, dilation=1, groups=1):
            kernel = w[name + ".weight"]
            k = kernel.shape[1]
            bias = w[name + ".bias"]
            if k == 1:
                return product(x, kernel[:, 0, :].T) + bias
            left = (k - 1) * dilation + 1 - stride
            x = mx.pad(x, ((0, 0), (left, 0), (0, 0)))
            return mx.conv1d(x, kernel, stride=stride, dilation=dilation, groups=groups) + bias

        def snake(x, name):
            a = w[name + ".alpha"]
            z = mx.sin(x * a)
            return x + z * z * mx.reciprocal(a)

        x = conv(x, _E + "0.conv")
        for i, stride in enumerate((2, 4, 8, 8)):
            layer = _E + f"{i + 1}.block."
            for j, dilation in enumerate((1, 3, 9)):
                r = layer + f"{j}.block."
                y = conv(snake(x, r + "0"), r + "1.conv", dilation=dilation)
                x = x + conv(snake(y, r + "2"), r + "3.conv")
                # 逐个残差块提交，限制前部高采样率卷积的临时空间。
                mx.eval(x)
            x = conv(snake(x, layer + "3"), layer + "4.conv", stride=stride)
            mx.eval(x)
        x = self._transform(x, _E + "4.block.5", 0, 4, 512)
        x = conv(snake(x, _E + "5"), _E + "6.conv")
        for i in range(2):
            layer = _Q + f"downsample.{i}."
            x = conv(x, layer + "0.conv", stride=2)
            p = layer + "1."
            h = conv(x, p + "dwconv.conv", groups=1024)
            h = mx.fast.layer_norm(h, w[p + "norm.weight"], w[p + "norm.bias"], 1e-6)
            h = product(h, self._matrix(20 + i * 2)) + w[p + "pwconv1.bias"]
            h = h * (1 + mx.erf(h / 1.4142135381698608)) * 0.5
            h = product(h, self._matrix(21 + i * 2)) + w[p + "pwconv2.bias"]
            x = x + h * w[p + "gamma"]
        return self._transform(x, _Q + "pre_module", 24, 8, 128)

    def _codes(self, x):
        w = self.w

        def normalize(y):
            return y / mx.maximum(mx.sqrt(mx.sum(y * y, axis=-1, keepdims=True)), 1e-12)

        codes = []
        minima = []
        for i in range(10):
            prefix = _Q + (
                "semantic_quantizer.quantizers.0." if i == 0 else "quantizer.quantizers." + str(i - 1) + "."
            )
            # 固定图的 weight_norm 已被折叠为 Conv 初始化器。
            layer = 7155 + 10 * i
            y = product(x, w[prefix+"in_proj.weight" if self.native else f"onnx::Conv_{layer}"][:, 0, :].T) + w[prefix + "in_proj.bias"]
            book = w[prefix + "codebook.weight"]
            a, b = normalize(y), normalize(book)
            d = mx.sum(a * a, axis=-1, keepdims=True) - 2 * (product(a, b.T)) + mx.sum(b * b, axis=-1)
            code = mx.argmin(d, axis=-1)
            best = mx.partition(d, kth=1, axis=-1)[..., :2]
            minima.append(mx.min(best[..., 1] - best[..., 0]))
            codes.append(code)
            if i != 9:
                chosen = y + (book[code] - y)
                x = x - (product(chosen, w[prefix+"out_proj.weight" if self.native else f"onnx::Conv_{layer + 7}"][:, 0, :].T) + w[prefix + "out_proj.bias"])
        result = mx.stack(codes, axis=1)
        certainty = mx.stack(minima)
        mx.eval(result, certainty)
        # 浮点规约次序会影响两个近乎等距的码字。遇到这类边界交给原图选码。
        margins = np.asarray(certainty)
        if not np.isfinite(margins).all():
            raise ValueError("S2-Pro 编码距离出现非有限值")
        if not self.native and margins.min() < 1e-5:
            return None
        return np.asarray(result).astype(np.int64)

    def encode(self, audio: np.ndarray) -> np.ndarray | None:
        # 官方图将音频补至 344064 采样点再按实际长度截断。因果网络只用到有效帧的左侧。
        if not audio.size:
            raise ValueError("参考音频为空")
        a = np.asarray(audio, dtype=np.float32).reshape(-1)[:344064]
        a = np.pad(a, (0, -a.size % 2048))
        x = self._features(mx.array(a).reshape(1, -1, 1))
        return self._codes(x)
