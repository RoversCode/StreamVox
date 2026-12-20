"""Breeze TTS 2 的单帧解码器。每次保留 21 组卷积历史和 8 层注意力的 16 组 KV。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import is_checkpoint, load_component
from .weights import read_weights
from .precise import projection

_DIGEST = "00b6701e8214fd1dd6f9f1e13469b2ec766e47d604061098cc6070b36b313787"


class BreezeCodec:
    """执行固定的 decoder_step.onnx，16 个码本合成为 1920 个 24 kHz 采样点。"""

    def __init__(self, path: Path):
        self.dtype = mx.float16
        if is_checkpoint(path):
            state = load_component(path, "breeze_decoder", {"books", "mats", "project", "snakes", "w"})
            self.books = state["books"]
            self.mats = state["mats"]
            if len(self.mats) != 62:
                raise ValueError("Breeze 解码器矩阵数量不符")
            self.dtype = self.mats[0].dtype
            if self.dtype not in (mx.float16, mx.float32) or any(m.dtype != self.dtype for m in self.mats):
                raise ValueError("Breeze 解码器矩阵精度不一致")
            self.project = state["project"]
            self.snakes = state["snakes"]
            self.w = state["w"]
        else:
            self._from_onnx(path)
        self._step = mx.compile(self._decode)

    def _from_onnx(self, path):
        dtype = mx.float16
        w, mat = read_weights(path, _DIGEST)
        self.mats = [w.pop(n).astype(dtype) for n in mat]
        if len(mat) != 62:
            raise ValueError("Breeze 解码器矩阵数量不符")
        alpha = [mx.exp(w.pop(n)).transpose(0, 2, 1) for n in list(w) if n.startswith("onnx::Exp_")]
        if len(alpha) != 58:
            raise ValueError("Breeze 解码器激活参数数量不符")
        self.snakes = [
            (a.astype(dtype), (1 / (b + 1e-9)).astype(dtype))
            for a, b in zip(alpha[::2], alpha[1::2], strict=True)
        ]
        # 第一层和后面 15 层分别投影，提前按原图的使用计数归一化只读码本。
        self.books = []
        self.project = []
        for k in ["rvq_first", "rvq_rest"]:
            p = "decoder.quantizer." + k + "."
            self.project.append(w.pop(p + "output_proj.weight").squeeze(-1).T)
            for i in range(1 if k == "rvq_first" else 15):
                s = p + "vq.layers." + str(i) + "._codebook."
                self.books.append(
                    w.pop(s + "embedding_sum") / mx.maximum(w.pop(s + "cluster_usage")[:, None], 1e-5)
                )
        self.books = mx.stack(self.books)
        # 转为 MLX 的 NLC 顺序，步长为卷积核长度一半的转置卷积由两段相邻输出相加。
        self.w = {}
        for name, v in w.items():
            if v.ndim == 3:
                v = v.transpose(0, 2, 1)
                if name.endswith("block.1.conv.weight") or (
                    name.startswith("decoder.upsample.") and name.endswith(".0.conv.weight")
                ):
                    v = v.reshape(v.shape[0], -1)
            self.w[name] = mx.contiguous(v.astype(dtype))
        mx.eval(self.books, self.mats, self.snakes, self.w, self.project)

    def close(self):
        self._step = None
        self.mats.clear()
        self.snakes.clear()
        self.w.clear()
        self.books = None
        self.project.clear()

    def _decode(self, codes, pos, states):
        w = self.w
        out = {}

        def conv(x, p, key=None, dilation=1, groups=1):
            layer = w[p + ".conv.weight"]
            b = w[p + ".conv.bias"]
            if key is None:
                return projection(x, layer[:, 0, :].T) + b
            old = states[key]
            y = mx.concatenate([old.transpose(0, 2, 1), x], axis=1)
            out["next_" + key] = mx.contiguous(y[:, -old.shape[-1] :, :].transpose(0, 2, 1))
            return mx.conv1d(y, layer, dilation=dilation, groups=groups) + b

        def up(x, p, s, key=None):
            mat = w[p + ".conv.weight"]
            b = w[p + ".conv.bias"]
            if key is not None:
                prev = states[key].transpose(0, 2, 1)
                out["next_" + key] = mx.contiguous(x[:, -1:, :].transpose(0, 2, 1))
                a, z = mx.split(projection(mx.concatenate([prev, x], 1), mat), 2, axis=-1)
                y = a[:, 1:] + z[:, :-1]
            else:
                y = projection(x, mat)
            return y.reshape(1, x.shape[1] * s, -1) + b

        sn = iter(self.snakes)

        def snake(x):
            a, b = next(sn)
            t = mx.sin(x * a)
            return x + t * t * b

        selected = self.books[mx.arange(16), codes.reshape(-1)]
        x = (selected[0] @ self.project[0] + mx.sum(selected[1:], axis=0) @ self.project[1]).astype(self.dtype)
        x = conv(x.reshape(1, 1, 512), "decoder.pre_conv", "pre_conv")
        p = "decoder.pre_transformer."
        x = projection(x, self.mats[0]) + w[p + "input_proj.bias"]
        # 当前帧加上至多 71 个历史位置。窗口满后仍沿用绝对位置生成旋转编码。
        mask = mx.arange(72) >= 71 - pos
        rms = lambda x, s: mx.fast.rms_norm(x, w[s + ".weight"], 1e-5)

        def heads(x):
            return x.reshape(1, 16, 1, 64)

        def rope(x):
            return mx.fast.rope(
                heads(x), 64, traditional=False, scale=1.0, base=10000.0, offset=pos.reshape(())
            )

        for i in range(8):
            l = p + f"layers.{i}."
            y = rms(x, l + "input_layernorm")
            q, k, v, o, g, u, d = self.mats[1 + i * 7 : 8 + i * 7]
            q, k, v = rope(projection(y, q)), rope(projection(y, k)), heads(projection(y, v))
            k = mx.concatenate([states["key_" + str(i)][:, :, 1:], k], axis=2)
            v = mx.concatenate([states["value_" + str(i)][:, :, 1:], v], axis=2)
            out["next_key_" + str(i)] = k
            out["next_value_" + str(i)] = v
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
            x = x + (projection(a.reshape(1, 1, -1), o)) * w[l + "self_attn_layer_scale.scale"]
            y = rms(x, l + "post_attention_layernorm")
            a = projection(y, g)
            x = x + (projection((a * mx.sigmoid(a) * (projection(y, u))), d)) * w[l + "mlp_layer_scale.scale"]
        x = projection(rms(x, p + "norm"), self.mats[57]) + w[p + "output_proj.bias"]
        # 两次两倍上采样和四级带因果残差的转置卷积，总倍率为 1920。
        for i in range(2):
            layer = f"decoder.upsample.{i}."
            x = up(x, layer + "0", 2)
            prefix = layer + "1."
            y = conv(x, prefix + "dwconv", f"upsample_{i}_depthwise", groups=1024)
            y = mx.fast.layer_norm(y, w[prefix + "norm.weight"], w[prefix + "norm.bias"], 1e-6)
            y = projection(y, self.mats[58 + i * 2]) + w[prefix + "pwconv1.bias"]
            y = y * (1 + mx.erf(y * (2**-0.5))) * 0.5
            x = x + (projection(y, self.mats[59 + i * 2]) + w[prefix + "pwconv2.bias"]) * w[prefix + "gamma"]
        x = conv(x, "decoder.decoder.0", "decoder_pre_conv")
        for i, s in enumerate((8, 5, 4, 3)):
            prefix = f"decoder.decoder.{i + 1}.block."
            x = up(snake(x), prefix + "1", s, f"decoder_{i}_transpose")
            for j, dil in enumerate((1, 3, 9)):
                p = prefix + str(j + 2) + "."
                y = conv(snake(x), p + "conv1", f"decoder_{i}_residual_{j}", dil)
                x = x + conv(snake(y), p + "conv2")
        audio = conv(snake(x), "decoder.decoder.6", "final_conv")
        out["audio"] = mx.clip(audio, -1, 1).reshape(1, -1).astype(mx.float32)
        return out

    def run(self, feeds: dict) -> dict:
        # 只在第一帧建立 GPU 状态，后续只把最终音频传回主机。
        states = {
            n: v if isinstance(v, mx.array) else mx.array(v, dtype=self.dtype)
            for n, v in feeds.items()
            if n not in ("codes", "position")
        }
        out = self._step(
            mx.array(feeds["codes"], dtype=mx.int32), mx.array(feeds["position"], dtype=mx.int32), states
        )
        mx.eval(out)
        out["audio"] = np.asarray(out["audio"])
        if not np.isfinite(out["audio"]).all():
            raise RuntimeError("Breeze 解码出现非有限波形")
        return out
