"""VoxCPM2 的局部声学网络。全程使用原始 FP32 权重和原时间表。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .precise import product
from .voxcpm_linear import linear, pack, supports_packed_weights
from .checkpoint import is_checkpoint, load_component
from .weights import read_weights

_ENCODER = "35007598b6a8ac728c91af7bd899242e2166e6f7b8ff1df68cc045f671bc05ea"
_ESTIMATOR = "061b8de3c844f8cfa4690c44f83291a8bbb96a885a0a4361992fca4591d488c3"
_TIME = "/estimator/time_embeddings/Constant_2_output_0"
_DELTA = "/estimator/time_embeddings_1/Constant_2_output_0"


class _LocalTransformer:
    """LocEnc 和 LocDiT 共用的 12 层分组查询注意力，参数各自独立。"""

    def __init__(self, path: Path, *, encoder: bool):
        if is_checkpoint(path):
            names = {"weights", "in_proj", "layers", "norm", "cos", "sin"}
            if not encoder:
                names.update(("cond_proj", "out_proj"))
            state = load_component(path, "vox_locenc" if encoder else "vox_locdit", names)
            if len(state["layers"]) != 12:
                raise ValueError("VoxCPM2 局部网络层数不匹配")
            # 预排布矩阵需要支持按块读取 BF16，不能当作普通行主序权重加载。
            if (
                any(layer[1].dtype == mx.bfloat16 for layer in state["layers"])
                and not supports_packed_weights()
            ):
                raise ValueError("此设备不支持已打包的 VoxCPM2 投影，请改用通用检查点。")
            for name in names:
                setattr(self, name, state[name])
            return
        prefix = "locenc.encoder" if encoder else "estimator.decoder"
        rope = "/" + prefix.replace(".", "/") + "/rope_emb/Constant"
        cos, sin = rope + "_output_0", rope + "_1_output_0"
        constants = {cos, sin} if encoder else {cos, sin, _TIME, _DELTA}
        self.weights, matrices = read_weights(
            path,
            _ENCODER if encoder else _ESTIMATOR,
            constants=frozenset(constants),
            pack_projections=supports_packed_weights(),
        )
        w = self.weights
        self.cos, self.sin = w[cos], w[sin]
        self.in_proj = w.pop(matrices[0])
        if not encoder:
            self.cond_proj = w.pop(matrices[1])
            self.out_proj = w.pop(matrices[-1])
        self.norm = w[prefix + ".norm.weight"]
        self.layers = []
        if len(matrices) != 12 * 7 + (1 if encoder else 3):
            raise ValueError("VoxCPM2 的局部网络矩阵数量不符")
        for index in range(12):
            offset = (1 if encoder else 2) + 7 * index
            q, k, v, out, gate, up, down = [w.pop(name) for name in matrices[offset : offset + 7]]
            layer = f"{prefix}.layers.{index}."
            # 按列合并，不改变权重精度。逐层求值防止初始化时复制一整套模型。
            qkv = mx.concatenate([q, k, v], axis=1)
            gate_up = mx.concatenate([gate, up], axis=1)
            qkv, out, gate_up, down = map(pack, (qkv, out, gate_up, down))
            mx.eval(qkv, out, gate_up, down)
            self.layers.append(
                (
                    w[layer + "input_layernorm.weight"],
                    qkv,
                    out,
                    w[layer + "post_attention_layernorm.weight"],
                    gate_up,
                    down,
                )
            )

    def _transform(self, x):
        batch, length, _ = x.shape
        cos, sin = self.cos[:length], self.sin[:length]

        def rotate(h):
            a, b = mx.split(h, 2, axis=-1)
            return h * cos + mx.concatenate([-b, a], axis=-1) * sin

        for ln, qkv, out, post_ln, gate_up, down in self.layers:
            y = linear(mx.fast.rms_norm(x, ln, 1e-5), qkv)
            heads = y.reshape(batch, length, 20, 128).transpose(0, 2, 1, 3)
            q, k, v = mx.split(heads, [16, 18], axis=1)
            # 局部注意力只有 5 或 11 个位置。显式保留 FP32 规约，避免短序列
            # 回退至 TF32 矩阵乘法时影响声码和扩散轨迹。
            q = rotate(q).reshape(batch, 2, 8, length, 128)
            k = rotate(k)
            score = mx.sum(q[..., None, :] * k[:, :, None, None, :, :], axis=-1) * (128**-0.5)
            probabilities = mx.softmax(score, axis=-1, precise=True)
            y = mx.sum(probabilities[..., None] * v[:, :, None, None, :, :], axis=-2)
            y = y.reshape(batch, 16, length, 128)
            x = x + linear(y.transpose(0, 2, 1, 3).reshape(batch, length, 2048), out)
            gate, up = mx.split(linear(mx.fast.rms_norm(x, post_ln, 1e-5), gate_up), 2, axis=-1)
            x = x + linear(gate * mx.sigmoid(gate) * up, down)
        return mx.fast.rms_norm(x, self.norm, 1e-5)

    def close(self):
        # 编译后的绑定方法引用实例。切换角色时主动断开，释放数百 MB 的 GPU 权重。
        self._run = self._predict = self._times = None
        self.layers.clear()
        self.weights.clear()


class LocalEncoder(_LocalTransformer):
    def __init__(self, path: Path, worker):
        self.worker = worker
        super().__init__(path, encoder=True)
        self._run = mx.compile(self._encode)

    def _encode(self, patches):
        batch, time, _, _ = patches.shape
        x = product(patches, self.in_proj) + self.weights["locenc.in_proj.bias"]
        token = mx.broadcast_to(self.weights["locenc.special_token"], (batch, time, 1, 1024))
        x = mx.concatenate([token, x], axis=2).reshape(batch * time, 5, 1024)
        return self._transform(x)[:, 0, :].reshape(batch, time, 1024)

    def run(self, feeds):
        return {"locenc_hidden": self.worker.call(self._apply, feeds["patches"])}

    def _apply(self, patches):
        batch, time, _, _ = patches.shape
        total = batch * time
        if total <= 25:
            return np.asarray(self._run(mx.array(patches)))
        # Each four-frame patch attends only to its own special token and
        # four features. Bound intermediate lifetimes across a long prompt.
        # A final singleton must still use the prefill reduction order.
        values = mx.array(patches).reshape(1, total, 4, 64)
        result = []
        for start in range(0, total, 25):
            block = values[:, start : start + 25]
            size = block.shape[1]
            if size == 1:
                block = mx.concatenate([block, block], axis=1)
            out = self._run(block)[:, :size]
            mx.eval(out)
            result.append(out)
        return np.asarray(mx.concatenate(result, axis=1).reshape(batch, time, -1))


class DiffusionEstimator(_LocalTransformer):
    def __init__(self, path: Path, worker):
        self.worker = worker
        super().__init__(path, encoder=False)
        self._predict = mx.compile(self._velocity)
        self._time_key = None
        self._times = None

    def _embed_time(self, t, freq, name):
        w = self.weights
        z = t[:, None] * 1000.0 * w[freq]
        z = mx.concatenate([mx.sin(z), mx.cos(z)], axis=-1)
        z = product(z, w[name + ".linear_1.weight"].T) + w[name + ".linear_1.bias"]
        return product((z * mx.sigmoid(z)), w[name + ".linear_2.weight"].T) + w[name + ".linear_2.bias"]

    def _velocity(self, x, context):
        x = product(x.transpose(0, 2, 1), self.in_proj) + self.weights["estimator.in_proj.bias"]
        hidden = self._transform(mx.concatenate([context, x], axis=1))
        result = product(hidden[:, -4:, :], self.out_proj) + self.weights["estimator.out_proj.bias"]
        return result.transpose(0, 2, 1)

    def solve_euler(self, **kwargs):
        return self.worker.call(self._solve, **kwargs)

    def _solve(self, *, x, t_span, mu, cond, cfg_value, use_cfg_zero_star):
        # 步数、首步 zero-star、时间和 CFG 沿用上游公式。中间量留在 GPU。
        span = np.asarray(t_span, dtype=np.float32)
        key = span.tobytes()
        if self._time_key != key:
            t = mx.array(span[:-1])
            self._times = self._embed_time(t, _TIME, "estimator.time_mlp") + self._embed_time(
                mx.zeros_like(t),
                _DELTA,
                "estimator.delta_time_mlp",
            )
            mx.eval(self._times)
            self._time_key = key

        state = mx.array(x, dtype=mx.float32)
        batch = state.shape[0]
        condition = (
            product(mx.array(cond).transpose(0, 2, 1), self.cond_proj)
            + self.weights["estimator.cond_proj.bias"]
        )
        condition = mx.concatenate([condition, condition], axis=0)
        mean = mx.array(mu).reshape(batch, -1, 1024)
        mean = mx.concatenate([mean, mx.zeros_like(mean)], axis=0)
        zero_steps = max(1, int(len(span) * 0.04)) if use_cfg_zero_star else 0
        for i in range(zero_steps, len(span) - 1):
            embed = mx.broadcast_to(self._times[i], (2 * batch, 1, 1024))
            context = mx.concatenate([mean, embed, condition], axis=1)
            velocity = self._predict(mx.concatenate([state, state], axis=0), context)
            positive, negative = mx.split(velocity, 2, axis=0)
            if use_cfg_zero_star:
                scale = mx.sum(positive * negative, axis=(1, 2), keepdims=True) / (
                    mx.sum(negative * negative, axis=(1, 2), keepdims=True) + 1e-8
                )
                negative = negative * scale
            dt = float(span[i]) - float(span[i + 1])
            state = state - dt * (negative + cfg_value * (positive - negative))
        return np.asarray(state)
