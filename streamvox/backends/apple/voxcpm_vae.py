"""VoxCPM2 AudioVAE 的参考编码与 48 kHz 有状态解码。"""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np

from .checkpoint import is_checkpoint, load_component
from .weights import read_weights
from .precise import projection

_ENCODER = "07c67c215ca853b1097eca342ba46bfbca27dba7ab17e5d1d9e7aef2821b1f70"
_DECODER = "3d589135cbc10c64c1a8fd7a517a00bcfa8ff10612af020d3d9d58035eeb9498"


def _weights(path: Path, encoder: bool):
    """先在 FP32 中折叠原图的 weight_norm。卷积按 MLX 的 NLC 顺序保存。"""
    if is_checkpoint(path):
        return load_component(path, "vox_encoder" if encoder else "vox_decoder", {"w"})["w"]
    raw, _ = read_weights(path, _ENCODER if encoder else _DECODER)
    prefix = "audio_vae.encoder." if encoder else "audio_vae.decoder."
    w = {}
    for name, array in raw.items():
        if not name.startswith(prefix):
            continue
        key = name[len(prefix) :]
        if key.endswith(".weight_g"):
            continue
        if key.endswith(".weight_v"):
            key = key.removesuffix("_v")
            v = array.astype(mx.float32)
            g = raw[prefix + key + "_g"].astype(mx.float32)
            norm = mx.sqrt(mx.sum(v * v, axis=(1, 2), keepdims=True))
            value = (v * (g / norm)).transpose(0, 2, 1)
            if not encoder and key.endswith(".block.1.weight") and key.count(".block.") == 1:
                value = value.reshape(value.shape[0], -1)
            w[key] = mx.contiguous(value.astype(mx.float16))
        elif key.endswith(".alpha"):
            w[key] = array.reshape(-1).astype(mx.float32)
        elif key.startswith("sr_cond_model."):
            # 原图用固定的 48000 与 20000、30000、40000 比较，查第 3 行。
            w[key] = array[3]
        else:
            w[key] = array
        if array.size >= 1 << 20:
            mx.eval(w[key])
    mx.eval(w)
    return w


def _snake(x, alpha):
    # 使用原始 alpha，周期非线性保留单精度再交给卷积，避免大角度截断。
    z = mx.sin(x * alpha)
    return (x + z * z / (alpha + 1e-9 if x.dtype == mx.float32 else alpha)).astype(x.dtype)


class AudioEncoder:
    """将每 2560 个 16 kHz 采样编码为四个 64 维向量，不改变提示补齐策略。"""

    def __init__(self, path, worker):
        self.worker = worker
        self.path = path
        self._closed = False

    def _encode(self, audio, w=None):
        if self._closed:
            raise RuntimeError("VoxCPM2 参考编码器已关闭")
        # 长参考的所有窗口共享权重，完成后不在语音对话期间保留编码器。
        if w is None:
            w = _weights(self.path, True)

        def conv(x, p, stride=1, dilation=1, groups=1):
            weight = w[p + ".weight"]
            if weight.dtype != x.dtype:
                x = x.astype(weight.dtype)
            if weight.shape[1] == 1:
                return projection(x, weight[:, 0, :].T) + w[p + ".bias"]
            left = (weight.shape[1] - 1) * dilation + 1 - stride
            x = mx.pad(x, ((0, 0), (left, 0), (0, 0)))
            return mx.conv1d(x, weight, stride=stride, dilation=dilation, groups=groups) + w[p + ".bias"]

        if audio.ndim != 3 or audio.shape[:2] != (1, 1) or audio.shape[2] % 2560:
            raise ValueError("VoxCPM2 参考音频需按 2560 个采样点对齐")
        if audio.shape[2] > 32 * 2560:
            # 因果编码器总感受野小于 10240 点，取四个完整历史块，保持步长相位。
            # 长参考按窗口计算，抑制第一层高采样率卷积中间张量的峰值。
            parts = []
            for i in range(0, audio.shape[2], 28 * 2560):
                begin = max(0, i - 4 * 2560)
                output = self._encode(audio[:, :, begin : i + 28 * 2560], w)
                parts.append(output[:, (i - begin) // 2560 :])
            return np.concatenate(parts, axis=1)
        x = conv(mx.array(audio.transpose(0, 2, 1), dtype=w["block.0.weight"].dtype), "block.0")
        for i, stride in enumerate((2, 5, 8, 8), 1):
            block = f"block.{i}.block."
            for j, dilation in enumerate((1, 3, 9)):
                p = block + f"{j}.block."
                y = conv(_snake(x, w[p + "0.alpha"]), p + "1", dilation=dilation, groups=x.shape[-1])
                x = x + conv(_snake(y, w[p + "2.alpha"]), p + "3")
                mx.eval(x)
            x = conv(_snake(x, w[block + "3.alpha"]), block + "4", stride=stride)
            mx.eval(x)
        feat = conv(x, "fc_mu").reshape(1, -1, 4, 64).astype(mx.float32)
        result = np.asarray(feat)
        if not np.isfinite(result).all():
            raise RuntimeError("VoxCPM2 参考编码出现非有限值")
        return result

    def run(self, feeds):
        return {"audio_feat": self.worker.call(self._encode, feeds["waveform"])}

    def close(self):
        self._closed = True


class AudioDecoder:
    """保留 26 组卷积历史，固定 4 帧输入产生 7680 个采样点。"""

    providers = ()

    def __init__(self, path: Path):
        self.w = _weights(path, False)
        self.dtype = self.w["model.0.weight"].dtype
        if self.dtype not in (mx.float16, mx.float32):
            raise ValueError("VoxCPM2 声码器的参数精度不符")
        self.shapes = {"state_00_model_0": (1, 64, 6)}
        for i in range(2, 8):
            channels = 2048 >> (i - 2)
            stem = f"model_{i}_block_"
            self.shapes[f"state_{len(self.shapes):02}_{stem}1"] = (1, channels, 1)
            for j, size in enumerate((6, 18, 54), 2):
                self.shapes[f"state_{len(self.shapes):02}_{stem}{j}_block_1"] = (1, channels // 2, size)
        self.shapes["state_25_model_9"] = (1, 32, 6)
        self.states = None
        self._step = None

    def reset_states_zero(self):
        self.states = [mx.zeros(shape, dtype=self.dtype) for shape in self.shapes.values()]

    def load_initial_states(self, initial):
        if set(initial) != set(self.shapes) or any(initial[k].shape != s for k, s in self.shapes.items()):
            raise ValueError("VoxCPM2 声码器历史形状不匹配")
        self.states = [mx.array(initial[key], dtype=self.dtype) for key in self.shapes]

    def snapshot_states(self):
        if self.states is None:
            self.reset_states_zero()
        return {
            k: np.asarray(v, dtype=np.float32).copy() for k, v in zip(self.shapes, self.states, strict=True)
        }

    def _decode(self, x, states):
        w = self.w
        new = []

        def history(x):
            old = states[len(new)]
            z = mx.concatenate([old.transpose(0, 2, 1), x], axis=1)
            new.append(mx.contiguous(z[:, -old.shape[-1] :].transpose(0, 2, 1)))
            return z

        def conv(x, p, dilation=1, groups=1):
            weight = w[p + ".weight"]
            if weight.shape[1] == 1:
                return projection(x, weight[:, 0].T) + w[p + ".bias"]
            return mx.conv1d(history(x), weight, dilation=dilation, groups=groups) + w[p + ".bias"]

        x = conv(conv(x, "model.0", groups=64), "model.1")
        for i, stride in enumerate((8, 6, 5, 2, 2, 2), 2):
            cond = f"sr_cond_model.{i}."
            x = x * w[cond + "scale_embed.weight"] + w[cond + "bias_embed.weight"]
            block = f"model.{i}.block."
            data = history(_snake(x, w[block + "0.alpha"]))
            # 转置卷积核长恰为步长的两倍。拼接相邻两半并裁去左右各一步。
            a, b = mx.split(projection(data, w[block + "1.weight"]), 2, axis=-1)
            x = (a[:, 1:] + b[:, :-1]).reshape(1, x.shape[1] * stride, -1) + w[block + "1.bias"]
            for j, dilation in enumerate((1, 3, 9), 2):
                p = block + f"{j}.block."
                y = conv(_snake(x, w[p + "0.alpha"]), p + "1", dilation=dilation, groups=x.shape[-1])
                x = x + conv(_snake(y, w[p + "2.alpha"]), p + "3")
        x = conv(_snake(x, w["model.8.alpha"]), "model.9")
        return mx.tanh(x).reshape(1, 1, -1).astype(mx.float32), new

    def warmup(self):
        self.reset_states_zero()
        self.step({"latent_patch": np.zeros((1, 4, 64), dtype=np.float32)})
        self.reset_states_zero()

    def step(self, feeds, *, copy_outputs_to_host=()):
        if self._step is None:
            self._step = mx.compile(self._decode)
        if self.states is None:
            self.reset_states_zero()
        patch = mx.array(feeds["latent_patch"], dtype=self.dtype)
        if patch.shape != (1, 4, 64):
            raise ValueError("VoxCPM2 音频块形状错误")
        pcm, self.states = self._step(patch, self.states)
        mx.eval(pcm, self.states)
        y = np.asarray(pcm)
        if not np.isfinite(y).all():
            raise RuntimeError("VoxCPM2 解码出现非有限值")
        return {"waveform_chunk": y}

    def close(self):
        self._step = self.states = None
        self.w.clear()
