# Adapted from Zyphra ZONOS3-Mini models/lm.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""ZONOS3-Mini CUDA 推理。每个句子在位置 0 重置所有循环状态。"""

from __future__ import annotations

from functools import partial

import numpy as np
from gguf import GGMLQuantizationType as Kind

from ...backends import voice_kernels as ops
from . import cuda_kernels as kernels
from .backbone import Backbone, State
from .cuda_speaker import CudaSpeaker
from .cuda_vocoder import CudaZac
from .network import Steering, ZonosNetwork
from .weights import Ops


class CudaBackbone(Backbone):
    def __init__(self, path, host, n_ctx, lane):
        self.lane = lane
        super().__init__(path, host, n_ctx)
        ops.install(lane, kernels.BACKBONE, kernels.NAMES)
        self.position = lane.tensor("lm.position", (1,), np.int32)
        self.steering = lane.tensor("lm.steering", (23, 1024))

    def _load_weights(self, f):
        if (self.layers, self.heads, self.kv_heads, self.dim, self.gdn_heads, self.gdn_dim, self.top) != (
            11,
            16,
            4,
            32,
            4,
            128,
            [0] + [2] * 10,
        ):
            raise ValueError("ZONOS3 CUDA 需要 Mini 版的 11 层混合结构")
        lane = self.lane
        self.tables = {}
        for key, t in f.tensors.items():
            if key.startswith(("audio_embd.", "text_embd.", "speaker_proj.", "cond_embd.")):
                self.tables[key] = f.array(key).astype(np.float32)
                continue
            if key.endswith("_exps.weight"):
                shape = (64, 256, 1536) if "down" in key else (64, 1536, 256)
                if t.tensor_type != Kind.Q4_0 or tuple(t.shape[::-1]) != shape:
                    raise ValueError(f"ZONOS3 CUDA 需要 GGUF Q4_0 专家权重 {key}")
                blocks = t.data.reshape(-1, 18)
                lane.weight(key, blocks[:, 2:])
                scales = np.ascontiguousarray(blocks[:, :2]).view(np.float16)
                lane.weight(key + ".scale", scales.astype(np.float32))
            elif key.endswith(
                ("attn_q.weight", "attn_k.weight", "attn_v.weight", "ffn_gate.weight", "ffn_up.weight")
            ):
                continue
            elif t.tensor_type in (Kind.F32, Kind.F16):
                lane.weight(key, f.array(key).astype(np.float32, copy=False))
            else:
                lane.weight(key, self.ops.matrix(f, key))
        for i in (3, 7):
            p = f"blk.{i}.attn_"
            lane.weight(p + "qkv", np.concatenate([self.ops.matrix(f, p + k + ".weight") for k in "qkv"]))
        lane.weight(
            "blk.0.gu",
            np.concatenate([f.array("blk.0.ffn_" + k + ".weight") for k in ("gate", "up")]).astype(
                np.float32
            ),
        )
        for name, size in {
            "attnres_q.weight": 23 * 1024,
            **{f"blk.{i}.router_bias": 64 for i in range(1, 11)},
        }.items():
            if lane[name].size != size:
                raise ValueError(f"{name} 形状不符")
        for i in range(self.layers):
            p = f"blk.{i}."
            if (i + 1) % 4:
                for name, size in {
                    "gdn_A_log": 4,
                    "gdn_dt_bias": 4,
                    "gdn_norm.weight": 128,
                    "gdn_conv.weight": 6144,
                }.items():
                    if lane[p + name].size != size:
                        raise ValueError(f"{p}{name} 形状不符")

    def _delta(self, x, p, y, slot):
        lane = self.lane
        n = x.shape[0]
        a = lane.tensor("gdn.a", (n, 2056))
        history = lane.tensor(f"state.{slot}.{p}conv", (3, 1536))
        memory = lane.tensor(f"state.{slot}.{p}memory", (4, 128, 128))
        qkv = lane.tensor("gdn.qkv", (n, 1536))
        factors = lane.tensor("gdn.factors", (n, 8))
        lane.linear(x, p + "gdn_in.weight", a)
        lane.kernel(
            "convolve_gdn",
            12,
            128,
            a,
            lane[p + "gdn_conv.weight"],
            lane[p + "gdn_dt_bias"],
            lane[p + "gdn_A_log"],
            history,
            qkv,
            factors,
            self.position,
            n,
        )
        lane.kernel("delta_rule", 128, 128, qkv, factors, memory, y, self.position, n)
        lane.kernel("gate_gdn", 4 * n, 128, a, y, lane[p + "gdn_norm.weight"])

    def _global(self, x, p, y, slot):
        lane = self.lane
        n = x.shape[0]
        qkv = lane.tensor("lm.qkv", (n, 768))
        q = lane.tensor("lm.q", (n, 512))
        kv = lane.tensor(f"state.{slot}.{p}kv", (self.context, 256))
        gate = lane.tensor("lm.gate", (n, 16))
        lane.linear(x, p + "attn_gate.weight", gate)
        lane.linear(x, p + "attn_qkv", qkv)
        ops.attention(
            lane,
            qkv,
            q,
            kv,
            y,
            self.position,
            16,
            4,
            None,
            temp=lane[p + "attn_temp"],
            eps=self.qk_eps,
            gate=gate,
        )

    def _moe(self, x, p, out):
        lane = self.lane
        n = x.shape[0]
        router = lane.tensor("moe.norm", (n, 1024))
        scores = lane.tensor("moe.score", (n, 64))
        ids = lane.tensor("moe.id", (n, 2), np.int32)
        probs = lane.tensor("moe.prob", (n, 2))
        latent = lane.tensor("moe.in", (n, 256))
        hidden = lane.tensor("moe.hidden", (n * 2, 1536))
        result = lane.tensor("moe.result", (n, 256))
        ops.norm(lane, x, router, lane[p + "router_norm.weight"], eps=self.eps)
        lane.linear(router, p + "router.weight", scores)
        lane.kernel("route", n, 32, scores, lane[p + "router_bias"], ids, probs)
        lane.linear(x, p + "ffn_latent_down.weight", latent)

        def expert(kind):
            name = p + "ffn_" + kind + "_exps.weight"
            return lane[name], lane[name + ".scale"]

        lane.kernel(
            "expert_gate", hidden.size // 4, 128, *expert("gate"), *expert("up"), ids, latent, hidden
        )
        lane.kernel("expert_down", result.size // 4, 128, *expert("down"), ids, probs, hidden, result)
        lane.linear(result, p + "ffn_latent_up.weight", out)

    def _build(self, inputs, logits, directions, slot):
        lane = self.lane
        n = inputs.shape[0]
        bank = lane.tensor("lm.bank", (23, n, 1024))
        inv = lane.tensor("lm.inv", (23, n))
        x = lane.tensor("lm.norm", (n, 1024))
        y = lane.tensor("lm.mixed", (n, 512))

        def source(index):
            return bank.view((n, 1024), index * n * 1024)

        def mix(index, norm):
            delta = self.steering.view((1024,), 1024 * index) if index in directions else None
            if lane[norm].size != 1024:
                raise ValueError(f"{norm} 形状不符")
            lane.kernel(
                "mix",
                n,
                256,
                bank,
                inv,
                lane["attnres_q.weight"],
                lane[norm],
                delta,
                x,
                index,
                float(self.eps),
            )

        ops.norm(lane, inputs, source(0), eps=self.eps)
        for i in range(self.layers):
            p = f"blk.{i}."
            mix(2 * i, p + "attn_norm.weight")
            if (i + 1) % 4:
                self._delta(x, p, y, slot)
            else:
                self._global(x, p, y, slot)
            lane.linear(y, p + "attn_output.weight", source(2 * i + 1))
            mix(2 * i + 1, p + "ffn_norm.weight")
            if not i:
                gu = lane.tensor("lm.gu", (n, 4096))
                h = lane.tensor("lm.h", (n, 2048))
                lane.linear(x, p + "gu", gu)
                lane.kernel("swiglu", h.size // 256, 256, gu, h, 2048, h.size)
                lane.linear(h, p + "ffn_down.weight", source(2))
            else:
                self._moe(x, p, source(2 * i + 2))
        mix(22, "output_norm.weight")
        if logits is not None:
            lane.linear(x.view((1, 1024), (n - 1) * 1024), "output.weight", logits)

    def _copy_prefix(self, slot, length, *, save):
        lane = self.lane
        lane.stream.activate()
        for layer in range(self.layers):
            entries = (
                (("conv", (3, 1536)), ("memory", (4, 128, 128)))
                if (layer + 1) % 4
                else (("kv", (self.context, 256)),)
            )
            for key, shape in entries:
                name = f"blk.{layer}.{key}"
                buffer = lane.tensor(f"state.{slot}.{name}", shape)
                if key == "kv":
                    buffer = buffer.view((length, 256))
                other = lane.tensor("reference." + name, buffer.shape)
                src, dst = (buffer, other) if save else (other, buffer)
                lane.stream.copy_d2d_async(dst.ptr, src.ptr, src.nbytes)

    def _save_prefix(self, state):
        self._copy_prefix(state.slot, state.position, save=True)
        return state.position

    def _restore_prefix(self, saved, state):
        self._copy_prefix(state.slot, saved, save=False)
        state.position = saved

    def forward(self, rows, state, *, speaker=None, buckets=None, deltas=None, condition_start=0):
        lane = self.lane
        if not len(rows) or state.position < 0 or state.position + len(rows) > self.context:
            raise ValueError("ZONOS3 输入超出上下文窗口")
        tables = self.tables
        x = tables["audio_embd.0.weight"][rows[:, 0]]
        for i in range(1, 10):
            x += tables[f"audio_embd.{i}.weight"][rows[:, i]]
        x += tables["text_embd.weight"][rows[:, -1]]
        if condition_start is not None and (state.position == 0 or buckets is not None):
            if speaker is not None:
                x[0] = (
                    np.einsum("ij,j->i", tables["speaker_proj.weight"], speaker)
                    + tables["speaker_proj.bias"]
                )
            for i, (key, unknown) in enumerate(self.conditions.items()):
                x[condition_start + i + int(speaker is not None)] = tables[f"cond_embd.{i}.weight"][
                    (buckets or {}).get(key, unknown)
                ]
        directions = tuple(sorted(deltas or ()))
        if deltas and state.recurrent.get("directions") is not deltas:
            for i, vec in deltas.items():
                lane.write(self.steering.view((1024,), i * 1024), vec)
            state.recurrent["directions"] = deltas
        logits = lane.tensor("lm.output", (1, 40980))
        for start in range(0, len(x), 64):
            part = x[start : start + 64]
            inputs = lane.tensor("lm.inputs", part.shape)
            lane.write(inputs, part)
            lane.write(self.position, np.asarray([state.position], np.int32))
            last = logits if start + 64 >= len(x) else None
            key = ("lm", state.slot, directions) if len(part) == 1 else None
            lane.run(key, partial(self._build, inputs, last, directions, state.slot))
            state.position += len(part)
        result = lane.read(logits).reshape(10, -1)
        return self.softcap * np.tanh(result / self.softcap)


class CudaZonos(ZonosNetwork):
    def __init__(self, root, device, n_ctx):
        self.ops = Ops(False)
        self.steering = Steering(root / "steer.gguf")
        self.speaker = CudaSpeaker(root / "spk-encoder.gguf", self.ops, device.main)
        self.backbone = CudaBackbone(root / "backbone-ptq.gguf", self.ops, n_ctx, device.main)
        self.vocoder = CudaZac(root / "zac-keep2.gguf", self.ops, device.codec)
        self.normalizer = self._normalizer()

    def warmup(self):
        rows = self.backbone.prompt("好。")
        if len(rows) + 1 <= self.backbone.context:
            state = State()
            self.backbone.forward(rows, state, speaker=np.zeros(192, np.float32))
            self.backbone.forward(rows[-1:], state)
