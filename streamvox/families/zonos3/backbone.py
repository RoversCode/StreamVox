# Adapted from Zyphra ZONOS3-Mini models/lm.py, MIT.
# Copyright (c) 2026 Zyphra, Inc. See third_party/licenses/zonos3-mini-MIT.txt.
"""Full AttnRes、Gated DeltaNet、全局注意力和稀疏专家。每句使用独立的递归状态。"""

from __future__ import annotations

import hashlib
import json
import weakref
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from tokenizers import Tokenizer

from .sampling import CODEBOOKS, PAD, TEXT_PAD
from .weights import Checkpoint, Packed


@dataclass
class State:
    position: int = 0
    kv: dict = field(default_factory=dict)
    conv: dict = field(default_factory=dict)
    recurrent: dict = field(default_factory=dict)
    slot: int = 0


def _delta_cpu(q, k, v, decay, beta, state):
    output = np.empty_like(v)
    for i in range(len(v)):
        state = state * decay[i, :, None, None]
        memory = (state * k[i, :, None, :]).sum(axis=-1)
        delta = (v[i] - memory) * beta[i, :, None]
        state += delta[:, :, None] * k[i, :, None, :]
        output[i] = (state * q[i, :, None, :]).sum(axis=-1)
    return output, state


class Backbone:
    def __init__(self, path, ops, n_ctx=None):
        self.ops, self.xp = ops, ops.xp
        f = Checkpoint(path, "zonos3")
        if (
            f.meta("attention.pattern") != "gdn3_global1"
            or f.meta("residual.type") != "full_attnres"
            or f.meta("n_codebooks") != CODEBOOKS
            or f.meta("audio_pad_id") != PAD
            or f.meta("text_vocab") != TEXT_PAD
            or f.meta("embedding_length") != 1024
        ):
            raise ValueError("不是受支持的 ZONOS3-Mini GGUF")
        if n_ctx and n_ctx > f.meta("context_length"):
            raise ValueError("n_ctx 大于 ZONOS3 上下文窗口")
        self.context = n_ctx or f.meta("context_length")
        self.layers = f.meta("block_count")
        self.eps = f.meta("attention.layer_norm_rms_epsilon")
        self.qk_eps = f.meta("attention.qk_norm_epsilon")
        self.softcap = f.meta("logit_softcap")
        self.silence = np.array(f.meta("silence_frame"), dtype=np.int32)
        self.conditions = dict(
            zip(f.meta("condition.names"), f.meta("condition.bucket_counts"), strict=True)
        )
        self.heads = f.meta("attention.head_count")
        self.kv_heads = f.meta("attention.head_count_kv")
        self.dim = f.meta("head_dim")
        self.gdn_heads = f.meta("gdn.head_count")
        self.gdn_dim = f.meta("gdn.head_dim")
        self.top = f.meta("expert_used_count_per_layer")
        spec = json.loads(f.meta("text_tokenizer_spec"))
        tokenizer = f.meta("tokenizer.json")
        if (
            spec.get("kind") != "superbpe"
            or spec.get("offset") != 4
            or hashlib.sha256(tokenizer.encode()).hexdigest() != spec["sha256"]
        ):
            raise ValueError("SuperBPE 分词器校验失败")
        self.tokenizer = Tokenizer.from_str(tokenizer)
        self._load_weights(f)
        if ops.metal:
            # 跟踪逐帧计算；位置、KV 和表演向量都是输入，不能编入常量。
            self._step = self.xp.compile(partial(Backbone._decode, weakref.proxy(self)))
            self._zero = self.xp.zeros((1024,))

    def _load_weights(self, f):
        ops = self.ops
        self.weights = {}
        self.tables = {}
        for name, tensor in f.tensors.items():
            if (
                len(tensor.shape) == 1
                or name.endswith(".gdn_conv.weight")
                or name == "attnres_q.weight"
                or name.startswith(("audio_embd.", "text_embd.", "cond_embd."))
            ):
                self.tables[name] = self.xp.array(f.array(name), dtype=self.xp.float32)
            else:
                self.weights[name] = ops.matrix(f, name, head=name == "output.weight")
        ops.evaluate(self.tables, [w.tensor if isinstance(w, Packed) else w for w in self.weights.values()])

    def prompt(self, text, *, has_speaker=True, reference=None, silence_frames=3):
        if reference is not None and has_speaker:
            raise ValueError("原声参考与声纹槽互斥")
        tokens = [2] + [i + 4 for i in self.tokenizer.encode(text, add_special_tokens=False).ids] + [3]
        start = int(has_speaker) + len(self.conditions)
        rows = np.full((start + len(tokens) + silence_frames, CODEBOOKS + 1), PAD, np.int32)
        rows[:, -1] = TEXT_PAD
        rows[start : start + len(tokens), -1] = tokens
        for j in range(silence_frames):
            width = min(j + 1, CODEBOOKS)
            rows[-silence_frames + j, :width] = self.silence[:width]
        if reference is not None:
            from .reference import reference_prefix

            rows = np.concatenate((reference_prefix(reference), rows))
        return rows

    def _linear(self, p, x, experts=None):
        return self.ops.matmul(x, self.weights[p + ".weight"], experts)

    def _attention(self, x, i, state):
        p, xp = f"blk.{i}.", self.xp
        t, hd = len(x), self.dim
        q = self._linear(p + "attn_q", x).reshape(t, self.heads, hd)
        k = self._linear(p + "attn_k", x).reshape(t, self.kv_heads, hd)
        v = self._linear(p + "attn_v", x).reshape(t, self.kv_heads, hd)
        q = self.ops.rms(q, None, self.qk_eps) * self.tables[p + "attn_temp"][:, None]
        k = self.ops.rms(k, None, self.qk_eps)
        q = self.ops.rope(q.transpose(1, 0, 2), state.position)
        k = self.ops.rope(k.transpose(1, 0, 2), state.position)
        v = v.transpose(1, 0, 2)
        mask = None
        if self.ops.metal and t == 1 and i in state.kv:
            old_k, old_v = state.kv[i]
            k = xp.slice_update(old_k, k, state.position, axes=[1])
            v = xp.slice_update(old_v, v, state.position, axes=[1])
            valid = xp.arange(k.shape[1]) <= state.position
            mask = xp.where(valid, 0.0, -float("inf")).reshape(1, 1, 1, -1)
        else:
            if i in state.kv:
                old_k, old_v = state.kv[i]
                k = xp.concatenate((old_k[:, : state.position], k), axis=1)
                v = xp.concatenate((old_v[:, : state.position], v), axis=1)
            if t > 1:
                mask = xp.arange(k.shape[1])[None] <= (state.position + xp.arange(t))[:, None]
        state.kv[i] = k, v
        a = self.ops.attention(q[None], k[None], v[None], hd**-0.5, mask)[0]
        gate = self.ops.sigmoid(self._linear(p + "attn_gate", x))
        mixed = a.transpose(1, 0, 2) * gate[:, :, None]
        return self._linear(p + "attn_output", mixed.reshape(t, -1))

    def _silu(self, x):
        return x * self.ops.sigmoid(x)

    def _gdn(self, x, i, state):
        xp, p = self.xp, f"blk.{i}."
        n, h, d = len(x), self.gdn_heads, self.gdn_dim
        a = self._linear(p + "gdn_in", x)
        qkv, z, alpha, beta = xp.split(a, [3 * h * d, 4 * h * d, 4 * h * d + h], axis=1)
        taps = self.tables[p + "gdn_conv.weight"]
        width = taps.shape[1]
        history = state.conv.get(i)
        if history is None:
            history = xp.zeros((width - 1, 3 * h * d), dtype=xp.float32)
        seq = xp.concatenate((history, qkv), axis=0)
        state.conv[i] = seq[-(width - 1) :]
        y = seq[:n] * taps[:, 0]
        for j in range(1, width):
            y = y + seq[j : j + n] * taps[:, j]
        q, k, v = xp.split(self._silu(y).reshape(n, 3 * h, d), 3, axis=1)
        for_q = (q * q).sum(axis=-1, keepdims=True) + 1e-6
        for_k = (k * k).sum(axis=-1, keepdims=True) + 1e-6
        q = q * (xp.rsqrt(for_q) if self.ops.metal else 1 / xp.sqrt(for_q))
        k = k * (xp.rsqrt(for_k) if self.ops.metal else 1 / xp.sqrt(for_k))
        step = xp.logaddexp(alpha + self.tables[p + "gdn_dt_bias"], xp.zeros_like(alpha))
        decay = xp.exp(-xp.exp(self.tables[p + "gdn_A_log"]) * step)
        beta = self.ops.sigmoid(beta)
        memory = state.recurrent.get(i)
        if memory is None:
            memory = xp.zeros((h, d, d), dtype=xp.float32)
        if self.ops.metal:
            from .gdn_metal import gated_delta

            y, mem = gated_delta(
                (q * d**-0.5)[None], k[None], v[None], decay[None], beta[None], memory[None]
            )
            y, state.recurrent[i] = y[0], mem[0]
        else:
            y, state.recurrent[i] = _delta_cpu(q * d**-0.5, k, v, decay, beta, memory)
        y = self.ops.rms(y, self.tables[p + "gdn_norm.weight"], 1e-5)
        return self._linear(p + "attn_output", (y * self._silu(z.reshape(n, h, d))).reshape(n, -1))

    def _experts(self, x, i):
        xp, p = self.xp, f"blk.{i}."
        top = self.top[i]
        if not top:
            h = self._linear(p + "ffn_up", x) * self._silu(self._linear(p + "ffn_gate", x))
            return self._linear(p + "ffn_down", h)
        norm = self.ops.rms(x, self.tables[p + "router_norm.weight"], self.eps)
        logits = self._linear(p + "router", norm)
        selected = xp.argpartition(self.tables[p + "router_bias"] - logits, kth=top - 1, axis=-1)[:, :top]
        probs = self.ops.softmax(xp.take_along_axis(logits, selected, axis=-1), axis=-1)
        z = self._linear(p + "ffn_latent_down", x)[:, None, None]
        gate = self._linear(p + "ffn_gate_exps", z, selected)
        up = self._linear(p + "ffn_up_exps", z, selected)
        h = self._linear(p + "ffn_down_exps", self._silu(gate) * up, selected)
        return self._linear(p + "ffn_latent_up", (h[:, :, 0] * probs[:, :, None]).sum(axis=1))

    def _embed(self, ids):
        tables = self.tables
        x = tables["audio_embd.0.weight"][ids[:, 0]]
        for cb in range(1, CODEBOOKS):
            x = x + tables[f"audio_embd.{cb}.weight"][ids[:, cb]]
        x = x + tables["text_embd.weight"][ids[:, -1]]
        return x

    def _layers(self, x, state, deltas):
        xp, tables = self.xp, self.tables
        x = self.ops.rms(x, None, self.eps)
        bank, scores = [], []

        def mix(y):
            idx = len(bank)
            if deltas and idx in deltas:
                y = y + deltas[idx]
            bank.append(y)
            scores.append(self.ops.rms(y, None, self.eps) @ tables["attnres_q.weight"].T)
            if not idx:
                return y
            weights = self.ops.softmax(xp.stack([s[:, idx] for s in scores]), axis=0)
            return (xp.stack(bank) * weights[:, :, None]).sum(axis=0)

        for i in range(self.layers):
            p = f"blk.{i}."
            y = self.ops.rms(mix(x), tables[p + "attn_norm.weight"], self.eps)
            attn = self._attention(y, i, state) if (i + 1) % 4 == 0 else self._gdn(y, i, state)
            ffn = self.ops.rms(mix(attn), tables[p + "ffn_norm.weight"], self.eps)
            x = self._experts(ffn, i)
        x = self.ops.rms(mix(x), tables["output_norm.weight"], self.eps)
        logits = self._linear("output", x[-1:]).reshape(CODEBOOKS, -1)
        logits = self.softcap * xp.tanh(logits / self.softcap)
        return logits

    def _decode(self, ids, position, kv, conv, recurrent, deltas):
        state = State(position, dict(kv), dict(conv), dict(recurrent))
        logits = self._layers(self._embed(ids), state, deltas)
        return logits, state.kv, state.conv, state.recurrent

    def _metal_frame(self, ids, state, deltas):
        xp = self.xp
        # 以 128 个位置起步，按需翻倍。长句只在越过容量时扩展，不逐帧拼接缓存。
        for i, (key, value) in list(state.kv.items()):
            if state.position >= key.shape[1]:
                capacity = max(128, 1 << state.position.bit_length())
                padding = [(0, 0), (0, capacity - key.shape[1]), (0, 0)]
                state.kv[i] = xp.pad(key, padding), xp.pad(value, padding)
        # 上游 steer.gguf 的表演方向位于 15、19 两处；未指定的方向加零，
        # 保持编译签名稳定，同时保留自定义方向。
        directions = {15: self._zero, 19: self._zero}
        directions.update(deltas or {})
        position = xp.array([state.position], dtype=xp.int32)
        logits, state.kv, state.conv, state.recurrent = self._step(
            ids, position, state.kv, state.conv, state.recurrent, directions
        )
        return logits

    def _save_prefix(self, state):
        # 张量的后续更新会替换字典条目，不原地修改已有数组。
        return State(state.position, dict(state.kv), dict(state.conv), dict(state.recurrent))

    def _restore_prefix(self, saved, state):
        state.position = saved.position
        state.kv.update(saved.kv)
        state.conv.update(saved.conv)
        state.recurrent.update(saved.recurrent)

    def prefill(self, rows, state, *, speaker, buckets, prefix):
        """只缓存最近一段原声前缀。条件、文本、采样状态均在每句重新计算。"""
        if prefix:
            key = rows[:prefix].tobytes()
            if getattr(self, "_prefix_key", None) == key:
                self._restore_prefix(self._prefix_state, state)
            else:
                self._prefix_key = None
                self.forward(rows[:prefix], state, condition_start=None)
                self._prefix_state = self._save_prefix(state)
                self._prefix_key = key
        return self.forward(rows[prefix:], state, speaker=speaker, buckets=buckets)

    def forward(self, rows, state, *, speaker=None, buckets=None, deltas=None, condition_start=0):
        xp, tables = self.xp, self.tables
        if state.position + len(rows) > self.context:
            raise ValueError("ZONOS3 输入超出上下文窗口")
        ids = xp.array(rows, dtype=xp.int32)
        if self.ops.metal and state.position and len(rows) == 1:
            logits = self._metal_frame(ids, state, deltas)
        else:
            x = self._embed(ids)
            if condition_start is not None and (state.position == 0 or buckets is not None):
                if speaker is not None:
                    x[0] = (
                        self._linear("speaker_proj", xp.array(speaker)[None])[0]
                        + tables["speaker_proj.bias"]
                    )
                for j, (key, unknown) in enumerate(self.conditions.items()):
                    x[condition_start + j + int(speaker is not None)] = tables[f"cond_embd.{j}.weight"][
                        (buckets or {}).get(key, unknown)
                    ]
            # CPU 按位置索引专家会展开大矩阵。分批预填充避免随参考时长线性增长。
            if not self.ops.metal and len(x) > 32:
                for start in range(0, len(x), 32):
                    block = x[start : start + 32]
                    logits = self._layers(block, state, deltas)
                    state.position += len(block)
                return np.asarray(logits)
            logits = self._layers(x, state, deltas)
        state.position += len(rows)
        self.ops.evaluate(
            logits, list(state.kv.values()), list(state.conv.values()), list(state.recurrent.values())
        )
        return np.asarray(logits)
