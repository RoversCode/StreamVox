"""MOSS-TTS-Nano from the original tied BF16 tables. Accumulate projections in FP32."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx

from .sampling import sample

from .precise import product
from .voxcpm_linear import packed_mode

# An input row stays in registers while fetching four output rows. The BF16->FP32
# expansion is exact and local to a thread. No expanded weight tensor is allocated.
_VECTOR = """
    const uint n = thread_position_in_grid.y * 4;
    const uint lane = thread_position_in_grid.x;
    float a[4] = {0, 0, 0, 0};
    for (uint i = lane * 4; i < K; i += 128) {
        const float4 input(x[i], x[i+1], x[i+2], x[i+3]);
        for (uint j = 0; j < 4; ++j) {
            const uint k = (n + j) * K + i;
            /*LOAD_VECTOR*/
            a[j] += dot(input, weight);
        }
    }
    for (uint j = 0; j < 4; ++j) {
        float total = simd_sum(a[j]);
        if (lane == 0) y[n+j] = total + b[n+j];
    }
"""

# An 8x8 simdgroup tile reads transposed rows of the original unmodified weight.
_MATRIX = """
    const uint col = thread_position_in_grid.x / 32 * 8;
    const uint row = thread_position_in_grid.y * 8;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    for (uint i = 0; i < K; i += 8) {
        simdgroup_float8x8 a, wt;
        simdgroup_load(a, x + row*K+i, K);
        /*LOAD_TILE*/
        simdgroup_multiply_accumulate(acc, a, wt, acc);
    }
    simdgroup_store(acc, y + row*N+col, N);
"""


_NATIVE = """
        simdgroup_matrix<bfloat, 8, 8> raw;
        simdgroup_load(raw, w + col*K+i, K, ulong2(0,0), true);
        wt.thread_elements()[0] = float(raw.thread_elements()[0]);
        wt.thread_elements()[1] = float(raw.thread_elements()[1]);
"""

# Each fragment holds a pair of columns in the transposed matrix.
_BITS = """
        const uint lane = thread_index_in_simdgroup;
        const uint r = ((lane >> 1) & 3) + ((lane >> 2) & 4);
        const uint c = ((lane >> 1) & 4) + 2 * (lane & 1);
        const uint p = (col + c) * K + i + r;
        wt.thread_elements()[0] = as_type<float>(uint(w[p]) << 16);
        wt.thread_elements()[1] = as_type<float>(uint(w[p+K]) << 16);
"""


@lru_cache(maxsize=4)
def _kernel(single, mode):
    if single:
        load = (
            "const float4 weight(w[k], w[k+1], w[k+2], w[k+3]);"
            if mode == "native"
            else "const float4 weight = as_type<float4>(uint4(w[k], w[k+1], w[k+2], w[k+3]) << 16);"
        )
        source = _VECTOR.replace("/*LOAD_VECTOR*/", load)
    else:
        source = _MATRIX.replace("/*LOAD_TILE*/", _NATIVE if mode == "native" else _BITS)
    return mx.fast.metal_kernel(
        name=("streamvox_bf16_gemv_" if single else "streamvox_bf16_gemm_") + mode,
        input_names=["x", "w", "b"] if single else ["x", "w"],
        output_names=["y"],
        source=source,
        header="#include <metal_simdgroup_matrix>\n",
    )


def linear(x, weights):
    w, bias = weights
    if w.dtype != mx.bfloat16 or x.dtype != mx.float32:
        return mx.addmm(bias, x, w.T)
    mode = packed_mode()
    if mode is None:
        raise ValueError("此设备不支持已打包的 BF16 投影")
    return _project(x, weights, mode)


def _project(x, weights, mode):
    w, bias = weights
    if mode == "bits":
        w = w.view(mx.uint16)
    n, k = w.shape
    if not x.size or k % 128 or not n or n % 8 or x.shape[-1] != k or n * k >= 2**32:
        raise ValueError("MOSS 投影尺寸不符")
    m = x.size // k
    if m == 1:
        return _kernel(True, mode)(
            inputs=[x, w, bias],
            template=[("K", k)],
            grid=(32, n // 4, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(*x.shape[:-1], n)],
            output_dtypes=[mx.float32],
        )[0]
    size = (m + 7) // 8 * 8
    rows = x.reshape(m, k)
    if size > m:
        rows = mx.pad(rows, ((0, size - m), (0, 0)))
    y = _kernel(False, mode)(
        inputs=[rows, w],
        template=[("N", n), ("K", k)],
        grid=(4 * n, size // 8, 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(size, n)],
        output_dtypes=[mx.float32],
    )[0]
    return y[:m].reshape(*x.shape[:-1], n) + bias


def norm(x, weights):
    return mx.fast.layer_norm(x, *weights, 1e-5)


def block(x, layer, offset, cache=None, valid=None):
    pre, qkv, out, post, up, down = layer
    length = x.shape[1]
    y = linear(norm(x, pre), qkv)
    q, k, v = mx.split(y.reshape(1, length, 36, 64).transpose(0, 2, 1, 3), 3, axis=1)
    q, k = (mx.fast.rope(z, 64, traditional=True, base=10000.0, scale=1.0, offset=offset) for z in (q, k))
    if cache is not None:
        if valid is not None:
            k, v = (
                mx.slice_update(old, new, offset.reshape(1), axes=(2,))
                for old, new in zip(cache, (k, v), strict=True)
            )
        else:
            k, v = (mx.concatenate((old, new), axis=2) for old, new in zip(cache, (k, v), strict=True))
    mask = valid if valid is not None else ("causal" if length > 1 else None)
    if q.dtype != mx.float32:
        attention = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mask)
    else:
        # 多位置 SDPA 的常规矩阵乘法可能在某些 Apple GPU 上使用 TF32。
        # 显式执行 FP32 规约，防止拆分前缀后发生额外的单步误差。
        if length == 1:
            score = mx.sum(q * k, axis=-1)[:, :, None, :]
        else:
            score = product(q, k.swapaxes(-2, -1))
        if valid is not None:
            score = mx.where(valid, score, -mx.inf)
        elif length > 1:
            positions = mx.arange(length) + offset
            score = mx.where(positions[:, None] >= mx.arange(k.shape[2]), score, -mx.inf)
        prob = mx.softmax(score * 0.125, axis=-1, precise=True)
        attention = (
            mx.sum(prob.swapaxes(-2, -1) * v, axis=2, keepdims=True) if length == 1 else product(prob, v)
        )
    x = x + linear(attention.transpose(0, 2, 1, 3).reshape(1, length, 768), out)
    h = linear(norm(x, post), up)
    # GPT-2 gelu_new, using the coefficients of the trained graph.
    h = 0.5 * h * (1 + mx.tanh(0.7978845608028654 * (h + 0.044715 * h**3)))
    return x + linear(h, down), k, v


class MossNetwork:
    """12 global blocks and a one-layer, 17-position local decoder with tied output weights."""

    def __init__(self, path):
        from .checkpoint import load_component

        if not packed_mode():
            raise ValueError("此设备不支持 MOSS BF16 投影")
        state = load_component(path, "moss_transformer", {"main", "final", "local", "tail", "text", "audio"})
        self.main, self.final = state["main"], state["final"]
        self.local, self.tail = state["local"], state["tail"]
        self.text, self.audio = state["text"], state["audio"]
        if len(self.main) != 12 or self.text.shape != (16384, 768) or self.audio.shape != (16, 1024, 768):
            raise ValueError("MOSS 词表、码本或层数不符")
        self.dtype = self.final[0].dtype
        self.zero = mx.zeros(1024, dtype=self.dtype)
        self.slot = self.text[9].astype(self.dtype).reshape(1, 1, -1)
        self.control = self.text[mx.array([9, 7])].astype(self.dtype)
        self._advance = mx.compile(self._next)
        self._sample = mx.compile(self._codes)
        self._prefix = self._key = None
        self.reset()

    def reset(self):
        self._guard = None
        self.cache = self.hidden = self.seen = None
        self.pos = 0

    def invalidate(self):
        self.reset()
        self._key = self._prefix = None

    def embed(self, rows):
        text = self.text[rows[:, 0]].astype(self.dtype)
        indices = rows[:, 1:]
        mask = indices != 1024
        safe = mx.where(mask, indices, 0)
        parts = self.audio[mx.arange(16)[None, :], safe].astype(self.dtype)
        parts = mx.where(mask[..., None], parts, 0)
        # Match the original sequential summation over all 16 codebooks.
        for i in range(16):
            text = text + parts[:, i]
        return text[None]

    def forward(self, x, start, cache=None, valid=None):
        updated = []
        for index, layer in enumerate(self.main):
            previous = cache[2 * index : 2 * index + 2] if cache is not None else None
            x, k, v = block(x, layer, start, previous, valid)
            updated.extend([k, v])
        return norm(x[:, -1:], self.final), updated

    def _prefill(self, rows):
        for start in range(0, len(rows), 256):
            segment = rows[start : start + 256]
            x = self.embed(mx.array(segment))
            self.hidden, self.cache = self.forward(x, self.pos, self.cache)
            self.pos += len(segment)
            mx.eval(self.hidden, self.cache)

    def begin(self, request):
        self.reset()
        hit = self._key == request.prefix_fingerprint and self._prefix is not None
        if not hit:
            self.invalidate()
            self._prefill(request.prefix_rows)
            self._key = request.prefix_fingerprint
            self._prefix = (self.pos, self.cache)
        self.pos, self.cache = self._prefix
        self._prefill(request.suffix_rows)
        self.seen = mx.zeros((16, 1024), dtype=mx.bool_)
        return hit

    def _codes(self, hidden, seen, uniforms, temperature, text_temperature, k, p, penalty):
        h, keys, values = block(hidden, self.local, 0)
        control = norm(h, self.tail) @ self.control.T
        stop = sample(control, uniforms[0], 0, 1.0, text_temperature)
        finite = mx.isfinite(control).all()
        x = self.slot
        frame = []
        for q in range(16):
            h, keys, values = block(x, self.local, q + 1, (keys, values))
            logits = linear(norm(h, self.tail), (self.audio[q], self.zero))
            finite = finite & mx.isfinite(logits).all()
            token = sample(logits, uniforms[q + 1], k, p, temperature, penalty, seen[q])
            frame.append(token)
            if q < 15:
                x = self.audio[q, token].astype(self.dtype).reshape(1, 1, -1)
        # Read the margin with the existing stop flag. No second projection,
        # frame loop, waveform inspection or additional synchronization.
        pair = control.reshape(2).astype(mx.float32)
        return mx.stack([mx.where(finite, stop, -1).astype(mx.float32), pair[1] - pair[0]]), mx.stack(frame)

    def _next(self, frame, seen, cache, offset):
        seen = seen | (mx.arange(1024)[None, :] == frame[:, None])
        emb = self.embed(mx.concatenate([mx.array([9]), frame])[None])
        valid = mx.arange(cache[0].shape[2]) <= offset
        h, updated = self.forward(emb, offset, cache, valid)
        return h, updated, seen

    def generate(self, uniforms, options):
        stop, frame = self._sample(
            self.hidden,
            self.seen,
            mx.array(uniforms),
            options.audio_temperature if options.do_sample else 0.0,
            options.text_temperature if options.do_sample else 0.0,
            options.audio_top_k,
            options.audio_top_p,
            options.audio_repetition_penalty,
        )
        mx.eval(stop, frame)
        signal, margin = stop.tolist()
        if signal < 0:
            raise RuntimeError("MOSS 产生了无效的采样分数")
        if options.end_guard and options.do_sample and options.text_temperature > 0:
            if self._guard is None:
                from ...families.moss_tts_nano.endings import EndGuard

                self._guard = EndGuard()
            signal = self._guard.observe(margin / options.text_temperature, bool(signal))
        if signal:
            return None
        if self.pos == self.cache[0].shape[2]:
            padding = 128 - self.pos % 128
            pads = [(0, 0), (0, 0), (0, padding), (0, 0)]
            self.cache = [mx.pad(v, pads) for v in self.cache]
        self.hidden, self.cache, self.seen = self._advance(frame, self.seen, self.cache, mx.array(self.pos))
        self.pos += 1
        # Caller can hand the previous frame to the asynchronous codec while this runs.
        mx.async_eval(self.hidden, self.cache, self.seen)
        return frame

    def close(self):
        self.invalidate()
        self._advance = self._sample = None
        self.main.clear()
