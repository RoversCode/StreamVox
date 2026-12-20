"""S2-Pro 和 Breeze 的流式自回归层。从原生 MLX 分片或固定摘要的 GGUF 直接加载。"""

from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from ...assets.verified_files import cached_sha256 as sha256_file
from .checkpoint import SUFFIX, is_checkpoint, load_component


@dataclass(frozen=True)
class _Model:
    sha256: str
    blocks: int
    width: int
    queries: int
    kv: int
    traditional: bool
    eps: float


_MODELS = {
    "slow_hf_q8_0.gguf": _Model(
        "c4a41add6910bce7cad0425c20a1257ee7e3f9f0a3e3556702efae03c3f71611",
        36,
        2560,
        32,
        8,
        False,
        1e-6,
    ),
    "fast_hf_q8_0.gguf": _Model(
        "d9642448414c81b22c179c517f727008a7b1e5be9216c9ac836d5c3e11c14288",
        4,
        2560,
        32,
        8,
        True,
        1e-6,
    ),
    "backbone.gguf": _Model(
        "8a2953b958fb019e1533b3dc68c97d83d1f4e883940a4ab0fbc4ac58ef2b2d85",
        28,
        2048,
        16,
        8,
        False,
        1e-6,
    ),
    "depth.gguf": _Model(
        "676a1763a7474e6fc19fe3cded5940be0877233fab349739624e548bd56ef336",
        12,
        1024,
        8,
        2,
        True,
        1e-5,
    ),
}

NATIVE_MODELS = {
    "s2_slow": "slow_hf_q8_0.gguf",
    "s2_fast": "fast_hf_q8_0.gguf",
    "breeze_backbone": "backbone.gguf",
    "breeze_depth": "depth.gguf",
}

# S2 的输出为共享的文本嵌入矩阵。只有这段连续的语音标记和结束符参与抽样。
S2_START = 151678
S2_COUNT = 4096
S2_END_OF_TURN = 151645


@dataclass(frozen=True)
class _Projection:
    """连续读取一个投影，避免 Metal 从文件映射复制时频繁发生缺页。"""

    offset: int
    shape: tuple[int, ...]

    def read(self, fd: int) -> np.ndarray:
        data = os.pread(fd, math.prod(self.shape), self.offset)
        return np.frombuffer(data, dtype=np.uint8).reshape(self.shape)


def _skip_gguf_value(data: np.ndarray, offset: int, tag: int) -> int:
    """专用图的摘要已固定，只需解析 GGUF 标量、字符串和一维数组的长度。"""
    count = 1
    if tag == 9:
        tag, count = struct.unpack_from("<IQ", data, offset)
        offset += 12
    if tag == 8:
        for _ in range(count):
            offset += 8 + struct.unpack_from("<Q", data, offset)[0]
        return offset
    sizes = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
    if tag >= len(sizes) or not sizes[tag]:
        raise ValueError(f"不支持的 GGUF 元数据类型 {tag}")
    return offset + count * sizes[tag]


def _tensors(path: Path, spec: _Model) -> dict[str, np.ndarray | _Projection]:
    """跳过大型词表，以只读视图逐层读取。头字段及对齐由固定模型摘要保证。"""

    if sha256_file(path) != spec.sha256:
        raise ValueError(f"语音模型版本与 Metal 加速图不符 {path.name}")
    data = np.memmap(path, mode="r", dtype=np.uint8)
    count, entries = struct.unpack_from("<QQ", data, 8)
    offset = 24
    for _ in range(entries):
        offset += 8 + struct.unpack_from("<Q", data, offset)[0]
        (tag,) = struct.unpack_from("<I", data, offset)
        offset = _skip_gguf_value(data, offset + 4, tag)
    params = {}
    for _ in range(count):
        (size,) = struct.unpack_from("<Q", data, offset)
        offset += 8
        name = data[offset : offset + size].tobytes().decode().removesuffix(".weight")
        offset += size
        (dims,) = struct.unpack_from("<I", data, offset)
        offset += 4
        shape = struct.unpack_from(f"<{dims}Q", data, offset)[::-1]
        offset += dims * 8
        kind, relative = struct.unpack_from("<IQ", data, offset)
        params[name] = (kind, relative, shape)
        offset += 12
    base = (offset + 31) // 32 * 32
    tensors = {}
    for name, (kind, relative, shape) in params.items():
        if kind == 0:
            dtype = np.float32
        elif kind == 8 and len(shape) == 2 and shape[1] % 32 == 0:
            # 每 32 个 int8 权重共用一个小端 float16 比例。
            shape = (shape[0], shape[1] // 32, 34)
            if name.startswith("blk."):
                tensors[name] = _Projection(base + relative, shape)
                continue
            dtype = np.uint8
        else:
            raise ValueError(f"不支持的语音张量类型 {kind}")
        tensors[name] = np.frombuffer(
            data, dtype=dtype, count=math.prod(shape), offset=base + relative
        ).reshape(shape)
    return tensors


def _unpack(rows: np.ndarray) -> mx.array:
    raw = mx.array(rows)
    scale = raw[:, :, :2].view(mx.float16)
    return (raw[:, :, 2:].view(mx.int8).astype(mx.float16) * scale).reshape(rows.shape[0], -1)


# 一个 SIMD 组处理同一行中的 GROUP_SIZE 个权重，直接从两个或四个 Q8_0
# 块拟合一组比例与偏移。浮点权重只在寄存器中短暂停留。
_PACK = """
    const uint lane = thread_index_in_simdgroup;
    const uint group = thread_position_in_grid.x / 32;
    constexpr int blocks = GROUP_SIZE / 32;
    const device uchar *raw = values + group * blocks * 34;
    constexpr uint max_code = (1 << BITS) - 1;
    const uint wi = (group % (WIDTH / GROUP_SIZE)) * GROUP_SIZE + lane;
    float x[blocks], tap[blocks];
    float low = 0.f, high = 0.f, sx = 0.f, sw = 0.f;
    for (int j = 0; j < blocks; ++j) {
        const float d = float(*(device const half *)(raw + 34*j));
        x[j] = d * float(((device const char *)(raw + 34*j + 2))[lane]);
        tap[j] = importance[wi + 32*j];
        low = min(low, x[j]);
        high = max(high, x[j]);
        sx += tap[j] * x[j];
        sw += tap[j];
    }
    // Keep the original reduction order for calibrated 64-weight groups.
    // Small rounding changes can affect a later autoregressive sample.
    const float2 values2 = float2(x[0], x[1]);
    const float2 weights2 = float2(tap[0], tap[1]);
    if (blocks == 2) {
        sx = dot(values2, weights2);
    }
    low = simd_min(low);
    high = simd_max(high);
    sw = simd_sum(sw);
    sx = simd_sum(sx);
    // Choose the lowest activation-weighted error among several clipping ranges.
    float scale = 1.f, bias = 0.f, best = INFINITY;
    for (int trial = 0; trial < (CALIBRATED ? 3 : 2); ++trial) {
        const float span = trial == 0 ? 1.f : (CALIBRATED ?
            (trial == 1 ? .82f : .65f) : (BITS == 3 ? .83f : .94f));
        float a = max((high - low) * span / float(max_code), 1.0e-7f);
        float b = high == low ? low : (high + low - max_code*a) * .5f;
        for (int iter = 0; iter < (BITS == 3 ? 6 : 3); ++iter) {
            float sq = 0.f, sqq = 0.f, sqx = 0.f;
            if (blocks == 2) {
                const float2 code = clamp(rint((values2 - b) / a), 0.f, float(max_code));
                sq = dot(code, weights2);
                sqq = dot(code*weights2, code);
                sqx = dot(code*weights2, values2);
            } else {
                for (int j = 0; j < blocks; ++j) {
                    float q = clamp(rint((x[j] - b) / a), 0.f, float(max_code));
                    sq += q * tap[j];
                    sqq += q * q * tap[j];
                    sqx += q * x[j] * tap[j];
                }
            }
            sq = simd_sum(sq);
            sqq = simd_sum(sqq);
            sqx = simd_sum(sqx);
            const float den = sqq * sw - sq*sq;
            if (den > 1.e-6f) {
                a = max((sqx*sw - sq*sx) / den, 1.e-7f);
                b = (sx - sq*a) / sw;
            }
        }
        float error = 0.f;
        if (blocks == 2) {
            const float2 delta = values2 - (a * clamp(rint((values2-b)/a), 0.f, float(max_code)) + b);
            error = dot(delta*weights2, delta);
        } else {
            for (int j = 0; j < blocks; ++j) {
                const float delta = x[j] - a * clamp(rint((x[j]-b)/a), 0.f, float(max_code)) - b;
                error += tap[j] * delta * delta;
            }
        }
        error = simd_sum(error);
        if (error < best) {
            scale = a;
            bias = b;
            best = error;
        }
    }
    if (lane == 0) {
        scales[group] = half(scale);
        offsets[group] = half(bias);
    }
    for (uint j = 0; j < blocks; ++j) {
        uint q = uint(clamp(rint((x[j] - bias) / scale), 0.f, float(max_code)));
        uint word = q << ((lane % 8) * BITS);
        word |= simd_shuffle_xor(word, 1);
        word |= simd_shuffle_xor(word, 2);
        word |= simd_shuffle_xor(word, 4);
        if ((lane & 7) == 0) {
            uint off = (group*(GROUP_SIZE/8) + j*4 + lane/8) * BITS;
            for (int i = 0; i < BITS; ++i) packed[off+i] = uchar(word >> (i*8));
        }
    }
"""


@lru_cache(maxsize=1)
def _packer():
    return mx.fast.metal_kernel(
        name="streamvox_voice_pack",
        source=_PACK,
        input_names=["values", "importance"],
        output_names=["packed", "scales", "offsets"],
    )


def pack_q8(blocks: np.ndarray, bits: int, importance=None, *, group_size=64):
    if blocks.ndim != 3 or blocks.shape[2] != 34 or blocks.dtype != np.uint8:
        raise ValueError("语音权重需要 Q8_0 格式")
    rows, groups = blocks.shape[:2]
    width = groups * 32
    if bits not in (3, 4) or group_size not in (64, 128) or width % group_size:
        raise ValueError("不支持的语音量化布局")
    if importance is not None and (importance.shape != (width,) or importance.dtype != mx.float32):
        raise ValueError("语音量化通道数不符")
    packed, scales, offsets = _packer()(
        inputs=[
            mx.array(blocks),
            mx.ones((width,), dtype=mx.float32) if importance is None else importance,
        ],
        template=[
            ("BITS", bits),
            ("WIDTH", width),
            ("GROUP_SIZE", group_size),
            ("CALIBRATED", importance is not None),
        ],
        grid=(rows * (width // group_size) * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, width // 8 * bits), (rows, width // group_size), (rows, width // group_size)],
        output_dtypes=[mx.uint8, mx.float16, mx.float16],
    )
    return packed.view(mx.uint32), scales, offsets


def _unsigned_q8(blocks):
    # 原始有符号 Q8_0 位模式平移 128，保持原比例和分组，构造 MLX 所需的无符号布局。
    raw = mx.array(blocks)
    scale = mx.contiguous(raw[:, :, :2].view(mx.float16).squeeze(-1))
    shifted = mx.contiguous(mx.bitwise_xor(raw[:, :, 2:], 128))
    return shifted.view(mx.uint32).reshape(raw.shape[0], -1), scale, -128 * scale


def _matrices(parts, bits, group_size, importance=None):
    """拼接要使用同一份输入的投影，处理完一层即回收临时分配。"""
    packed = [
        _unsigned_q8(w) if bits == 8 else pack_q8(w, bits, importance, group_size=group_size) for w in parts
    ]
    joined = tuple(mx.concatenate(columns, axis=0) for columns in zip(*packed, strict=True))
    if importance is None:
        mx.eval(joined)
    return joined


def _linear(x, weights):
    if len(weights) == 1:
        return x @ weights[0].T
    if len(weights) == 3 and weights[1].dtype == mx.uint16:
        from .indexed import project_bf16

        return project_bf16(x, weights)
    bits = weights[0].shape[-1] * 32 // x.shape[-1]
    if len(weights) == 2:
        return mx.quantized_matmul(
            x, *weights, bits=bits, group_size=32, mode="mxfp8" if bits == 8 else "mxfp4"
        )
    return mx.quantized_matmul(x, *weights, bits=bits, group_size=x.shape[-1] // weights[1].shape[-1])


def _swiglu(x):
    gate, y = mx.split(x, 2, axis=-1)
    return gate * mx.sigmoid(gate) * y


class VoiceTransformer:
    """四种语音码网络，共用分组查询注意力、稠密或量化投影。

    按模型保留头数、键归一化、RoPE 排布、位置频率和所有层。模型文件只读，
    原生分片不再校准或量化。所有接口由同一个推理线程调用。
    """

    head_dim = 128

    def __init__(self, path: Path):
        native = is_checkpoint(path)
        component = path.name.removesuffix(SUFFIX)
        filename = NATIVE_MODELS.get(component) if native else path.name
        if filename not in _MODELS:
            raise ValueError("未知语音模型版本")
        spec = _MODELS[filename]
        if not mx.metal.is_available():
            raise RuntimeError("Metal 不可用")
        self.width = spec.width
        self.traditional = spec.traditional
        self.n_heads, self.n_kv = spec.queries, spec.kv
        self.rotary_base = 1000000.0
        self.rotary_freqs = None
        self.eps = spec.eps
        self.layers = []
        self.embedding = None
        self.output = self.output_q8 = None
        self.backbone = filename == "backbone.gguf"
        self.is_depth = filename == "depth.gguf"
        self.activation = mx.compile(_swiglu)
        if native:
            state = load_component(path, component, {"layers", "norm", "embedding", "output", "rotary_freqs"})
            self.layers, self.norm = state["layers"], state["norm"]
            self.output, self.embedding = state["output"], state["embedding"]
            self.rotary_freqs = state["rotary_freqs"]
            self.dtype = self.norm.dtype
            self.head_rows = self.output.shape[0]
            expected = {"s2_slow": 4097, "s2_fast": 4096, "breeze_backbone": 2052, "breeze_depth": 15 * 2051}
            if (
                len(self.layers) != spec.blocks
                or self.norm.shape != (spec.width,)
                or self.output.shape != (expected[component], spec.width)
                or (self.rotary_freqs is not None) != self.is_depth
            ):
                raise ValueError("原生自回归层与输出词表不符")
            if self.is_depth:
                self.rotary_base = None
            return
        self.dtype = mx.float16
        arrays = _tensors(path, spec)
        if self.is_depth:
            # Llama 3 的分频段缩放来自导出文件。
            scale = mx.array(arrays["rope_freqs"])
            self.rotary_freqs = scale * mx.power(mx.array(500000.0), mx.arange(0, 128, 2) / 128)
            self.rotary_base = None
            self.embedding = _unpack(arrays["token_embd"])
            self.output = _unpack(arrays["output"])
            self.head_rows = self.output.shape[0]
            mx.eval(self.rotary_freqs, self.embedding, self.output)
        elif self.backbone:
            self.output = _unpack(arrays["token_embd"])
            self.head_rows = self.output.shape[0]
            mx.eval(self.output)
        elif path.name == "slow_hf_q8_0.gguf":
            # 不计算随后会被白名单丢弃的 15 万个文本候选。
            w = arrays["token_embd"]
            self.output = mx.concatenate(
                [
                    _unpack(w[S2_START : S2_START + S2_COUNT]),
                    _unpack(w[S2_END_OF_TURN : S2_END_OF_TURN + 1]),
                ],
                axis=0,
            )
            self.head_rows = self.output.shape[0]
            mx.eval(self.output)
        else:
            self.head_rows = arrays["output"].shape[0]
            self.output_q8 = _unsigned_q8(arrays["output"])
            mx.eval(self.output_q8)

        self.norm = mx.array(arrays["output_norm"]).astype(mx.float16)
        with path.open("rb") as file:
            for i in range(spec.blocks):
                prefix = f"blk.{i}."
                weights = {
                    name.removeprefix(prefix): value.read(file.fileno())
                    if isinstance(value, _Projection)
                    else value
                    for name, value in arrays.items()
                    if name.startswith(prefix)
                }
                self.layers.append(self._layer(weights))
                del weights
        mx.eval(self.norm)

    @staticmethod
    def _layer(w):
        def norm(name):
            return mx.array(w[name]).astype(mx.float16) if name in w else None

        def combine(*names):
            # 通用包保留原有 Q8_0 的全部码值和分组。仅翻转符号位以供 MLX 读取。
            return _matrices([w[k] for k in names], 8, 32)

        return (
            norm("attn_norm"),
            combine("attn_q", "attn_k", "attn_v"),
            norm("attn_q_norm"),
            norm("attn_k_norm"),
            combine("attn_output"),
            norm("ffn_norm"),
            combine("ffn_gate", "ffn_up"),
            combine("ffn_down"),
        )

    def _rotate(self, x, offset):
        return mx.fast.rope(
            x,
            self.head_dim,
            traditional=self.traditional,
            base=self.rotary_base,
            freqs=self.rotary_freqs,
            scale=1.0,
            offset=offset,
        )

    def _attention(self, y, qn, kn, offset, cache, valid):
        batch, length, _ = y.shape
        q_width = self.n_heads * self.head_dim
        kv_width = self.n_kv * self.head_dim
        q, k, v = mx.split(y, [q_width, q_width + kv_width], axis=-1)
        q, k, v = (a.reshape(batch, length, -1, self.head_dim).transpose(0, 2, 1, 3) for a in (q, k, v))
        if qn is not None:
            q = mx.fast.rms_norm(q, qn, self.eps)
            k = mx.fast.rms_norm(k, kn, self.eps)
        q = self._rotate(q, offset)
        k = self._rotate(k, offset)
        if cache is not None:
            old_k, old_v = cache
            if valid is None:
                k = mx.concatenate([old_k, k], axis=2)
                v = mx.concatenate([old_v, v], axis=2)
            else:
                k = mx.slice_update(old_k, k, offset.reshape(1), axes=(2,))
                v = mx.slice_update(old_v, v, offset.reshape(1), axes=(2,))
        mask = valid if valid is not None else ("causal" if length > 1 else None)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.head_dim**-0.5, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(batch, length, q_width)
        return y, k, v

    def _block(self, x, layer, offset, cache=None, valid=None, last=False, project=_linear):
        pre, qkv, qn, kn, out, post, gate_up, down = layer
        length = x.shape[1]
        y = project(mx.fast.rms_norm(x, pre, self.eps), qkv)
        y, k, v = self._attention(y, qn, kn, offset, cache, valid)
        if last and length > 1:
            y, x = y[:, -1:, :], x[:, -1:, :]
        x = x + project(y, out)
        ff = project(mx.fast.rms_norm(x, post, self.eps), gate_up)
        x = x + project(self.activation(ff), down)
        return x, k, v

    def forward(self, x, offset, cache=None, valid=None):
        """主干按绝对位置写入预分配区，单帧内深度解码只需短暂的连续 KV。"""
        updated = []
        for i, layer in enumerate(self.layers):
            pair = cache[2 * i : 2 * i + 2] if cache is not None else None
            x, k, v = self._block(x, layer, offset, pair, valid, i == len(self.layers) - 1)
            updated.extend((k, v))
        return mx.fast.rms_norm(x, self.norm, self.eps), updated

    def logits(self, hidden, start: int = 0, count: int = 0):
        x = hidden.reshape(hidden.shape[0], -1)
        if self.output_q8 is not None:
            scores = mx.quantized_matmul(x, *self.output_q8, bits=8, group_size=32)
        else:
            weight = self.output[start : start + count] if count else self.output
            scores = x @ weight.T
        return scores.astype(mx.float32)

    def close(self):
        self.layers.clear()
        self.activation = self.norm = self.rotary_freqs = None
        self.output = self.output_q8 = self.embedding = None
