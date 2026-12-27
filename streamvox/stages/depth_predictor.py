"""提供多码本深度预测阶段与分位置拆头投影器，统一覆盖 Qwen3/S2-Pro/Breeze/MOSS。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np

from ..backends.core_native import (
    GGML_Q8_0_BLOCK_BYTES,
    GGML_Q8_0_BLOCK_SIZE,
    SVX_HEAD_MODE_LLAMA_SLICE,
    SVX_HEAD_MODE_SPLIT_F32,
    SVX_HEAD_MODE_SPLIT_Q8_0,
    SVX_STEP_INPUT_EMBED,
    SVX_STEP_INPUT_TOKEN,
    SvxDepthFrameConfig,
)
from ..backends.llama.runtime import llama_decode_scope
from .base import MountedAdapter, compute_adapter_fingerprint
from .gpu_ops import GpuLinearOps
from .sampler import SamplingParams, UnifiedSampler

if TYPE_CHECKING:
    from ..backends.core_native import NativeCoreBridge, NativeDepthWorkspace
    from ..backends.llama.lora import GgufAdapterPool
    from ..backends.llama.runtime import LlamaContext, LlamaContextConfig, LlamaModel


def _as_q8_0_bytes(buffer: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """将单个拆头的原始 Q8_0 缓冲区规整为连续一维 ``uint8`` 数组。"""
    if isinstance(buffer, np.ndarray):
        return np.ascontiguousarray(buffer).view(np.uint8).reshape(-1)
    if isinstance(buffer, memoryview):
        raw = buffer if buffer.c_contiguous else memoryview(buffer.tobytes())
        return np.frombuffer(raw, dtype=np.uint8)
    if isinstance(buffer, (bytes, bytearray)):
        return np.frombuffer(buffer, dtype=np.uint8)
    raise TypeError(f"不支持的 Q8_0 权重缓冲类型：{type(buffer).__name__}")


def _dequantize_q8_0_to_f32(raw_bytes: np.ndarray, out_dim: int, in_dim: int) -> np.ndarray:
    """按 GGML Q8_0 块格式（2 字节 FP16 缩放 + 32 字节 int8）在纯 NumPy 中反量化为 FP32。"""
    n_blocks = out_dim * (in_dim // GGML_Q8_0_BLOCK_SIZE)
    blocks = np.ascontiguousarray(raw_bytes, dtype=np.uint8).reshape(n_blocks, GGML_Q8_0_BLOCK_BYTES)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    quants = blocks[:, 2:].view(np.int8).astype(np.float32)
    return np.ascontiguousarray((quants * scales).reshape(out_dim, in_dim), dtype=np.float32)


def _normalize_optional_bias(bias: np.ndarray | None, out_dim: int, step_idx: int) -> np.ndarray | None:
    """校验并规整单个拆头的可选一维 ``float32`` 偏置向量。"""
    if bias is None:
        return None
    bias_arr = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
    if bias_arr.size != out_dim:
        raise ValueError(f"第 {step_idx} 步偏置长度与权重行数不一致。")
    return bias_arr


def _normalize_embed_tables(
    embed_tables: np.ndarray | None,
    hidden_dim: int,
    embed_stride_elems: int,
) -> tuple[np.ndarray | None, int, int]:
    """将 1D/2D/3D 嵌入表规整为扁平连续 ``float32`` 数组及步间偏移、单表词表宽度。"""
    if embed_tables is None:
        return None, 0, 0
    arr = np.ascontiguousarray(embed_tables, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("embed_tables 不能为空。")
    if embed_stride_elems < 0:
        raise ValueError("embed_stride_elems 不能为负数。")
    if arr.ndim == 3:
        _n_tables, vocab, dim = arr.shape
        if dim != hidden_dim:
            raise ValueError(f"embed_tables 末维必须为 {hidden_dim}，实际为 {dim}。")
        stride = vocab * dim if embed_stride_elems == 0 else int(embed_stride_elems)
        return arr.reshape(-1), stride, int(vocab)
    if arr.ndim == 2:
        total_rows, dim = arr.shape
        if dim != hidden_dim:
            raise ValueError(f"embed_tables 末维必须为 {hidden_dim}，实际为 {dim}。")
        stride = int(embed_stride_elems)
        vocab = total_rows if stride == 0 else stride // dim
        return arr.reshape(-1), stride, int(vocab)
    if arr.ndim == 1 and arr.size % hidden_dim == 0:
        stride = int(embed_stride_elems)
        vocab = (arr.size // hidden_dim) if stride == 0 else stride // hidden_dim
        return arr, stride, int(vocab)
    raise ValueError(f"embed_tables 形状非法：{arr.shape}（期望末维为 {hidden_dim}）。")


def _lookup_embed_row(
    flat_embed: np.ndarray,
    stride_elems: int,
    hidden_dim: int,
    table_index: int,
    token_id: int,
) -> np.ndarray:
    """按统一偏移公式 ``table_index * stride_elems + token_id * hidden_dim`` 提取单行嵌入。"""
    offset = int(table_index) * stride_elems + int(token_id) * hidden_dim
    end = offset + hidden_dim
    if offset < 0 or end > flat_embed.size:
        raise IndexError(f"嵌入查表越界：table={table_index}, token={token_id}, offset={offset}。")
    return flat_embed[offset:end]


@dataclass(frozen=True, slots=True)
class DepthLoopSpec:
    """声明各模型家族深度码本循环的结构差异，避免为不同码本步数造畸形继承树。

    Args:
        num_codebooks: 每帧总码本数（Qwen3=16, S2-Pro=10, Breeze=16, MOSS=16/32）。
        prefill_tokens: 每帧深度模型启动时的预填充 token 数（Breeze=1，Qwen3/S2-Pro=2）。
        token_offset_stride: 联合词表模式下相邻码本步的 token 偏置步长（Breeze=vocab_size，其余通常为 0）。
        logit_slice_size: 未拆头时的每步输出切片宽度（Qwen3=2048，Breeze=2051），避免采样扫描全联合词表。
        use_external_split_heads: 是否启用外部 ``SplitHeadProjector`` 搭配 ``vocab_size=1`` 精简 GGUF。
    """

    num_codebooks: int
    prefill_tokens: int
    token_offset_stride: int = 0
    logit_slice_size: int | None = None
    use_external_split_heads: bool = False

    def __post_init__(self) -> None:
        """校验循环规格基础合法性。"""
        if self.num_codebooks <= 0:
            raise ValueError("num_codebooks 必须为正整数。")
        if self.prefill_tokens <= 0:
            raise ValueError("prefill_tokens 必须为正整数。")
        if self.token_offset_stride < 0:
            raise ValueError("token_offset_stride 不能为负数。")
        if self.logit_slice_size is not None and self.logit_slice_size <= 0:
            raise ValueError("logit_slice_size 必须为正整数或 None。")


class SplitHeadProjector:
    """外部化分位置小输出头（如 Qwen3 15×[2048,1024]、Breeze 15×[2051,1024]）。

    业务意图：
    配合离线切出的 ``vocab_size=1`` 精简 GGUF（#24 实证 b8683 下可直接出 hidden 且跳过
    30,720 / 32,816 合并大头 93%+ 的废算与 D2H 拷贝），按当前步序号仅乘对应码本小头，
    严格保持数学比特等价。

    Args:
        weights_per_step: 各深度步的 FP32 权重矩阵序列，每项形状为 ``[vocab_out, hidden_dim]``。
        biases_per_step: 可选偏置序列，与权重序列等长。
        gpu_ops: 可选共享 ``GpuLinearOps`` 执行器。
        op_prefix: 注册到 ``gpu_ops`` 的层名称前缀。
        native_core: 可选 ``streamvox_core`` 原生加速桥接器；存在且未走 ``gpu_ops`` 时直通原生 GEMV。
        q8_0_weights_per_step: 可选原始 GGML Q8_0 拆头字节块序列，配合 ``native_core`` 零 FP32 展开直算。
        hidden_dim: 使用 ``q8_0_weights_per_step`` 时必须提供的隐藏维度（32 的整数倍）。
        head_vocab_size: 使用 ``q8_0_weights_per_step`` 时必须提供的单头词表输出维度。
    """

    def __init__(
        self,
        weights_per_step: Sequence[np.ndarray] = (),
        *,
        biases_per_step: Sequence[np.ndarray | None] | None = None,
        gpu_ops: GpuLinearOps | None = None,
        op_prefix: str = "split_head",
        native_core: NativeCoreBridge | None = None,
        q8_0_weights_per_step: Sequence[bytes | bytearray | memoryview | np.ndarray] | None = None,
        hidden_dim: int | None = None,
        head_vocab_size: int | None = None,
    ) -> None:
        has_f32 = bool(weights_per_step)
        has_q8_0 = bool(q8_0_weights_per_step)
        if has_f32 and has_q8_0:
            raise ValueError("不能同时提供 FP32 weights_per_step 与 q8_0_weights_per_step。")
        if not has_f32 and not has_q8_0:
            raise ValueError("weights_per_step 不能为空。")

        self._gpu_ops = gpu_ops
        self._native_core = native_core
        self._is_q8_0 = False
        self._hidden_dim: int | None = None
        self._head_vocab_size: int | None = None
        self._weights_t: list[np.ndarray] = []
        self._weights_row_major: list[np.ndarray] = []
        self._q8_0_weights: list[np.ndarray] = []
        self._biases: list[np.ndarray | None] = []
        self._packed_native_cache: tuple[int, np.ndarray, np.ndarray | None, int] | None = None

        if has_q8_0:
            assert q8_0_weights_per_step is not None
            self.num_steps = len(q8_0_weights_per_step)
            self._op_names = tuple(f"{op_prefix}_{idx}" for idx in range(self.num_steps))
            self._init_q8_0_heads(
                q8_0_weights_per_step,
                biases_per_step=biases_per_step,
                hidden_dim=hidden_dim,
                head_vocab_size=head_vocab_size,
            )
            return

        self.num_steps = len(weights_per_step)
        self._op_names = tuple(f"{op_prefix}_{idx}" for idx in range(self.num_steps))
        self._init_f32_heads(weights_per_step, biases_per_step=biases_per_step)

    @classmethod
    def from_q8_0(
        cls,
        q8_0_weights_per_step: Sequence[bytes | bytearray | memoryview | np.ndarray],
        *,
        hidden_dim: int,
        head_vocab_size: int,
        biases_per_step: Sequence[np.ndarray | None] | None = None,
        gpu_ops: GpuLinearOps | None = None,
        op_prefix: str = "split_head",
        native_core: NativeCoreBridge | None = None,
    ) -> SplitHeadProjector:
        """从原始 GGML Q8_0 拆头字节块构造投影器（有 ``native_core`` 时零 FP32 展开直算）。

        Args:
            q8_0_weights_per_step: 各步原始 Q8_0 字节缓冲序列。
            hidden_dim: 输入隐藏维度（须为 32 的正整数倍）。
            head_vocab_size: 每个小头的输出词表大小。
            biases_per_step: 可选偏置序列。
            gpu_ops: 可选共享 ``GpuLinearOps`` 执行器。
            op_prefix: 注册到 ``gpu_ops`` 的层前缀。
            native_core: 可选 ``NativeCoreBridge`` 实例。

        Returns:
            配置完成的 ``SplitHeadProjector`` 实例。
        """
        return cls(
            (),
            biases_per_step=biases_per_step,
            gpu_ops=gpu_ops,
            op_prefix=op_prefix,
            native_core=native_core,
            q8_0_weights_per_step=q8_0_weights_per_step,
            hidden_dim=hidden_dim,
            head_vocab_size=head_vocab_size,
        )

    def _init_q8_0_heads(
        self,
        q8_0_weights_per_step: Sequence[bytes | bytearray | memoryview | np.ndarray],
        *,
        biases_per_step: Sequence[np.ndarray | None] | None,
        hidden_dim: int | None,
        head_vocab_size: int | None,
    ) -> None:
        """初始化原始 Q8_0 拆头；存在 ``native_core`` 且未托管 ``gpu_ops`` 时零展开保留原始块。"""
        if biases_per_step is not None and len(biases_per_step) != self.num_steps:
            raise ValueError("biases_per_step 长度必须与 weights_per_step 一致。")
        if hidden_dim is None or head_vocab_size is None or hidden_dim <= 0 or head_vocab_size <= 0:
            raise ValueError("使用 q8_0_weights_per_step 时必须提供正整数 hidden_dim 与 head_vocab_size。")
        if hidden_dim % GGML_Q8_0_BLOCK_SIZE != 0:
            raise ValueError(f"Q8_0 拆头要求 hidden_dim 为 {GGML_Q8_0_BLOCK_SIZE} 的整数倍，实际为 {hidden_dim}。")

        self._hidden_dim = int(hidden_dim)
        self._head_vocab_size = int(head_vocab_size)
        expected_bytes = self._head_vocab_size * (self._hidden_dim // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
        keep_raw_q8_0 = self._gpu_ops is None and self._native_core is not None

        for idx, raw_item in enumerate(q8_0_weights_per_step):
            raw_bytes = _as_q8_0_bytes(raw_item)
            if raw_bytes.nbytes != expected_bytes:
                raise ValueError(
                    f"第 {idx} 步 Q8_0 拆头字节数不匹配：期望 {expected_bytes}，实际 {raw_bytes.nbytes}。"
                )
            bias_arr = _normalize_optional_bias(
                None if biases_per_step is None else biases_per_step[idx],
                self._head_vocab_size,
                idx,
            )
            if keep_raw_q8_0:
                self._q8_0_weights.append(raw_bytes)
                self._biases.append(bias_arr)
                continue

            # 未启用原生 Q8_0 GEMV 或走 gpu_ops 时，透明反量化为 FP32 保持与原路径完全等价。
            dequant = _dequantize_q8_0_to_f32(raw_bytes, self._head_vocab_size, self._hidden_dim)
            if self._gpu_ops is not None:
                self._gpu_ops.register_linear(self._op_names[idx], dequant, bias=bias_arr)
                continue
            self._weights_t.append(np.ascontiguousarray(dequant.T, dtype=np.float32))
            self._biases.append(bias_arr)

        self._is_q8_0 = keep_raw_q8_0

    def _init_f32_heads(
        self,
        weights_per_step: Sequence[np.ndarray],
        *,
        biases_per_step: Sequence[np.ndarray | None] | None,
    ) -> None:
        """初始化标准 FP32 拆头，按执行后端选择 cuBLAS、原生行主序或 NumPy 预转置存储。"""
        if biases_per_step is not None and len(biases_per_step) != self.num_steps:
            raise ValueError("biases_per_step 长度必须与 weights_per_step 一致。")

        uniform_shape: tuple[int, int] | None = None
        shapes_uniform = True
        for idx, weight in enumerate(weights_per_step):
            arr = np.ascontiguousarray(weight, dtype=np.float32)
            if arr.ndim != 2 or 0 in arr.shape:
                raise ValueError(f"第 {idx} 步拆头权重必须为非空二维数组，实际为 {arr.shape}。")
            shape = (int(arr.shape[0]), int(arr.shape[1]))
            if uniform_shape is None:
                uniform_shape = shape
            elif shape != uniform_shape:
                shapes_uniform = False

            bias_arr = _normalize_optional_bias(
                None if biases_per_step is None else biases_per_step[idx],
                shape[0],
                idx,
            )
            if self._gpu_ops is not None:
                self._gpu_ops.register_linear(self._op_names[idx], arr, bias=bias_arr)
                continue
            if self._native_core is not None:
                self._weights_row_major.append(arr)
                self._biases.append(bias_arr)
                continue
            self._weights_t.append(np.ascontiguousarray(arr.T, dtype=np.float32))
            self._biases.append(bias_arr)

        if shapes_uniform and uniform_shape is not None:
            self._head_vocab_size, self._hidden_dim = uniform_shape

    @property
    def is_q8_0(self) -> bool:
        """返回当前拆头是否直接保留原始 Q8_0 量化块（零 FP32 展开）。"""
        return self._is_q8_0

    @property
    def native_core(self) -> NativeCoreBridge | None:
        """返回绑定的 ``NativeCoreBridge``，未配置时为 None。"""
        return self._native_core

    @property
    def hidden_dim(self) -> int | None:
        """当所有步输入维度一致时返回 ``hidden_dim``，否则返回 None。"""
        return self._hidden_dim

    @property
    def head_vocab_size(self) -> int | None:
        """当所有步输出词表一致时返回 ``head_vocab_size``，否则返回 None。"""
        return self._head_vocab_size

    @property
    def can_pack_native_heads(self) -> bool:
        """判断当前拆头能否打包为连续原生缓冲供 ``svx_depth_decode_frame`` 直接消费。"""
        if self._hidden_dim is None or self._head_vocab_size is None:
            return False
        if self._gpu_ops is not None:
            return False
        return self._is_q8_0 or bool(self._weights_row_major) or bool(self._weights_t)

    def pack_native_heads(self) -> tuple[int, np.ndarray, np.ndarray | None, int]:
        """将全部步拆头打包并缓存为连续原生缓冲。

        Returns:
            四元组 ``(head_mode, packed_weights, packed_biases, head_stride_bytes)``。
        """
        if self._packed_native_cache is not None:
            return self._packed_native_cache
        if not self.can_pack_native_heads:
            raise RuntimeError("当前 SplitHeadProjector 不支持打包为原生连续拆头缓冲。")
        assert self._hidden_dim is not None and self._head_vocab_size is not None

        if self._is_q8_0:
            head_mode = SVX_HEAD_MODE_SPLIT_Q8_0
            packed_heads = np.ascontiguousarray(np.stack(self._q8_0_weights, axis=0), dtype=np.uint8)
            stride_bytes = int(self._q8_0_weights[0].nbytes)
        else:
            head_mode = SVX_HEAD_MODE_SPLIT_F32
            rows = (
                self._weights_row_major
                if self._weights_row_major
                else [np.ascontiguousarray(w_t.T, dtype=np.float32) for w_t in self._weights_t]
            )
            packed_heads = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float32)
            stride_bytes = int(self._head_vocab_size * self._hidden_dim * 4)

        packed_biases: np.ndarray | None = None
        if any(item is not None for item in self._biases):
            zero_row = np.zeros((self._head_vocab_size,), dtype=np.float32)
            packed_biases = np.ascontiguousarray(
                np.stack([zero_row if item is None else item for item in self._biases], axis=0),
                dtype=np.float32,
            )

        self._packed_native_cache = (head_mode, packed_heads, packed_biases, stride_bytes)
        return self._packed_native_cache

    def project(self, step_index: int, hidden: np.ndarray) -> np.ndarray:
        """按 0 起始的深度步序号，将隐藏态投影为该码本的 logits。

        Args:
            step_index: 深度步序号，范围 ``[0, num_steps)``。
            hidden: 隐藏态数组，末维等于 ``hidden_dim``。

        Returns:
            ``float32`` 连续 logits 数组。
        """
        if not 0 <= step_index < self.num_steps:
            raise IndexError(f"step_index={step_index} 超出拆头范围 [0, {self.num_steps})。")
        if self._gpu_ops is not None:
            return self._gpu_ops.linear(self._op_names[step_index], hidden)
        if self._native_core is not None:
            bias = self._biases[step_index]
            if self._is_q8_0:
                assert self._head_vocab_size is not None
                return self._native_core.dequant_q8_0_gemv(
                    hidden,
                    self._q8_0_weights[step_index],
                    self._head_vocab_size,
                    bias=bias,
                )
            return self._native_core.linear_f32(hidden, self._weights_row_major[step_index], bias=bias)
        out = np.matmul(np.asarray(hidden, dtype=np.float32), self._weights_t[step_index])
        bias = self._biases[step_index]
        if bias is not None:
            out = out + bias
        return np.ascontiguousarray(out, dtype=np.float32)


class DepthPredictorStage:
    """多码本深度预测阶段，每帧轻重置 KV 并消除合并大词表废算。

    Args:
        stage_id: 逻辑阶段标识（如 ``predictor``、``fast``、``depth``、``local_lm``）。
        model: 常驻 ``LlamaModel`` 实例。
        context_config: 上下文配置（推荐按实际 ``num_codebooks`` 紧凑配置 ``n_ctx`` 与 ``n_batch``）。
        loop_spec: 该模型家族的深度循环规格。
        adapter_pool: 可选 GGUF LoRA 句柄池。
        split_heads: 可选外部 ``SplitHeadProjector``；配置时自动由隐藏态投影替代合并大头。
        native_core: 可选 ``streamvox_core`` 原生加速桥接器；配置时 ``decode_frame`` 走单次 C 紧循环。
    """

    def __init__(
        self,
        *,
        stage_id: str,
        model: LlamaModel,
        context_config: LlamaContextConfig,
        loop_spec: DepthLoopSpec,
        adapter_pool: GgufAdapterPool | None = None,
        split_heads: SplitHeadProjector | None = None,
        native_core: NativeCoreBridge | None = None,
    ) -> None:
        self.stage_id = stage_id
        self.model = model
        self.loop_spec = loop_spec
        self._adapter_pool = adapter_pool
        self.split_heads = split_heads
        self._native_core = native_core
        self._native_workspace: NativeDepthWorkspace | None = None
        self.context: LlamaContext = model.create_context(context_config)
        self._active_mounts: tuple[MountedAdapter, ...] = ()
        self._adapter_fingerprint: str = "base"
        self._closed = False

    @property
    def adapter_fingerprint(self) -> str:
        """返回本深度阶段当前激活的适配器指纹。"""
        return self._adapter_fingerprint

    @property
    def native_core(self) -> NativeCoreBridge | None:
        """返回可选绑定的 ``NativeCoreBridge``，未启用时为 None。"""
        return self._native_core

    @property
    def uses_native_core(self) -> bool:
        """返回本深度阶段是否已配置原生整帧紧循环加速。"""
        return self._native_core is not None

    def reset_frame(self) -> None:
        """重置当前帧的深度 KV 缓存（纯 Attention 模型默认走 ``clear_data=False`` 零 memset）。"""
        if self._closed:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 已关闭。")
        self.context.clear_memory()

    def prefill_frame(
        self,
        embeddings: np.ndarray,
        *,
        seq_ids: Sequence[int],
        extract_output: bool = False,
        step_index: int = 0,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """向深度预测器注入当前帧起始嵌入（支持 1-token 条件或 2-token 合并预填充）。

        Args:
            embeddings: 形状为 ``[B, L, D]``（或单分支 ``[L, D]``）的起始嵌入。
            seq_ids: 各分支序列编号。
            extract_output: 是否提取末位输出（如 Qwen3/S2-Pro 2-token prefill 直接出第 1 步 logits）。
            step_index: ``extract_output=True`` 时对应的 0 起始深度步序号。

        Returns:
            ``(logits, hidden)`` 二元组；未请求输出时返回 ``(None, None)``。
        """
        if self._closed:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 已关闭。")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or 0 in arr.shape[:2]:
            raise ValueError(f"prefill_frame 嵌入必须为 [B, L, D]，实际为 {arr.shape}。")

        batch_size, seq_len, hidden_dim = arr.shape
        if len(seq_ids) != batch_size:
            raise ValueError("seq_ids 长度必须等于 batch_size。")

        packed = np.ascontiguousarray(arr.reshape(batch_size * seq_len, hidden_dim), dtype=np.float32)
        positions = np.tile(np.arange(seq_len, dtype=np.int32), batch_size)
        seq_arr = np.repeat(np.asarray(seq_ids, dtype=np.int32), seq_len)
        logits_indices = tuple((branch + 1) * seq_len - 1 for branch in range(batch_size)) if extract_output else ()

        if not extract_output:
            self.context.decode_embeddings(
                packed,
                positions,
                seq_arr,
                logits_indices=(),
                extract_logits=False,
                extract_embeddings=False,
            )
            return None, None

        return self._decode_and_project_embeddings(
            packed,
            positions=positions,
            seq_ids=seq_arr,
            logits_indices=logits_indices,
            step_index=step_index,
        )

    def step_token(
        self,
        tokens: np.ndarray,
        *,
        position: int,
        seq_ids: Sequence[int],
        step_index: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """按离散码本 token 推进深度预测一步（适用于 Breeze 等内置嵌入表的深度模型）。

        Args:
            tokens: 当前步各分支输入码本编号，形状为 ``[B]`` 或 ``[B, 1]``。
            position: 当前步在帧内 KV 中的绝对位置。
            seq_ids: 各分支序列编号。
            step_index: 0 起始的深度步序号，用于偏置计算、拆头索引或 logits 切片。

        Returns:
            ``(logits, hidden)`` 二元组。
        """
        if self._closed:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 已关闭。")
        tok_arr = np.asarray(tokens, dtype=np.int32).reshape(-1)
        batch_size = int(tok_arr.size)
        if batch_size == 0 or len(seq_ids) != batch_size:
            raise ValueError("tokens 与 seq_ids 必须非空且长度一致。")

        if self.loop_spec.token_offset_stride > 0:
            tok_arr = tok_arr + int(step_index * self.loop_spec.token_offset_stride)

        positions = np.full(batch_size, int(position), dtype=np.int32)
        seq_arr = np.asarray(seq_ids, dtype=np.int32)
        logits_indices = tuple(range(batch_size))

        if self.split_heads is not None:
            _logits, hidden = self.context.decode_tokens(
                np.ascontiguousarray(tok_arr, dtype=np.int32),
                positions,
                seq_arr,
                logits_indices=logits_indices,
                extract_logits=False,
                extract_embeddings=True,
            )
            if hidden is None:
                raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 启用拆头但未获得隐藏态。")
            return self.split_heads.project(step_index, hidden), hidden

        logits, hidden = self.context.decode_tokens(
            np.ascontiguousarray(tok_arr, dtype=np.int32),
            positions,
            seq_arr,
            logits_indices=logits_indices,
            extract_logits=True,
            extract_embeddings=False,
            logit_slice=self._resolve_logit_slice(step_index),
        )
        if logits is None:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 未返回 logits。")
        return logits, hidden

    def step_embedding(
        self,
        embeddings: np.ndarray,
        *,
        position: int,
        seq_ids: Sequence[int],
        step_index: int,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """按外部查表嵌入推进深度预测一步（适用于 Qwen3、S2-Pro 及 ``vocab_size=1`` 拆头模型）。

        Args:
            embeddings: 当前步嵌入，形状为 ``[B, D]`` 或 ``[D]``。
            position: 当前步在帧内 KV 中的绝对位置。
            seq_ids: 各分支序列编号。
            step_index: 0 起始的深度步序号。

        Returns:
            ``(logits, hidden)`` 二元组。
        """
        if self._closed:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 已关闭。")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr[:, 0, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"step_embedding 输入必须为 [B, D]，实际为 {arr.shape}。")

        batch_size = int(arr.shape[0])
        if len(seq_ids) != batch_size:
            raise ValueError("seq_ids 长度必须等于 batch_size。")

        positions = np.full(batch_size, int(position), dtype=np.int32)
        seq_arr = np.asarray(seq_ids, dtype=np.int32)
        logits_indices = tuple(range(batch_size))
        logits, hidden = self._decode_and_project_embeddings(
            np.ascontiguousarray(arr, dtype=np.float32),
            positions=positions,
            seq_ids=seq_arr,
            logits_indices=logits_indices,
            step_index=step_index,
        )
        if logits is None:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 未返回 logits。")
        return logits, hidden

    def decode_frame(
        self,
        prefill_embeddings: np.ndarray,
        *,
        n_steps: int,
        sampler: UnifiedSampler,
        sampling_params: SamplingParams | Sequence[SamplingParams],
        seq_ids: Sequence[int] = (0,),
        step_input_mode: Literal["embed", "token"] = "embed",
        embed_tables: np.ndarray | None = None,
        embed_stride_elems: int = 0,
        base_accum_embed: np.ndarray | None = None,
        accumulate_embed: bool = False,
        eos_step0_token_id: int = -1,
        clear_kv_data: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """执行单帧多步深度码本解码；启用 ``native_core`` 时单次跨 C 边界跑完整帧紧循环。

        Args:
            prefill_embeddings: 起始预填充嵌入，形状为 ``[B, L, D]`` 或 ``[L, D]``。
            n_steps: 本帧需预测的深度步数（含预填充末位产出的第 0 步）。
            sampler: 请求独占的 ``UnifiedSampler`` 实例。
            sampling_params: 全部步共用的单个 ``SamplingParams`` 或长度为 ``n_steps`` 的配置序列。
            seq_ids: 各分支序列编号，默认 ``(0,)``；CFG 双分支传 ``(0, 1)``。
            step_input_mode: 第 ``1..n_steps-1`` 步的输入模式（``embed`` 查外置表或 ``token`` 喂码本号）。
            embed_tables: 可选嵌入表（用于 ``embed`` 步进查表及 ``accumulate_embed`` 累加）。
            embed_stride_elems: 相邻步嵌入表的元素跨度；共享单表传 ``0``，3D 表传 ``0`` 时自动推导。
            base_accum_embed: 可选初始累加嵌入向量 ``[D]``。
            accumulate_embed: 是否原地累加第 ``0..n_steps-1`` 步采样码本的对应嵌入。
            eos_step0_token_id: 第 0 步早停结束符编号；小于 0 时禁用早停。
            clear_kv_data: 清空 KV 时是否清零显存数据；为 None 时按 ``model.is_recurrent`` 自动决策。

        Returns:
            三元组 ``(codes, accum_embed, steps_executed)``：
            - ``codes`` 为形状 ``[n_steps]`` 的 ``int32`` 码本数组；
            - ``accum_embed`` 在 ``accumulate_embed=True`` 且未早停时返回 ``[D]`` ``float32``，否则为 None；
            - ``steps_executed`` 为实际执行的步数（早停时为 1，正常完成为 ``n_steps``）。
        """
        if self._closed:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 已关闭。")
        if n_steps <= 0:
            raise ValueError("n_steps 必须为正整数。")
        if step_input_mode not in {"embed", "token"}:
            raise ValueError(f"不支持的 step_input_mode：{step_input_mode!r}")

        arr = np.ascontiguousarray(prefill_embeddings, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr[None, :, :]
        if arr.ndim != 3 or 0 in arr.shape:
            raise ValueError(f"prefill_embeddings 必须为非空 [B, L, D]，实际为 {arr.shape}。")

        n_branches, n_prefill, hidden_dim = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
        if len(seq_ids) != n_branches:
            raise ValueError("seq_ids 长度必须等于 prefill_embeddings 的分支数。")

        step_params = (
            (sampling_params,) * n_steps if isinstance(sampling_params, SamplingParams) else tuple(sampling_params)
        )
        if len(step_params) != n_steps:
            raise ValueError(f"sampling_params 长度必须为 {n_steps}，实际为 {len(step_params)}。")

        flat_embed, stride_elems, table_vocab = _normalize_embed_tables(embed_tables, hidden_dim, embed_stride_elems)
        if (accumulate_embed or (step_input_mode == "embed" and n_steps > 1)) and flat_embed is None:
            raise ValueError("启用 embed 步进或 accumulate_embed 时必须提供 embed_tables。")

        if self._can_run_native_frame(n_steps=n_steps, n_branches=n_branches, seq_ids=seq_ids, step_params=step_params):
            return self._decode_frame_native(
                arr,
                n_steps=n_steps,
                n_prefill=n_prefill,
                n_branches=n_branches,
                hidden_dim=hidden_dim,
                sampler=sampler,
                step_params=step_params,
                step_input_mode=step_input_mode,
                flat_embed=flat_embed,
                stride_elems=stride_elems,
                table_vocab=table_vocab,
                base_accum_embed=base_accum_embed,
                accumulate_embed=accumulate_embed,
                eos_step0_token_id=int(eos_step0_token_id),
                clear_kv_data=clear_kv_data,
            )

        return self._decode_frame_python(
            arr,
            n_steps=n_steps,
            n_prefill=n_prefill,
            n_branches=n_branches,
            hidden_dim=hidden_dim,
            sampler=sampler,
            step_params=step_params,
            seq_ids=seq_ids,
            step_input_mode=step_input_mode,
            flat_embed=flat_embed,
            stride_elems=stride_elems,
            base_accum_embed=base_accum_embed,
            accumulate_embed=accumulate_embed,
            eos_step0_token_id=int(eos_step0_token_id),
            clear_kv_data=clear_kv_data,
        )

    def _can_run_native_frame(
        self,
        *,
        n_steps: int,
        n_branches: int,
        seq_ids: Sequence[int],
        step_params: tuple[SamplingParams, ...],
    ) -> bool:
        """检查当前帧是否满足单次 ``svx_depth_decode_frame`` 快路径全部前置约束。"""
        if self._native_core is None:
            return False
        if not int(getattr(self.context, "handle", 0) or 0):
            return False
        if n_branches not in (1, 2) or tuple(int(s) for s in seq_ids) != tuple(range(n_branches)):
            return False
        if any(param.allowed_extra_tokens for param in step_params):
            return False
        if len({param.suppressed_tokens for param in step_params}) > 1:
            return False
        if self.split_heads is not None:
            return self.split_heads.can_pack_native_heads and self.split_heads.num_steps >= n_steps
        return True

    def _ensure_native_workspace(self, max_tokens: int, hidden_dim: int, max_vocab: int) -> NativeDepthWorkspace:
        """按需创建或扩容复用的原生深度工作区，避免每帧分配释放原生批次缓冲。"""
        assert self._native_core is not None
        ws = self._native_workspace
        if (
            ws is not None
            and not ws.closed
            and ws.max_tokens >= max_tokens
            and ws.hidden_dim == hidden_dim
            and ws.max_vocab >= max_vocab
        ):
            return ws
        if ws is not None:
            ws.close()
        self._native_workspace = self._native_core.create_depth_workspace(max_tokens, hidden_dim, max_vocab)
        return self._native_workspace

    def _sync_context_embeddings_mode(self, ctx_handle: int, *, need_emb: bool) -> None:
        """在调用原生紧循环前同步 ``LlamaContext`` 的 embeddings 提取状态，避免 C 侧读到空指针或错态。"""
        api = getattr(self.context, "_api", None)
        set_emb = getattr(api, "llama_set_embeddings", None) if api is not None else None
        if not callable(set_emb):
            return
        current = getattr(self.context, "_extract_hidden", None)
        if current is not None and bool(current) == need_emb:
            return
        set_emb(ctx_handle, bool(need_emb))
        setattr(self.context, "_extract_hidden", bool(need_emb))

    def _resolve_native_head_layout(
        self,
        n_steps: int,
        full_vocab_size: int,
    ) -> tuple[int, int, int, np.ndarray | None, np.ndarray | None, np.ndarray | None, int]:
        """解析原生整帧解码所需的输出头模式、词表宽度、切片偏移与连续拆头缓冲。"""
        if self.split_heads is not None:
            head_mode, heads_buf, biases_buf, stride_bytes = self.split_heads.pack_native_heads()
            assert self.split_heads.head_vocab_size is not None
            head_vocab = int(self.split_heads.head_vocab_size)
            return head_mode, head_vocab, max(full_vocab_size, head_vocab), heads_buf, biases_buf, None, stride_bytes

        slice_size = self.loop_spec.logit_slice_size
        head_vocab = full_vocab_size if slice_size is None else int(slice_size)
        if full_vocab_size <= 0 or head_vocab <= 0 or full_vocab_size < head_vocab:
            raise ValueError(
                f"LLAMA_SLICE 模式要求模型真实词表 {full_vocab_size} >= 单步切片宽度 {head_vocab}。"
            )
        if slice_size is None:
            return SVX_HEAD_MODE_LLAMA_SLICE, head_vocab, full_vocab_size, None, None, None, 0

        stride = self.loop_spec.token_offset_stride if self.loop_spec.token_offset_stride > 0 else slice_size
        offsets = np.arange(n_steps, dtype=np.int32) * int(stride)
        max_end = int(offsets[-1]) + head_vocab
        if max_end > full_vocab_size:
            raise ValueError(f"LLAMA_SLICE 切片末位 {max_end} 超出模型真实词表大小 {full_vocab_size}。")
        return SVX_HEAD_MODE_LLAMA_SLICE, head_vocab, full_vocab_size, None, None, offsets, 0

    def _decode_frame_native(
        self,
        prefill_arr: np.ndarray,
        *,
        n_steps: int,
        n_prefill: int,
        n_branches: int,
        hidden_dim: int,
        sampler: UnifiedSampler,
        step_params: tuple[SamplingParams, ...],
        step_input_mode: Literal["embed", "token"],
        flat_embed: np.ndarray | None,
        stride_elems: int,
        table_vocab: int,
        base_accum_embed: np.ndarray | None,
        accumulate_embed: bool,
        eos_step0_token_id: int,
        clear_kv_data: bool | None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """单次调用 ``svx_depth_decode_frame`` 完成整帧清空 KV、预填充、多步循环与累加。"""
        assert self._native_core is not None
        if not self._native_core.is_llama_bound:
            api = getattr(self.context, "_api", None)
            llama_lib = getattr(api, "llama", None) if api is not None else None
            if llama_lib is not None:
                self._native_core.bind_llama(llama_lib)

        full_vocab_size = int(getattr(self.model, "vocab_size", 0) or 0)
        (
            head_mode,
            head_vocab_size,
            cfg_full_vocab_size,
            split_heads_buf,
            split_head_biases,
            head_vocab_offsets,
            head_stride_bytes,
        ) = self._resolve_native_head_layout(n_steps, full_vocab_size)

        clear_flag = bool(getattr(self.model, "is_recurrent", False)) if clear_kv_data is None else bool(clear_kv_data)
        frame_cfg = SvxDepthFrameConfig(
            n_steps=n_steps,
            n_prefill_tokens=n_prefill,
            n_branches=n_branches,
            hidden_dim=hidden_dim,
            head_vocab_size=head_vocab_size,
            full_vocab_size=cfg_full_vocab_size,
            clear_kv_data=1 if clear_flag else 0,
            head_mode=head_mode,
            step_input_mode=SVX_STEP_INPUT_EMBED if step_input_mode == "embed" else SVX_STEP_INPUT_TOKEN,
            token_id_stride=int(self.loop_spec.token_offset_stride),
            accumulate_embed=1 if accumulate_embed else 0,
            eos_step0_token_id=eos_step0_token_id,
            head_stride_bytes=head_stride_bytes,
            embed_stride_elems=stride_elems,
            embed_table_vocab=table_vocab,
            _pad0=0,
        )
        step_cfgs = [sampler._build_native_config(param, head_vocab_size) for param in step_params]
        suppressed = step_params[0].suppressed_tokens or None
        workspace = self._ensure_native_workspace(
            max(n_branches * n_prefill, n_branches),
            hidden_dim,
            max(head_vocab_size, cfg_full_vocab_size, 1),
        )

        # 持 LlamaContext 锁复检句柄并同步 embeddings 模式，杜绝并发 close() 引发 UAF 或提取态错乱。
        ctx_lock = getattr(self.context, "_lock", None)
        need_emb = head_mode != SVX_HEAD_MODE_LLAMA_SLICE
        with (ctx_lock if ctx_lock is not None else nullcontext()), llama_decode_scope(self.model):
            ctx_handle = int(getattr(self.context, "handle", 0) or 0)
            if getattr(self.context, "_closed", False) or not ctx_handle:
                raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 底层 LlamaContext 已关闭。")
            self._sync_context_embeddings_mode(ctx_handle, need_emb=need_emb)
            codes, accum, steps_executed = self._native_core.decode_depth_frame(
                workspace,
                frame_cfg,
                step_cfgs,
                llama_ctx=ctx_handle,
                prefill_embd=prefill_arr,
                split_heads_buf=split_heads_buf,
                split_head_biases=split_head_biases,
                embed_tables_f32=flat_embed,
                base_accum_embed_f32=base_accum_embed,
                head_vocab_offsets=head_vocab_offsets,
                suppressed_tokens=suppressed,
            )
        if eos_step0_token_id >= 0 and steps_executed == 1 and int(codes[0]) == eos_step0_token_id:
            return codes, None, 1
        return codes, accum, steps_executed

    def _decode_frame_python(
        self,
        prefill_arr: np.ndarray,
        *,
        n_steps: int,
        n_prefill: int,
        n_branches: int,
        hidden_dim: int,
        sampler: UnifiedSampler,
        step_params: tuple[SamplingParams, ...],
        seq_ids: Sequence[int],
        step_input_mode: Literal["embed", "token"],
        flat_embed: np.ndarray | None,
        stride_elems: int,
        base_accum_embed: np.ndarray | None,
        accumulate_embed: bool,
        eos_step0_token_id: int,
        clear_kv_data: bool | None,
    ) -> tuple[np.ndarray, np.ndarray | None, int]:
        """未启用原生核心时的纯 Python 整帧深度解码回退路径，语义与原生快路径逐项等价。"""
        if clear_kv_data is None:
            self.reset_frame()
        else:
            self.context.clear_memory(clear_data=bool(clear_kv_data))

        logits0, _ = self.prefill_frame(prefill_arr, seq_ids=seq_ids, extract_output=True, step_index=0)
        if logits0 is None:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) prefill_frame 未返回有效 logits。")

        codes = np.zeros((n_steps,), dtype=np.int32)
        neg0 = None if n_branches == 1 else logits0[1]
        prev_code = sampler.sample(logits0[0], step_params[0], negative_logits=neg0)
        codes[0] = prev_code
        if eos_step0_token_id >= 0 and prev_code == eos_step0_token_id:
            return codes, None, 1

        accum: np.ndarray | None = None
        if accumulate_embed:
            assert flat_embed is not None
            accum = (
                np.zeros((hidden_dim,), dtype=np.float32)
                if base_accum_embed is None
                else np.array(base_accum_embed, dtype=np.float32, copy=True).reshape(hidden_dim)
            )
            accum += _lookup_embed_row(flat_embed, stride_elems, hidden_dim, 0, prev_code)

        for step_idx in range(1, n_steps):
            position = n_prefill + step_idx - 1
            if step_input_mode == "embed":
                assert flat_embed is not None
                row = _lookup_embed_row(flat_embed, stride_elems, hidden_dim, step_idx - 1, prev_code)
                step_emb = np.broadcast_to(row[None, :], (n_branches, hidden_dim))
                step_logits, _ = self.step_embedding(step_emb, position=position, seq_ids=seq_ids, step_index=step_idx)
            else:
                step_tokens = np.full((n_branches,), prev_code, dtype=np.int32)
                step_logits, _ = self.step_token(step_tokens, position=position, seq_ids=seq_ids, step_index=step_idx)
            neg = None if n_branches == 1 else step_logits[1]
            prev_code = sampler.sample(step_logits[0], step_params[step_idx], negative_logits=neg)
            codes[step_idx] = prev_code
            if accum is not None and flat_embed is not None:
                accum += _lookup_embed_row(flat_embed, stride_elems, hidden_dim, step_idx, prev_code)

        return codes, accum, n_steps

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换本深度阶段的 GGUF LoRA 适配器（幂等，底座零重载）。"""
        if self._closed:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 已关闭。")
        stage_mounts = tuple(
            mount for mount in mounts if mount.stage_id == self.stage_id and mount.format == "gguf_lora"
        )
        new_fp = compute_adapter_fingerprint(stage_mounts)
        if new_fp == self._adapter_fingerprint:
            return

        if not stage_mounts or new_fp == "base":
            self.context.clear_adapters()
            self._active_mounts = ()
            self._adapter_fingerprint = "base"
            return

        if self._adapter_pool is None:
            raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 未配置 GgufAdapterPool，无法挂载 LoRA。")
        from ..backends.llama.lora import AdapterKey

        pairs = []
        for mount in stage_mounts:
            if round(mount.scale, 4) == 0.0:
                continue
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            handle = self._adapter_pool.get_or_load(key, mount.path)
            pairs.append((handle, mount.scale))
        if not pairs:
            self.context.clear_adapters()
            self._active_mounts = ()
            self._adapter_fingerprint = "base"
            return

        self.context.set_adapters(pairs)
        self._active_mounts = stage_mounts
        self._adapter_fingerprint = new_fp

    def unmount_adapters(self) -> None:
        """卸载本深度阶段全部动态 LoRA。"""
        self.mount_adapters(())

    def close(self) -> None:
        """幂等释放原生工作区、适配器绑定与深度上下文。"""
        if self._closed:
            return
        self._closed = True
        workspace = self._native_workspace
        self._native_workspace = None
        try:
            if workspace is not None:
                workspace.close()
        finally:
            try:
                self.context.clear_adapters()
            finally:
                self._active_mounts = ()
                self._adapter_fingerprint = "base"
                self.context.close()

    def _resolve_logit_slice(self, step_index: int) -> tuple[int, int] | None:
        """在未拆头的联合词表模式下，仅切片当前码本所需区间以节省 D2H 拷贝与采样扫描。"""
        slice_size = self.loop_spec.logit_slice_size
        if slice_size is None:
            return None
        stride = self.loop_spec.token_offset_stride if self.loop_spec.token_offset_stride > 0 else slice_size
        return int(step_index * stride), int(slice_size)

    def _decode_and_project_embeddings(
        self,
        packed: np.ndarray,
        *,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        logits_indices: tuple[int, ...],
        step_index: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """统一执行嵌入解码并按需走外部拆头投影。"""
        if self.split_heads is not None:
            _logits, hidden = self.context.decode_embeddings(
                packed,
                positions,
                seq_ids,
                logits_indices=logits_indices,
                extract_logits=False,
                extract_embeddings=True,
            )
            if hidden is None:
                raise RuntimeError(f"DepthPredictorStage({self.stage_id}) 启用拆头但未获得隐藏态。")
            return self.split_heads.project(step_index, hidden), hidden

        return self.context.decode_embeddings(
            packed,
            positions,
            seq_ids,
            logits_indices=logits_indices,
            extract_logits=True,
            extract_embeddings=False,
            logit_slice=self._resolve_logit_slice(step_index),
        )
