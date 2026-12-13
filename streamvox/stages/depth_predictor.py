"""提供多码本深度预测阶段与分位置拆头投影器，统一覆盖 Qwen3/S2-Pro/Breeze/MOSS。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .base import MountedAdapter, compute_adapter_fingerprint
from .gpu_ops import GpuLinearOps

if TYPE_CHECKING:
    from ..backends.llama.lora import GgufAdapterPool
    from ..backends.llama.runtime import LlamaContext, LlamaContextConfig, LlamaModel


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
        weights_per_step: 各深度步的权重矩阵序列，每项形状为 ``[vocab_out, hidden_dim]``。
        biases_per_step: 可选偏置序列，与 ``weights_per_step`` 等长。
        gpu_ops: 可选共享 ``GpuLinearOps`` 执行器。
        op_prefix: 注册到 ``gpu_ops`` 的层名称前缀。
    """

    def __init__(
        self,
        weights_per_step: Sequence[np.ndarray],
        *,
        biases_per_step: Sequence[np.ndarray | None] | None = None,
        gpu_ops: GpuLinearOps | None = None,
        op_prefix: str = "split_head",
    ) -> None:
        if not weights_per_step:
            raise ValueError("weights_per_step 不能为空。")
        if biases_per_step is not None and len(biases_per_step) != len(weights_per_step):
            raise ValueError("biases_per_step 长度必须与 weights_per_step 一致。")

        self.num_steps = len(weights_per_step)
        self._gpu_ops = gpu_ops
        self._op_names: tuple[str, ...] = tuple(f"{op_prefix}_{idx}" for idx in range(self.num_steps))
        self._weights_t: list[np.ndarray] = []
        self._biases: list[np.ndarray | None] = []

        for idx, weight in enumerate(weights_per_step):
            arr = np.asarray(weight, dtype=np.float32)
            if arr.ndim != 2 or 0 in arr.shape:
                raise ValueError(f"第 {idx} 步拆头权重必须为非空二维数组，实际为 {arr.shape}。")
            bias = None if biases_per_step is None else biases_per_step[idx]
            if gpu_ops is not None:
                gpu_ops.register_linear(self._op_names[idx], arr, bias=bias)
                continue
            self._weights_t.append(np.ascontiguousarray(arr.T, dtype=np.float32))
            if bias is None:
                self._biases.append(None)
            else:
                bias_arr = np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
                if bias_arr.size != arr.shape[0]:
                    raise ValueError(f"第 {idx} 步偏置长度与权重行数不一致。")
                self._biases.append(bias_arr)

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
    ) -> None:
        self.stage_id = stage_id
        self.model = model
        self.loop_spec = loop_spec
        self._adapter_pool = adapter_pool
        self.split_heads = split_heads
        self.context: LlamaContext = model.create_context(context_config)
        self._active_mounts: tuple[MountedAdapter, ...] = ()
        self._adapter_fingerprint: str = "base"
        self._closed = False

    @property
    def adapter_fingerprint(self) -> str:
        """返回本深度阶段当前激活的适配器指纹。"""
        return self._adapter_fingerprint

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
        """幂等释放适配器绑定与深度上下文。"""
        if self._closed:
            return
        self._closed = True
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
