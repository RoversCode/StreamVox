"""提供统一主干自回归语言模型推理阶段，支持 CFG 多分支、M-RoPE、子集头与 GGUF LoRA。"""

from __future__ import annotations

from dataclasses import replace
from enum import Enum
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .base import MountedAdapter, compute_adapter_fingerprint
from .gpu_ops import GpuLinearOps
from .prefix_cache import PrefixCacheKey, PrefixKVCache

if TYPE_CHECKING:
    from ..backends.llama.lora import GgufAdapterPool
    from ..backends.llama.runtime import LlamaContext, LlamaContextConfig, LlamaModel


class PositionLayout(str, Enum):
    """主干自回归模型的位置编码布局策略。"""

    STANDARD_1D = "standard_1d"
    MROPE_4D = "mrope_4d"  # Qwen3 Talker 专用 4D 布局：[pos, pos, pos, 0]


class SubsetHeadProjector:
    """外部化子集输出头（如 S2-Pro Slow 155,776 -> 4,097 音频头），严格数学比特等价。

    Args:
        weight: 音频子集输出头权重，形状为 ``[vocab_subset, hidden_dim]``。
        bias: 可选偏置向量，长度为 ``vocab_subset``。
        gpu_ops: 可选共享 ``GpuLinearOps`` 执行器；为空时使用内部预转置连续矩阵。
        op_name: 注册到 ``gpu_ops`` 时使用的线性层名称。
    """

    def __init__(
        self,
        weight: np.ndarray,
        *,
        bias: np.ndarray | None = None,
        gpu_ops: GpuLinearOps | None = None,
        op_name: str = "subset_lm_head",
    ) -> None:
        arr = np.asarray(weight, dtype=np.float32)
        if arr.ndim != 2 or 0 in arr.shape:
            raise ValueError(f"SubsetHeadProjector 权重必须为非空二维数组，实际形状为 {arr.shape}。")
        self.vocab_size = int(arr.shape[0])
        self.hidden_size = int(arr.shape[1])
        self._gpu_ops = gpu_ops
        self._op_name = op_name

        if gpu_ops is not None:
            gpu_ops.register_linear(op_name, arr, bias=bias)
            self._weight_t: np.ndarray | None = None
            self._bias: np.ndarray | None = None
            return

        self._weight_t = np.ascontiguousarray(arr.T, dtype=np.float32)
        self._bias = None if bias is None else np.ascontiguousarray(bias, dtype=np.float32).reshape(-1)
        if self._bias is not None and self._bias.size != self.vocab_size:
            raise ValueError(f"偏置长度 {self._bias.size} 与子集词表大小 {self.vocab_size} 不一致。")

    def project(self, hidden: np.ndarray) -> np.ndarray:
        """将主干隐藏态投影至子集词表 logits。

        Args:
            hidden: 末维等于 ``hidden_size`` 的隐藏态数组。

        Returns:
            末维等于 ``vocab_size`` 的 ``float32`` logits 数组。
        """
        if self._gpu_ops is not None:
            return self._gpu_ops.linear(self._op_name, hidden)
        assert self._weight_t is not None
        out = np.matmul(np.asarray(hidden, dtype=np.float32), self._weight_t)
        if self._bias is not None:
            out = out + self._bias
        return np.ascontiguousarray(out, dtype=np.float32)


class AutoregressiveStage:
    """统一主干 AR LM 推理阶段。

    核心职责：
    1. 统一封装单分支与 CFG ``batch=2`` 的 ragged 多序列打包 Prefill 与单步 Decode；
    2. 严格仅对每条分支的末位 token 置 ``logits_indices``，彻底杜绝末块全量无意义计算；
    3. 内置 ``PrefixKVCache`` 与 GGUF 复数 LoRA 挂载，确保热切换音色时 KV 严格隔离。

    Args:
        stage_id: 逻辑阶段标识（如 ``backbone``、``talker``、``slow``、``base_lm``）。
        model_id: 所属注册模型标识。
        model: 常驻的 ``LlamaModel`` 实例。
        context_config: 初始上下文配置。
        position_layout: 位置编码布局（标准 1D 或 Qwen3 4D M-RoPE）。
        adapter_pool: 可选 GGUF LoRA 句柄池。
        subset_head: 可选外部子集输出头；存在时跳过 GGUF 全词表 logits 提取。
        max_prefix_host_bytes: ``PrefixKVCache`` 主机温态快照预算字节数。
        vram_slot_seq_ids: 可选显存多槽前缀序列编号列表。
    """

    def __init__(
        self,
        *,
        stage_id: str,
        model_id: str,
        model: LlamaModel,
        context_config: LlamaContextConfig,
        position_layout: PositionLayout = PositionLayout.STANDARD_1D,
        adapter_pool: GgufAdapterPool | None = None,
        subset_head: SubsetHeadProjector | None = None,
        max_prefix_host_bytes: int = 512 * 1024 * 1024,
        vram_slot_seq_ids: Sequence[int] = (),
    ) -> None:
        self.stage_id = stage_id
        self.model_id = model_id
        self.model = model
        self.position_layout = position_layout
        self._adapter_pool = adapter_pool
        self.subset_head = subset_head
        self.context: LlamaContext = model.create_context(context_config)
        self.prefix_cache = PrefixKVCache(
            self.context,
            stage_id=stage_id,
            model_id=model_id,
            max_host_bytes=max_prefix_host_bytes,
            vram_slot_seq_ids=vram_slot_seq_ids,
        )
        self._active_mounts: tuple[MountedAdapter, ...] = ()
        self._adapter_fingerprint: str = "base"
        self._closed = False

    @property
    def adapter_fingerprint(self) -> str:
        """返回当前已挂载到本阶段的 LoRA 组合指纹。"""
        return self._adapter_fingerprint

    def make_prefix_cache_key(self, prompt_fingerprint: str) -> PrefixCacheKey:
        """构造绑定当前阶段与激活 LoRA 指纹的强隔离 KV 前缀缓存键。

        Args:
            prompt_fingerprint: 参考提示内容的稳定哈希摘要。

        Returns:
            包含当前 ``adapter_fingerprint``、``n_ctx`` 与 ``kv_dtype`` 的 ``PrefixCacheKey``。
        """
        return PrefixCacheKey(
            model_id=self.model_id,
            stage_id=self.stage_id,
            adapter_fingerprint=self._adapter_fingerprint,
            prompt_fingerprint=prompt_fingerprint,
            n_ctx=int(self.context.config.n_ctx),
            kv_dtype=int(self.context.config.kv_type),
        )

    def reserve_ctx(self, required_n_ctx: int) -> None:
        """按需扩容上下文容量（只重建上下文与 KV，不重载底座模型权重）。

        Args:
            required_n_ctx: 请求的最小总上下文容量。
        """
        if self._closed:
            raise RuntimeError(f"AutoregressiveStage({self.stage_id}) 已关闭。")
        if required_n_ctx <= 0:
            raise ValueError("required_n_ctx 必须为正整数。")
        if required_n_ctx <= self.context.config.n_ctx:
            return

        new_config = replace(self.context.config, n_ctx=int(required_n_ctx))
        self.prefix_cache.invalidate_vram()
        self.context.clear_adapters()
        self.context.close()

        self.context = self.model.create_context(new_config)
        self.prefix_cache.rebind_context(self.context)
        if self._active_mounts:
            self._apply_mounts_to_context(self._active_mounts)

    def prefill_embeddings(
        self,
        branch_embeddings: Sequence[np.ndarray],
        *,
        start_positions: Sequence[int],
        seq_ids: Sequence[int],
        extract_logits: bool = True,
        extract_embeddings: bool = True,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """将一条或多条（含 CFG 不等长 ragged）分支嵌入打包为单次原生 Prefill。

        Args:
            branch_embeddings: 各分支嵌入序列，每项形状为 ``[L_i, D]``（或 ``[1, L_i, D]``）。
            start_positions: 各分支在 KV 中的起始绝对位置。
            seq_ids: 各分支对应的独立序列编号。
            extract_logits: 是否返回各分支末位 logits。
            extract_embeddings: 是否返回各分支末位归一化隐藏态。
            logit_slice: 无 ``subset_head`` 时可选的词表切片 ``(start, count)``。

        Returns:
            ``(logits, hidden)`` 二元组，未请求的项为 ``None``；返回数组首维等于分支数。
        """
        if self._closed:
            raise RuntimeError(f"AutoregressiveStage({self.stage_id}) 已关闭。")
        if not branch_embeddings:
            raise ValueError("branch_embeddings 不能为空。")
        if len(branch_embeddings) != len(start_positions) or len(branch_embeddings) != len(seq_ids):
            raise ValueError("branch_embeddings、start_positions 与 seq_ids 长度必须一致。")

        normalized_branches: list[np.ndarray] = []
        lengths: list[int] = []
        for idx, branch in enumerate(branch_embeddings):
            arr = np.asarray(branch, dtype=np.float32)
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr[0]
            if arr.ndim != 2 or arr.shape[0] == 0:
                raise ValueError(f"分支 {idx} 嵌入必须为非空二维数组 [L, D]，实际为 {arr.shape}。")
            normalized_branches.append(np.ascontiguousarray(arr, dtype=np.float32))
            lengths.append(int(arr.shape[0]))

        packed_embd = normalized_branches[0] if len(normalized_branches) == 1 else np.concatenate(normalized_branches, axis=0)
        positions = self._build_positions(lengths, start_positions)
        seq_ids_arr = np.concatenate(
            [np.full(length, int(seq_id), dtype=np.int32) for length, seq_id in zip(lengths, seq_ids, strict=True)]
        )

        # 仅在每条分支最后一个 token 置 logits=1，避免对前序 token 白算 lm_head。
        need_output = extract_logits or extract_embeddings
        if need_output:
            cursor = 0
            last_indices: list[int] = []
            for length in lengths:
                cursor += length
                last_indices.append(cursor - 1)
            logits_indices: tuple[int, ...] = tuple(last_indices)
        else:
            logits_indices = ()

        return self._dispatch_embeddings_decode(
            packed_embd,
            positions=positions,
            seq_ids=seq_ids_arr,
            logits_indices=logits_indices,
            extract_logits=extract_logits,
            extract_embeddings=extract_embeddings,
            logit_slice=logit_slice,
        )

    def step_embeddings(
        self,
        embeddings: np.ndarray,
        *,
        positions: Sequence[int],
        seq_ids: Sequence[int],
        extract_logits: bool = True,
        extract_embeddings: bool = True,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """推进单步单分支或 CFG 多分支自回归解码。

        Args:
            embeddings: 形状为 ``[B, D]``（或单分支 ``[D]``）的当前步嵌入。
            positions: 各分支当前步的绝对位置。
            seq_ids: 各分支对应的序列编号。
            extract_logits: 是否返回当前步 logits。
            extract_embeddings: 是否返回当前步隐藏态。
            logit_slice: 无 ``subset_head`` 时可选的词表切片 ``(start, count)``。

        Returns:
            ``(logits, hidden)`` 二元组，首维为 ``B``。
        """
        if self._closed:
            raise RuntimeError(f"AutoregressiveStage({self.stage_id}) 已关闭。")
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        elif arr.ndim == 3 and arr.shape[1] == 1:
            arr = arr[:, 0, :]
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"step_embeddings 输入必须为 [B, D]，实际为 {arr.shape}。")

        batch_size = int(arr.shape[0])
        if len(positions) != batch_size or len(seq_ids) != batch_size:
            raise ValueError("positions 与 seq_ids 长度必须等于 batch_size。")

        pos_arr = self._build_positions([1] * batch_size, positions)
        seq_arr = np.asarray(seq_ids, dtype=np.int32)
        logits_indices = tuple(range(batch_size)) if (extract_logits or extract_embeddings) else ()

        return self._dispatch_embeddings_decode(
            np.ascontiguousarray(arr, dtype=np.float32),
            positions=pos_arr,
            seq_ids=seq_arr,
            logits_indices=logits_indices,
            extract_logits=extract_logits,
            extract_embeddings=extract_embeddings,
            logit_slice=logit_slice,
        )

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换本阶段 GGUF LoRA 适配器组合，底座模型零重载。

        Args:
            mounts: 引擎传入的全部挂载项；本方法自动筛选 ``stage_id == self.stage_id`` 且格式为 ``gguf_lora`` 的项。
        """
        if self._closed:
            raise RuntimeError(f"AutoregressiveStage({self.stage_id}) 已关闭。")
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
            # PrefixCacheKey 已强制携带 adapter_fingerprint，切回旧 LoRA 时仍可安全复用对应槽位或快照。
            return

        if self._adapter_pool is None:
            raise RuntimeError(f"AutoregressiveStage({self.stage_id}) 未配置 GgufAdapterPool，无法挂载 LoRA。")
        self._apply_mounts_to_context(stage_mounts)
        self._active_mounts = stage_mounts
        self._adapter_fingerprint = new_fp

    def unmount_adapters(self) -> None:
        """卸载本阶段全部动态 LoRA 并恢复纯底座状态。"""
        self.mount_adapters(())

    def close(self) -> None:
        """按严格逆序幂等释放前缀缓存、适配器绑定与上下文。"""
        if self._closed:
            return
        self._closed = True
        try:
            self.prefix_cache.invalidate_all()
        finally:
            try:
                self.context.clear_adapters()
            finally:
                self._active_mounts = ()
                self._adapter_fingerprint = "base"
                self.context.close()

    def _dispatch_embeddings_decode(
        self,
        embeddings: np.ndarray,
        *,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        logits_indices: tuple[int, ...],
        extract_logits: bool,
        extract_embeddings: bool,
        logit_slice: tuple[int, int] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """根据是否配置外部子集头分派原生解码与投影。"""
        use_subset_head = self.subset_head is not None and extract_logits
        native_extract_logits = extract_logits and not use_subset_head
        native_extract_embd = extract_embeddings or use_subset_head

        logits, hidden = self.context.decode_embeddings(
            embeddings,
            positions,
            seq_ids,
            logits_indices=logits_indices,
            extract_logits=native_extract_logits,
            extract_embeddings=native_extract_embd,
            logit_slice=None if use_subset_head else logit_slice,
        )
        if use_subset_head:
            if hidden is None:
                raise RuntimeError(f"AutoregressiveStage({self.stage_id}) 启用 SubsetHeadProjector 但未获得隐藏态。")
            assert self.subset_head is not None
            logits = self.subset_head.project(hidden)
        return logits, (hidden if extract_embeddings else None)

    def _build_positions(self, lengths: Sequence[int], start_positions: Sequence[int]) -> np.ndarray:
        """按 1D 或 Qwen3 4D M-RoPE 布局构造扁平 ``int32`` 位置数组。"""
        pos_1d = np.concatenate(
            [
                np.arange(int(start), int(start) + int(length), dtype=np.int32)
                for start, length in zip(start_positions, lengths, strict=True)
            ]
        )
        if self.position_layout == PositionLayout.MROPE_4D:
            zeros = np.zeros(pos_1d.shape[0], dtype=np.int32)
            return np.concatenate([pos_1d, pos_1d, pos_1d, zeros])
        return pos_1d

    def _apply_mounts_to_context(self, mounts: Sequence[MountedAdapter]) -> None:
        """通过 GgufAdapterPool 加载句柄并批量应用到原生上下文（复数 llama_set_adapters_lora）。"""
        assert self._adapter_pool is not None
        from ..backends.llama.lora import AdapterKey

        pairs = []
        for mount in mounts:
            if round(mount.scale, 4) == 0.0:
                continue
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            handle = self._adapter_pool.get_or_load(key, mount.path)
            pairs.append((handle, mount.scale))
        if not pairs:
            self.context.clear_adapters()
            return
        self.context.set_adapters(pairs)
