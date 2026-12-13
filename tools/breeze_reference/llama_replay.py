"""面向离线参考验收脚本的 GGUF 严格 FP32 轨迹重放封装（基于统一 Layer 1 后端）。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from streamvox.backends.llama import (
    GGML_TYPE_F32,
    LlamaContext,
    LlamaContextConfig,
    LlamaModel,
)


class LlamaDecoder:
    """为离线 GGUF / Q8 验收工具提供严格 FP32 KV 与非 FlashAttention 重放接口。"""

    def __init__(
        self,
        model_path: str | Path,
        *,
        backend: str = "cpu",
        device_id: int = 0,
        n_ctx: int = 512,
        n_seq_max: int = 2,
        embeddings: bool = False,
    ) -> None:
        self.path = Path(model_path).resolve()
        self.backend = backend
        self.device_id = int(device_id)
        self.n_seq_max = int(n_seq_max)
        self.embeddings = bool(embeddings)
        self._n_ctx_per_seq = int(n_ctx)
        self._model = LlamaModel(
            self.path,
            backend=backend,  # type: ignore[arg-type]
            device_id=self.device_id,
            n_gpu_layers=0 if backend == "cpu" else -1,
        )
        self.input_size = int(self._model.n_embd_inp)
        self.hidden_size = int(self._model.n_embd_out)
        self.vocab_size = int(self._model.vocab_size)
        self._context: LlamaContext | None = self._create_context(self._n_ctx_per_seq)

    def _create_context(self, n_ctx_per_seq: int) -> LlamaContext:
        """按严格 FP32 验收策略构造底层上下文（禁用 FlashAttention，KV 为 F32）。"""
        total_ctx = max(1, int(n_ctx_per_seq)) * self.n_seq_max
        config = LlamaContextConfig(
            n_ctx=total_ctx,
            n_batch=min(512, total_ctx),
            n_ubatch=2 if self.n_seq_max > 1 else min(512, total_ctx),
            n_seq_max=self.n_seq_max,
            embeddings=self.embeddings,
            flash_attn=False,
            kv_type=GGML_TYPE_F32,
            kv_unified=True,
        )
        return self._model.create_context(config)

    def reset(self) -> None:
        """清空全部序列的 KV 缓存。"""
        if self._context is not None:
            self._context.clear_memory(clear_data=True)

    def reserve(self, n_ctx: int) -> None:
        """确保每条分支拥有至少 ``n_ctx`` 的上下文容量。"""
        target = int(n_ctx)
        if target <= self._n_ctx_per_seq:
            return
        if self._context is not None:
            self._context.close()
        self._n_ctx_per_seq = target
        self._context = self._create_context(target)

    def remove_sequence(self, sequence: int, start: int, end: int = -1) -> None:
        """删除指定序列在 ``[start, end)`` 区间的 KV 缓存。"""
        if self._context is not None:
            self._context.seq_rm(int(sequence), int(start), int(end))

    def decode(
        self,
        *,
        embeddings: np.ndarray | None = None,
        tokens: np.ndarray | None = None,
        positions: Sequence[int],
        sequence_ids: Sequence[int],
        logit_start: int = 0,
        logit_count: int | None = None,
        output: bool = True,
    ) -> dict[str, np.ndarray | None]:
        """按统一批次接口执行单步或多步重放并返回末位 logits 与隐藏态。"""
        if self._context is None:
            raise RuntimeError("LlamaDecoder 已关闭。")
        if (embeddings is None) == (tokens is None):
            raise ValueError("embeddings 与 tokens 必须且只能提供其一。")

        batch_size = len(sequence_ids)
        if len(positions) != batch_size:
            raise ValueError("positions 与 sequence_ids 长度必须一致。")

        if embeddings is not None:
            arr = np.ascontiguousarray(embeddings, dtype=np.float32)
            if arr.ndim != 3 or arr.shape[0] != batch_size:
                raise ValueError(f"embeddings 形状非法：{arr.shape}")
            seq_len = int(arr.shape[1])
            flat_values = arr.reshape(batch_size * seq_len, arr.shape[2])
        else:
            arr = np.ascontiguousarray(tokens, dtype=np.int32)
            if arr.ndim != 2 or arr.shape[0] != batch_size:
                raise ValueError(f"tokens 形状非法：{arr.shape}")
            seq_len = int(arr.shape[1])
            flat_values = arr.reshape(batch_size * seq_len)

        flat_pos = np.empty(batch_size * seq_len, dtype=np.int32)
        flat_seq = np.empty(batch_size * seq_len, dtype=np.int32)
        logits_indices: list[int] = []
        for row in range(batch_size):
            offset = row * seq_len
            start_pos = int(positions[row])
            flat_pos[offset : offset + seq_len] = np.arange(start_pos, start_pos + seq_len, dtype=np.int32)
            flat_seq[offset : offset + seq_len] = int(sequence_ids[row])
            if output:
                logits_indices.append(offset + seq_len - 1)

        logit_slice = None if logit_count is None else (int(logit_start), int(logit_count))
        if embeddings is not None:
            logits, hidden = self._context.decode_embeddings(
                flat_values,
                flat_pos,
                flat_seq,
                logits_indices=tuple(logits_indices) if output else (),
                extract_logits=output,
                extract_embeddings=output and self.embeddings,
                logit_slice=logit_slice,
            )
        else:
            logits, hidden = self._context.decode_tokens(
                flat_values,
                flat_pos,
                flat_seq,
                logits_indices=tuple(logits_indices) if output else (),
                extract_logits=output,
                extract_embeddings=output and self.embeddings,
                logit_slice=logit_slice,
            )
        return {"logits": logits, "hidden": hidden}

    def close(self) -> None:
        """幂等释放底层上下文与 GGUF 模型句柄。"""
        if self._context is not None:
            self._context.close()
            self._context = None
        if self._model is not None:
            self._model.close()
            self._model = None  # type: ignore[assignment]
