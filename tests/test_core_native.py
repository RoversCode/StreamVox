"""全面验证 Phase 2 纯 C-ABI ``streamvox_core`` 桥接层、安全降级与 Stage 透明加速路径。"""

from __future__ import annotations

import ctypes as ct
import gc
from pathlib import Path
import threading
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from streamvox import native_assets
from streamvox.backends import (
    NativeCoreBridge,
    NativeCoreHook,
    NativeDepthWorkspace,
    SVX_ABI_VERSION,
    SvxDepthFrameConfig,
    SvxDepthFrameIO,
    SvxSamplerConfig,
    is_native_core_available,
    load_native_core,
)
from streamvox.backends.core_native import (
    GGML_Q8_0_BLOCK_BYTES,
    GGML_Q8_0_BLOCK_SIZE,
    SVX_ERR_ABI_MISMATCH,
    SVX_ERR_DECODE_FAILED,
    SVX_ERR_INVALID_ARG,
    SVX_ERR_NAN,
    SVX_ERR_NOT_BOUND,
    SVX_ERR_OOM,
    SVX_ERR_UNSUPPORTED,
    SVX_HEAD_MODE_LLAMA_SLICE,
    SVX_HEAD_MODE_SPLIT_F32,
    SVX_HEAD_MODE_SPLIT_Q8_0,
    SVX_OK,
    SVX_STEP_INPUT_EMBED,
    SVX_STEP_INPUT_TOKEN,
)
from streamvox.backends.tensor_bridge import load_native_core as load_native_core_bridge
from streamvox.stages import (
    DepthLoopSpec,
    DepthPredictorStage,
    SamplingParams,
    SplitHeadProjector,
    UnifiedSampler,
)


# ---------------------------------------------------------------------------
# 辅助编码器与纯 Python C-ABI v1 模拟桩（按真实内存地址读写指针并执行数学等价逻辑）
# ---------------------------------------------------------------------------


def _quantize_f32_to_q8_0(weight: np.ndarray) -> tuple[bytes, np.ndarray]:
    """将二维 ``float32`` 权重按 GGML Q8_0 块布局（2B FP16 scale + 32B int8）编码。

    Args:
        weight: 形状为 ``[out_dim, in_dim]``（``in_dim % 32 == 0``）的权重矩阵。

    Returns:
        ``(raw_bytes, dequantized_reference_f32)`` 二元组。
    """
    arr = np.ascontiguousarray(weight, dtype=np.float32)
    out_dim, in_dim = arr.shape
    assert in_dim % GGML_Q8_0_BLOCK_SIZE == 0
    n_blocks = out_dim * (in_dim // GGML_Q8_0_BLOCK_SIZE)
    blocks = arr.reshape(n_blocks, GGML_Q8_0_BLOCK_SIZE)

    max_abs = np.max(np.abs(blocks), axis=1)
    scales_f16 = (max_abs / 127.0).astype(np.float16)
    scales_f32 = scales_f16.astype(np.float32)
    inv_scales = np.where(scales_f32 > 0.0, 1.0 / scales_f32, 0.0)
    quants = np.clip(np.rint(blocks * inv_scales[:, None]), -127, 127).astype(np.int8)

    packed = np.empty((n_blocks, GGML_Q8_0_BLOCK_BYTES), dtype=np.uint8)
    packed[:, :2] = scales_f16.view(np.uint8).reshape(n_blocks, 2)
    packed[:, 2:] = quants.view(np.uint8)
    dequant = (quants.astype(np.float32) * scales_f32[:, None]).reshape(out_dim, in_dim)
    return packed.tobytes(), np.ascontiguousarray(dequant, dtype=np.float32)


def _deref(ptr: object) -> object:
    """兼容 ``ctypes.byref`` 与 ``ctypes.pointer`` 参数解引用。"""
    if hasattr(ptr, "_obj"):
        return getattr(ptr, "_obj")
    if hasattr(ptr, "contents"):
        return getattr(ptr, "contents")
    return ptr


def _read_f32(addr: int | None, count: int) -> np.ndarray:
    """从整数内存地址读取指定长度的 ``float32`` 视图。"""
    assert addr
    buf = (ct.c_float * count).from_address(int(addr))
    return np.ctypeslib.as_array(buf)


def _read_i32(addr: int | None, count: int) -> np.ndarray:
    """从整数内存地址读取指定长度的 ``int32`` 视图。"""
    assert addr
    buf = (ct.c_int32 * count).from_address(int(addr))
    return np.ctypeslib.as_array(buf)


def _read_u8(addr: int | None, count: int) -> np.ndarray:
    """从整数内存地址读取指定长度的 ``uint8`` 视图。"""
    assert addr
    buf = (ct.c_uint8 * count).from_address(int(addr))
    return np.ctypeslib.as_array(buf)


def _dequant_q8_0_view(raw_u8: np.ndarray, out_dim: int, in_dim: int) -> np.ndarray:
    """在桩中按 GGML Q8_0 块布局反量化用于 GEMV 参考计算。"""
    n_blocks = out_dim * (in_dim // GGML_Q8_0_BLOCK_SIZE)
    blocks = raw_u8.reshape(n_blocks, GGML_Q8_0_BLOCK_BYTES)
    scales = blocks[:, :2].copy().view(np.float16).astype(np.float32)
    quants = blocks[:, 2:].view(np.int8).astype(np.float32)
    return (quants * scales).reshape(out_dim, in_dim)


class FakeCoreCLib:
    """精确遵循冻结 C-ABI v1 指针语义的纯 Python 测试桩，支持注入错误码与 GC 保活测试。"""

    def __init__(self, *, abi_version: int = SVX_ABI_VERSION, build_info: bytes = b"streamvox_core-v1-stub") -> None:
        self._abi_version = abi_version
        self._build_info = build_info
        self.bind_llama_calls: list[int] = []
        self.bind_cublas_calls: list[tuple[int, int]] = []
        self.sample_calls: list[dict[str, object]] = []
        self.linear_calls: list[tuple[int, int, int]] = []
        self.q8_0_calls: list[tuple[int, int, int]] = []
        self.gather_calls: list[tuple[int, int]] = []
        self.depth_frame_calls: list[dict[str, object]] = []
        self.created_workspaces: dict[int, tuple[int, int, int]] = {}
        self.destroyed_workspaces: list[int] = []
        self._next_ws_handle = 0x10000
        self._lock = threading.Lock()
        self.forced_status: dict[str, int] = {}
        self.fail_workspace_create = False
        self.trigger_gc_inside_calls = False

    def svx_abi_version(self) -> int:
        return self._abi_version

    def svx_build_info(self) -> bytes:
        return self._build_info

    def svx_bind_llama(self, handle: int | None) -> int:
        forced = self.forced_status.get("svx_bind_llama")
        if forced is not None:
            return forced
        self.bind_llama_calls.append(int(handle or 0))
        return SVX_OK

    def svx_bind_cublas(self, cudart_handle: int | None, cublas_handle: int | None) -> int:
        forced = self.forced_status.get("svx_bind_cublas")
        if forced is not None:
            return forced
        self.bind_cublas_calls.append((int(cudart_handle or 0), int(cublas_handle or 0)))
        return SVX_OK

    def _compute_sample_token(
        self,
        scores: np.ndarray,
        cfg: SvxSamplerConfig,
        *,
        uncond: np.ndarray | None,
        history: np.ndarray | None,
        suppressed: np.ndarray | None,
        ras_window: np.ndarray | None,
    ) -> tuple[int, int]:
        """在桩内复现与 ``streamvox_core`` 对齐的采样与 NaN 检测逻辑。"""
        vocab_size = int(scores.size)
        slice_off = int(cfg.slice_offset)
        slice_len = vocab_size - slice_off if int(cfg.slice_len) == 0 else int(cfg.slice_len)
        if slice_off < 0 or slice_len <= 0 or slice_off + slice_len > vocab_size:
            return SVX_ERR_INVALID_ARG, -1

        work = scores[slice_off : slice_off + slice_len].astype(np.float32, copy=True)
        if uncond is not None and float(cfg.cfg_scale) != 1.0:
            neg = uncond[slice_off : slice_off + slice_len]
            work = neg + float(cfg.cfg_scale) * (work - neg)

        if np.isnan(work).any() or np.isposinf(work).any():
            return SVX_ERR_NAN, -1

        if history is not None and float(cfg.repeat_penalty) != 1.0:
            pen = float(cfg.repeat_penalty)
            for tok in np.unique(history):
                rel = int(tok) - slice_off
                if 0 <= rel < slice_len:
                    work[rel] = work[rel] / pen if work[rel] > 0.0 else work[rel] * pen

        if suppressed is not None:
            for tok in suppressed:
                rel = int(tok) - slice_off
                if 0 <= rel < slice_len:
                    work[rel] = -np.inf

        if not np.isfinite(work).any():
            return SVX_ERR_NAN, -1

        if int(cfg.do_sample) == 0 or float(cfg.temperature) <= 0.0:
            return SVX_OK, slice_off + int(np.argmax(work))

        scaled = work / float(cfg.temperature)
        order = np.argsort(-scaled, kind="stable")
        if 0 < int(cfg.top_k) < order.size:
            order = order[: int(cfg.top_k)]
        top_scores = scaled[order]
        finite = np.isfinite(top_scores)
        order = order[finite]
        top_scores = top_scores[finite]
        probs = np.exp(top_scores.astype(np.float64) - float(top_scores[0]))
        probs /= float(probs.sum())

        u01 = float(cfg.external_u01) if int(cfg.use_external_u01) != 0 else 0.5
        pick = int(np.searchsorted(np.cumsum(probs), u01, side="right"))
        pick = min(pick, order.size - 1)
        token = slice_off + int(order[pick])

        if int(cfg.ras_enabled) != 0 and ras_window is not None and ras_window.size > 0:
            repeat_count = int(np.count_nonzero(ras_window == token))
            if repeat_count > 0 and (repeat_count / float(ras_window.size)) >= float(cfg.ras_threshold):
                cfg.rng_state = (int(cfg.rng_state) + 1) & 0xFFFFFFFFFFFFFFFF
                # 复用已排序 top-k 候选执行 RAS 回退重采。
                raw_top = work[order]
                ras_p = np.exp(raw_top.astype(np.float64) - float(raw_top[0]))
                ras_p /= float(ras_p.sum())
                ras_u = ((int(cfg.rng_state) * 2654435761) & 0xFFFFFFFF) / float(1 << 32)
                ras_pick = min(int(np.searchsorted(np.cumsum(ras_p), ras_u, side="right")), order.size - 1)
                token = slice_off + int(order[ras_pick])
        return SVX_OK, token

    def svx_sample_logits_f32(
        self,
        logits_ptr: int | None,
        vocab_size: int,
        uncond_ptr: int | None,
        history_ptr: int | None,
        history_len: int,
        suppressed_ptr: int | None,
        n_suppressed: int,
        ras_ptr: int | None,
        ras_len: int,
        cfg_ptr: object,
        out_token_ptr: object,
    ) -> int:
        if self.trigger_gc_inside_calls:
            gc.collect()
        forced = self.forced_status.get("svx_sample_logits_f32")
        if forced is not None:
            return forced
        cfg = _deref(cfg_ptr)
        out_token = _deref(out_token_ptr)
        assert isinstance(cfg, SvxSamplerConfig)
        assert isinstance(out_token, ct.c_int32)

        logits = _read_f32(logits_ptr, int(vocab_size))
        uncond = None if not uncond_ptr else _read_f32(uncond_ptr, int(vocab_size))
        history = None if not history_ptr or history_len <= 0 else _read_i32(history_ptr, int(history_len))
        suppressed = None if not suppressed_ptr or n_suppressed <= 0 else _read_i32(suppressed_ptr, int(n_suppressed))
        ras_window = None if not ras_ptr or ras_len <= 0 else _read_i32(ras_ptr, int(ras_len))

        self.sample_calls.append(
            {
                "vocab_size": int(vocab_size),
                "has_uncond": bool(uncond_ptr),
                "slice_offset": int(cfg.slice_offset),
                "slice_len": int(cfg.slice_len),
                "cfg_scale": float(cfg.cfg_scale),
                "cfg_depth_order": int(cfg.cfg_depth_order),
                "ras_enabled": int(cfg.ras_enabled),
                "use_external_u01": int(cfg.use_external_u01),
            }
        )
        status, tok = self._compute_sample_token(
            logits,
            cfg,
            uncond=uncond,
            history=history,
            suppressed=suppressed,
            ras_window=ras_window,
        )
        if status == SVX_OK:
            out_token.value = tok
        return status

    def svx_linear_f32(
        self,
        x_ptr: int | None,
        w_ptr: int | None,
        b_ptr: int | None,
        out_ptr: int | None,
        batch: int,
        in_dim: int,
        out_dim: int,
    ) -> int:
        if self.trigger_gc_inside_calls:
            gc.collect()
        forced = self.forced_status.get("svx_linear_f32")
        if forced is not None:
            return forced
        x = _read_f32(x_ptr, batch * in_dim).reshape(batch, in_dim)
        w = _read_f32(w_ptr, out_dim * in_dim).reshape(out_dim, in_dim)
        out = _read_f32(out_ptr, batch * out_dim).reshape(batch, out_dim)
        res = x @ w.T
        if b_ptr:
            res = res + _read_f32(b_ptr, out_dim)
        out[:] = res
        self.linear_calls.append((batch, in_dim, out_dim))
        return SVX_OK

    def svx_dequant_q8_0_gemv(
        self,
        x_ptr: int | None,
        q8_ptr: int | None,
        b_ptr: int | None,
        out_ptr: int | None,
        batch: int,
        in_dim: int,
        out_dim: int,
    ) -> int:
        if self.trigger_gc_inside_calls:
            gc.collect()
        forced = self.forced_status.get("svx_dequant_q8_0_gemv")
        if forced is not None:
            return forced
        x = _read_f32(x_ptr, batch * in_dim).reshape(batch, in_dim)
        nbytes = out_dim * (in_dim // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
        raw_u8 = _read_u8(q8_ptr, nbytes)
        w = _dequant_q8_0_view(raw_u8, out_dim, in_dim)
        out = _read_f32(out_ptr, batch * out_dim).reshape(batch, out_dim)
        res = x @ w.T
        if b_ptr:
            res = res + _read_f32(b_ptr, out_dim)
        out[:] = res
        self.q8_0_calls.append((batch, in_dim, out_dim))
        return SVX_OK

    def svx_gather_sum_f32(
        self,
        tables_ptr: int | None,
        offsets_ptr: int | None,
        tokens_ptr: int | None,
        n_tables: int,
        dim: int,
        base_ptr: int | None,
        out_ptr: int | None,
    ) -> int:
        if self.trigger_gc_inside_calls:
            gc.collect()
        forced = self.forced_status.get("svx_gather_sum_f32")
        if forced is not None:
            return forced
        offsets = _read_i32(offsets_ptr, n_tables)
        tokens = _read_i32(tokens_ptr, n_tables)
        max_row = int(np.max(offsets + tokens)) + 1
        tables = _read_f32(tables_ptr, max_row * dim).reshape(max_row, dim)
        out = _read_f32(out_ptr, dim)
        acc = _read_f32(base_ptr, dim).copy() if base_ptr else np.zeros((dim,), dtype=np.float32)
        for idx in range(n_tables):
            acc += tables[int(offsets[idx]) + int(tokens[idx])]
        out[:] = acc
        self.gather_calls.append((n_tables, dim))
        return SVX_OK

    def svx_depth_workspace_create(self, max_tokens: int, hidden_dim: int, max_vocab: int) -> int:
        if self.fail_workspace_create:
            return 0
        with self._lock:
            handle = self._next_ws_handle
            self._next_ws_handle += 0x10
            self.created_workspaces[handle] = (int(max_tokens), int(hidden_dim), int(max_vocab))
            return handle

    def svx_depth_workspace_destroy(self, ws_handle: int) -> None:
        with self._lock:
            self.destroyed_workspaces.append(int(ws_handle))

    def svx_depth_decode_frame(
        self,
        ws_handle: int,
        frame_cfg_ptr: object,
        step_cfgs_ptr: object,
        io_ptr: object,
    ) -> int:
        if self.trigger_gc_inside_calls:
            gc.collect()
        forced = self.forced_status.get("svx_depth_decode_frame")
        if forced is not None:
            return forced
        if int(ws_handle) not in self.created_workspaces:
            return SVX_ERR_INVALID_ARG

        cfg = _deref(frame_cfg_ptr)
        io = _deref(io_ptr)
        assert isinstance(cfg, SvxDepthFrameConfig)
        assert isinstance(io, SvxDepthFrameIO)

        n_steps = int(cfg.n_steps)
        n_prefill = int(cfg.n_prefill_tokens)
        n_branches = int(cfg.n_branches)
        hidden_dim = int(cfg.hidden_dim)
        head_vocab = int(cfg.head_vocab_size)
        head_mode = int(cfg.head_mode)

        prefill = _read_f32(io.prefill_embd, n_branches * n_prefill * hidden_dim).reshape(
            n_branches, n_prefill, hidden_dim
        )
        out_codes = _read_i32(io.out_codes, n_steps)
        out_steps = _read_i32(io.out_steps_executed, 1)
        suppressed = (
            None
            if not io.suppressed_tokens or int(io.n_suppressed_tokens) <= 0
            else _read_i32(io.suppressed_tokens, int(io.n_suppressed_tokens))
        )
        offsets = None if not io.head_vocab_offsets else _read_i32(io.head_vocab_offsets, n_steps)
        biases = None if not io.split_head_biases else _read_f32(io.split_head_biases, n_steps * head_vocab)

        # 精确还原与 FakeDepthContext 一致的隐藏态/logits 递推，用于端到端对照 Python 路径。
        hidden = prefill[:, -1, :].copy()
        accum = None
        if int(cfg.accumulate_embed) != 0 and io.out_accum_embed_f32:
            accum = (
                _read_f32(io.base_accum_embed_f32, hidden_dim).copy()
                if io.base_accum_embed_f32
                else np.zeros((hidden_dim,), dtype=np.float32)
            )

        embed_flat = None
        if io.embed_tables_f32:
            stride_elems = int(cfg.embed_stride_elems)
            table_vocab = max(int(cfg.embed_table_vocab), head_vocab)
            total_elems = (
                max(n_steps * stride_elems, table_vocab * hidden_dim)
                if stride_elems > 0
                else table_vocab * hidden_dim
            )
            embed_flat = _read_f32(io.embed_tables_f32, total_elems)

        executed = 0
        for step_idx in range(n_steps):
            step_cfg = step_cfgs_ptr[step_idx]
            step_logits = self._project_stub_step(
                hidden,
                step_idx=step_idx,
                head_mode=head_mode,
                head_vocab=head_vocab,
                hidden_dim=hidden_dim,
                head_stride_bytes=int(cfg.head_stride_bytes),
                split_heads_ptr=io.split_heads_ptr,
                biases=biases,
                offsets=offsets,
            )
            neg = None if n_branches == 1 else step_logits[1]
            status, code = self._compute_sample_token(
                step_logits[0],
                step_cfg,
                uncond=neg,
                history=None,
                suppressed=suppressed,
                ras_window=None,
            )
            if status != SVX_OK:
                return status

            out_codes[step_idx] = code
            executed = step_idx + 1
            if step_idx == 0 and int(cfg.eos_step0_token_id) >= 0 and code == int(cfg.eos_step0_token_id):
                break

            if accum is not None and embed_flat is not None:
                emb_off = step_idx * int(cfg.embed_stride_elems) + code * hidden_dim
                accum += embed_flat[emb_off : emb_off + hidden_dim]

            if step_idx + 1 < n_steps:
                if int(cfg.step_input_mode) == SVX_STEP_INPUT_EMBED:
                    assert embed_flat is not None
                    emb_off = step_idx * int(cfg.embed_stride_elems) + code * hidden_dim
                    next_vec = embed_flat[emb_off : emb_off + hidden_dim]
                    hidden = np.broadcast_to(next_vec[None, :], (n_branches, hidden_dim)).copy()
                else:
                    tok_val = float(code + (step_idx + 1) * int(cfg.token_id_stride) + 1)
                    hidden = np.full((n_branches, hidden_dim), tok_val, dtype=np.float32)

        if accum is not None and io.out_accum_embed_f32 and executed == n_steps:
            _read_f32(io.out_accum_embed_f32, hidden_dim)[:] = accum
        out_steps[0] = executed
        self.depth_frame_calls.append(
            {
                "ws_handle": int(ws_handle),
                "llama_ctx": int(io.llama_ctx or 0),
                "n_steps": n_steps,
                "n_branches": n_branches,
                "head_mode": head_mode,
                "head_vocab_size": head_vocab,
                "full_vocab_size": int(cfg.full_vocab_size),
                "step_input_mode": int(cfg.step_input_mode),
                "clear_kv_data": int(cfg.clear_kv_data),
                "steps_executed": executed,
            }
        )
        return SVX_OK

    @staticmethod
    def _project_stub_step(
        hidden: np.ndarray,
        *,
        step_idx: int,
        head_mode: int,
        head_vocab: int,
        hidden_dim: int,
        head_stride_bytes: int,
        split_heads_ptr: int | None,
        biases: np.ndarray | None,
        offsets: np.ndarray | None,
    ) -> np.ndarray:
        """按 ``head_mode`` 0/1/2 生成对应步的分支 logits，与 Python ``FakeDepthContext`` 保持数学一致。"""
        if head_mode == SVX_HEAD_MODE_SPLIT_F32:
            assert split_heads_ptr
            base = int(split_heads_ptr) + step_idx * head_stride_bytes
            w = _read_f32(base, head_vocab * hidden_dim).reshape(head_vocab, hidden_dim)
            logits = hidden @ w.T
            if biases is not None:
                logits = logits + biases[step_idx * head_vocab : (step_idx + 1) * head_vocab]
            return logits
        if head_mode == SVX_HEAD_MODE_SPLIT_Q8_0:
            assert split_heads_ptr
            base = int(split_heads_ptr) + step_idx * head_stride_bytes
            raw_u8 = _read_u8(base, head_stride_bytes)
            w = _dequant_q8_0_view(raw_u8, head_vocab, hidden_dim)
            logits = hidden @ w.T
            if biases is not None:
                logits = logits + biases[step_idx * head_vocab : (step_idx + 1) * head_vocab]
            return logits
        start = 0 if offsets is None else int(offsets[step_idx])
        base_row = np.arange(head_vocab, dtype=np.float32) + float(start)
        return np.stack([base_row + float(row[0]) for row in hidden], axis=0)


class _FakeDepthContext:
    """配合 ``DepthPredictorStage`` 测试原生与 Python 路径数学等价的最小上下文桩。"""

    def __init__(self, *, vocab_size: int, hidden_size: int, handle: int = 0x5555) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.handle = handle
        self._api = SimpleNamespace(llama=SimpleNamespace(_handle=0x9999))
        self.memory_clears: list[bool | None] = []
        self.closed = False

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        self.memory_clears.append(clear_data)

    def decode_embeddings(
        self,
        embeddings: np.ndarray,
        _positions: np.ndarray,
        _seq_ids: np.ndarray,
        *,
        logits_indices: tuple[int, ...] | None = None,
        extract_logits: bool = True,
        extract_embeddings: bool = False,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        indices = tuple(logits_indices or ())
        if not indices:
            return None, None
        selected = np.asarray(embeddings[list(indices)], dtype=np.float32)
        hidden = selected.copy() if extract_embeddings else None
        logits = None
        if extract_logits:
            start = 0 if logit_slice is None else int(logit_slice[0])
            width = self.vocab_size if logit_slice is None else int(logit_slice[1])
            base_row = np.arange(width, dtype=np.float32) + float(start)
            logits = np.stack([base_row + float(row[0]) for row in selected], axis=0)
        return logits, hidden

    def decode_tokens(
        self,
        tokens: np.ndarray,
        _positions: np.ndarray,
        _seq_ids: np.ndarray,
        *,
        logits_indices: tuple[int, ...] | None = None,
        extract_logits: bool = True,
        extract_embeddings: bool = False,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        indices = tuple(logits_indices or ())
        if not indices:
            return None, None
        hidden = np.stack(
            [np.full(self.hidden_size, float(tokens[i] + 1), dtype=np.float32) for i in indices],
            axis=0,
        )
        logits = None
        if extract_logits:
            start = 0 if logit_slice is None else int(logit_slice[0])
            width = self.vocab_size if logit_slice is None else int(logit_slice[1])
            base_row = np.arange(width, dtype=np.float32) + float(start)
            logits = np.stack([base_row + float(row[0]) for row in hidden], axis=0)
        return logits, hidden if extract_embeddings else None

    def clear_adapters(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class _FakeDepthModel:
    """配合 ``_FakeDepthContext`` 使用的最小模型桩。"""

    def __init__(self, *, vocab_size: int, hidden_size: int, is_recurrent: bool = False) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.is_recurrent = is_recurrent
        self.contexts: list[_FakeDepthContext] = []

    def create_context(self, _config: object) -> _FakeDepthContext:
        ctx = _FakeDepthContext(vocab_size=self.vocab_size, hidden_size=self.hidden_size)
        self.contexts.append(ctx)
        return ctx


# ---------------------------------------------------------------------------
# 1. C-ABI v1 结构体尺寸与逐字段偏移强断言
# ---------------------------------------------------------------------------


def test_c_abi_v1_struct_sizes_and_exact_field_offsets() -> None:
    """强断言三个 C-ABI v1 结构体的精确字节大小、逐字段偏移与零 ``c_bool`` 约束。"""
    # 1. SvxSamplerConfig：6×f32(24) + 6×i32(24) + u64(8) + f64(8) + 2×i32(8) = 72 字节
    assert ct.sizeof(SvxSamplerConfig) == 72
    expected_sampler_offsets = {
        "temperature": (0, 4),
        "top_p": (4, 4),
        "min_p": (8, 4),
        "repeat_penalty": (12, 4),
        "cfg_scale": (16, 4),
        "ras_threshold": (20, 4),
        "top_k": (24, 4),
        "do_sample": (28, 4),
        "cfg_depth_order": (32, 4),
        "ras_enabled": (36, 4),
        "slice_offset": (40, 4),
        "slice_len": (44, 4),
        "rng_state": (48, 8),
        "external_u01": (56, 8),
        "use_external_u01": (64, 4),
        "_pad0": (68, 4),
    }
    assert [name for name, _ in SvxSamplerConfig._fields_] == list(expected_sampler_offsets)
    for name, (offset, size) in expected_sampler_offsets.items():
        field = getattr(SvxSamplerConfig, name)
        assert (field.offset, field.size) == (offset, size), f"SvxSamplerConfig.{name}"

    # 2. SvxDepthFrameConfig：16×i32 = 64 字节
    assert ct.sizeof(SvxDepthFrameConfig) == 64
    expected_frame_fields = (
        "n_steps",
        "n_prefill_tokens",
        "n_branches",
        "hidden_dim",
        "head_vocab_size",
        "full_vocab_size",
        "clear_kv_data",
        "head_mode",
        "step_input_mode",
        "token_id_stride",
        "accumulate_embed",
        "eos_step0_token_id",
        "head_stride_bytes",
        "embed_stride_elems",
        "embed_table_vocab",
        "_pad0",
    )
    assert tuple(name for name, _ in SvxDepthFrameConfig._fields_) == expected_frame_fields
    for idx, name in enumerate(expected_frame_fields):
        field = getattr(SvxDepthFrameConfig, name)
        assert (field.offset, field.size) == (idx * 4, 4), f"SvxDepthFrameConfig.{name}"

    # 3. SvxDepthFrameIO：8×void*(64) + 2×i32(8) + 3×void*(24) = 96 字节（64 位平台）
    assert ct.sizeof(ct.c_void_p) == 8
    assert ct.sizeof(SvxDepthFrameIO) == 96
    expected_io_offsets = {
        "llama_ctx": (0, 8),
        "prefill_embd": (8, 8),
        "split_heads_ptr": (16, 8),
        "split_head_biases": (24, 8),
        "embed_tables_f32": (32, 8),
        "base_accum_embed_f32": (40, 8),
        "head_vocab_offsets": (48, 8),
        "suppressed_tokens": (56, 8),
        "n_suppressed_tokens": (64, 4),
        "_pad0": (68, 4),
        "out_codes": (72, 8),
        "out_accum_embed_f32": (80, 8),
        "out_steps_executed": (88, 8),
    }
    assert [name for name, _ in SvxDepthFrameIO._fields_] == list(expected_io_offsets)
    for name, (offset, size) in expected_io_offsets.items():
        field = getattr(SvxDepthFrameIO, name)
        assert (field.offset, field.size) == (offset, size), f"SvxDepthFrameIO.{name}"

    # 严禁在任何 C-ABI 结构体中使用 c_bool。
    for struct_cls in (SvxSamplerConfig, SvxDepthFrameConfig, SvxDepthFrameIO):
        for field_name, field_type in struct_cls._fields_:
            assert field_type is not ct.c_bool, f"{struct_cls.__name__}.{field_name} 禁止使用 c_bool"


# ---------------------------------------------------------------------------
# 2. 动态库发现优先级、ABI 校验拒绝与非法环境变量安全降级
# ---------------------------------------------------------------------------


def test_optional_native_core_discovery_and_graceful_degradation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证缺失库返回 None、查找优先级、ABI 不匹配拒绝加载及非法环境变量安全降级。"""
    # 发行红线：streamvox_core 绝不能被塞进必选 NATIVE_DLL_SHA256。
    assert "streamvox_core.dll" not in native_assets.NATIVE_DLL_SHA256
    assert set(native_assets.OPTIONAL_NATIVE_CORE_ASSETS) == {"windows", "linux", "darwin"}
    assert native_assets.OPTIONAL_NATIVE_CORE_ASSETS["windows"].filename == "streamvox_core.dll"
    assert native_assets.OPTIONAL_NATIVE_CORE_ASSETS["linux"].filename == "libstreamvox_core.so"

    monkeypatch.delenv(native_assets.STREAMVOX_CORE_LIB_ENV, raising=False)
    assert native_assets.find_streamvox_core_library(bin_dir=tmp_path) is None
    assert load_native_core(tmp_path) is None
    assert load_native_core_bridge(tmp_path) is None
    assert is_native_core_available(tmp_path) is False

    # 非法或不存在的 STREAMVOX_CORE_LIB（含非法路径字符/空目录/空白）及非法 explicit_path 均安全降级为 None。
    for bad_env in (str(tmp_path / "does_not_exist.dll"), "bad<>|path.dll", str(tmp_path), "   "):
        monkeypatch.setenv(native_assets.STREAMVOX_CORE_LIB_ENV, bad_env)
        assert load_native_core(tmp_path) is None
    assert load_native_core(explicit_path="bad\x00path.dll") is None
    monkeypatch.delenv(native_assets.STREAMVOX_CORE_LIB_ENV, raising=False)

    # 查找优先级：explicit_path > STREAMVOX_CORE_LIB > bin_dir。
    lib_name = native_assets.streamvox_core_filename()
    bin_file = tmp_path / "bin_dir" / lib_name
    env_file = tmp_path / "env_dir" / lib_name
    exp_file = tmp_path / "exp_dir" / lib_name
    for target in (bin_file, env_file, exp_file):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"placeholder")

    monkeypatch.setenv(native_assets.STREAMVOX_CORE_LIB_ENV, str(env_file))
    assert native_assets.find_streamvox_core_library(explicit_path=exp_file, bin_dir=bin_file.parent) == exp_file.resolve()
    assert native_assets.find_streamvox_core_library(bin_dir=bin_file.parent) == env_file.resolve()
    monkeypatch.delenv(native_assets.STREAMVOX_CORE_LIB_ENV, raising=False)
    assert native_assets.find_streamvox_core_library(bin_dir=bin_file.parent) == bin_file.resolve()

    # 损坏/非 DLL 文件在真实 CDLL 加载失败时安全降级返回 None。
    assert load_native_core(explicit_path=exp_file) is None

    # ABI 版本不匹配时：直接构造抛 RuntimeError，load_native_core 安全拒绝并返回 None。
    bad_abi_stub = FakeCoreCLib(abi_version=SVX_ABI_VERSION + 1)
    with pytest.raises(RuntimeError, match="版本不匹配"):
        NativeCoreBridge(bad_abi_stub)
    with patch("streamvox.backends.core_native.ct.CDLL", return_value=bad_abi_stub):
        assert load_native_core(explicit_path=exp_file) is None
        assert is_native_core_available(explicit_path=exp_file) is False

    # 缺少导出符号时 load_native_core 安全返回 None。
    incomplete_stub = SimpleNamespace(svx_abi_version=lambda: SVX_ABI_VERSION)
    with patch("streamvox.backends.core_native.ct.CDLL", return_value=incomplete_stub):
        assert load_native_core(explicit_path=exp_file) is None

    # 合法 C-ABI v1 库加载成功并返回满足 NativeCoreHook 的 NativeCoreBridge。
    good_stub = FakeCoreCLib(abi_version=SVX_ABI_VERSION)
    with patch("streamvox.backends.core_native.ct.CDLL", return_value=good_stub):
        bridge = load_native_core(explicit_path=exp_file)
        assert isinstance(bridge, NativeCoreBridge)
        assert bridge.abi_version == SVX_ABI_VERSION
        assert bridge.api_version == SVX_ABI_VERSION
        assert bridge.build_info == "streamvox_core-v1-stub"
        assert is_native_core_available(explicit_path=exp_file) is True
        hook: NativeCoreHook = bridge
        assert hook.api_version == SVX_ABI_VERSION


# ---------------------------------------------------------------------------
# 3. NativeCoreBridge 核心算子、幂等绑定、工作区线程安全与错误码映射
# ---------------------------------------------------------------------------


def test_native_core_bridge_ops_bindings_workspace_and_error_mapping() -> None:
    """端到端验证桥接器全部算子、指针 GC 保活、幂等绑定、工作区释放与异常映射。"""
    stub = FakeCoreCLib()
    stub.trigger_gc_inside_calls = True
    bridge = NativeCoreBridge(stub)

    # 1. bind_llama / bind_cublas 幂等性与多种句柄提取。
    fake_native_lib = SimpleNamespace(llama=SimpleNamespace(_handle=0x1111))
    bridge.bind_llama(fake_native_lib)
    bridge.bind_llama(0x1111)  # 同一句柄幂等跳过
    bridge.bind_llama(None)  # 切换为默认自动解析句柄触发一次新绑定
    assert stub.bind_llama_calls == [0x1111, 0]
    assert bridge.is_llama_bound is True

    fake_cudart = SimpleNamespace(_lib=SimpleNamespace(_handle=0x2222))
    fake_cublas = SimpleNamespace(_lib=SimpleNamespace(_handle=0x3333))
    bridge.bind_cublas(fake_cudart, fake_cublas)
    bridge.bind_cublas(0x2222, 0x3333)
    assert stub.bind_cublas_calls == [(0x2222, 0x3333)]
    assert bridge.is_cublas_bound is True

    # 2. linear_f32（含非连续输入触发临时副本 + GC 保活验证）。
    rng = np.random.default_rng(7)
    x_full = rng.standard_normal((4, 16)).astype(np.float32)
    x_non_contig = x_full[:, ::2]  # 形状 [4, 8]，非连续
    assert not x_non_contig.flags["C_CONTIGUOUS"]
    w_f32 = rng.standard_normal((6, 8)).astype(np.float32)
    bias_f32 = rng.standard_normal(6).astype(np.float32)
    y_f32 = bridge.linear_f32(x_non_contig, w_f32, bias=bias_f32)
    np.testing.assert_allclose(y_f32, x_non_contig @ w_f32.T + bias_f32, atol=1e-5)

    # 3. dequant_q8_0_gemv（原始 GGML Q8_0 字节直算，支持 bytes / memoryview / ndarray）。
    w_big = rng.standard_normal((5, 64)).astype(np.float32)
    q8_bytes, w_ref = _quantize_f32_to_q8_0(w_big)
    x_q8 = rng.standard_normal((2, 64)).astype(np.float32)
    b_q8 = rng.standard_normal(5).astype(np.float32)
    y_q8_bytes = bridge.dequant_q8_0_gemv(x_q8, q8_bytes, 5, bias=b_q8)
    y_q8_mv = bridge.dequant_q8_0_gemv(x_q8, memoryview(q8_bytes), 5, bias=b_q8)
    np.testing.assert_allclose(y_q8_bytes, x_q8 @ w_ref.T + b_q8, atol=1e-5)
    np.testing.assert_allclose(y_q8_mv, y_q8_bytes, atol=0.0)
    with pytest.raises(ValueError, match="32 的整数倍"):
        bridge.dequant_q8_0_gemv(np.zeros((1, 30), dtype=np.float32), b"\x00" * 34, 1)
    with pytest.raises(ValueError, match="字节数不匹配"):
        bridge.dequant_q8_0_gemv(x_q8, q8_bytes[:-1], 5)

    # 4. gather_sum_f32 + 越界保护。
    tables = rng.standard_normal((20, 8)).astype(np.float32)
    base = rng.standard_normal(8).astype(np.float32)
    gathered = bridge.gather_sum_f32(tables, [0, 5, 10], [2, 3, 4], base_add=base)
    expected_gather = base + tables[2] + tables[8] + tables[14]
    np.testing.assert_allclose(gathered, expected_gather, atol=1e-5)
    with pytest.raises(ValueError, match="超出嵌入表行数范围"):
        bridge.gather_sum_f32(tables, [18], [5])

    # 5. NativeDepthWorkspace 线程安全与幂等 close()。
    ws = bridge.create_depth_workspace(max_tokens=4, hidden_dim=32, max_vocab=64)
    assert isinstance(ws, NativeDepthWorkspace) and ws.handle != 0 and not ws.closed
    threads = [threading.Thread(target=ws.close) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ws.close()
    assert ws.closed and ws.handle == 0
    assert len(stub.destroyed_workspaces) == 1

    stub.fail_workspace_create = True
    with pytest.raises(MemoryError, match="无法创建"):
        bridge.create_depth_workspace(4, 32, 64)
    stub.fail_workspace_create = False

    # 6. 错误码转明确 Python 异常。
    cfg = SvxSamplerConfig(do_sample=0, cfg_scale=1.0, repeat_penalty=1.0)
    logits = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    for err_code, exc_type in (
        (SVX_ERR_INVALID_ARG, ValueError),
        (SVX_ERR_OOM, MemoryError),
        (SVX_ERR_NAN, RuntimeError),
        (SVX_ERR_NOT_BOUND, RuntimeError),
        (SVX_ERR_ABI_MISMATCH, RuntimeError),
        (SVX_ERR_DECODE_FAILED, RuntimeError),
        (SVX_ERR_UNSUPPORTED, RuntimeError),
    ):
        stub.forced_status["svx_sample_logits_f32"] = err_code
        with pytest.raises(exc_type):
            bridge.sample_logits_f32(logits, cfg)
    stub.forced_status.clear()

    with pytest.raises(NotImplementedError):
        bridge.run_dit_patch()


# ---------------------------------------------------------------------------
# 4. UnifiedSampler 原生快路径与 NumPy 回退透明一致性
# ---------------------------------------------------------------------------


def test_unified_sampler_native_core_fast_path_and_fallback() -> None:
    """验证 ``UnifiedSampler(native_core=...)`` 透明走原生采样并在不适用场景安全回退。"""
    stub = FakeCoreCLib()
    bridge = NativeCoreBridge(stub)

    native_sampler = UnifiedSampler(seed=99, native_core=bridge)
    py_sampler = UnifiedSampler(seed=99, native_core=None)
    assert native_sampler.native_core is bridge
    assert py_sampler.native_core is None

    # 1. 贪心 + allowed_range + repetition_penalty + suppressed_tokens + CFG。
    pos = np.full(64, -5.0, dtype=np.float32)
    neg = np.full(64, -5.0, dtype=np.float32)
    pos[5] = 99.0  # 区间外应被忽略
    pos[24] = 8.0
    pos[27] = 6.0
    neg[27] = 2.0
    neg[24] = 7.0
    params = SamplingParams(
        do_sample=False,
        repetition_penalty=2.0,
        suppressed_tokens=(24,),
        allowed_range=(20, 40),
        cfg_scale=2.0,
    )
    tok_native = native_sampler.sample(pos, params, negative_logits=neg, history_set={27})
    tok_py = py_sampler.sample(pos, params, negative_logits=neg, history_set={27})
    assert tok_native == tok_py == 27
    assert len(stub.sample_calls) == 1
    assert stub.sample_calls[0]["slice_offset"] == 20
    assert stub.sample_calls[0]["slice_len"] == 20

    # 2. 随机采样通过 external_u01 保持 reset(seed) 可复现。
    rand_logits = np.array([0.2, 1.5, 2.3, 0.9, 1.8], dtype=np.float32)
    stoch_params = SamplingParams(do_sample=True, temperature=0.8, top_k=4, top_p=1.0)
    native_sampler.reset(1234)
    seq_a = [native_sampler.sample(rand_logits, stoch_params) for _ in range(8)]
    native_sampler.reset(1234)
    seq_b = [native_sampler.sample(rand_logits, stoch_params) for _ in range(8)]
    assert seq_a == seq_b
    assert stub.sample_calls[-1]["use_external_u01"] == 1

    # 3. NaN 必须经 SVX_ERR_NAN 转为 RuntimeError。
    nan_logits = np.array([1.0, np.nan, 2.0], dtype=np.float32)
    with pytest.raises(RuntimeError, match="SVX_ERR_NAN"):
        native_sampler.sample(nan_logits, SamplingParams(do_sample=False))

    # 4. 含 allowed_extra_tokens 时透明回退 NumPy，不误调原生切片。
    calls_before = len(stub.sample_calls)
    extra_params = SamplingParams(do_sample=False, allowed_range=(20, 30), allowed_extra_tokens=(5,))
    assert native_sampler.sample(pos, extra_params) == 5
    assert len(stub.sample_calls) == calls_before

    # 5. sample_with_ras：兼容参数走单次原生调用，含 eos_token 时安全回退 NumPy。
    ras_logits = np.array([10.0, 9.0, 1.0, -5.0], dtype=np.float32)
    primary = SamplingParams(do_sample=True, temperature=0.8, top_k=3, top_p=1.0)
    fallback_std = SamplingParams(do_sample=True, temperature=1.0, top_k=3, top_p=1.0)
    calls_before_ras = len(stub.sample_calls)
    native_sampler.sample_with_ras(
        ras_logits,
        primary,
        fallback_std,
        recent_window=[0, 1, 2, 0],
        win_size=4,
        tau_r=0.25,
    )
    assert len(stub.sample_calls) == calls_before_ras + 1
    assert stub.sample_calls[-1]["ras_enabled"] == 1

    # 传入 eos_token=0 时安全走 NumPy，保持 EOS 豁免。
    calls_before_eos = len(stub.sample_calls)
    greedy_p = SamplingParams(do_sample=False, top_k=3)
    assert native_sampler.sample_with_ras(
        ras_logits,
        greedy_p,
        fallback_std,
        recent_window=[0, 0, 0, 0],
        win_size=4,
        tau_r=0.25,
        eos_token=0,
    ) == 0
    assert len(stub.sample_calls) == calls_before_eos


# ---------------------------------------------------------------------------
# 5. SplitHeadProjector（Q8_0 原始块直算）与 DepthPredictorStage 整帧单次原生循环
# ---------------------------------------------------------------------------


def test_split_head_projector_q8_0_and_f32_native_core_parity() -> None:
    """验证 ``SplitHeadProjector`` 在 Q8_0 原始块与 FP32 模式下直通原生核并与纯 Python 等价。"""
    stub = FakeCoreCLib()
    bridge = NativeCoreBridge(stub)
    rng = np.random.default_rng(11)

    hidden_dim = 64
    head_vocab = 12
    raw_weights = [rng.standard_normal((head_vocab, hidden_dim)).astype(np.float32) for _ in range(3)]
    biases = [rng.standard_normal(head_vocab).astype(np.float32) for _ in range(3)]
    q8_encoded = [_quantize_f32_to_q8_0(w) for w in raw_weights]
    q8_blobs = [blob for blob, _ref in q8_encoded]

    # 1. Q8_0 + native_core：零 FP32 展开，直接调用 svx_dequant_q8_0_gemv。
    q8_native = SplitHeadProjector.from_q8_0(
        q8_blobs,
        hidden_dim=hidden_dim,
        head_vocab_size=head_vocab,
        biases_per_step=biases,
        native_core=bridge,
    )
    q8_fallback = SplitHeadProjector.from_q8_0(
        q8_blobs,
        hidden_dim=hidden_dim,
        head_vocab_size=head_vocab,
        biases_per_step=biases,
        native_core=None,
    )
    assert q8_native.is_q8_0 is True
    assert q8_fallback.is_q8_0 is False

    x = rng.standard_normal((2, hidden_dim)).astype(np.float32)
    out_native = q8_native.project(1, x)
    out_fallback = q8_fallback.project(1, x)
    np.testing.assert_allclose(out_native, out_fallback, atol=1e-5)
    assert stub.q8_0_calls == [(2, hidden_dim, head_vocab)]

    # 2. FP32 + native_core：直通 svx_linear_f32，与纯 NumPy 等价。
    f32_native = SplitHeadProjector(raw_weights, biases_per_step=biases, native_core=bridge)
    f32_py = SplitHeadProjector(raw_weights, biases_per_step=biases, native_core=None)
    np.testing.assert_allclose(f32_native.project(2, x), f32_py.project(2, x), atol=1e-5)
    assert stub.linear_calls == [(2, hidden_dim, head_vocab)]


def test_depth_predictor_stage_single_call_native_frame_modes_and_errors() -> None:
    """验证 ``DepthPredictorStage(native_core=...)`` 整帧单次调用在 Q8_0/F32/切片/CFG/早停/异常下的行为。"""
    stub = FakeCoreCLib()
    bridge = NativeCoreBridge(stub)
    rng = np.random.default_rng(23)

    hidden_dim = 32
    head_vocab = 10
    n_steps = 4
    raw_weights = [rng.standard_normal((head_vocab, hidden_dim)).astype(np.float32) for _ in range(n_steps)]
    biases = [rng.standard_normal(head_vocab).astype(np.float32) for _ in range(n_steps)]
    q8_blobs = [_quantize_f32_to_q8_0(w)[0] for w in raw_weights]
    embed_tables = rng.standard_normal((n_steps, head_vocab, hidden_dim)).astype(np.float32)
    base_accum = rng.standard_normal(hidden_dim).astype(np.float32)
    prefill = rng.standard_normal((1, 2, hidden_dim)).astype(np.float32)

    # 1. Q8_0 拆头 + 外部嵌入查表 + 累加嵌入（Qwen3 风格）：整帧仅 1 次 C 调用，且与纯 Python 完全一致。
    model_native = _FakeDepthModel(vocab_size=1, hidden_size=hidden_dim)
    model_py = _FakeDepthModel(vocab_size=1, hidden_size=hidden_dim)
    spec = DepthLoopSpec(num_codebooks=5, prefill_tokens=2, use_external_split_heads=True)

    stage_native = DepthPredictorStage(
        stage_id="predictor",
        model=model_native,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=spec,
        split_heads=SplitHeadProjector.from_q8_0(
            q8_blobs,
            hidden_dim=hidden_dim,
            head_vocab_size=head_vocab,
            biases_per_step=biases,
            native_core=bridge,
        ),
        native_core=bridge,
    )
    stage_py = DepthPredictorStage(
        stage_id="predictor",
        model=model_py,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=spec,
        split_heads=SplitHeadProjector.from_q8_0(
            q8_blobs,
            hidden_dim=hidden_dim,
            head_vocab_size=head_vocab,
            biases_per_step=biases,
            native_core=None,
        ),
        native_core=None,
    )
    assert stage_native.uses_native_core is True
    assert stage_py.uses_native_core is False

    greedy = SamplingParams(do_sample=False, suppressed_tokens=(9,))
    codes_n, accum_n, steps_n = stage_native.decode_frame(
        prefill,
        n_steps=n_steps,
        sampler=UnifiedSampler(seed=0),
        sampling_params=greedy,
        step_input_mode="embed",
        embed_tables=embed_tables,
        base_accum_embed=base_accum,
        accumulate_embed=True,
    )
    codes_p, accum_p, steps_p = stage_py.decode_frame(
        prefill,
        n_steps=n_steps,
        sampler=UnifiedSampler(seed=0),
        sampling_params=greedy,
        step_input_mode="embed",
        embed_tables=embed_tables,
        base_accum_embed=base_accum,
        accumulate_embed=True,
    )
    assert steps_n == steps_p == n_steps
    assert np.array_equal(codes_n, codes_p)
    assert accum_n is not None and accum_p is not None
    np.testing.assert_allclose(accum_n, accum_p, atol=1e-5)
    assert len(stub.depth_frame_calls) == 1
    assert stub.depth_frame_calls[0]["head_mode"] == SVX_HEAD_MODE_SPLIT_Q8_0
    assert stub.depth_frame_calls[0]["step_input_mode"] == SVX_STEP_INPUT_EMBED
    assert stub.bind_llama_calls == [0x9999]  # 自动完成一次 llama 句柄绑定

    # 第二帧复用同一个工作区，不再重复创建工作区。
    ws_count_before = len(stub.created_workspaces)
    stage_native.decode_frame(
        prefill,
        n_steps=n_steps,
        sampler=UnifiedSampler(seed=0),
        sampling_params=greedy,
        step_input_mode="embed",
        embed_tables=embed_tables,
        accumulate_embed=False,
    )
    assert len(stub.created_workspaces) == ws_count_before

    # 错误码透传（SVX_ERR_DECODE_FAILED -> RuntimeError, SVX_ERR_INVALID_ARG -> ValueError）。
    stub.forced_status["svx_depth_decode_frame"] = SVX_ERR_DECODE_FAILED
    with pytest.raises(RuntimeError, match="SVX_ERR_DECODE_FAILED"):
        stage_native.decode_frame(
            prefill,
            n_steps=n_steps,
            sampler=UnifiedSampler(seed=0),
            sampling_params=greedy,
            embed_tables=embed_tables,
        )
    stub.forced_status["svx_depth_decode_frame"] = SVX_ERR_INVALID_ARG
    with pytest.raises(ValueError, match="SVX_ERR_INVALID_ARG"):
        stage_native.decode_frame(
            prefill,
            n_steps=n_steps,
            sampler=UnifiedSampler(seed=0),
            sampling_params=greedy,
            embed_tables=embed_tables,
        )
    stub.forced_status.clear()

    # 关闭阶段时幂等释放工作区与上下文。
    stage_native.close()
    stage_native.close()
    assert len(stub.destroyed_workspaces) == 1
    assert model_native.contexts[0].closed is True
    stage_py.close()

    # 2. FP32 拆头 + CFG 双分支（n_branches=2）等价性校验。
    cfg_prefill = rng.standard_normal((2, 1, hidden_dim)).astype(np.float32)
    cfg_params = SamplingParams(do_sample=False, cfg_scale=2.5, suppressed_tokens=(8, 9))
    cfg_model_n = _FakeDepthModel(vocab_size=1, hidden_size=hidden_dim)
    cfg_model_p = _FakeDepthModel(vocab_size=1, hidden_size=hidden_dim)
    cfg_stage_n = DepthPredictorStage(
        stage_id="depth_cfg",
        model=cfg_model_n,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=DepthLoopSpec(num_codebooks=5, prefill_tokens=1, use_external_split_heads=True),
        split_heads=SplitHeadProjector(raw_weights, biases_per_step=biases),
        native_core=bridge,
    )
    cfg_stage_p = DepthPredictorStage(
        stage_id="depth_cfg",
        model=cfg_model_p,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=DepthLoopSpec(num_codebooks=5, prefill_tokens=1, use_external_split_heads=True),
        split_heads=SplitHeadProjector(raw_weights, biases_per_step=biases),
        native_core=None,
    )
    cfg_codes_n, _, cfg_steps_n = cfg_stage_n.decode_frame(
        cfg_prefill,
        n_steps=n_steps,
        sampler=UnifiedSampler(seed=0),
        sampling_params=cfg_params,
        seq_ids=(0, 1),
        step_input_mode="embed",
        embed_tables=embed_tables,
    )
    cfg_codes_p, _, cfg_steps_p = cfg_stage_p.decode_frame(
        cfg_prefill,
        n_steps=n_steps,
        sampler=UnifiedSampler(seed=0),
        sampling_params=cfg_params,
        seq_ids=(0, 1),
        step_input_mode="embed",
        embed_tables=embed_tables,
    )
    assert cfg_steps_n == cfg_steps_p == n_steps
    assert np.array_equal(cfg_codes_n, cfg_codes_p)
    assert stub.depth_frame_calls[-1]["head_mode"] == SVX_HEAD_MODE_SPLIT_F32
    assert stub.depth_frame_calls[-1]["n_branches"] == 2
    cfg_stage_n.close()
    cfg_stage_p.close()

    # 3. llama 联合词表切片（head_mode=0）+ token 步进 + 第 0 步 EOS 早停。
    slice_spec = DepthLoopSpec(num_codebooks=5, prefill_tokens=1, token_offset_stride=16, logit_slice_size=16)
    slice_model_n = _FakeDepthModel(vocab_size=64, hidden_size=hidden_dim)
    slice_model_p = _FakeDepthModel(vocab_size=64, hidden_size=hidden_dim)
    slice_stage_n = DepthPredictorStage(
        stage_id="depth_slice",
        model=slice_model_n,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=slice_spec,
        native_core=bridge,
    )
    slice_stage_p = DepthPredictorStage(
        stage_id="depth_slice",
        model=slice_model_p,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=slice_spec,
        native_core=None,
    )
    slice_prefill = np.ones((1, 1, hidden_dim), dtype=np.float32)
    sl_codes_n, _, sl_steps_n = slice_stage_n.decode_frame(
        slice_prefill,
        n_steps=3,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
    )
    sl_codes_p, _, sl_steps_p = slice_stage_p.decode_frame(
        slice_prefill,
        n_steps=3,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
    )
    assert sl_steps_n == sl_steps_p == 3
    assert np.array_equal(sl_codes_n, sl_codes_p)
    assert stub.depth_frame_calls[-1]["head_mode"] == SVX_HEAD_MODE_LLAMA_SLICE
    assert stub.depth_frame_calls[-1]["step_input_mode"] == SVX_STEP_INPUT_TOKEN

    # 第 0 步命中 eos_step0_token_id=15 时立即早停且不做累加。
    eos_codes_n, eos_accum_n, eos_steps_n = slice_stage_n.decode_frame(
        slice_prefill,
        n_steps=3,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
        embed_tables=np.ones((3, 16, hidden_dim), dtype=np.float32),
        accumulate_embed=True,
        eos_step0_token_id=15,
    )
    eos_codes_p, eos_accum_p, eos_steps_p = slice_stage_p.decode_frame(
        slice_prefill,
        n_steps=3,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
        embed_tables=np.ones((3, 16, hidden_dim), dtype=np.float32),
        accumulate_embed=True,
        eos_step0_token_id=15,
    )
    assert eos_steps_n == eos_steps_p == 1
    assert int(eos_codes_n[0]) == int(eos_codes_p[0]) == 15
    assert eos_accum_n is None and eos_accum_p is None
    slice_stage_n.close()
    slice_stage_p.close()


# ---------------------------------------------------------------------------
# 6. 审查回归单测（#123）：embeddings 同步、ctx 锁/关闭 UAF 防护、词表边界、RAS/CFG=1、严格校验
# ---------------------------------------------------------------------------


def test_review_regressions_context_sync_lock_vocab_and_strict_guards() -> None:
    """覆盖 #123 全部 3 项运行期安全与语义回归场景。"""
    stub = FakeCoreCLib()
    bridge = NativeCoreBridge(stub)
    other_bridge = NativeCoreBridge(FakeCoreCLib())

    # 1. core_native.decode_depth_frame 严格校验：跨桥接器 workspace、head_stride_bytes<=0、偏置不足、切片词表不足。
    foreign_ws = other_bridge.create_depth_workspace(4, 32, 16)
    own_ws = bridge.create_depth_workspace(4, 32, 16)
    prefill = np.ones((1, 1, 32), dtype=np.float32)
    step_cfgs = [SvxSamplerConfig(do_sample=0, cfg_scale=1.0, repeat_penalty=1.0) for _ in range(2)]
    valid_slice_cfg = SvxDepthFrameConfig(
        n_steps=2,
        n_prefill_tokens=1,
        n_branches=1,
        hidden_dim=32,
        head_vocab_size=8,
        full_vocab_size=16,
        head_mode=SVX_HEAD_MODE_LLAMA_SLICE,
        step_input_mode=SVX_STEP_INPUT_TOKEN,
    )
    with pytest.raises(ValueError, match="不属于当前 NativeCoreBridge"):
        bridge.decode_depth_frame(foreign_ws, valid_slice_cfg, step_cfgs, llama_ctx=0x1234, prefill_embd=prefill)

    bad_stride_cfg = SvxDepthFrameConfig(
        n_steps=2,
        n_prefill_tokens=1,
        n_branches=1,
        hidden_dim=32,
        head_vocab_size=8,
        full_vocab_size=8,
        head_mode=SVX_HEAD_MODE_SPLIT_F32,
        step_input_mode=SVX_STEP_INPUT_TOKEN,
        head_stride_bytes=0,
    )
    with pytest.raises(ValueError, match="head_stride_bytes 为正整数"):
        bridge.decode_depth_frame(
            own_ws,
            bad_stride_cfg,
            step_cfgs,
            llama_ctx=0x1234,
            prefill_embd=prefill,
            split_heads_buf=np.zeros((2, 8, 32), dtype=np.float32),
        )

    good_f32_cfg = SvxDepthFrameConfig(
        n_steps=2,
        n_prefill_tokens=1,
        n_branches=1,
        hidden_dim=32,
        head_vocab_size=8,
        full_vocab_size=8,
        head_mode=SVX_HEAD_MODE_SPLIT_F32,
        step_input_mode=SVX_STEP_INPUT_TOKEN,
        head_stride_bytes=8 * 32 * 4,
    )
    with pytest.raises(ValueError, match="split_head_biases 元素数不足"):
        bridge.decode_depth_frame(
            own_ws,
            good_f32_cfg,
            step_cfgs,
            llama_ctx=0x1234,
            prefill_embd=prefill,
            split_heads_buf=np.zeros((2, 8, 32), dtype=np.float32),
            split_head_biases=np.zeros((10,), dtype=np.float32),  # 需要 2*8=16
        )

    bad_vocab_slice_cfg = SvxDepthFrameConfig(
        n_steps=2,
        n_prefill_tokens=1,
        n_branches=1,
        hidden_dim=32,
        head_vocab_size=16,
        full_vocab_size=8,
        head_mode=SVX_HEAD_MODE_LLAMA_SLICE,
        step_input_mode=SVX_STEP_INPUT_TOKEN,
    )
    with pytest.raises(ValueError, match="full_vocab_size"):
        bridge.decode_depth_frame(own_ws, bad_vocab_slice_cfg, step_cfgs, llama_ctx=0x1234, prefill_embd=prefill)
    foreign_ws.close()
    own_ws.close()

    # 2. UnifiedSampler：贪心 + RAS 与 cfg_depth_order + RAS 必须回退 NumPy；cfg_scale=1.0 不传 neg 指针。
    sampler = UnifiedSampler(seed=7, native_core=bridge)
    ras_logits = np.array([10.0, 9.0, 1.0, -5.0], dtype=np.float32)
    std_ras = SamplingParams(do_sample=True, temperature=1.0, top_k=3, top_p=1.0)
    calls_before = len(stub.sample_calls)
    draws_greedy_ras = {
        sampler.sample_with_ras(
            ras_logits,
            SamplingParams(do_sample=False, top_k=3),
            std_ras,
            recent_window=[0, 1, 2, 3],
            win_size=4,
            tau_r=0.25,
        )
        for _ in range(15)
    }
    assert len(draws_greedy_ras) > 1  # NumPy 路径正确触发 RAS 回退重采样
    assert len(stub.sample_calls) == calls_before

    sampler.sample_with_ras(
        ras_logits,
        SamplingParams(do_sample=True, temperature=0.8, top_k=3, cfg_depth_order=True),
        std_ras,
        recent_window=[0, 1, 2, 3],
        win_size=4,
        tau_r=0.25,
    )
    assert len(stub.sample_calls) == calls_before

    # cfg_scale == 1.0 时仍校验 neg 长度，但传给 C 侧的 cfg_uncond_logits 为 None。
    with pytest.raises(ValueError, match="长度必须与 logits 一致"):
        sampler.sample(
            ras_logits,
            SamplingParams(do_sample=False, cfg_scale=1.0),
            negative_logits=np.zeros((2,), dtype=np.float32),
        )
    sampler.sample(
        ras_logits,
        SamplingParams(do_sample=False, cfg_scale=1.0),
        negative_logits=np.zeros_like(ras_logits),
    )
    assert stub.sample_calls[-1]["has_uncond"] is False

    # 3. DepthPredictorStage：同步 llama_set_embeddings、持 ctx._lock、复检 _closed 防 UAF、LLAMA_SLICE 禁虚高词表。
    set_emb_calls: list[tuple[int, bool]] = []
    lock_events: list[str] = []

    class _TrackingLock:
        def __enter__(self) -> None:
            lock_events.append("enter")

        def __exit__(self, *_exc: object) -> None:
            lock_events.append("exit")

    class _GuardedContext(_FakeDepthContext):
        def __init__(self, *, vocab_size: int, hidden_size: int, extract_hidden: bool) -> None:
            super().__init__(vocab_size=vocab_size, hidden_size=hidden_size)
            self._lock = _TrackingLock()
            self._closed = False
            self._extract_hidden = extract_hidden
            self._api = SimpleNamespace(
                llama=SimpleNamespace(_handle=0x9999),
                llama_set_embeddings=lambda handle, flag: set_emb_calls.append((int(handle), bool(flag))),
            )

    class _GuardedModel:
        def __init__(self, *, vocab_size: int, hidden_size: int, extract_hidden: bool) -> None:
            self.vocab_size = vocab_size
            self.hidden_size = hidden_size
            self.is_recurrent = False
            self._init_extract = extract_hidden
            self.ctx: _GuardedContext | None = None

        def create_context(self, _config: object) -> _GuardedContext:
            self.ctx = _GuardedContext(
                vocab_size=self.vocab_size,
                hidden_size=self.hidden_size,
                extract_hidden=self._init_extract,
            )
            return self.ctx

    # 3a. 拆头模式（head_mode=1）遇到 _extract_hidden=False 时自动同步 llama_set_embeddings(True)，次帧不重复切。
    w_list = [np.ones((8, 32), dtype=np.float32) for _ in range(2)]
    split_model = _GuardedModel(vocab_size=1, hidden_size=32, extract_hidden=False)
    split_stage = DepthPredictorStage(
        stage_id="sync_split",
        model=split_model,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=DepthLoopSpec(num_codebooks=3, prefill_tokens=1, use_external_split_heads=True),
        split_heads=SplitHeadProjector(w_list, native_core=bridge),
        native_core=bridge,
    )
    split_stage.decode_frame(
        prefill,
        n_steps=2,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
    )
    split_stage.decode_frame(
        prefill,
        n_steps=2,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
    )
    assert set_emb_calls == [(0x5555, True)]
    assert split_model.ctx is not None and split_model.ctx._extract_hidden is True
    assert lock_events == ["enter", "exit", "enter", "exit"]

    # 模拟底层上下文被并发关闭：持锁复检 _closed 立即报错且不调 C 侧。
    calls_before_uaf = len(stub.depth_frame_calls)
    split_model.ctx._closed = True
    with pytest.raises(RuntimeError, match="底层 LlamaContext 已关闭"):
        split_stage.decode_frame(
            prefill,
            n_steps=2,
            sampler=UnifiedSampler(seed=0),
            sampling_params=SamplingParams(do_sample=False),
            step_input_mode="token",
        )
    assert len(stub.depth_frame_calls) == calls_before_uaf
    split_stage.close()

    # 3b. LLAMA_SLICE 模式：_extract_hidden=True 同步为 False，并严格传真实词表大小、拦截越界切片。
    set_emb_calls.clear()
    slice_model = _GuardedModel(vocab_size=32, hidden_size=32, extract_hidden=True)
    slice_stage = DepthPredictorStage(
        stage_id="sync_slice",
        model=slice_model,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=DepthLoopSpec(num_codebooks=3, prefill_tokens=1, token_offset_stride=16, logit_slice_size=16),
        native_core=bridge,
    )
    slice_stage.decode_frame(
        prefill,
        n_steps=2,
        sampler=UnifiedSampler(seed=0),
        sampling_params=SamplingParams(do_sample=False),
        step_input_mode="token",
    )
    assert set_emb_calls == [(0x5555, False)]
    assert slice_model.ctx is not None and slice_model.ctx._extract_hidden is False
    assert stub.depth_frame_calls[-1]["full_vocab_size"] == 32
    # 3 步 * 16 = 48 > 真实词表 32 -> 必须抛 ValueError，禁止虚高 full_vocab_size。
    with pytest.raises(ValueError, match="超出模型真实词表大小"):
        slice_stage.decode_frame(
            prefill,
            n_steps=3,
            sampler=UnifiedSampler(seed=0),
            sampling_params=SamplingParams(do_sample=False),
            step_input_mode="token",
        )
    slice_stage.close()

    # 真实词表 1 < 切片宽度 2048 -> 必须直接拦截，禁止虚高为 2048。
    tiny_vocab_model = _GuardedModel(vocab_size=1, hidden_size=32, extract_hidden=False)
    tiny_slice_stage = DepthPredictorStage(
        stage_id="bad_slice",
        model=tiny_vocab_model,  # type: ignore[arg-type]
        context_config=object(),  # type: ignore[arg-type]
        loop_spec=DepthLoopSpec(num_codebooks=3, prefill_tokens=1, logit_slice_size=2048),
        native_core=bridge,
    )
    with pytest.raises(ValueError, match="真实词表 1"):
        tiny_slice_stage.decode_frame(
            prefill,
            n_steps=2,
            sampler=UnifiedSampler(seed=0),
            sampling_params=SamplingParams(do_sample=False),
            step_input_mode="token",
        )
    tiny_slice_stage.close()


# ---------------------------------------------------------------------------
# 7. 四大离散深度家族运行时自动探测与透传 load_native_core()（含 Q8_0 与 None 回退）
# ---------------------------------------------------------------------------


def test_qwen3_predictor_and_runtime_native_core_q8_0_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Qwen3 自动探测 load_native_core()：保留原始 Q8_0 拆头、绑定 llama 并透传 Stage/Sampler，缺失时无损回退。"""
    import json
    from streamvox.assets.safetensors_io import save_safetensors
    from streamvox.backends.device import PrecisionPolicy, build_execution_plan
    from streamvox.backends.llama.runtime import LlamaContextConfig
    from streamvox.families.base import RuntimeRequest
    from streamvox.families.qwen3 import (
        QWEN3_CLONE_06B_SPEC,
        Qwen3Assets,
        Qwen3CodePredictor,
        Qwen3TTSClone06BFamily,
        build_predictor_sampling_params,
        discover_predictor_split_heads,
    )
    from tests.test_family_qwen3 import (
        _FakeAdapterPool,
        _FakeVocoderRunner,
        _StubTokenizer,
        _create_fake_qwen3_core_dir,
    )

    hidden_dim = 32
    head_vocab = 16
    core_dir = _create_fake_qwen3_core_dir(tmp_path / "src_core", hidden_dim=hidden_dim)
    assets = Qwen3Assets(core_dir)

    rng = np.random.default_rng(77)
    raw_q8_heads: dict[str, np.ndarray] = {}
    for idx in range(15):
        w = rng.standard_normal((head_vocab, hidden_dim)).astype(np.float32) * 0.25
        blob, _ref = _quantize_f32_to_q8_0(w)
        row_bytes = (hidden_dim // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
        raw_q8_heads[f"head_{idx}"] = np.frombuffer(blob, dtype=np.uint8).reshape(head_vocab, row_bytes).copy()

    pred_gguf = core_dir / "qwen3_tts_predictor.q8_0.gguf"
    slim_gguf = core_dir / "qwen3_tts_predictor.q8_0_split_heads.gguf"
    slim_st = core_dir / "qwen3_tts_predictor.q8_0_split_heads.safetensors"
    slim_gguf.write_bytes(b"slim-pred")
    save_safetensors(
        slim_st,
        raw_q8_heads,
        metadata={
            "head_count": "15",
            "head_size": str(head_vocab),
            "n_embd": str(hidden_dim),
            "external_dtype": "raw",
            "output_ggml_type": "Q8_0",
        },
    )

    # 1. preserve_raw_q8_0=True 保留原始 Q8_0 字节不反量化；False 维持原有 FP32 路径。
    split_q8 = discover_predictor_split_heads(pred_gguf, preserve_raw_q8_0=True)
    assert split_q8 is not None
    assert split_q8.q8_0_head_weights is not None and len(split_q8.q8_0_head_weights) == 15
    assert split_q8.head_weights == ()
    assert split_q8.hidden_dim == hidden_dim and split_q8.head_vocab_size == head_vocab

    split_f32 = discover_predictor_split_heads(pred_gguf, preserve_raw_q8_0=False)
    assert split_f32 is not None
    assert split_f32.q8_0_head_weights is None and len(split_f32.head_weights) == 15

    # 2. Qwen3CodePredictor：命中 native_core 时自动 bind_llama(model.api) + from_q8_0 + 整帧单次 C 循环等价。
    stub = FakeCoreCLib()
    bridge = NativeCoreBridge(stub)

    class _NativeAwareDepthModel(_FakeDepthModel):
        def __init__(self) -> None:
            super().__init__(vocab_size=1, hidden_size=hidden_dim)
            self.n_embd = hidden_dim
            self.n_embd_inp = hidden_dim
            self.n_embd_out = hidden_dim
            self.n_layer = 4
            self.api = SimpleNamespace(llama=SimpleNamespace(_handle=0x4321))

        def close(self) -> None:
            pass

    model_native = _NativeAwareDepthModel()
    model_py = _NativeAwareDepthModel()
    ctx_cfg = LlamaContextConfig(n_ctx=64, n_batch=2, n_ubatch=2, embeddings=True)

    pred_native = Qwen3CodePredictor(
        model=model_native,  # type: ignore[arg-type]
        assets=assets,
        context_config=ctx_cfg,
        split_head_assets=split_q8,
        native_core=bridge,
    )
    pred_py = Qwen3CodePredictor(
        model=model_py,  # type: ignore[arg-type]
        assets=assets,
        context_config=ctx_cfg,
        split_head_assets=split_f32,
        native_core=None,
    )
    assert stub.bind_llama_calls == [0x4321]
    assert pred_native.stage.uses_native_core is True
    assert pred_native.stage.split_heads is not None and pred_native.stage.split_heads.is_q8_0 is True
    assert pred_py.stage.uses_native_core is False
    assert pred_py.stage.split_heads is not None and pred_py.stage.split_heads.is_q8_0 is False

    master_hidden = rng.standard_normal((hidden_dim,)).astype(np.float32)
    greedy = build_predictor_sampling_params(do_sample=False, temperature=0.0)
    codes_n, sum_n = pred_native.predict_frame(
        master_hidden,
        code_0=3,
        sampler=UnifiedSampler(seed=0, native_core=bridge),
        sampling_params=greedy,
    )
    codes_p, sum_p = pred_py.predict_frame(
        master_hidden,
        code_0=3,
        sampler=UnifiedSampler(seed=0, native_core=None),
        sampling_params=greedy,
    )
    assert np.array_equal(codes_n, codes_p)
    np.testing.assert_allclose(sum_n, sum_p, atol=1e-5)
    assert len(stub.depth_frame_calls) == 1
    assert stub.depth_frame_calls[0]["head_mode"] == SVX_HEAD_MODE_SPLIT_Q8_0
    pred_native.close()
    pred_py.close()

    # 3. Qwen3Runtime 自动探测 load_native_core() 并透传至 Predictor/Stage/UnifiedSampler，缺失时安全回退 None。
    bundle_root = tmp_path / "qwen_bundle"
    ckpt = bundle_root / "ckpt"
    core = ckpt / "clone_0.6B"
    emb_dir = core / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)
    for npy_file in (core_dir / "embeddings").glob("*.npy"):
        (emb_dir / npy_file.name).write_bytes(npy_file.read_bytes())
    (ckpt / "tokenizer.json").write_text("{}", encoding="utf-8")
    (ckpt / "qwen3_tts_decoder.fp16.onnx").write_bytes(b"onnx")
    (core / "qwen3_tts_talker.q5_k.gguf").write_bytes(b"talker")
    (core / "qwen3_tts_predictor.q8_0_split_heads.gguf").write_bytes(b"slim-pred")
    (core / "qwen3_tts_predictor.q8_0_split_heads.safetensors").write_bytes(slim_st.read_bytes())
    (bundle_root / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "model": QWEN3_CLONE_06B_SPEC.model_name,
                "assets": [
                    {"path": "ckpt/tokenizer.json", "sha256": "0" * 64, "role": "runtime_required"},
                    {"path": "ckpt/qwen3_tts_decoder.fp16.onnx", "sha256": "0" * 64, "role": "runtime_required"},
                    {"path": "ckpt/clone_0.6B/qwen3_tts_talker.q5_k.gguf", "sha256": "0" * 64, "role": "runtime_required"},
                    {"path": "ckpt/clone_0.6B/qwen3_tts_predictor.q8_0_split_heads.gguf", "sha256": "0" * 64, "role": "runtime_optional"},
                    {"path": "ckpt/clone_0.6B/qwen3_tts_predictor.q8_0_split_heads.safetensors", "sha256": "0" * 64, "role": "runtime_optional"},
                ],
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("streamvox.families.qwen3.vocoder.OrtGraphRunner", lambda *a, **kw: _FakeVocoderRunner(backend="cpu"))
    monkeypatch.setattr("streamvox.families.qwen3.runtime.Tokenizer.from_file", lambda _p: _StubTokenizer())
    monkeypatch.setattr("streamvox.families.qwen3.runtime.LlamaModel", lambda *_a, **_kw: _NativeAwareDepthModel())
    monkeypatch.setattr("streamvox.families.qwen3.runtime.GgufAdapterPool", lambda *_a, **_kw: _FakeAdapterPool())

    family = Qwen3TTSClone06BFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)

    stub_rt = FakeCoreCLib()
    bridge_rt = NativeCoreBridge(stub_rt)
    monkeypatch.setattr("streamvox.families.qwen3.runtime.load_native_core", lambda: bridge_rt)
    rt_on = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan, verify_model_sha256=False))
    try:
        assert rt_on.native_core is bridge_rt
        assert rt_on.predictor is not None
        assert rt_on.predictor.stage.native_core is bridge_rt
        assert rt_on.predictor.stage.split_heads is not None and rt_on.predictor.stage.split_heads.is_q8_0 is True
        assert rt_on.runtime_info.metadata["native_core"] == "true"
        assert stub_rt.bind_llama_calls == [0x4321]
    finally:
        rt_on.shutdown()

    monkeypatch.setattr("streamvox.families.qwen3.runtime.load_native_core", lambda: None)
    rt_off = family.load_runtime(RuntimeRequest(model_dir=bundle_root, execution_plan=plan, verify_model_sha256=False))
    try:
        assert rt_off.native_core is None
        assert rt_off.predictor is not None
        assert rt_off.predictor.stage.native_core is None
        assert rt_off.predictor.stage.split_heads is not None and rt_off.predictor.stage.split_heads.is_q8_0 is False
        assert rt_off.runtime_info.metadata["native_core"] == "false"
    finally:
        rt_off.shutdown()
    assets.close()


def test_breeze_runtime_auto_wire_native_core_q8_0_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 Breeze 运行时自动探测 load_native_core()：绑定 llama、保留 Q8_0 拆头并透传至 DepthStage 与 Sampler。"""
    from streamvox.assets.safetensors_io import save_safetensors
    from streamvox.backends.device import (
        LlamaBackendResolution,
        OnnxBackendResolution,
        PrecisionPolicy,
        build_execution_plan,
    )
    from streamvox.families.base import RuntimeRequest
    from streamvox.families.breeze import BreezeTTS2GGUFFamily
    from tests.test_family_breeze import (
        _FakeAdapterPool as _BreezeFakePool,
        _FakeLlamaModel as _BreezeFakeModel,
        _FakeTextEncoder as _BreezeFakeText,
        _FakeTokenizer as _BreezeFakeTok,
        _FakeVocoder as _BreezeFakeVocoder,
        _build_fake_breeze_bundle,
    )

    depth_hidden = 32
    vocab_size = 10
    breeze_bundle = _build_fake_breeze_bundle(
        tmp_path / "breeze",
        with_split_heads=True,
        depth_hidden=depth_hidden,
        vocab_size=vocab_size,
    )
    # 将拆头 Safetensors 替换为原始 Q8_0 块，验证命中 native_core 时保留 Q8_0、缺失时透明反量化。
    rng = np.random.default_rng(101)
    row_bytes = (depth_hidden // GGML_Q8_0_BLOCK_SIZE) * GGML_Q8_0_BLOCK_BYTES
    q8_tensors: dict[str, np.ndarray] = {
        "token_embd": np.frombuffer(
            _quantize_f32_to_q8_0(rng.standard_normal((16 * vocab_size, depth_hidden)).astype(np.float32) * 0.1)[0],
            dtype=np.uint8,
        )
        .reshape(16 * vocab_size, row_bytes)
        .copy()
    }
    for idx in range(15):
        blob, _ = _quantize_f32_to_q8_0(rng.standard_normal((vocab_size, depth_hidden)).astype(np.float32) * 0.2)
        q8_tensors[f"head_{idx}"] = np.frombuffer(blob, dtype=np.uint8).reshape(vocab_size, row_bytes).copy()
    save_safetensors(
        breeze_bundle / "ckpt" / "depth_split_heads.safetensors",
        q8_tensors,
        metadata={
            "external_dtype": "raw",
            "n_embd": str(depth_hidden),
            "head_count": "15",
            "head_size": str(vocab_size),
            "token_embd_ggml_type": "Q8_0",
            "output_ggml_type": "Q8_0",
        },
    )

    breeze_close_log: list[str] = []
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_llama_backend",
        lambda **_: LlamaBackendResolution("cpu", None, (), "test"),
    )
    monkeypatch.setattr(
        "streamvox.families.breeze.runtime.select_onnx_backend",
        lambda **_: OnnxBackendResolution("cpu", None, "test"),
    )
    monkeypatch.setattr("streamvox.families.breeze.runtime.Tokenizer.from_file", staticmethod(lambda _p: _BreezeFakeTok()))
    monkeypatch.setattr("streamvox.families.breeze.runtime.CpuTextEncoder", lambda *_a, **_kw: _BreezeFakeText(hidden_size=8))
    monkeypatch.setattr("streamvox.families.breeze.runtime.BreezeStreamingVocoder", lambda *_a, **_kw: _BreezeFakeVocoder(breeze_close_log))

    def _make_breeze_model(path: Path, *, backend: str, device_id: int = 0) -> _BreezeFakeModel:
        model = _BreezeFakeModel(path, backend=backend, device_id=device_id, close_log=breeze_close_log)
        if "backbone" not in model.path.name:
            model.n_embd_inp = depth_hidden
            model.n_embd_out = depth_hidden
        model.api = SimpleNamespace(llama=SimpleNamespace(_handle=0xB001))  # type: ignore[attr-defined]
        return model

    monkeypatch.setattr("streamvox.families.breeze.runtime.LlamaModel", _make_breeze_model)
    monkeypatch.setattr("streamvox.families.breeze.runtime.GgufAdapterPool", lambda m: _BreezeFakePool(m, breeze_close_log))

    breeze_stub = FakeCoreCLib()
    breeze_bridge = NativeCoreBridge(breeze_stub)
    breeze_family = BreezeTTS2GGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)

    monkeypatch.setattr("streamvox.families.breeze.runtime.load_native_core", lambda: breeze_bridge)
    breeze_rt_on = breeze_family.load_runtime(
        RuntimeRequest(model_dir=breeze_bundle, execution_plan=plan, verify_model_sha256=False)
    )
    try:
        assert breeze_rt_on.native_core is breeze_bridge
        assert breeze_rt_on._depth_stage is not None and breeze_rt_on._depth_stage.native_core is breeze_bridge
        assert breeze_rt_on._depth_stage.split_heads is not None
        assert breeze_rt_on._depth_stage.split_heads.native_core is breeze_bridge
        assert breeze_rt_on._depth_stage.split_heads.is_q8_0 is True
        assert breeze_rt_on.runtime_info.metadata["native_core"] == "true"
        assert breeze_stub.bind_llama_calls == [0xB001]
        # 端到端合成校验：UnifiedSampler 与 Q8_0 拆头均走 native_core。
        chunks = list(
            breeze_family.synthesize(
                breeze_rt_on,
                text="测试原生加速",
                voice=breeze_family.create_default_voice(breeze_rt_on),
                max_new_tokens=2,
                chunk_frames=1,
                do_sample=False,
            )
        )
        assert len(chunks) >= 1
        assert len(breeze_stub.q8_0_calls) >= 15
        assert len(breeze_stub.sample_calls) >= 16
    finally:
        breeze_rt_on.shutdown()

    monkeypatch.setattr("streamvox.families.breeze.runtime.load_native_core", lambda: None)
    breeze_rt_off = breeze_family.load_runtime(
        RuntimeRequest(model_dir=breeze_bundle, execution_plan=plan, verify_model_sha256=False)
    )
    try:
        assert breeze_rt_off.native_core is None
        assert breeze_rt_off._depth_stage is not None and breeze_rt_off._depth_stage.native_core is None
        assert breeze_rt_off._depth_stage.split_heads is not None
        assert breeze_rt_off._depth_stage.split_heads.is_q8_0 is False
        assert breeze_rt_off.runtime_info.metadata["native_core"] == "false"
    finally:
        breeze_rt_off.shutdown()


def test_s2pro_runtime_auto_wire_native_core_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 S2-Pro 运行时自动探测并绑定 load_native_core() 至 Fast Stage 与 Sampler，缺失时安全回退 None。"""
    from streamvox.backends.device import PrecisionPolicy, build_execution_plan
    from streamvox.families.base import RuntimeRequest
    from streamvox.families.s2_pro import S2Pro4BGGUFFamily
    from tests.test_family_s2_pro import _create_fake_s2pro_bundle, _patch_s2pro_backends

    s2_bundle, tok_meta = _create_fake_s2pro_bundle(tmp_path / "s2pro")
    sem0 = tok_meta["semantic_begin_id"]
    im_end = tok_meta["im_end_id"]
    fakes_s2 = _patch_s2pro_backends(monkeypatch, tok_meta=tok_meta, slow_script=[sem0 + 1, im_end])
    orig_s2_ctor = __import__("streamvox.families.s2_pro.runtime", fromlist=["LlamaModel"]).LlamaModel

    def _s2_model_with_api(path: Path, **kw: object) -> object:
        m = orig_s2_ctor(path, **kw)
        m.api = SimpleNamespace(llama=SimpleNamespace(_handle=0x5201))
        return m

    monkeypatch.setattr("streamvox.families.s2_pro.runtime.LlamaModel", _s2_model_with_api)

    s2_stub = FakeCoreCLib()
    s2_bridge = NativeCoreBridge(s2_stub)
    s2_family = S2Pro4BGGUFFamily()
    plan = build_execution_plan("cpu", families=("llama", "onnx"), precision=PrecisionPolicy.LOSSLESS)

    monkeypatch.setattr("streamvox.families.s2_pro.runtime.load_native_core", lambda: s2_bridge)
    s2_rt_on = s2_family.load_runtime(RuntimeRequest(model_dir=s2_bundle, execution_plan=plan))
    try:
        assert s2_rt_on.native_core is s2_bridge
        assert s2_rt_on.fast_stage is not None and s2_rt_on.fast_stage.native_core is s2_bridge
        assert s2_rt_on.runtime_info.metadata["native_core"] == "true"
        assert s2_stub.bind_llama_calls == [0x5201]
        codes = s2_rt_on.generate_fast_codes(
            sem0 + 2,
            np.ones((16,), dtype=np.float32),
            sampler=UnifiedSampler(seed=0, native_core=s2_bridge),
            fast_params=SamplingParams(do_sample=False),
        )
        assert codes.shape == (10,) and int(codes[0]) == 2
        assert len(s2_stub.sample_calls) >= 9
    finally:
        s2_rt_on.shutdown()

    monkeypatch.setattr("streamvox.families.s2_pro.runtime.load_native_core", lambda: None)
    s2_rt_off = s2_family.load_runtime(RuntimeRequest(model_dir=s2_bundle, execution_plan=plan))
    try:
        assert s2_rt_off.native_core is None
        assert s2_rt_off.fast_stage is not None and s2_rt_off.fast_stage.native_core is None
        assert s2_rt_off.runtime_info.metadata["native_core"] == "false"
        assert fakes_s2["fast_model"] is not None
    finally:
        s2_rt_off.shutdown()


def test_moss_gguf_runner_auto_wire_native_core_and_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """验证 MOSS-TTS-Nano GGUF 执行器自动探测并透传 load_native_core() 至 Local Stage/拆头/Sampler，缺失时回退 None。"""
    from streamvox.backends.device import ExecutionTarget, LlamaBackendResolution, PrecisionPolicy
    from streamvox.families.moss_tts_nano import (
        MossGgufRunner,
        MossTTSNanoConfig,
        resolve_moss_cpu_thread_partition,
    )
    from tests.test_family_moss import (
        FakeLlamaModel as _MossFakeModel,
        _make_fake_bundle as _make_moss_bundle,
        _make_fake_gguf_assets as _make_moss_gguf_assets,
    )

    moss_bundle = _make_moss_bundle(tmp_path / "moss", n_vq=4, vocab_size=32, hidden=8)
    moss_assets = _make_moss_gguf_assets(tmp_path / "moss", n_vq=4, vocab_size=32, hidden=8)
    moss_stub = FakeCoreCLib()
    moss_bridge = NativeCoreBridge(moss_stub)

    g_model_on = _MossFakeModel(hidden_size=8)
    l_model_on = _MossFakeModel(hidden_size=8)
    l_model_on.api.llama = SimpleNamespace(_handle=0xA055)  # type: ignore[attr-defined]
    monkeypatch.setattr("streamvox.families.moss_tts_nano.gguf_runner.load_native_core", lambda: moss_bridge)
    runner_on = MossGgufRunner(
        model_name="moss-tts-nano-onnx",
        bundle=moss_bundle,
        gguf_assets=moss_assets,
        config=MossTTSNanoConfig(),
        llama_target=ExecutionTarget(family="llama", mode="cpu"),
        precision=PrecisionPolicy.LOSSLESS,
        thread_partition=resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False),
        global_model=g_model_on,
        local_model=l_model_on,
        llama_resolution=LlamaBackendResolution("cpu", None, (), "test"),
    )
    try:
        assert runner_on.native_core is moss_bridge
        assert runner_on._local_stage is not None and runner_on._local_stage.native_core is moss_bridge
        assert runner_on._local_stage.split_heads is not None and runner_on._local_stage.split_heads.native_core is moss_bridge
        assert runner_on._sampler.native_core is moss_bridge
        assert moss_stub.bind_llama_calls == [0xA055]
        frame = runner_on._sample_local_frame(
            np.ones((1, 8), dtype=np.float32),
            text_params=SamplingParams(do_sample=False),
            audio_params=SamplingParams(do_sample=False),
            seen_sets=[set() for _ in range(4)],
        )
        assert frame is not None and frame.shape == (4,)
        assert len(moss_stub.linear_calls) == 4
        assert len(moss_stub.sample_calls) == 5
    finally:
        runner_on.close()

    monkeypatch.setattr("streamvox.families.moss_tts_nano.gguf_runner.load_native_core", lambda: None)
    runner_off = MossGgufRunner(
        model_name="moss-tts-nano-onnx",
        bundle=moss_bundle,
        gguf_assets=moss_assets,
        config=MossTTSNanoConfig(),
        llama_target=ExecutionTarget(family="llama", mode="cpu"),
        precision=PrecisionPolicy.LOSSLESS,
        thread_partition=resolve_moss_cpu_thread_partition(is_llm_gpu=False, is_codec_gpu=False),
        global_model=_MossFakeModel(hidden_size=8),
        local_model=_MossFakeModel(hidden_size=8),
        llama_resolution=LlamaBackendResolution("cpu", None, (), "test"),
    )
    try:
        assert runner_off.native_core is None
        assert runner_off._local_stage is not None and runner_off._local_stage.native_core is None
        assert runner_off._sampler.native_core is None
    finally:
        runner_off.close()
