"""统一 GGUF 模型、上下文、零逐帧分配批容器与原生采样器链封装。"""

from __future__ import annotations

import ctypes as ct
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from threading import RLock

import numpy as np

from ..cuda import cuda_graph_guard
from ..device import LlamaBackendName, resolve_cpu_thread_plan
from .lora import GgufAdapterHandle
from .native import (
    GGML_TYPE_F16,
    LLAMA_FLASH_ATTN_TYPE_DISABLED,
    LLAMA_FLASH_ATTN_TYPE_ENABLED,
    LogitBias,
    ModelKvOverride,
    NativeBatch,
    NativeLibrary,
    native_library,
)


@dataclass(frozen=True, slots=True)
class LlamaContextConfig:
    """统一 llama.cpp 推理上下文构建配置。"""

    n_ctx: int
    n_batch: int = 512
    n_ubatch: int = 512
    n_seq_max: int = 1
    embeddings: bool = False
    flash_attn: bool = True
    kv_type: int = GGML_TYPE_F16
    offload_kqv: bool = True
    op_offload: bool = True
    kv_unified: bool = True
    n_threads: int | None = None
    n_threads_batch: int | None = None
    yarn_ext_factor: float | None = None


class ReusableBatch:
    """预分配复用的原生批次容器，通过 NumPy 视图向量化写入，消除每步 malloc/free。"""

    def __init__(
        self,
        *,
        capacity: int,
        embd_dim: int = 0,
        max_seq_per_token: int = 1,
        pos_per_token: int = 1,
        api: NativeLibrary | None = None,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity 必须为正整数。")
        if embd_dim < 0:
            raise ValueError("embd_dim 不能为负数。")
        if max_seq_per_token <= 0 or pos_per_token <= 0:
            raise ValueError("max_seq_per_token 与 pos_per_token 必须为正整数。")

        self.capacity = int(capacity)
        self.embd_dim = int(embd_dim)
        self.max_seq_per_token = int(max_seq_per_token)
        self.pos_per_token = int(pos_per_token)
        self._api = native_library() if api is None else api
        self._closed = False

        # M-RoPE 等多维位置编码每 token 需要 pos_per_token 个 int32，按乘法扩容避免 pos 缓冲区越界。
        alloc_tokens = self.capacity * self.pos_per_token
        native = self._api.llama_batch_init(alloc_tokens, self.embd_dim, self.max_seq_per_token)
        if not native.pos or not (native.embd if self.embd_dim > 0 else native.token):
            self._api.llama_batch_free(native)
            raise MemoryError("无法分配 llama.cpp 复用批次缓冲。")

        self.struct = native
        self._token_view = (
            np.ctypeslib.as_array(native.token, shape=(alloc_tokens,)).reshape(alloc_tokens)
            if self.embd_dim == 0
            else None
        )
        self._embd_view = (
            np.ctypeslib.as_array(native.embd, shape=(alloc_tokens, self.embd_dim)).reshape(alloc_tokens, self.embd_dim)
            if self.embd_dim > 0
            else None
        )
        self._pos_view = np.ctypeslib.as_array(native.pos, shape=(alloc_tokens,)).reshape(alloc_tokens)
        self._n_seq_id_view = np.ctypeslib.as_array(native.n_seq_id, shape=(alloc_tokens,)).reshape(alloc_tokens)
        self._logits_view = np.ctypeslib.as_array(native.logits, shape=(alloc_tokens,)).reshape(alloc_tokens)
        self._seq_id_contiguous_view = self._detect_contiguous_seq_id_view(native)

    def _detect_contiguous_seq_id_view(self, native: NativeBatch) -> np.ndarray | None:
        """探测原生 seq_id 二维指针数组是否连续，连续时可直接用 NumPy 向量化填充。"""
        if not native.seq_id or not native.seq_id[0]:
            return None
        base_addr = ct.cast(native.seq_id[0], ct.c_void_p).value
        if not base_addr:
            return None
        stride_bytes = self.max_seq_per_token * 4
        check_count = min(self.capacity, 8)
        for index in range(1, check_count):
            addr = ct.cast(native.seq_id[index], ct.c_void_p).value
            if addr != base_addr + index * stride_bytes:
                return None
        if self.capacity > 1:
            last_addr = ct.cast(native.seq_id[self.capacity - 1], ct.c_void_p).value
            if last_addr != base_addr + (self.capacity - 1) * stride_bytes:
                return None
        return np.ctypeslib.as_array(native.seq_id[0], shape=(self.capacity, self.max_seq_per_token))

    def _fill_metadata(
        self,
        n_tokens: int,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        logits_mask: np.ndarray,
    ) -> None:
        """向量化写入位置、序列编号与输出掩码。"""
        pos_arr = np.ascontiguousarray(positions, dtype=np.int32).reshape(-1)
        expected_pos_len = n_tokens * self.pos_per_token
        if pos_arr.size != expected_pos_len:
            raise ValueError(f"positions 长度必须为 {expected_pos_len}，实际为 {pos_arr.size}。")

        seq_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).reshape(-1)
        if seq_arr.size != n_tokens:
            raise ValueError(f"seq_ids 长度必须为 {n_tokens}，实际为 {seq_arr.size}。")

        mask_arr = np.ascontiguousarray(logits_mask, dtype=np.int8).reshape(-1)
        if mask_arr.size != n_tokens:
            raise ValueError(f"logits_mask 长度必须为 {n_tokens}，实际为 {mask_arr.size}。")

        self.struct.n_tokens = n_tokens
        self._pos_view[:expected_pos_len] = pos_arr
        self._n_seq_id_view[:n_tokens] = 1
        self._logits_view[:n_tokens] = mask_arr

        if self._seq_id_contiguous_view is not None:
            self._seq_id_contiguous_view[:n_tokens, 0] = seq_arr
            return
        for index in range(n_tokens):
            self.struct.seq_id[index][0] = int(seq_arr[index])

    def fill_tokens(
        self,
        tokens: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        logits_mask: np.ndarray,
    ) -> NativeBatch:
        """将整型 token 批次写入复用缓冲。

        Args:
            tokens: 一维整型 token 数组，长度不超过 ``capacity``。
            positions: 位置数组，长度为 ``N`` 或 ``pos_per_token * N``。
            seq_ids: 长度为 ``N`` 的序列编号数组。
            logits_mask: 长度为 ``N`` 的 0/1 掩码，精确控制哪些位置计算输出。

        Returns:
            可直接传给 ``llama_decode`` 的 ``NativeBatch``。
        """
        if self._closed:
            raise RuntimeError("ReusableBatch 已经关闭。")
        if self._token_view is None:
            raise ValueError("当前 ReusableBatch 为嵌入模式，不能调用 fill_tokens。")
        tok_arr = np.ascontiguousarray(tokens, dtype=np.int32).reshape(-1)
        n_tokens = int(tok_arr.size)
        if n_tokens == 0 or n_tokens > self.capacity:
            raise ValueError(f"token 数量 {n_tokens} 超出批容量 1..{self.capacity}。")
        self._token_view[:n_tokens] = tok_arr
        self._fill_metadata(n_tokens, positions, seq_ids, logits_mask)
        return self.struct

    def fill_embeddings(
        self,
        embeddings: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        logits_mask: np.ndarray,
    ) -> NativeBatch:
        """将浮点嵌入批次写入复用缓冲。

        Args:
            embeddings: 形状为 ``[N, embd_dim]`` 的浮点嵌入数组。
            positions: 位置数组，长度为 ``N`` 或 ``pos_per_token * N``。
            seq_ids: 长度为 ``N`` 的序列编号数组。
            logits_mask: 长度为 ``N`` 的 0/1 掩码，精确控制哪些位置计算输出。

        Returns:
            可直接传给 ``llama_decode`` 的 ``NativeBatch``。
        """
        if self._closed:
            raise RuntimeError("ReusableBatch 已经关闭。")
        if self._embd_view is None:
            raise ValueError("当前 ReusableBatch 为 token 模式，不能调用 fill_embeddings。")
        emb_arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if emb_arr.ndim != 2 or emb_arr.shape[1] != self.embd_dim:
            raise ValueError(f"embeddings 形状必须为 [N, {self.embd_dim}]，实际为 {emb_arr.shape}。")
        n_tokens = int(emb_arr.shape[0])
        if n_tokens == 0 or n_tokens > self.capacity:
            raise ValueError(f"嵌入数量 {n_tokens} 超出批容量 1..{self.capacity}。")
        self._embd_view[:n_tokens] = emb_arr
        self._fill_metadata(n_tokens, positions, seq_ids, logits_mask)
        return self.struct

    def close(self) -> None:
        """释放原生批次内存，允许幂等重复调用。"""
        if self._closed:
            return
        self._closed = True
        self._token_view = None
        self._embd_view = None
        self._pos_view = None  # type: ignore[assignment]
        self._n_seq_id_view = None  # type: ignore[assignment]
        self._logits_view = None  # type: ignore[assignment]
        self._seq_id_contiguous_view = None
        self._api.llama_batch_free(self.struct)


class LlamaModel:
    """GGUF 模型句柄封装，显式绑定单一设备防止跨后端漂移。"""

    def __init__(
        self,
        path: Path,
        *,
        backend: LlamaBackendName,
        device_id: int = 0,
        n_gpu_layers: int = -1,
        use_mmap: bool = True,
        kv_overrides: Sequence[ModelKvOverride] | None = None,
        api: NativeLibrary | None = None,
    ) -> None:
        self.path = Path(path).resolve(strict=True)
        self.backend: LlamaBackendName = backend
        self.device_id = int(device_id)
        self.api = native_library() if api is None else api
        self._lock = RLock()
        self._closed = False
        self.handle = 0

        # 显式单设备列表阻止同进程其他已注册后端接管当前模型权重。
        dev_ptr = self.api.device(backend, self.device_id)
        self._device_list = (ct.c_void_p * 2)(dev_ptr, None)
        params = self.api.llama_model_default_params()
        params.devices = self._device_list
        params.n_gpu_layers = 0 if backend == "cpu" else int(n_gpu_layers)
        params.split_mode = 0
        params.main_gpu = 0
        params.use_mmap = bool(use_mmap)

        self._kv_overrides_buf = None
        if kv_overrides:
            arr_type = ModelKvOverride * (len(kv_overrides) + 1)
            buf = arr_type()
            for idx, item in enumerate(kv_overrides):
                buf[idx] = item
            self._kv_overrides_buf = buf
            params.kv_overrides = ct.cast(buf, ct.c_void_p)

        raw = self.api.llama_model_load_from_file(str(self.path).encode("utf-8"), params)
        if not raw:
            raise RuntimeError(f"llama.cpp 无法加载模型：{self.path}")
        self.handle = int(raw)

        try:
            self.n_embd = int(self.api.llama_model_n_embd(self.handle))
            self.n_embd_inp = int(self.api.llama_model_n_embd_inp(self.handle))
            self.n_embd_out = int(self.api.llama_model_n_embd_out(self.handle))
            self.n_layer = int(self.api.llama_model_n_layer(self.handle))
            self.is_recurrent = bool(self.api.llama_model_is_recurrent(self.handle))
            self.rope_type = int(self.api.llama_model_rope_type(self.handle))
            self._vocab = int(self.api.llama_model_get_vocab(self.handle))
            self.vocab_size = int(self.api.llama_vocab_n_tokens(self._vocab))
            self.eos_token = int(self.api.llama_vocab_eos(self._vocab))
            self.bos_token = int(self.api.llama_vocab_bos(self._vocab))
        except BaseException:
            self.close()
            raise

    def tokenize(self, text: str, *, add_special: bool = True, parse_special: bool = True) -> np.ndarray:
        """使用模型内置 GGUF 词表将文本编码为 token ID 数组。

        Args:
            text: 待分词 UTF-8 字符串。
            add_special: 是否添加 BOS 等特殊首尾标记。
            parse_special: 是否解析文本中的特殊控制 token。

        Returns:
            一维 ``int32`` token 数组。
        """
        if not self.handle:
            raise RuntimeError("LlamaModel 已经关闭。")
        encoded = text.encode("utf-8")
        needed = int(
            self.api.llama_tokenize(
                self._vocab, encoded, len(encoded), None, 0, bool(add_special), bool(parse_special)
            )
        )
        capacity = -needed if needed < 0 else needed
        if capacity == 0:
            return np.empty((0,), dtype=np.int32)
        out = np.empty((capacity,), dtype=np.int32)
        written = int(
            self.api.llama_tokenize(
                self._vocab,
                encoded,
                len(encoded),
                out.ctypes.data_as(ct.POINTER(ct.c_int32)),
                capacity,
                bool(add_special),
                bool(parse_special),
            )
        )
        if written < 0:
            raise RuntimeError(f"llama_tokenize 分词失败，返回码 {written}。")
        return out[:written].copy()

    def token_to_piece(self, token_id: int, *, special: bool = False) -> str:
        """将单个 token ID 还原为文本片段。"""
        if not self.handle:
            raise RuntimeError("LlamaModel 已经关闭。")
        buf = ct.create_string_buffer(64)
        written = int(self.api.llama_token_to_piece(self._vocab, int(token_id), buf, len(buf), 0, bool(special)))
        if written < 0:
            buf = ct.create_string_buffer(-written + 1)
            written = int(self.api.llama_token_to_piece(self._vocab, int(token_id), buf, len(buf), 0, bool(special)))
        return buf.raw[: max(0, written)].decode("utf-8", errors="replace")

    def create_context(self, config: LlamaContextConfig) -> LlamaContext:
        """基于当前模型创建独立的推理上下文。

        Args:
            config: 上下文长度、微批次、KV 精度与线程配置。

        Returns:
            新建的 ``LlamaContext`` 实例。
        """
        if not self.handle:
            raise RuntimeError("LlamaModel 已经关闭，无法创建上下文。")
        return LlamaContext(self, config)

    def close(self) -> None:
        """释放原生 ``llama_model*``，允许幂等重复调用；调用前须释放关联 LoRA 与上下文。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            handle = self.handle
            self.handle = 0
            if handle:
                self.api.llama_model_free(handle)


def _normalize_positions(positions: np.ndarray, total_tokens: int) -> tuple[np.ndarray, int]:
    """规整 1D 或 4D M-RoPE 位置数组，并返回每个 token 的位置维度数。"""
    pos_arr = np.ascontiguousarray(positions, dtype=np.int32).reshape(-1)
    if pos_arr.size == total_tokens:
        return pos_arr, 1
    if pos_arr.size == total_tokens * 4:
        return pos_arr, 4
    raise ValueError(f"positions 元素数必须为 {total_tokens} 或 {total_tokens * 4}，实际为 {pos_arr.size}。")


def _slice_positions(pos_arr: np.ndarray, pos_per_token: int, total_tokens: int, start: int, stop: int) -> np.ndarray:
    """对 1D 或 4D M-RoPE 平面位置执行分块切片，保持平面布局连续。"""
    if pos_per_token == 1:
        return pos_arr[start:stop]
    planes = pos_arr.reshape(pos_per_token, total_tokens)
    return np.ascontiguousarray(planes[:, start:stop]).reshape(-1)


def llama_decode_scope(model: LlamaModel) -> AbstractContextManager[None]:
    """覆盖直接调用 llama_decode 和可选的原生深度解码循环。"""
    if getattr(model, "backend", None) == "cuda":
        return cuda_graph_guard(model.device_id).may_capture()
    return nullcontext()


class LlamaContext:
    """GGUF 推理上下文：复用批、精确控制 logits 掩码、安全 KV 管理与复数 LoRA 挂载。"""

    def __init__(self, model: LlamaModel, config: LlamaContextConfig) -> None:
        if not model.handle:
            raise RuntimeError("LlamaModel 已经关闭。")
        if config.n_ctx <= 0 or config.n_batch <= 0 or config.n_ubatch <= 0 or config.n_seq_max <= 0:
            raise ValueError("n_ctx、n_batch、n_ubatch 和 n_seq_max 必须均为正整数。")

        self.model = model
        self.config = config
        self._api = model.api
        self._lock = RLock()
        self._closed = False
        self.handle = 0
        self._batches: dict[tuple[bool, int], ReusableBatch] = {}
        self._active_adapters: tuple[GgufAdapterHandle, ...] = ()
        self._active_adapters_sig: tuple[tuple[int, float], ...] = ()

        params = self._api.llama_context_default_params()
        params.n_ctx = int(config.n_ctx)
        effective_batch = min(int(config.n_batch), int(config.n_ctx))
        effective_ubatch = min(int(config.n_ubatch), effective_batch)
        params.n_batch = effective_batch
        params.n_ubatch = effective_ubatch
        params.n_seq_max = int(config.n_seq_max)
        params.embeddings = bool(config.embeddings)
        params.flash_attn_type = (
            LLAMA_FLASH_ATTN_TYPE_ENABLED if config.flash_attn else LLAMA_FLASH_ATTN_TYPE_DISABLED
        )
        params.type_k = int(config.kv_type)
        params.type_v = int(config.kv_type)
        params.pooling_type = 0
        params.attention_type = 0
        params.no_perf = True
        is_gpu = model.backend != "cpu"
        params.offload_kqv = bool(config.offload_kqv and is_gpu)
        params.op_offload = bool(config.op_offload and is_gpu)
        params.kv_unified = bool(config.kv_unified)
        if config.yarn_ext_factor is not None:
            params.yarn_ext_factor = float(config.yarn_ext_factor)

        thread_plan = resolve_cpu_thread_plan(is_gpu=is_gpu)
        params.n_threads = thread_plan.n_threads if config.n_threads is None else int(config.n_threads)
        params.n_threads_batch = (
            thread_plan.n_threads_batch if config.n_threads_batch is None else int(config.n_threads_batch)
        )

        raw = self._api.llama_init_from_model(model.handle, params)
        if not raw:
            raise RuntimeError(f"llama.cpp 无法创建上下文（n_ctx={config.n_ctx}, n_seq_max={config.n_seq_max}）。")
        self.handle = int(raw)
        self._batch_limit = int(self._api.llama_n_batch(self.handle)) or effective_batch
        self._extract_hidden = bool(config.embeddings)

    def _require_open(self) -> None:
        """卫语句校验上下文未关闭。"""
        if self._closed or not self.handle:
            raise RuntimeError("LlamaContext 已经关闭。")

    def _get_batch(self, *, embedded: bool, pos_per_token: int, required: int) -> ReusableBatch:
        """按模式与位置维度复用批次，仅在容量不足时按 2 倍策略扩容。"""
        key = (embedded, pos_per_token)
        existing = self._batches.get(key)
        if existing is not None and existing.capacity >= required:
            return existing
        prev_cap = 0
        if existing is not None:
            prev_cap = existing.capacity
            existing.close()
            del self._batches[key]
        capacity = min(self._batch_limit, max(required, 32, prev_cap * 2))
        batch = ReusableBatch(
            capacity=capacity,
            embd_dim=self.model.n_embd_inp if embedded else 0,
            max_seq_per_token=1,
            pos_per_token=pos_per_token,
            api=self._api,
        )
        self._batches[key] = batch
        return batch

    def _resolve_target_indices(
        self,
        *,
        total_tokens: int,
        branch_count: int | None,
        branch_len: int | None,
        logits_indices: tuple[int, ...] | None,
        extract_logits: bool,
        extract_embeddings: bool,
    ) -> tuple[int, ...]:
        """确定需要设置 logits=1 的精确索引，彻底避免 prefill 中间 token 浪费 lm_head 计算。"""
        if not extract_logits and not extract_embeddings:
            return ()
        if logits_indices is not None:
            resolved = tuple(int(idx) for idx in logits_indices)
            for idx in resolved:
                if idx < 0 or idx >= total_tokens:
                    raise ValueError(f"logits_indices 中的索引 {idx} 超出批次范围 0..{total_tokens - 1}。")
            return resolved
        if branch_count is not None and branch_len is not None:
            return tuple((branch + 1) * branch_len - 1 for branch in range(branch_count))
        return (total_tokens - 1,)

    def _resolve_logit_slice(self, logit_slice: tuple[int, int] | None) -> tuple[int, int]:
        """校验 logits 切片区间，避免复制冗余大词表。"""
        if logit_slice is None:
            return 0, self.model.vocab_size
        start, count = int(logit_slice[0]), int(logit_slice[1])
        if start < 0 or count < 0 or start + count > self.model.vocab_size:
            raise ValueError(f"logit_slice=({start}, {count}) 超出词表大小 {self.model.vocab_size}。")
        return start, count

    def _run_chunked_decode(
        self,
        *,
        embedded: bool,
        payload: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        branch_count: int | None,
        branch_len: int | None,
        logits_indices: tuple[int, ...] | None,
        extract_logits: bool,
        extract_embeddings: bool,
        logit_slice: tuple[int, int] | None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """按 n_batch 分块提交解码，并在每个块完成后立即提取命中该块的精确输出行。"""
        total_tokens = int(payload.shape[0])
        pos_arr, pos_per_token = _normalize_positions(positions, total_tokens)
        seq_arr = np.ascontiguousarray(seq_ids, dtype=np.int32).reshape(-1)
        if seq_arr.size != total_tokens:
            raise ValueError(f"seq_ids 长度必须为 {total_tokens}，实际为 {seq_arr.size}。")
        if np.any(seq_arr < 0) or np.any(seq_arr >= self.config.n_seq_max):
            raise ValueError(f"seq_ids 超出上下文 n_seq_max={self.config.n_seq_max} 范围。")

        target_indices = self._resolve_target_indices(
            total_tokens=total_tokens,
            branch_count=branch_count,
            branch_len=branch_len,
            logits_indices=logits_indices,
            extract_logits=extract_logits,
            extract_embeddings=extract_embeddings,
        )
        logit_start, logit_count = self._resolve_logit_slice(logit_slice)

        with self._lock:
            self._require_open()
            collected_logits: dict[int, np.ndarray] = {}
            collected_embds: dict[int, np.ndarray] = {}
            target_set = set(target_indices)

            for start in range(0, total_tokens, self._batch_limit):
                stop = min(total_tokens, start + self._batch_limit)
                chunk_len = stop - start
                chunk_targets = [idx for idx in target_set if start <= idx < stop]

                # 对于 vocab_size == 1 的离线拆头/纯隐态模型（如 Breeze/Qwen3 split_heads、MOSS GGUF），
                # 保持 embeddings 模式常开并全置 logits_mask=1，避免逐帧切换 llama_set_embeddings
                # 破坏 CUDA Graph，同时消除 b8683 对未标记 token 的重复 overriding 告警。
                keep_steady_emb = bool(self.config.embeddings and self.model.vocab_size == 1)
                if keep_steady_emb:
                    logits_mask = np.ones(chunk_len, dtype=np.int8)
                    need_emb = True
                else:
                    logits_mask = np.zeros(chunk_len, dtype=np.int8)
                    for idx in chunk_targets:
                        logits_mask[idx - start] = 1
                    need_emb = bool(extract_embeddings and chunk_targets)

                if need_emb != self._extract_hidden:
                    self._api.llama_set_embeddings(self.handle, need_emb)
                    self._extract_hidden = need_emb

                batch = self._get_batch(embedded=embedded, pos_per_token=pos_per_token, required=chunk_len)
                chunk_pos = _slice_positions(pos_arr, pos_per_token, total_tokens, start, stop)
                chunk_seq = seq_arr[start:stop]
                if embedded:
                    native = batch.fill_embeddings(payload[start:stop], chunk_pos, chunk_seq, logits_mask)
                else:
                    native = batch.fill_tokens(payload[start:stop], chunk_pos, chunk_seq, logits_mask)

                with llama_decode_scope(self.model):
                    status = int(self._api.llama_decode(self.handle, native))
                if status != 0:
                    raise RuntimeError(f"llama_decode 解码失败，返回状态码 {status}。")

                for idx in chunk_targets:
                    local_idx = idx - start
                    if extract_logits:
                        ptr = self._api.llama_get_logits_ith(self.handle, local_idx)
                        if not ptr:
                            raise RuntimeError(f"llama_get_logits_ith({local_idx}) 返回空指针。")
                        row = np.ctypeslib.as_array(ptr, shape=(self.model.vocab_size,))
                        collected_logits[idx] = row[logit_start : logit_start + logit_count].copy()
                    if extract_embeddings:
                        eptr = self._api.llama_get_embeddings_ith(self.handle, local_idx)
                        if not eptr:
                            raise RuntimeError(f"llama_get_embeddings_ith({local_idx}) 返回空指针。")
                        erow = np.ctypeslib.as_array(eptr, shape=(self.model.n_embd_out,))
                        collected_embds[idx] = erow.copy()

            logits_out = (
                np.stack([collected_logits[idx] for idx in target_indices], axis=0)
                if extract_logits and target_indices
                else None
            )
            embds_out = (
                np.stack([collected_embds[idx] for idx in target_indices], axis=0)
                if extract_embeddings and target_indices
                else None
            )
            return logits_out, embds_out

    def decode_embeddings(
        self,
        embeddings: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        *,
        logits_indices: tuple[int, ...] | None = None,
        extract_logits: bool = True,
        extract_embeddings: bool = False,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """以浮点嵌入形式推进解码并返回指定位置的 logits 与隐藏状态。

        Args:
            embeddings: 形状为 ``[N, D]`` 或 ``[B, L, D]`` 的嵌入数组。
            positions: 一维位置 ``[N]``、二维 ``[B, L]`` 或 4D M-RoPE ``[4*N]``。
            seq_ids: 序列编号 ``[N]``，或在 3D 输入时支持 ``[B]`` 自动按分支展开。
            logits_indices: 显式指定需计算输出的全局索引；缺省取最后位置（3D 取每分支末尾）。
            extract_logits: 是否提取词表分数。
            extract_embeddings: 是否提取最终归一化隐藏状态。
            logit_slice: 可选 ``(start, count)`` 切片区间，切片后再复制以减少拷贝。

        Returns:
            ``(logits, embeddings)`` 元组，未请求项为 None。
        """
        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        branch_count: int | None = None
        branch_len: int | None = None
        seq_arr = np.asarray(seq_ids, dtype=np.int32)
        if arr.ndim == 3:
            branch_count, branch_len, dim = arr.shape
            if branch_count == 0 or branch_len == 0:
                raise ValueError("embeddings 批次与长度维度不能为空。")
            flat = arr.reshape(branch_count * branch_len, dim)
            if seq_arr.ndim == 1 and seq_arr.size == branch_count:
                seq_arr = np.repeat(seq_arr, branch_len)
        elif arr.ndim == 2:
            if arr.shape[0] == 0:
                raise ValueError("embeddings 长度不能为空。")
            flat = arr
        else:
            raise ValueError(f"embeddings 必须为 2D 或 3D 数组，实际维度为 {arr.ndim}。")

        if flat.shape[1] != self.model.n_embd_inp:
            raise ValueError(f"嵌入维度必须为 {self.model.n_embd_inp}，实际为 {flat.shape[1]}。")

        return self._run_chunked_decode(
            embedded=True,
            payload=flat,
            positions=positions,
            seq_ids=seq_arr,
            branch_count=branch_count,
            branch_len=branch_len,
            logits_indices=logits_indices,
            extract_logits=extract_logits,
            extract_embeddings=extract_embeddings,
            logit_slice=logit_slice,
        )

    def decode_tokens(
        self,
        tokens: np.ndarray,
        positions: np.ndarray,
        seq_ids: np.ndarray,
        *,
        logits_indices: tuple[int, ...] | None = None,
        extract_logits: bool = True,
        extract_embeddings: bool = False,
        logit_slice: tuple[int, int] | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        """以整型 token 形式推进解码并返回指定位置的 logits 与隐藏状态。

        Args:
            tokens: 形状为 ``[N]`` 或 ``[B, L]`` 的整型 token 数组。
            positions: 位置数组 ``[N]`` 或 ``[B, L]``。
            seq_ids: 序列编号 ``[N]``，或在 2D 输入时支持 ``[B]`` 自动按分支展开。
            logits_indices: 显式指定需计算输出的全局索引；缺省取最后位置（2D 取每分支末尾）。
            extract_logits: 是否提取词表分数。
            extract_embeddings: 是否提取最终归一化隐藏状态。
            logit_slice: 可选 ``(start, count)`` 切片区间。

        Returns:
            ``(logits, embeddings)`` 元组，未请求项为 None。
        """
        raw_arr = np.asarray(tokens)
        if raw_arr.dtype.kind not in "iu":
            raise ValueError("tokens 必须为整数数组。")
        arr = np.ascontiguousarray(raw_arr, dtype=np.int32)
        branch_count: int | None = None
        branch_len: int | None = None
        seq_arr = np.asarray(seq_ids, dtype=np.int32)
        if arr.ndim == 2:
            branch_count, branch_len = arr.shape
            if branch_count == 0 or branch_len == 0:
                raise ValueError("tokens 批次与长度维度不能为空。")
            flat = arr.reshape(branch_count * branch_len)
            if seq_arr.ndim == 1 and seq_arr.size == branch_count:
                seq_arr = np.repeat(seq_arr, branch_len)
        elif arr.ndim == 1:
            if arr.size == 0:
                raise ValueError("tokens 不能为空。")
            flat = arr
        else:
            raise ValueError(f"tokens 必须为 1D 或 2D 数组，实际维度为 {arr.ndim}。")

        if np.any(flat < 0) or np.any(flat >= self.model.vocab_size):
            raise ValueError(f"token ID 超出词表范围 0..{self.model.vocab_size - 1}。")

        return self._run_chunked_decode(
            embedded=False,
            payload=flat,
            positions=positions,
            seq_ids=seq_arr,
            branch_count=branch_count,
            branch_len=branch_len,
            logits_indices=logits_indices,
            extract_logits=extract_logits,
            extract_embeddings=extract_embeddings,
            logit_slice=logit_slice,
        )

    def clear_memory(self, *, clear_data: bool | None = None) -> None:
        """清空上下文 KV 缓存；纯 Attention 模型默认仅重置元数据（零显存 memset 开销）。

        Args:
            clear_data: 显式指定是否清零底层显存数据；为 None 时按 ``model.is_recurrent`` 自动选择。
        """
        with self._lock:
            self._require_open()
            data_flag = bool(self.model.is_recurrent) if clear_data is None else bool(clear_data)
            memory = self._api.llama_get_memory(self.handle)
            self._api.llama_memory_clear(memory, data_flag)

    def seq_rm(self, seq_id: int, p0: int, p1: int = -1) -> None:
        """删除指定序列在半开位置区间 ``[p0, p1)`` 内的 KV 缓存。

        Args:
            seq_id: 序列编号。
            p0: 起始绝对位置（含）；-1 表示不限起点。
            p1: 结束绝对位置（不含）；-1 表示删至末尾。
        """
        if isinstance(seq_id, bool) or not isinstance(seq_id, (int, np.integer)) or not 0 <= int(seq_id) < self.config.n_seq_max:
            raise ValueError(f"seq_id 超出范围 0..{self.config.n_seq_max - 1}。")
        if isinstance(p0, bool) or not isinstance(p0, (int, np.integer)):
            raise ValueError("p0 必须为整数。")
        if isinstance(p1, bool) or not isinstance(p1, (int, np.integer)):
            raise ValueError("p1 必须为整数。")
        if int(p0) < -1 or int(p1) < -1 or (int(p1) != -1 and int(p0) > int(p1)):
            raise ValueError(f"非法位置区间 [{p0}, {p1})。")
        with self._lock:
            self._require_open()
            memory = self._api.llama_get_memory(self.handle)
            ok = self._api.llama_memory_seq_rm(memory, int(seq_id), int(p0), int(p1))
            if not ok:
                raise RuntimeError(f"llama_memory_seq_rm 失败：seq={seq_id}, 区间=[{p0}, {p1})。")

    def seq_cp(self, src_seq_id: int, dst_seq_id: int, p0: int = -1, p1: int = -1) -> None:
        """将源序列在 ``[p0, p1)`` 内的 KV 元数据零拷贝扇出到目标序列（用于 CFG 分支共享前缀）。"""
        with self._lock:
            self._require_open()
            memory = self._api.llama_get_memory(self.handle)
            self._api.llama_memory_seq_cp(memory, int(src_seq_id), int(dst_seq_id), int(p0), int(p1))

    def seq_keep(self, seq_id: int) -> None:
        """仅保留指定序列缓存并移除其他全部序列。"""
        with self._lock:
            self._require_open()
            memory = self._api.llama_get_memory(self.handle)
            self._api.llama_memory_seq_keep(memory, int(seq_id))

    def seq_pos_max(self, seq_id: int) -> int:
        """查询指定序列当前缓存中的最大位置，空序列返回 -1。"""
        with self._lock:
            self._require_open()
            memory = self._api.llama_get_memory(self.handle)
            return int(self._api.llama_memory_seq_pos_max(memory, int(seq_id)))

    def export_seq_state(self, seq_id: int) -> bytearray:
        """将单条序列的 KV 状态零多余拷贝导出到单个 ``bytearray``。

        Args:
            seq_id: 源序列编号。

        Returns:
            包含完整序列状态的 ``bytearray``。
        """
        with self._lock:
            self._require_open()
            size = int(self._api.llama_state_seq_get_size(self.handle, int(seq_id)))
            if size <= 0:
                return bytearray()
            buf = bytearray(size)
            c_view = (ct.c_ubyte * size).from_buffer(buf)
            written = int(
                self._api.llama_state_seq_get_data(self.handle, ct.cast(c_view, ct.c_void_p), size, int(seq_id))
            )
            if written <= 0:
                raise RuntimeError(f"llama_state_seq_get_data 导出序列 {seq_id} 状态失败。")
            if written < size:
                del buf[written:]
            return buf

    def import_seq_state(self, seq_id: int, data: bytes | bytearray | memoryview) -> int:
        """将导出的序列状态快照直接恢复到目标序列。

        Args:
            seq_id: 目标序列编号。
            data: ``export_seq_state`` 生成的状态字节缓冲。

        Returns:
            原生库实际恢复的字节数。
        """
        view = memoryview(data)
        size = int(view.nbytes)
        with self._lock:
            self._require_open()
            if size == 0:
                self.seq_rm(seq_id, -1, -1)
                return 0
            if not view.readonly and view.c_contiguous:
                c_buf = (ct.c_ubyte * size).from_buffer(view)
                ptr = ct.cast(c_buf, ct.c_void_p)
            else:
                raw_bytes = bytes(view)
                ptr = ct.cast(ct.c_char_p(raw_bytes), ct.c_void_p)
            restored = int(self._api.llama_state_seq_set_data(self.handle, ptr, size, int(seq_id)))
            if restored == 0:
                # 快照损坏或与当前上下文规格不兼容时返回 0，交由上层 PrefixKVCache 驱逐并回退重算。
                return 0
            if restored != size:
                raise RuntimeError(f"llama_state_seq_set_data 恢复字节不匹配：实际 {restored}，预期 {size}。")
            return restored

    def set_adapters(self, adapters: Sequence[tuple[GgufAdapterHandle, float]]) -> None:
        """幂等调用复数 ``llama_set_adapters_lora`` 挂载/热切换多 LoRA 适配器。

        Args:
            adapters: ``(GgufAdapterHandle, scale)`` 序列；空序列表示卸载全部 LoRA。
        """
        handles: list[GgufAdapterHandle] = []
        sig_items: list[tuple[int, float]] = []
        for adapter, scale in adapters:
            if not adapter.handle:
                raise RuntimeError(f"GGUF LoRA 适配器 {adapter.key} 已经关闭。")
            handles.append(adapter)
            sig_items.append((adapter.handle, float(scale)))
        signature = tuple(sig_items)

        with self._lock:
            self._require_open()
            # 激活组合完全一致时直接跳过，避免触发 llama.cpp 内部计算图重建与 CUDA Graph 重捕。
            if signature == self._active_adapters_sig:
                return
            count = len(handles)
            if count == 0:
                status = int(self._api.llama_set_adapters_lora(self.handle, None, 0, None))
            else:
                ptr_arr = (ct.c_void_p * count)(*(item.handle for item in handles))
                scale_arr = (ct.c_float * count)(*(scale for _, scale in sig_items))
                status = int(self._api.llama_set_adapters_lora(self.handle, ptr_arr, count, scale_arr))
            if status != 0:
                raise RuntimeError(f"llama_set_adapters_lora 设置失败，状态码 {status}。")
            self._active_adapters = tuple(handles)
            self._active_adapters_sig = signature

    def clear_adapters(self) -> None:
        """卸载上下文当前挂载的全部 LoRA 适配器。"""
        self.set_adapters(())

    def synchronize(self) -> None:
        """等待当前上下文所有异步计算完成。"""
        with self._lock:
            self._require_open()
            self._api.llama_synchronize(self.handle)

    def set_threads(self, n_threads: int, n_threads_batch: int) -> None:
        """动态更新上下文的单步与批处理 CPU 线程数。"""
        with self._lock:
            self._require_open()
            self._api.llama_set_n_threads(self.handle, int(n_threads), int(n_threads_batch))

    def close(self) -> None:
        """按适配器、批次、上下文的顺序安全释放原生资源，允许幂等重复调用。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.handle and self._active_adapters_sig:
                try:
                    self._api.llama_set_adapters_lora(self.handle, None, 0, None)
                except Exception:
                    pass
            self._active_adapters = ()
            self._active_adapters_sig = ()
            for batch in self._batches.values():
                batch.close()
            self._batches.clear()
            handle = self.handle
            self.handle = 0
            if handle:
                self._api.llama_free(handle)


class LlamaSampler:
    """基于 llama.cpp 原生采样器链的 C 端低开销采样器，避免大词表 logits 回传 Python。"""

    def __init__(
        self,
        *,
        temperature: float = 0.9,
        top_k: int = 50,
        top_p: float = 1.0,
        min_p: float = 0.0,
        repeat_penalty: float = 1.0,
        freq_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        penalty_last_n: int = 64,
        logit_bias: dict[int, float] | None = None,
        vocab_size: int = 0,
        seed: int | None = None,
        greedy: bool = False,
        api: NativeLibrary | None = None,
    ) -> None:
        self._api = native_library() if api is None else api
        self._closed = False
        chain_params = self._api.llama_sampler_chain_default_params()
        chain_params.no_perf = True
        raw = self._api.llama_sampler_chain_init(chain_params)
        if not raw:
            raise RuntimeError("llama_sampler_chain_init 初始化失败。")
        self.handle = int(raw)

        try:
            if logit_bias:
                if vocab_size <= 0:
                    raise ValueError("配置 logit_bias 时必须提供正数 vocab_size。")
                items = list(logit_bias.items())
                bias_arr = (LogitBias * len(items))(*(LogitBias(int(tok), float(val)) for tok, val in items))
                self._api.llama_sampler_chain_add(
                    self.handle, self._api.llama_sampler_init_logit_bias(int(vocab_size), len(items), bias_arr)
                )
            if repeat_penalty != 1.0 or freq_penalty != 0.0 or presence_penalty != 0.0:
                self._api.llama_sampler_chain_add(
                    self.handle,
                    self._api.llama_sampler_init_penalties(
                        int(penalty_last_n), float(repeat_penalty), float(freq_penalty), float(presence_penalty)
                    ),
                )
            if greedy or temperature <= 0.0:
                self._api.llama_sampler_chain_add(self.handle, self._api.llama_sampler_init_greedy())
            else:
                if top_k > 0:
                    self._api.llama_sampler_chain_add(self.handle, self._api.llama_sampler_init_top_k(int(top_k)))
                if top_p < 1.0:
                    self._api.llama_sampler_chain_add(self.handle, self._api.llama_sampler_init_top_p(float(top_p), 1))
                if min_p > 0.0:
                    self._api.llama_sampler_chain_add(self.handle, self._api.llama_sampler_init_min_p(float(min_p), 1))
                self._api.llama_sampler_chain_add(self.handle, self._api.llama_sampler_init_temp(float(temperature)))
                resolved_seed = 0xFFFFFFFF if seed is None else (int(seed) & 0xFFFFFFFF)
                self._api.llama_sampler_chain_add(self.handle, self._api.llama_sampler_init_dist(resolved_seed))
        except BaseException:
            self.close()
            raise

    def sample(self, context: LlamaContext, idx: int = -1) -> int:
        """直接在原生层对上下文第 ``idx`` 位置的 logits 执行采样并自动记录历史。"""
        if self._closed or not self.handle:
            raise RuntimeError("LlamaSampler 已经关闭。")
        if not context.handle:
            raise RuntimeError("LlamaContext 已经关闭。")
        return int(self._api.llama_sampler_sample(self.handle, context.handle, int(idx)))

    def accept(self, token_id: int) -> None:
        """向采样器历史手动提交已选 token（用于外部采样或提示预填充）。"""
        if self._closed or not self.handle:
            raise RuntimeError("LlamaSampler 已经关闭。")
        self._api.llama_sampler_accept(self.handle, int(token_id))

    def reset(self) -> None:
        """重置采样器内部惩罚滑窗与随机状态。"""
        if self._closed or not self.handle:
            raise RuntimeError("LlamaSampler 已经关闭。")
        self._api.llama_sampler_reset(self.handle)

    def close(self) -> None:
        """释放原生采样器链，允许幂等重复调用。"""
        if self._closed:
            return
        self._closed = True
        handle = self.handle
        self.handle = 0
        if handle:
            self._api.llama_sampler_free(handle)


__all__ = [
    "LlamaContext",
    "LlamaContextConfig",
    "LlamaModel",
    "LlamaSampler",
    "ReusableBatch",
]
