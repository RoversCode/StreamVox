"""提供 MOSS-TTS-Nano 最大效果主路径：starcoder2 GGUF（Global 12L + Local 1L）+ 外置拆头 + PrefixKVCache + 动态 LoRA。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any, Iterator, Sequence

import numpy as np

from ...assets.safetensors_io import load_safetensors
from ...backends.core_native import NativeCoreBridge, bind_native_core_for_model, load_native_core
from ...backends.device import (
    ExecutionTarget,
    LlamaBackendResolution,
    PrecisionPolicy,
    packaged_llama_gpu_backends,
    select_llama_backend,
)
from ...backends.llama.lora import AdapterKey, GgufAdapterPool
from ...backends.llama.native import GGML_TYPE_F16, GGML_TYPE_F32, native_library
from ...backends.llama.runtime import LlamaContextConfig, LlamaModel
from ...pipeline.scheduler import CancellationToken
from ...pipeline.telemetry import StreamTelemetry
from ...stages.autoregressive import AutoregressiveStage, PositionLayout
from ...stages.base import MountedAdapter
from ...stages.depth_predictor import DepthLoopSpec, DepthPredictorStage, SplitHeadProjector
from ...stages.gpu_ops import GpuLinearOps
from ...stages.sampler import SamplingParams, UnifiedSampler
from .common import (
    MossCpuThreadPartition,
    MossGgufAssets,
    MossOnnxBundle,
    resolve_llama_bin_dir,
    select_stage_adapters,
)
from .prompt_builder import MossPromptRequest
from .spec import MossTTSNanoConfig


@dataclass(slots=True)
class MossGenerationOptions:
    """单次 MOSS 帧生成请求的采样与长度控制参数。"""

    max_new_frames: int
    do_sample: bool
    text_temperature: float
    audio_temperature: float
    audio_top_p: float
    audio_top_k: int
    audio_repetition_penalty: float
    seed: int | None = None
    end_guard: bool = False


class MossGgufRunner:
    """基于统一 ``llama.cpp`` b8683 ``starcoder2`` 底座的 MOSS-TTS-Nano 主执行器。

    架构亮点：
    1. Global(12L ``starcoder2``, ``vocab_size=1``) 运行在 ``AutoregressiveStage`` 上，
       天然接入 ``PrefixKVCache``（复用 ~152 token ``voice_clone`` 前缀与 69 token 模板前缀）
       及 ``llama_set_adapters_lora`` 动态 LoRA；
    2. Local(1L ``starcoder2``, ``vocab_size=1``) 运行在 ``DepthPredictorStage`` 上，
       彻底废除 4,949 节点展开 ONNX 图；第 0 步仅对 ``[audio_assistant_slot, audio_end]`` 两行
       切片投影（较完整 16,384 词表头缩小 8,192 倍且 100% 比特等价），触发结束符即刻早停跳过
       全部 16 路音频码本步；
    3. 16 路音频码本使用外置 ``SplitHeadProjector`` + ``UnifiedSampler`` + O(1) 增量 ``seen_sets``，
       并同步支持 ``global_lm`` 与 ``local_lm`` 双阶段 GGUF LoRA 热切换。

    Args:
        model_name: 注册模型标识，用于前缀缓存键与日志。
        bundle: MOSS 清单与元数据包。
        gguf_assets: 已解析的 ``global.gguf`` / ``local.gguf`` / Safetensors 四件套。
        config: MOSS 运行配置。
        llama_target: 执行计划中的 ``llama`` 设备目标。
        precision: 运行期精度门禁策略。
        thread_partition: 按 P 核分区后的 CPU 线程方案。
        n_ctx: 可选覆盖的 Global 上下文容量。
        llama_bin_dir: 可选显式 ``llama.cpp`` 原生库目录（兼容独立 worktree）。
        global_model: 可选外部注入的 Global ``LlamaModel``（供单元测试隔离）。
        local_model: 可选外部注入的 Local ``LlamaModel``（供单元测试隔离）。
        llama_resolution: 可选外部注入的后端解析结果（供单元测试隔离）。
    """

    def __init__(
        self,
        *,
        model_name: str,
        bundle: MossOnnxBundle,
        gguf_assets: MossGgufAssets,
        config: MossTTSNanoConfig,
        llama_target: ExecutionTarget,
        precision: PrecisionPolicy,
        thread_partition: MossCpuThreadPartition,
        n_ctx: int | None = None,
        llama_bin_dir: Path | None = None,
        global_model: Any | None = None,
        local_model: Any | None = None,
        llama_resolution: LlamaBackendResolution | None = None,
    ) -> None:
        self.model_name = model_name
        self.bundle = bundle
        self.gguf_assets = gguf_assets
        self.config = config
        self.precision = precision

        tts_cfg = bundle.manifest["tts_config"]
        self._n_vq = int(tts_cfg["n_vq"])
        self._audio_pad_token_id = int(tts_cfg["audio_pad_token_id"])
        self._audio_assistant_slot_token_id = int(tts_cfg["audio_assistant_slot_token_id"])
        self._audio_end_token_id = int(tts_cfg["audio_end_token_id"])
        self._native_core: NativeCoreBridge | None = None
        self._sampler = UnifiedSampler(seed=1234)
        self._closed = False

        self._global_model: Any | None = None
        self._local_model: Any | None = None
        self._global_adapter_pool: GgufAdapterPool | None = None
        self._local_adapter_pool: GgufAdapterPool | None = None
        self._global_stage: AutoregressiveStage | None = None
        self._local_stage: DepthPredictorStage | None = None
        self._gpu_ops: GpuLinearOps | None = None

        self._text_embedding: np.ndarray | None = None
        self._audio_embeddings: tuple[np.ndarray, ...] = ()
        self._assistant_slot_emb: np.ndarray | None = None
        self._known_keys: dict[str, set[AdapterKey]] = {"global_lm": set(), "local_lm": set()}
        self._active_mounts: tuple[MountedAdapter, ...] = ()

        try:
            bin_dir = resolve_llama_bin_dir(llama_bin_dir)
            if llama_resolution is not None:
                self.llama_resolution = llama_resolution
            else:
                packaged = packaged_llama_gpu_backends(bin_dir) if bin_dir is not None else None
                self.llama_resolution = select_llama_backend(
                    target=llama_target,
                    model_label=model_name,
                    strict_explicit=True,
                    packaged_backends=packaged,
                )

            backend = self.llama_resolution.backend
            device_id = 0 if self.llama_resolution.gpu_index is None else int(self.llama_resolution.gpu_index)
            self._backend = backend
            self._device_id = device_id

            if global_model is not None and local_model is not None:
                self._global_model = global_model
                self._local_model = local_model
            else:
                api = native_library(bin_dir) if bin_dir is not None else native_library()
                self._global_model = LlamaModel(
                    gguf_assets.global_gguf,
                    backend=backend,
                    device_id=device_id,
                    api=api,
                )
                self._local_model = LlamaModel(
                    gguf_assets.local_gguf,
                    backend=backend,
                    device_id=device_id,
                    api=api,
                )

            self._global_adapter_pool = GgufAdapterPool(self._global_model)
            self._local_adapter_pool = GgufAdapterPool(self._local_model)

            # 自动探测并幂等绑定可选 streamvox_core；缺失时为 None，零开销回退现有纯 Python/cuBLAS 路径。
            self._native_core = bind_native_core_for_model(load_native_core(), self._local_model)
            self._sampler = UnifiedSampler(seed=1234, native_core=self._native_core)

            kv_type = GGML_TYPE_F32 if precision == PrecisionPolicy.STRICT_FP32 else GGML_TYPE_F16
            use_flash_attn = precision != PrecisionPolicy.STRICT_FP32
            resolved_n_ctx = max(512, int(n_ctx if n_ctx is not None else config.default_n_ctx))
            local_n_ctx = max(32, int(config.local_n_ctx))

            global_ctx_cfg = LlamaContextConfig(
                n_ctx=resolved_n_ctx,
                n_batch=min(512, resolved_n_ctx),
                n_ubatch=min(512, resolved_n_ctx),
                n_seq_max=1,
                embeddings=True,
                flash_attn=use_flash_attn,
                kv_type=kv_type,
                n_threads=thread_partition.llm_threads,
                n_threads_batch=thread_partition.llm_batch_threads,
            )
            local_ctx_cfg = LlamaContextConfig(
                n_ctx=local_n_ctx,
                n_batch=local_n_ctx,
                n_ubatch=local_n_ctx,
                n_seq_max=1,
                embeddings=True,
                flash_attn=use_flash_attn,
                kv_type=kv_type,
                n_threads=thread_partition.llm_threads,
                n_threads_batch=thread_partition.llm_batch_threads,
            )

            self._gpu_ops = GpuLinearOps(
                backend="cuda" if backend == "cuda" else "cpu",
                device_id=device_id,
                use_tf32=False,
            )
            split_heads = self._load_external_embeddings_and_heads(gguf_assets.embeddings_path)

            self._global_stage = AutoregressiveStage(
                stage_id="global_lm",
                model_id=model_name,
                model=self._global_model,
                context_config=global_ctx_cfg,
                position_layout=PositionLayout.STANDARD_1D,
                adapter_pool=self._global_adapter_pool,
            )
            self._local_stage = DepthPredictorStage(
                stage_id="local_lm",
                model=self._local_model,
                context_config=local_ctx_cfg,
                loop_spec=DepthLoopSpec(
                    num_codebooks=self._n_vq,
                    prefill_tokens=1,
                    use_external_split_heads=True,
                ),
                adapter_pool=self._local_adapter_pool,
                split_heads=split_heads,
                native_core=self._native_core,
            )
            self._pos0_arr = np.asarray([0], dtype=np.int32)
            self._seq0_arr = np.asarray([0], dtype=np.int32)
            self._local_pos_arrs = tuple(np.asarray([idx], dtype=np.int32) for idx in range(self._n_vq + 1))
        except BaseException:
            self.close()
            raise

    @property
    def llama_backend(self) -> str:
        """返回当前解析后的 ``llama.cpp`` 后端名称。"""
        return self._backend

    @property
    def llama_device_id(self) -> int | None:
        """返回当前 ``llama.cpp`` GPU 索引（CPU 时返回 None）。"""
        return self.llama_resolution.gpu_index

    @property
    def active_adapter_ids(self) -> tuple[str, ...]:
        """返回当前已挂载的 LoRA 适配器标识元组。"""
        return tuple(mount.adapter_id for mount in self._active_mounts)

    @property
    def native_core(self) -> NativeCoreBridge | None:
        """返回可选探测并绑定的 ``NativeCoreBridge``，未启用时返回 None。"""
        return self._native_core

    def _load_external_embeddings_and_heads(self, safetensors_path: Path) -> SplitHeadProjector:
        """零拷贝映射外置嵌入表与 17 路输出头，并将控制位头裁剪为 2 行精确投影。"""
        assert self._gpu_ops is not None
        tensors, _meta = load_safetensors(safetensors_path, mmap=True)
        if "text_embedding" not in tensors or "text_lm_head" not in tensors:
            raise KeyError(f"Safetensors 缺少 text_embedding 或 text_lm_head：{safetensors_path}")

        self._text_embedding = tensors["text_embedding"]
        # 16 路音频嵌入表总计仅 ~48 MB，转为连续 float32 可在单帧热循环中实现微秒级查表。
        self._audio_embeddings = tuple(
            np.ascontiguousarray(tensors[f"audio_embeddings.{q}"], dtype=np.float32)
            for q in range(self._n_vq)
        )
        self._assistant_slot_emb = np.ascontiguousarray(
            self._text_embedding[self._audio_assistant_slot_token_id],
            dtype=np.float32,
        ).reshape(1, -1)

        # MOSS 文本控制位仅在 [audio_assistant_slot_token_id, audio_end_token_id] 二选一，
        # 仅切出这 2 行投影与全 16,384 词表头完全比特等价，每帧立省 50 MB 权重带宽。
        text_head = tensors["text_lm_head"]
        control_rows = np.ascontiguousarray(
            np.stack(
                (
                    np.asarray(text_head[self._audio_assistant_slot_token_id], dtype=np.float32),
                    np.asarray(text_head[self._audio_end_token_id], dtype=np.float32),
                ),
                axis=0,
            ),
            dtype=np.float32,
        )
        self._gpu_ops.register_linear("moss_text_control_head", control_rows)

        audio_heads = [
            np.ascontiguousarray(tensors[f"audio_lm_heads.{q}"], dtype=np.float32)
            for q in range(self._n_vq)
        ]
        return SplitHeadProjector(
            audio_heads,
            gpu_ops=None if self._native_core is not None else self._gpu_ops,
            op_prefix="moss_audio_head",
            native_core=self._native_core,
        )

    def _embed_rows(self, rows: np.ndarray) -> np.ndarray:
        """将 ``[L, n_vq + 1]`` 整型行矩阵合成为 ``[L, hidden]`` 连续 ``float32`` 嵌入。"""
        assert self._text_embedding is not None
        emb = np.array(self._text_embedding[rows[:, 0]], dtype=np.float32, copy=True)
        for q in range(self._n_vq):
            col = rows[:, q + 1]
            valid = col != self._audio_pad_token_id
            if np.any(valid):
                emb[valid] += self._audio_embeddings[q][col[valid]]
        return np.ascontiguousarray(emb, dtype=np.float32)

    def _embed_single_audio_frame(self, frame: np.ndarray) -> np.ndarray:
        """将单帧生成出的 ``[n_vq]`` 音频码本快速求和为下一步 Global 输入嵌入 ``[1, hidden]``。"""
        assert self._assistant_slot_emb is not None
        emb = self._assistant_slot_emb.copy()
        for q in range(self._n_vq):
            emb[0] += self._audio_embeddings[q][int(frame[q])]
        return emb

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 ``global_lm`` 与 ``local_lm`` 阶段的 GGUF LoRA，底座权重零重载。

        Args:
            mounts: 待生效的适配器挂载序列。

        Raises:
            ValueError: 某阶段传入非零 LoRA 但全部格式均非 ``gguf_lora`` 时抛出。
        """
        self._ensure_open()
        assert self._global_stage is not None and self._local_stage is not None
        gguf_mounts = select_stage_adapters(
            mounts,
            supported_stages={"global_lm", "local_lm"},
            supported_formats={"gguf_lora"},
            runner_label="MOSS GGUF 执行器",
        )
        for mount in gguf_mounts:
            self._known_keys[mount.stage_id].add(
                AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            )
        self._global_stage.mount_adapters(gguf_mounts)
        self._local_stage.mount_adapters(gguf_mounts)
        self._active_mounts = gguf_mounts

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """提前将指定 GGUF LoRA 载入对应阶段的 LRU 句柄池，消除首次热切抖动。

        Args:
            mounts: 需要预热的适配器挂载序列。
        """
        self._ensure_open()
        assert self._global_adapter_pool is not None and self._local_adapter_pool is not None
        pool_map = {
            "global_lm": self._global_adapter_pool,
            "local_lm": self._local_adapter_pool,
        }
        for mount in mounts:
            if mount.format != "gguf_lora" or mount.stage_id not in pool_map:
                continue
            key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
            pool_map[mount.stage_id].get_or_load(key, mount.path)
            self._known_keys[mount.stage_id].add(key)

    def evict_adapter(self, voice_id: str) -> None:
        """从 ``global_lm`` / ``local_lm`` 适配器池驱逐指定音色的全部 LoRA 句柄。

        Args:
            voice_id: 待驱逐的音色标识。
        """
        self._ensure_open()
        assert self._global_adapter_pool is not None and self._local_adapter_pool is not None
        prefix = f"{voice_id}:"
        if any(m.adapter_id == voice_id or m.adapter_id.startswith(prefix) for m in self._active_mounts):
            remaining = tuple(
                m for m in self._active_mounts if not (m.adapter_id == voice_id or m.adapter_id.startswith(prefix))
            )
            self.mount_adapters(remaining)

        pool_map = {
            "global_lm": self._global_adapter_pool,
            "local_lm": self._local_adapter_pool,
        }
        for stage_id, pool in pool_map.items():
            stale = [
                key
                for key in self._known_keys[stage_id]
                if key.adapter_id == voice_id or key.adapter_id.startswith(prefix)
            ]
            for key in stale:
                pool.evict(key)
                self._known_keys[stage_id].discard(key)

    def _sample_local_frame(
        self,
        global_hidden: np.ndarray,
        *,
        text_params: SamplingParams,
        audio_params: SamplingParams,
        seen_sets: list[set[int]],
    ) -> np.ndarray | None:
        """运行 1 层 Local Transformer（1 控制步 + 16 音频码本步）生成单帧码本。"""
        assert self._local_stage is not None and self._gpu_ops is not None and self._assistant_slot_emb is not None
        self._local_stage.reset_frame()

        # 第 0 步：向局部模型送入 global_hidden，通过 2 行控制头判断是否继续生成音频帧。
        _unused, local_hidden_0 = self._local_stage.context.decode_embeddings(
            global_hidden,
            self._pos0_arr,
            self._seq0_arr,
            logits_indices=(0,),
            extract_logits=False,
            extract_embeddings=True,
        )
        if local_hidden_0 is None:
            raise RuntimeError("MOSS Local Transformer 第 0 步未返回隐藏态。")

        control_logits = self._gpu_ops.linear("moss_text_control_head", local_hidden_0)[0]
        if self._sampler.sample(control_logits, text_params) != 0:
            return None

        # 第 1..16 步：依次生成 16 路 RVQ 音频码本，实时更新 O(1) 重复集合。
        frame = np.empty((self._n_vq,), dtype=np.int32)
        current_emb = self._assistant_slot_emb
        assert self._local_stage.split_heads is not None
        for q in range(self._n_vq):
            _logits_unused, local_hidden = self._local_stage.context.decode_embeddings(
                current_emb,
                self._local_pos_arrs[q + 1],
                self._seq0_arr,
                logits_indices=(0,),
                extract_logits=False,
                extract_embeddings=True,
            )
            if local_hidden is None:
                raise RuntimeError(f"MOSS Local Transformer 第 {q + 1} 步未返回隐藏态。")
            logits = self._local_stage.split_heads.project(q, local_hidden)
            sampled = int(self._sampler.sample(logits[0], audio_params, history_set=seen_sets[q]))
            frame[q] = sampled
            seen_sets[q].add(sampled)
            if q + 1 < self._n_vq:
                current_emb = self._audio_embeddings[q][sampled].reshape(1, -1)
        return frame

    def generate_frames(
        self,
        request: MossPromptRequest,
        *,
        options: MossGenerationOptions,
        cancel_token: CancellationToken | None = None,
        telemetry: StreamTelemetry | None = None,
    ) -> Iterator[np.ndarray]:
        """执行前缀缓存预填充与逐帧自回归解码，逐帧产出 ``[n_vq]`` ``int32`` 音频码本。

        Args:
            request: 拆分好前缀与后缀的 ``MossPromptRequest``。
            options: 采样参数与最大帧数限制。
            cancel_token: 可选流式取消令牌，收到取消信号时安全收尾前缀缓存。
            telemetry: 可选结构化埋点对象，记录 ``prefill_ms`` 与 ``prefix_cache_hit``。

        Yields:
            每帧形状为 ``(n_vq,)`` 的 ``int32`` 码本数组。
        """
        self._ensure_open()
        assert self._global_stage is not None

        if options.seed is not None:
            self._sampler.reset(int(options.seed))

        required_ctx = int(request.full_rows.shape[0]) + int(options.max_new_frames) + 16
        self._global_stage.reserve_ctx(required_ctx)

        text_params = SamplingParams(
            do_sample=options.do_sample,
            temperature=options.text_temperature,
            top_k=0,
            top_p=1.0,
        )
        audio_params = SamplingParams(
            do_sample=options.do_sample,
            temperature=options.audio_temperature,
            top_k=options.audio_top_k,
            top_p=options.audio_top_p,
            repetition_penalty=options.audio_repetition_penalty,
        )

        cache_key = self._global_stage.make_prefix_cache_key(request.prefix_fingerprint)
        prefill_t0 = time.perf_counter()

        def _prefill_prefix(_seq_id: int) -> int:
            if request.prefix_rows.shape[0] == 0:
                return 0
            prefix_emb = self._embed_rows(request.prefix_rows)
            self._global_stage.prefill_embeddings(
                [prefix_emb],
                start_positions=(0,),
                seq_ids=(0,),
                extract_logits=False,
                extract_embeddings=False,
            )
            return int(prefix_emb.shape[0])

        prefix_len, cache_hit = self._global_stage.prefix_cache.prepare_for_request(
            cache_key,
            target_seq_ids=(0,),
            prefill_fn=_prefill_prefix,
        )
        succeeded = False
        try:
            suffix_emb = self._embed_rows(request.suffix_rows)
            _logits, global_hidden = self._global_stage.prefill_embeddings(
                [suffix_emb],
                start_positions=(prefix_len,),
                seq_ids=(0,),
                extract_logits=False,
                extract_embeddings=True,
            )
            if global_hidden is None:
                raise RuntimeError("MOSS Global Prefill 未返回隐藏态。")
            prefill_ms = (time.perf_counter() - prefill_t0) * 1000.0
            if telemetry is not None:
                telemetry.prefill_ms += prefill_ms
                telemetry.prefix_cache_hit = bool(telemetry.prefix_cache_hit or cache_hit)

            current_pos = prefix_len + int(suffix_emb.shape[0])
            seen_sets: list[set[int]] = [set() for _ in range(self._n_vq)]

            for _step in range(int(options.max_new_frames)):
                if cancel_token is not None and cancel_token.is_cancelled:
                    break
                frame = self._sample_local_frame(
                    global_hidden,
                    text_params=text_params,
                    audio_params=audio_params,
                    seen_sets=seen_sets,
                )
                if frame is None:
                    break
                yield frame

                if cancel_token is not None and cancel_token.is_cancelled:
                    break
                next_emb = self._embed_single_audio_frame(frame)
                _step_logits, global_hidden = self._global_stage.step_embeddings(
                    next_emb,
                    positions=(current_pos,),
                    seq_ids=(0,),
                    extract_logits=False,
                    extract_embeddings=True,
                )
                if global_hidden is None:
                    raise RuntimeError("MOSS Global Decode Step 未返回隐藏态。")
                current_pos += 1

            succeeded = cancel_token is None or not cancel_token.is_cancelled
        finally:
            self._global_stage.prefix_cache.finish_request(succeeded=succeeded, target_seq_ids=(0,))

    def warmup(self, warmup_request: MossPromptRequest) -> list[np.ndarray]:
        """执行单帧最小预热，并恢复随机数与前缀缓存洁净状态。

        Args:
            warmup_request: 最小合法 ``continuation`` 请求矩阵。

        Returns:
            预热产出的帧列表（至少返回一帧零码本供声码器预热）。
        """
        self._ensure_open()
        saved_state = dict(self._sampler.rng.bit_generator.state)
        frames: list[np.ndarray] = []
        try:
            opts = MossGenerationOptions(
                max_new_frames=1,
                do_sample=self.config.sample.do_sample,
                text_temperature=self.config.sample.text_temperature,
                audio_temperature=self.config.sample.audio_temperature,
                audio_top_p=self.config.sample.audio_top_p,
                audio_top_k=self.config.sample.audio_top_k,
                audio_repetition_penalty=self.config.sample.audio_repetition_penalty,
                seed=None,
            )
            frames = list(self.generate_frames(warmup_request, options=opts))
        finally:
            self._sampler.rng.bit_generator.state = saved_state
        return frames or [np.zeros((self._n_vq,), dtype=np.int32)]

    def _ensure_open(self) -> None:
        """卫语句拦截关闭后的调用。"""
        if self._closed:
            raise RuntimeError("MossGgufRunner 已经关闭。")

    def close(self) -> None:
        """严格按契约 §6 逆序幂等释放：Stages(PrefixCache/Context) -> AdapterPools -> Models -> GpuLinearOps。"""
        if self._closed:
            return
        self._closed = True

        if self._global_stage is not None:
            self._global_stage.close()
            self._global_stage = None
        if self._local_stage is not None:
            self._local_stage.close()
            self._local_stage = None

        if self._global_adapter_pool is not None:
            self._global_adapter_pool.clear()
            self._global_adapter_pool = None
        if self._local_adapter_pool is not None:
            self._local_adapter_pool.clear()
            self._local_adapter_pool = None

        if self._global_model is not None:
            self._global_model.close()
            self._global_model = None
        if self._local_model is not None:
            self._local_model.close()
            self._local_model = None

        if self._gpu_ops is not None:
            self._gpu_ops.close()
            self._gpu_ops = None

        self._text_embedding = None
        self._audio_embeddings = ()
        self._assistant_slot_emb = None
        self._native_core = None
        self._active_mounts = ()
        self._known_keys["global_lm"].clear()
        self._known_keys["local_lm"].clear()


__all__ = [
    "MossGenerationOptions",
    "MossGgufRunner",
]
