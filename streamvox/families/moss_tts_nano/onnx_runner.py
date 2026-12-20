"""提供 MOSS-TTS-Nano 存量纯 ONNX 高性能兼容执行器：O(1) 掩码、零反射、GPU IO Binding 与 ORT LoRA。"""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Iterator, Literal, Sequence

import numpy as np

from ...assets.safetensors_io import load_safetensors
from ...backends.cuda import CudaStream
from ...backends.llama.lora import AdapterKey
from ...backends.ort.graph_runner import OrtGraphRunner, StatefulCudaGraphRunner
from ...backends.ort.lora import OrtLoraManager, OrtLoraMode
from ...backends.ort.session import OrtSessionConfig
from ...pipeline.scheduler import CancellationToken
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from .common import MossCpuThreadPartition, MossOnnxBundle, normalize_sample_mode, select_stage_adapters
from .gguf_runner import MossGenerationOptions
from .prompt_builder import MossPromptRequest
from .spec import MossTTSNanoConfig


def _matches_voice_id(adapter_id: str, voice_id: str) -> bool:
    """判断适配器标识是否归属指定音色（精确匹配或 ``<voice_id>:`` 前缀匹配）。"""
    return adapter_id == voice_id or adapter_id.startswith(f"{voice_id}:")


def _extract_last_hidden_host(hidden_states: np.ndarray) -> np.ndarray:
    """从主机端 Global 输出提取末位隐藏态 ``[1, hidden]``（零冗余拷贝）。"""
    arr = np.asarray(hidden_states, dtype=np.float32)
    if arr.ndim == 2:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 1:
        raise ValueError(f"非预期的 global_hidden 形状：{arr.shape}")
    return np.ascontiguousarray(arr[:, -1, :], dtype=np.float32)


class MossOnnxRunner:
    """针对存量纯 ONNX 模型包深度优化的 MOSS-TTS-Nano 执行器。

    修复 #11 审计检出的全部热路径瓶颈：
    1. 用单缓冲 O(1) 原地写入替代每帧分配 64KB + 双层循环 O(T²) 重建 ``repetition_seen_mask``；
    2. 初始化阶段一次性缓存 ``output_names`` 与 ``present_* -> past_*`` 映射表，彻底消灭每帧
       ``session.get_outputs()`` 反射与 24 次字符串 ``.replace()``；
    3. CUDA 下使用 ``OrtGraphRunner`` 全程 GPU ``OrtValue`` 驻留 24 路 Global KV，并通过 3KB
       ``copy_d2d_async`` 将末位 ``global_hidden`` 直交 Local 图（零 PCIe 往返拷贝）；
    4. CPU 下基于 ``detect_cpu_topology()`` 的 P 核分区设置 ``intra_op_threads`` 并开启 ``allow_spinning=True``；
    5. 接入 ``OrtLoraManager`` 支持 ``onnx_adapter`` 动态热切换（兼容 ``global_lm`` / ``local_lm``）。

    Args:
        bundle: MOSS 元数据与路径包。
        config: MOSS 运行时配置。
        backend: 解析后的 ONNX 后端（``cpu`` / ``cuda`` / ``dml`` / ``tensorrt``）。
        device_id: GPU 设备编号。
        thread_partition: 按 P 核分区得到的线程分配方案。
        use_tf32: CUDA 下是否允许 TF32。
        shared_onnx: 在 Apple Silicon 复用固定图的权重和参考前缀。
        runners: 可选外部注入的 ``OrtGraphRunner`` 字典（键为 ``prefill``/``decode``/``local_fixed``/可选 ``local_greedy``），供单元测试隔离使用。
    """

    def __init__(
        self,
        *,
        bundle: MossOnnxBundle,
        config: MossTTSNanoConfig,
        backend: Literal["cpu", "cuda", "dml", "tensorrt"],
        device_id: int = 0,
        thread_partition: MossCpuThreadPartition,
        use_tf32: bool = False,
        shared_onnx: bool = False,
        runners: dict[str, OrtGraphRunner] | None = None,
        fixed_slot_runners: dict[str, StatefulCudaGraphRunner] | None = None,
    ) -> None:
        self.bundle = bundle
        self.manifest = bundle.manifest
        self.tts_meta = bundle.tts_meta
        self.config = config
        self.backend = backend
        self.shared_onnx = shared_onnx
        self.device_id = int(device_id)

        tts_cfg = self.manifest["tts_config"]
        model_cfg = self.tts_meta["model_config"]
        self._n_vq = int(tts_cfg["n_vq"])
        self._row_width = self._n_vq + 1
        self._hidden_size = int(model_cfg.get("hidden_size", 768))
        self._audio_pad_token_id = int(tts_cfg["audio_pad_token_id"])
        self._audio_assistant_slot_token_id = int(tts_cfg["audio_assistant_slot_token_id"])
        self._audio_codebook_size = int(model_cfg["audio_codebook_sizes"][0])

        # 一次性预构建 present -> past 名称映射元组，彻底消除热路径字符串 .replace()。
        onnx_meta = self.tts_meta["onnx"]
        self._prefill_kv_pairs: tuple[tuple[str, str], ...] = tuple(
            (name, name.replace("present_", "past_"))
            for name in onnx_meta["prefill_output_names"][1:]
        )
        self._decode_kv_pairs: tuple[tuple[str, str], ...] = tuple(
            (name, name.replace("present_", "past_"))
            for name in onnx_meta["decode_output_names"][1:]
        )

        # 单缓冲复用：全请求只分配一次 64KB 重复掩码、单帧行输入与随机采样缓冲。
        self._seen_mask = np.zeros((1, self._n_vq, self._audio_codebook_size), dtype=np.int32)
        self._next_row = np.full((1, 1, self._row_width), self._audio_pad_token_id, dtype=np.int32)
        self._next_row[0, 0, 0] = self._audio_assistant_slot_token_id
        self._past_len_buf = np.zeros((1,), dtype=np.int32)
        self._assistant_u_buf = np.zeros((1,), dtype=np.float32)
        self._audio_u_buf = np.zeros((1, self._n_vq), dtype=np.float32)
        self._rng = np.random.default_rng(1234)

        self._stream: CudaStream | None = None
        self._gpu_global_hidden: Any | None = None
        self._runners: dict[str, OrtGraphRunner] = {}
        self._fixed_slot_runners: dict[str, StatefulCudaGraphRunner] = dict(fixed_slot_runners or {})
        self._lora_manager = OrtLoraManager(mode=OrtLoraMode.ORT_ADAPTER)
        self._fixed_slot_lora_manager = OrtLoraManager(mode=OrtLoraMode.FIXED_SLOT)
        self._fixed_slot_cache: dict[tuple[str, str], dict[str, np.ndarray]] = {}
        self._known_ort_mounts: dict[AdapterKey, MountedAdapter] = {}
        self._known_fixed_mounts: dict[tuple[str, str, str], tuple[str, str]] = {}
        self._active_adapter_keys: dict[str, tuple[AdapterKey, ...]] = {"global_lm": (), "local_lm": ()}
        self._active_mounts: tuple[MountedAdapter, ...] = ()
        self._closed = False

        try:
            if runners is not None:
                self._runners = dict(runners)
            else:
                self._init_sessions(thread_partition=thread_partition, use_tf32=use_tf32)
        except BaseException:
            self.close()
            raise

    @property
    def session_providers(self) -> dict[str, tuple[str, ...]]:
        """返回全部进程内 TTS ONNX 会话的静态 Provider 快照（零反射）。"""
        return {f"tts_{name}": runner.providers for name, runner in self._runners.items()}

    @property
    def active_adapter_ids(self) -> tuple[str, ...]:
        """返回当前已挂载的 ORT LoRA 适配器标识元组。"""
        return tuple(mount.adapter_id for mount in self._active_mounts)

    def _init_sessions(self, *, thread_partition: MossCpuThreadPartition, use_tf32: bool) -> None:
        """按分区线程与独立 CUDA 流初始化全部存量 MOSS TTS ONNX 会话。"""
        tts_dir = self.bundle.tts_meta_path.parent
        files = self.tts_meta["files"]
        is_cpu = self.backend == "cpu"

        if self.backend == "cuda":
            self._stream = CudaStream(self.device_id)

        session_cfg = OrtSessionConfig(
            backend=self.backend,
            device_id=self.device_id,
            intra_op_threads=thread_partition.llm_threads if is_cpu else 1,
            inter_op_threads=1,
            # CPU 下开启 spinning 配合 P 核分区，消除高频算子线程休眠抖动。
            allow_spinning=is_cpu and not self.shared_onnx,
            enable_mem_pattern=is_cpu,
            deterministic_compute=False,
            use_tf32=use_tf32,
        )

        if self.shared_onnx:
            from ...backends.apple.moss import MossGlobalSession

            shared = MossGlobalSession(
                tts_dir / files["prefill"], tts_dir / files["decode_step"], manifest=self.manifest,
            )
            self._runners["prefill"] = self._runners["decode"] = shared
        else:
            self._runners["prefill"] = OrtGraphRunner(tts_dir / files["prefill"], session_cfg, stream=self._stream)
            self._runners["decode"] = OrtGraphRunner(tts_dir / files["decode_step"], session_cfg, stream=self._stream)
        self._runners["local_fixed"] = OrtGraphRunner(
            tts_dir / files["local_fixed_sampled_frame"], session_cfg, stream=self._stream
        )

        # 在首个 CUDA OrtGraphRunner 完成 NVIDIA 运行库预加载后再分配显存 OrtValue，避免 LoadLibrary 126。
        if self.backend == "cuda":
            import onnxruntime as ort

            self._gpu_global_hidden = ort.OrtValue.ortvalue_from_shape_and_type(
                [1, self._hidden_size], np.float32, "cuda", self.device_id
            )

        greedy_file = files.get("local_greedy_frame")
        if greedy_file:
            greedy_path = tts_dir / greedy_file
            if greedy_path.is_file():
                self._runners["local_greedy"] = OrtGraphRunner(greedy_path, session_cfg, stream=self._stream)

    def can_use_local_fixed_sampled_frame(self, options: MossGenerationOptions) -> bool:
        """校验当前采样参数是否与固化采样 ONNX 图内嵌常量一致。"""
        if not options.do_sample:
            return False
        if "local_fixed" not in self._runners:
            return False
        sample_mode = normalize_sample_mode(self.config.sample.sample_mode, options.do_sample)
        if sample_mode != "fixed":
            return False
        fixed_constants = dict(self.tts_meta.get("onnx", {}).get("fixed_sampled_frame_constants", {}))
        if not fixed_constants:
            return True

        current_values: dict[str, Any] = {
            "text_temperature": options.text_temperature,
            "text_top_p": 1.0,
            "text_top_k": 50,
            "audio_temperature": options.audio_temperature,
            "audio_top_p": options.audio_top_p,
            "audio_top_k": options.audio_top_k,
            "audio_repetition_penalty": options.audio_repetition_penalty,
        }
        for key, const_val in fixed_constants.items():
            cur_val = current_values.get(key)
            if isinstance(const_val, float):
                if cur_val is None or not math.isclose(float(cur_val), float(const_val), rel_tol=1e-6, abs_tol=1e-6):
                    return False
                continue
            if cur_val != const_val:
                return False
        return True

    def mount_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """热切换 ONNX 阶段动态 LoRA（支持 ``onnx_adapter`` 与 ``onnx_fixed_slot`` 双模式）。

        Args:
            mounts: 待生效的适配器挂载序列。

        Raises:
            ValueError: 某阶段传入非零 LoRA 但全部格式均非 ONNX 执行器支持格式时抛出。
        """
        self._ensure_open()
        self._check_shared_adapters(mounts)
        active_valid = select_stage_adapters(
            mounts,
            supported_stages={"global_lm", "local_lm"},
            supported_formats={"onnx_adapter", "onnx_fixed_slot"},
            runner_label="MOSS ONNX 执行器",
        )
        new_keys: dict[str, list[AdapterKey]] = {"global_lm": [], "local_lm": []}
        fixed_mounts_by_stage: dict[str, MountedAdapter] = {}

        for mount in active_valid:
            if mount.format == "onnx_adapter":
                key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
                self._lora_manager.load_ort_adapter(key, mount.path)
                self._known_ort_mounts[key] = mount
                new_keys[mount.stage_id].append(key)
                continue
            self._known_fixed_mounts[(mount.stage_id, mount.adapter_id, mount.sha256)] = (mount.stage_id, mount.sha256)
            fixed_mounts_by_stage[mount.stage_id] = mount

        self._apply_fixed_slot_mounts(fixed_mounts_by_stage)
        self._active_adapter_keys = {
            "global_lm": tuple(new_keys["global_lm"]),
            "local_lm": tuple(new_keys["local_lm"]),
        }
        self._active_mounts = active_valid

    def _apply_fixed_slot_mounts(self, fixed_mounts_by_stage: dict[str, MountedAdapter]) -> None:
        """向已声明 Fixed-Slot CUDA Graph 执行器的阶段原地写入 LoRA 槽位或清零复位。"""
        for stage_id, slot_runner in self._fixed_slot_runners.items():
            mount = fixed_mounts_by_stage.get(stage_id)
            if mount is None:
                self._fixed_slot_lora_manager.apply_fixed_slots(slot_runner, None, 0.0)
                continue
            cache_key = (stage_id, mount.sha256)
            slot_tensors = self._fixed_slot_cache.get(cache_key)
            if slot_tensors is None:
                slot_tensors, _meta = load_safetensors(mount.path, mmap=False)
                self._fixed_slot_cache[cache_key] = slot_tensors
            self._fixed_slot_lora_manager.apply_fixed_slots(slot_runner, slot_tensors, mount.scale)

    def _check_shared_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        if self.shared_onnx and any(m.stage_id == "global_lm" for m in mounts):
            raise ValueError("共享 MOSS 全局图不支持 LoRA，请用 precision='lossless'")

    def preload_adapters(self, mounts: Sequence[MountedAdapter]) -> None:
        """提前加载 ``onnx_adapter`` 与 ``onnx_fixed_slot`` 权重到内存池。

        Args:
            mounts: 待预热的适配器挂载序列。
        """
        self._ensure_open()
        self._check_shared_adapters(mounts)
        for mount in mounts:
            if mount.stage_id not in {"global_lm", "local_lm"}:
                continue
            if mount.format == "onnx_adapter":
                key = AdapterKey(stage_id=mount.stage_id, adapter_id=mount.adapter_id, sha256=mount.sha256)
                self._lora_manager.load_ort_adapter(key, mount.path)
                self._known_ort_mounts[key] = mount
            elif mount.format == "onnx_fixed_slot":
                cache_key = (mount.stage_id, mount.sha256)
                self._known_fixed_mounts[(mount.stage_id, mount.adapter_id, mount.sha256)] = cache_key
                if cache_key not in self._fixed_slot_cache:
                    tensors, _meta = load_safetensors(mount.path, mmap=False)
                    self._fixed_slot_cache[cache_key] = tensors

    def evict_adapter(self, voice_id: str) -> None:
        """卸载并清理指定音色在 ONNX 阶段缓存的全部活跃与非活跃 LoRA 句柄及槽位张量。

        Args:
            voice_id: 待移除的音色标识。
        """
        self._ensure_open()
        removed_active = [m for m in self._active_mounts if _matches_voice_id(m.adapter_id, voice_id)]
        remaining_active = tuple(m for m in self._active_mounts if not _matches_voice_id(m.adapter_id, voice_id))

        stale_ort_keys = [key for key in self._known_ort_mounts if _matches_voice_id(key.adapter_id, voice_id)]
        for key in stale_ort_keys:
            self._known_ort_mounts.pop(key, None)

        stale_fixed_entries = [
            entry_key for entry_key in self._known_fixed_mounts if _matches_voice_id(entry_key[1], voice_id)
        ]
        candidate_slot_keys = {self._known_fixed_mounts.pop(entry_key) for entry_key in stale_fixed_entries}
        still_used_slot_keys = set(self._known_fixed_mounts.values())
        for cache_key in candidate_slot_keys - still_used_slot_keys:
            self._fixed_slot_cache.pop(cache_key, None)

        if stale_ort_keys:
            self._lora_manager.clear()
            for key, mount in self._known_ort_mounts.items():
                self._lora_manager.load_ort_adapter(key, mount.path)

        if removed_active:
            self.mount_adapters(remaining_active)

    def _build_stage_run_options(self, stage_id: str) -> Any | None:
        """按需构造挂载当前阶段 LoRA 的 ``ort.RunOptions``，无 LoRA 时返回 None 零开销。"""
        keys = self._active_adapter_keys.get(stage_id, ())
        if not keys:
            return None
        return self._lora_manager.build_run_options(keys)

    def _slice_last_hidden(self, raw_hidden: object) -> object:
        """提取末位 ``global_hidden``：CUDA 路径通过 3KB D2D 拷贝留在显存，CPU 路径零复制切片。"""
        if isinstance(raw_hidden, np.ndarray):
            return _extract_last_hidden_host(raw_hidden)

        if self._stream is not None and self._gpu_global_hidden is not None:
            shape = tuple(int(dim) for dim in raw_hidden.shape())  # type: ignore[attr-defined]
            if shape == (1, self._hidden_size):
                return raw_hidden
            if len(shape) == 3 and shape[0] == 1 and shape[2] == self._hidden_size:
                seq_len = shape[1]
                row_bytes = self._hidden_size * 4
                src_ptr = int(raw_hidden.data_ptr()) + (seq_len - 1) * row_bytes  # type: ignore[attr-defined]
                dst_ptr = int(self._gpu_global_hidden.data_ptr())
                self._stream.activate()
                self._stream.copy_d2d_async(dst_ptr, src_ptr, row_bytes)
                self._stream.synchronize()
                return self._gpu_global_hidden

        return _extract_last_hidden_host(raw_hidden.numpy())  # type: ignore[attr-defined]

    def _run_local_step(
        self,
        global_hidden: object,
        *,
        use_greedy: bool,
        repetition_penalty: float,
        run_options: Any | None,
    ) -> tuple[bool, np.ndarray]:
        """执行单步 Local ONNX 图（单缓冲复用掩码 + 零输出反射）。"""
        if use_greedy:
            named_out = self._runners["local_greedy"].run(
                {
                    "global_hidden": global_hidden,
                    "repetition_seen_mask": self._seen_mask,
                    "repetition_penalty": np.asarray([float(repetition_penalty)], dtype=np.float32),
                },
                keep_outputs_on_device=False,
                run_options=run_options,
            )
        else:
            # 直接写入预分配浮点随机数缓冲，消除每帧 Python list comprehension。
            self._assistant_u_buf[0] = min(0.99999994, max(0.0, float(self._rng.random())))
            self._audio_u_buf[0] = np.clip(self._rng.random(self._n_vq), 0.0, 0.99999994).astype(
                np.float32, copy=False
            )
            named_out = self._runners["local_fixed"].run(
                {
                    "global_hidden": global_hidden,
                    "repetition_seen_mask": self._seen_mask,
                    "assistant_random_u": self._assistant_u_buf,
                    "audio_random_u": self._audio_u_buf,
                },
                keep_outputs_on_device=False,
                run_options=run_options,
            )

        should_continue = bool(int(np.asarray(named_out["should_continue"]).reshape(-1)[0]))
        frame = np.ascontiguousarray(
            np.asarray(named_out["frame_token_ids"], dtype=np.int32).reshape(-1)[: self._n_vq],
            dtype=np.int32,
        )
        return should_continue, frame

    def generate_frames(
        self,
        request: MossPromptRequest,
        *,
        options: MossGenerationOptions,
        cancel_token: CancellationToken | None = None,
        telemetry: StreamTelemetry | None = None,
    ) -> Iterator[np.ndarray]:
        """使用存量 MOSS ONNX 图逐帧生成 ``[n_vq]`` ``int32`` 音频码本。

        Args:
            request: 包含 ``full_rows`` 的 ``MossPromptRequest``。
            options: 采样参数与最大帧数配置。
            cancel_token: 可选流式取消令牌。
            telemetry: 可选结构化性能埋点对象。

        Yields:
            每帧形状为 ``(n_vq,)`` 的 ``int32`` 音频码本数组。

        Raises:
            RuntimeError: 当前采样模式没有可用的 Local ONNX 图时抛出。
        """
        self._ensure_open()
        if options.seed is not None:
            self._rng = np.random.default_rng(int(options.seed))

        use_greedy = "local_greedy" in self._runners and not options.do_sample
        if not use_greedy and not options.do_sample:
            raise RuntimeError(
                "存量 ONNX 模型包未包含 local_greedy_frame 图，无法执行 do_sample=False 贪心解码；"
                "请改用 do_sample=True 或切换至 GGUF 执行路径。"
            )
        if not use_greedy and not self.can_use_local_fixed_sampled_frame(options):
            raise RuntimeError("MOSS ONNX local_fixed_sampled_frame 不可用或采样参数与图内固化常量不匹配。")

        keep_on_gpu = self.backend == "cuda"
        global_run_opts = self._build_stage_run_options("global_lm")
        local_run_opts = self._build_stage_run_options("local_lm")

        input_ids = np.ascontiguousarray(request.full_rows[None, :, :], dtype=np.int32)
        seq_len = int(request.full_rows.shape[0])
        attention_mask = np.ones((1, seq_len), dtype=np.int32)

        prefill_t0 = time.perf_counter()
        prefill_out = self._runners["prefill"].run(
            {"input_ids": input_ids, "attention_mask": attention_mask},
            keep_outputs_on_device=keep_on_gpu,
            run_options=global_run_opts,
        )
        if telemetry is not None:
            telemetry.prefill_ms += (time.perf_counter() - prefill_t0) * 1000.0
            if self.shared_onnx:
                telemetry.prefix_cache_hit = self._runners["prefill"].last_hit

        global_hidden = self._slice_last_hidden(prefill_out["global_hidden"])
        past_by_name: dict[str, object] = {
            past_name: prefill_out[present_name] for present_name, past_name in self._prefill_kv_pairs
        }
        past_valid_length = seq_len

        # 复用单块 64KB 掩码缓冲并 O(1) 清零，彻底消灭每帧分配与 O(T²) 双层遍历。
        self._seen_mask.fill(0)

        for _step in range(int(options.max_new_frames)):
            if cancel_token is not None and cancel_token.is_cancelled:
                break
            should_continue, frame = self._run_local_step(
                global_hidden,
                use_greedy=use_greedy,
                repetition_penalty=options.audio_repetition_penalty,
                run_options=local_run_opts,
            )
            if not should_continue:
                break

            # 原地 O(n_vq) 更新已出现音频 token 标记，避免 O(T²) 重复重建。
            for q in range(self._n_vq):
                tok = int(frame[q])
                if 0 <= tok < self._audio_codebook_size:
                    self._seen_mask[0, q, tok] = 1

            yield frame

            if cancel_token is not None and cancel_token.is_cancelled:
                break
            self._next_row[0, 0, 1:] = frame
            self._past_len_buf[0] = past_valid_length
            decode_feeds: dict[str, object] = {
                "input_ids": self._next_row,
                "past_valid_lengths": self._past_len_buf,
            }
            decode_feeds.update(past_by_name)

            decode_out = self._runners["decode"].run(
                decode_feeds,
                keep_outputs_on_device=keep_on_gpu,
                run_options=global_run_opts,
            )
            global_hidden = self._slice_last_hidden(decode_out["global_hidden"])
            past_valid_length += 1
            past_by_name = {
                past_name: decode_out[present_name] for present_name, past_name in self._decode_kv_pairs
            }

    def warmup(self, warmup_request: MossPromptRequest) -> list[np.ndarray]:
        """执行最小单帧 ONNX 图预热并恢复随机数状态。

        Args:
            warmup_request: 最小合法 ``continuation`` 请求矩阵。

        Returns:
            预热生成的帧列表（为空时回退单帧零码本）。
        """
        self._ensure_open()
        saved_state = dict(self._rng.bit_generator.state)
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
            self._rng.bit_generator.state = saved_state
            self._seen_mask.fill(0)
        return frames or [np.zeros((self._n_vq,), dtype=np.int32)]

    def _ensure_open(self) -> None:
        """卫语句拦截关闭后的调用。"""
        if self._closed:
            raise RuntimeError("MossOnnxRunner 已经关闭。")

    def close(self) -> None:
        """严格逆序幂等释放：LoRA 池 -> ONNX 会话 -> GPU 缓冲 -> TTS CudaStream。"""
        if self._closed:
            return
        self._closed = True

        self._lora_manager.clear()
        self._fixed_slot_lora_manager.clear()
        self._fixed_slot_cache.clear()
        self._known_ort_mounts.clear()
        self._known_fixed_mounts.clear()
        self._active_adapter_keys = {"global_lm": (), "local_lm": ()}
        self._active_mounts = ()

        if self._stream is not None:
            try:
                self._stream.synchronize()
            except Exception:
                pass

        for slot_runner in self._fixed_slot_runners.values():
            slot_runner.close()
        self._fixed_slot_runners.clear()

        for runner in self._runners.values():
            runner.close()
        self._runners.clear()
        self._gpu_global_hidden = None

        if self._stream is not None:
            self._stream.close()
            self._stream = None


__all__ = ["MossOnnxRunner"]
