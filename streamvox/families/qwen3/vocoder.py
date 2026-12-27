"""封装 Qwen3 有状态流式声码器：同进程独立 CUDA 流与 19 组显存常驻状态乒乓。"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np

from ...backends.cuda import CudaStream, PinnedBuffer
from ...backends.ort.graph_runner import OrtGraphRunner
from ...backends.ort.session import OrtSessionConfig

NUM_LAYERS = 8
NUM_HEADS = 16
HEAD_DIM = 64
LOOKAHEAD_FRAMES = 4
KV_CACHE_WINDOW = 72
SAMPLES_PER_FRAME = 1920
DECODER_STATE_KEY_PREFIX = "decoder_state__"
SKIP_SAMPLES_KEY = "skip_samples"

# Qwen3 有状态 ONNX 解码器的 19 组循环状态（输入名 -> 输出名）。
STATE_IO_PAIRS: tuple[tuple[str, str], ...] = (
    ("pre_conv_history", "next_pre_conv_history"),
    ("latent_buffer", "next_latent_buffer"),
    ("conv_history", "next_conv_history"),
    *((f"past_key_{i}", f"next_key_{i}") for i in range(NUM_LAYERS)),
    *((f"past_value_{i}", f"next_value_{i}") for i in range(NUM_LAYERS)),
)
STATE_INPUT_NAMES: tuple[str, ...] = tuple(in_name for in_name, _out_name in STATE_IO_PAIRS)


def pack_vocoder_state_into_prompt_arrays(state: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """将声码器状态快照加前缀打平，供 ``VoiceProfile.prompt_arrays`` 直接落盘 Safetensors。

    Args:
        state: ``Qwen3Vocoder.snapshot_state()`` 返回的状态字典。

    Returns:
        键名带 ``decoder_state__`` 前缀的纯 ``np.ndarray`` 字典。
    """
    return {f"{DECODER_STATE_KEY_PREFIX}{key}": np.asarray(val) for key, val in state.items()}


def extract_vocoder_state_from_prompt_arrays(
    prompt_arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray] | None:
    """从 ``VoiceProfile.prompt_arrays`` 还原声码器预热状态；缺失时返回 None。

    Args:
        prompt_arrays: 音色资产中的热特征张量映射。

    Returns:
        完整 19 组状态加可选 ``skip_samples`` 的字典；若音色未携带预热状态则返回 None。
    """
    prefix_len = len(DECODER_STATE_KEY_PREFIX)
    extracted = {
        key[prefix_len:]: np.asarray(val)
        for key, val in prompt_arrays.items()
        if key.startswith(DECODER_STATE_KEY_PREFIX)
    }
    if not extracted:
        return None
    missing = [name for name in STATE_INPUT_NAMES if name not in extracted]
    if missing:
        raise ValueError(f"VoiceProfile 声码器预热状态不完整，缺少键：{missing[:3]}")
    return extracted


def _to_host_array(value: object) -> np.ndarray:
    """按需将显存 ``OrtValue`` 或主机数组取回为独立 ``np.ndarray`` 副本。"""
    if isinstance(value, np.ndarray):
        return value.copy()
    return np.asarray(value.numpy()).copy()  # type: ignore[attr-defined]


class _AppleDecoder:
    """按需在声码器工作线程加载 MLX 图，保留原版输出字段。"""

    providers = ()
    backend = "mlx"

    def __init__(self, path, causal=False):
        from ...backends.apple.inference_thread import MetalCache

        self._cache = MetalCache()
        self._path = path
        self.causal=causal
        self._initial=None
        self._graph = None
        self._outputs = ("final_wav", "valid_samples", *(name for _, name in STATE_IO_PAIRS))

    def reset(self, state):
        self._initial=state
        if self._graph is not None:
            self._graph.reset(state)
            self._initial=None

    def snapshot(self):
        return self._graph.snapshot() if self._graph is not None else {}

    def run(self, feeds, *, keep_outputs_on_device):
        if self._graph is None:
            from ...backends.apple.qwen_codec import QwenCodec

            self._graph = QwenCodec(self._path)
            self.reset(self._initial)
        result=self._graph.stream(feeds) if self.causal else self._graph.run(feeds)
        return dict(zip(self._outputs,result,strict=True))

    def close(self):
        if self._graph is not None:
            self._graph.close()
            self._graph = None
        self._cache.close()


class Qwen3Vocoder:
    """实现 ``StreamingVocoderStage`` 协议的同进程有状态 Qwen3 声码器。

    架构亮点：
    1. 彻底取代跨进程 ``multiprocessing(spawn)`` Worker 与每块 2.27 MiB pickle 往返；
    2. CUDA 路径开启 ``keep_outputs_on_device=True``，全部 19 组 ``next_*`` 状态以显存
       ``OrtValue`` 原地驻留 GPU 并直连下一块输入，稳态零 H2D/D2H 状态回传；
    3. 仅在首块 ``reset()`` 注入参考热态，且对 0 帧尾部调用做安全空数组卫语句，避免动态 Conv 崩溃。

    Args:
        model_path: ``qwen3_tts_decoder.fp16.onnx`` 文件路径。
        session_config: Layer 1 ONNX 会话配置（绑定独立非阻塞 ``CudaStream``）。
        cuda_stream: 可选独立 CUDA 流，用于声码器执行与音频异步回传。
        sample_rate: 输出音频采样率，默认 24000 Hz。
        chunk_size: 单次前向最大帧数，默认 12 帧。
    """

    def __init__(
        self,
        model_path: Path,
        session_config: OrtSessionConfig | None,
        *,
        cuda_stream: CudaStream | None = None,
        sample_rate: int = 24000,
        chunk_size: int = 12,
        use_mlx: bool = False,
        causal: bool = False,
        full_decoder: bool = False,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self.chunk_size = max(1, int(chunk_size))
        self._cuda_stream = cuda_stream
        if not use_mlx and session_config is None:
            raise ValueError("ONNX decoder requires a session configuration")
        if session_config is not None and session_config.backend in {"cuda", "tensorrt"}:
            # cuDNN 9.1 为动态一维卷积选择 NCD1 计划时可能失败。仅在本解码器上
            # 将补齐的维度放到长度之前，保留 TF32 与精度设置。
            session_config = replace(session_config, cudnn_conv1d_pad_to_nc1d=True)
        self._device_sync_scope = session_config.device_sync_scope if session_config is not None else nullcontext
        self._runner: OrtGraphRunner | _AppleDecoder | None = (
            _AppleDecoder(model_path, causal=causal) if use_mlx
            else OrtGraphRunner(model_path, session_config, stream=cuda_stream)
        )
        self.providers: tuple[str, ...] = self._runner.providers
        self.backend = self._runner.backend
        # CUDA 和 MLX 保留各自的设备状态，其他后端使用主机数组。
        self._keep_state_on_device: bool = self.backend in {"cuda", "mlx"}
        self.causal = use_mlx and causal
        apple_dtype = np.float32 if full_decoder else np.float16
        self.dtype = np.dtype(apple_dtype) if use_mlx else self._detect_float_dtype(self._runner)
        self._cuda_run_options: object | None = None
        self._valid_pinned: PinnedBuffer | None = None
        self._wav_pinned: PinnedBuffer | None = None
        if self.backend == "cuda" and self._cuda_stream is not None:
            self._init_cuda_async_resources()
        self._state_values: dict[str, object] = {}
        self._skip_samples: int = 0
        self._failed = False
        self._closed = False
        self.reset(None)

    def _require_ready(self) -> None:
        """卫语句校验声码器未关闭且未进入流同步故障毒化态。"""
        if self._closed or self._runner is None:
            raise RuntimeError("Qwen3Vocoder 已关闭。")
        if self._failed:
            raise RuntimeError("Qwen3Vocoder 曾发生 CUDA 流同步故障，已禁止复用锁页缓冲。")

    def _drain_cuda_after_failure(self, error: BaseException) -> None:
        """在 CUDA 推理或异步传输异常后排空本流，防止在途 DMA 污染后续锁页缓冲。"""
        if self._cuda_stream is None:
            return
        try:
            self._cuda_stream.synchronize()
        except BaseException as cleanup_error:
            self._failed = True
            error.add_note(f"Qwen3Vocoder 故障后排空 CUDA 流失败，执行器已毒化禁止复用：{cleanup_error}")

    def _init_cuda_async_resources(self) -> None:
        """初始化独立 CUDA 流的 RunOptions 与锁页回传缓冲。"""
        import onnxruntime as ort

        assert self._cuda_stream is not None
        opts = ort.RunOptions()
        # 关闭常规的执行结束同步。cuDNN 执行计划失败时的同步不受该选项控制。
        opts.add_run_config_entry("disable_synchronize_execution_providers", "1")
        self._cuda_run_options = opts
        self._valid_pinned = self._cuda_stream.allocate_host((1,), np.int64)
        # 预留 chunk_size + LOOKAHEAD_FRAMES 采样容量，避免 warmup/is_final=True 时发生二次锁页分配。
        self._wav_pinned = self._cuda_stream.allocate_host(
            ((self.chunk_size + LOOKAHEAD_FRAMES) * SAMPLES_PER_FRAME,), self.dtype
        )

    @staticmethod
    def _detect_float_dtype(runner: OrtGraphRunner) -> np.dtype:
        """从 ONNX 输入签名自动识别浮点状态精度（FP16 或 FP32）。"""
        session = runner.session
        assert session is not None
        for meta in session.get_inputs():  # type: ignore[attr-defined]
            type_str = str(meta.type).lower()
            if "float16" in type_str:
                return np.dtype(np.float16)
            if "float" in type_str:
                return np.dtype(np.float32)
        return np.dtype(np.float16)

    def _build_zero_state(self, history_frames: int = 0) -> dict[str, np.ndarray]:
        """构造干净零初始状态（或预热用的满历史状态）。"""
        hist = max(0, int(history_frames))
        if hist > 0:
            state: dict[str, np.ndarray] = {
                "pre_conv_history": np.zeros((1, 512, 2), dtype=self.dtype),
                "latent_buffer": np.zeros((1, 1024, 4), dtype=self.dtype),
                "conv_history": np.zeros((1, 1024, 4), dtype=self.dtype),
            }
        else:
            state = {
                "pre_conv_history": np.zeros((1, 512, 0), dtype=self.dtype),
                "latent_buffer": np.zeros((1, 1024, 0), dtype=self.dtype),
                "conv_history": np.zeros((1, 1024, 0), dtype=self.dtype),
            }
        for layer_idx in range(NUM_LAYERS):
            state[f"past_key_{layer_idx}"] = np.zeros((1, NUM_HEADS, hist, HEAD_DIM), dtype=self.dtype)
            state[f"past_value_{layer_idx}"] = np.zeros((1, NUM_HEADS, hist, HEAD_DIM), dtype=self.dtype)
        return state

    def warmup(self) -> None:
        """在持久 Vocoder 线程上执行满 KV 历史预热，触发 cuDNN/ORT 内存池就绪。"""
        self._require_ready()
        warmup_state = self._build_zero_state(history_frames=KV_CACHE_WINDOW)
        self.reset(warmup_state)
        warmup_codes = np.zeros((self.chunk_size, 16), dtype=np.int64)
        self._decode_atomic(warmup_codes, is_final=True)
        if self.backend == "mlx":
            for size in ((2, 3, 4) if self.causal else (7, 4)):
                self._decode_atomic(warmup_codes[:size], is_final=False)
        self.reset(None)

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """在单次流式请求或预热开始前重置 19 组状态与初始裁切采样数。

        Args:
            initial_state: 可选预热状态字典（来自 ``VoiceProfile``）；为空时重置为空历史。
        """
        self._require_ready()
        if self.causal:
            self._runner.reset(initial_state)
        if initial_state is None:
            self._state_values = dict(self._build_zero_state(history_frames=0))
            self._skip_samples = 0
            return

        missing = [name for name in STATE_INPUT_NAMES if name not in initial_state]
        if missing:
            raise ValueError(f"Qwen3Vocoder.reset 缺少必需状态键：{missing[:3]}")

        loaded: dict[str, object] = {}
        for name in STATE_INPUT_NAMES:
            loaded[name] = np.ascontiguousarray(initial_state[name], dtype=self.dtype)
        self._state_values = loaded

        raw_skip = initial_state.get(SKIP_SAMPLES_KEY)
        if raw_skip is None or self.causal:
            self._skip_samples = 0
        else:
            self._skip_samples = max(0, int(np.asarray(raw_skip).reshape(-1)[0]))

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """解码单个连续码本块，支持自动按 ``chunk_size`` 切片长预热码本并维护 lookahead 裁切。

        Args:
            codes_or_latent: 形状为 ``[N, 16]``、``[1, N, 16]`` 或 ``[16]`` 的整数码本块。
            frame_offset: 当前块首帧在流中的绝对偏移（遵循 ``StreamingVocoderStage`` 契约）。
            is_final: 是否为本次请求的最后一块。

        Returns:
            连续 1D ``float32`` PCM 音频数组；0 帧或全部被预热偏移抵消时返回空数组。
        """
        _ = frame_offset
        self._require_ready()

        codes = self._normalize_codes(codes_or_latent)
        n_frames = int(codes.shape[0])
        # Qwen3 动态 ONNX 图中的 Conv 节点不支持 0 帧输入，空块直接返回空数组与旧版语义严格对齐。
        if n_frames == 0:
            if self.backend == "mlx" and is_final and not self.causal:
                latent = self._state_values["latent_buffer"]
                # 预热后仅生成 1 到 3 帧也必须播放，不能把它们连同参考音尾部一起吞掉。
                if latent.shape[-1] * SAMPLES_PER_FRAME > self._skip_samples:
                    return self._decode_atomic(codes, is_final=True)
            return np.empty((0,), dtype=np.float32)

        if n_frames <= self.chunk_size:
            return self._decode_atomic(codes, is_final=is_final)

        chunks: list[np.ndarray] = []
        for start in range(0, n_frames, self.chunk_size):
            stop = min(n_frames, start + self.chunk_size)
            sub_final = bool(is_final and stop >= n_frames)
            pcm = self._decode_atomic(codes[start:stop], is_final=sub_final)
            if pcm.size > 0:
                chunks.append(pcm)
        if not chunks:
            return np.empty((0,), dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    def _normalize_codes(self, codes_or_latent: np.ndarray) -> np.ndarray:
        """将输入码本规整为连续 ``[N, 16]`` ``int64`` 数组。"""
        arr = np.asarray(codes_or_latent, dtype=np.int64)
        if arr.size == 0:
            return np.empty((0, 16), dtype=np.int64)
        if arr.ndim == 1:
            return np.ascontiguousarray(arr.reshape(-1, 16), dtype=np.int64)
        if arr.ndim == 3 and arr.shape[0] == 1:
            return np.ascontiguousarray(arr[0], dtype=np.int64)
        if arr.ndim == 2:
            return np.ascontiguousarray(arr, dtype=np.int64)
        raise ValueError(f"Qwen3Vocoder 期望码本形状为 [N, 16]，实际为 {arr.shape}。")

    def _run_cuda_stream_isolated(self, feeds: dict[str, object]) -> tuple[np.ndarray, dict[str, object]]:
        """在独立非阻塞 CUDA 流上执行 IO Binding 并通过锁页缓冲异步回传波形。"""
        assert self._runner is not None and self._runner.session is not None
        assert self._cuda_stream is not None and self._valid_pinned is not None

        session = self._runner.session
        stream = self._cuda_stream
        kept_cpu_arrays: list[np.ndarray] = []

        try:
            stream.activate()
            binding = session.io_binding()  # type: ignore[attr-defined]
            for name, value in feeds.items():
                if isinstance(value, np.ndarray):
                    contiguous = np.ascontiguousarray(value)
                    kept_cpu_arrays.append(contiguous)
                    binding.bind_cpu_input(name, contiguous)
                else:
                    binding.bind_ortvalue_input(name, value)

            for name in self._runner.output_names:
                binding.bind_output(name, "cuda", self._runner.device_id)

            # ORT 1.21.1 的 cudnn_fe_call.cc 在生成错误信息时会调用 cudaDeviceSynchronize。
            # 即使随后能重选计划，同卡正在捕获的 GGML 图也会失效（CUDA 900/901）。
            with self._device_sync_scope():
                session.run_with_iobinding(binding, self._cuda_run_options)  # type: ignore[attr-defined]
            outputs = dict(zip(self._runner.output_names, binding.get_outputs(), strict=True))

            # 仅异步拷回 8 字节 valid_samples 并精准同步本流（不阻塞/不干扰主线程 ggml CUDA Graph 捕获）。
            valid_ort = outputs["valid_samples"]
            stream.copy_d2h_async(self._valid_pinned.data_ptr, int(valid_ort.data_ptr()), 8)  # type: ignore[attr-defined]
        except BaseException as error:
            self._drain_cuda_after_failure(error)
            raise

        try:
            stream.synchronize()
        except BaseException:
            # 同步失败后无法确认设备 DMA 是否仍在写锁页缓冲，置毒化位永久阻断后续复用。
            self._failed = True
            raise
        kept_cpu_arrays.clear()

        valid_samples = max(0, int(self._valid_pinned.array[0]))
        if valid_samples <= 0:
            return np.empty((0,), dtype=np.float32), outputs

        try:
            if self._wav_pinned is None or self._wav_pinned.array.size < valid_samples:
                self._wav_pinned = stream.allocate_host((valid_samples,), self.dtype)
            wav_ort = outputs["final_wav"]
            copy_bytes = valid_samples * self.dtype.itemsize
            stream.copy_d2h_async(self._wav_pinned.data_ptr, int(wav_ort.data_ptr()), copy_bytes)  # type: ignore[attr-defined]
        except BaseException as error:
            self._drain_cuda_after_failure(error)
            raise

        try:
            stream.synchronize()
        except BaseException:
            self._failed = True
            raise

        audio = np.ascontiguousarray(self._wav_pinned.array[:valid_samples], dtype=np.float32)
        return audio, outputs

    def _decode_atomic(self, codes_2d: np.ndarray, *, is_final: bool) -> np.ndarray:
        """执行单次不超过 ``chunk_size`` 帧的 ONNX 前向推理，并原地更新 19 组显存/主机状态。"""
        assert self._runner is not None
        feeds: dict[str, object] = {
            "audio_codes": np.ascontiguousarray(codes_2d[np.newaxis, :, :], dtype=np.int64),
            "is_last": np.asarray([1.0 if is_final else 0.0], dtype=self.dtype),
        }
        feeds.update(self._state_values)

        if self._cuda_run_options is not None and self._cuda_stream is not None:
            audio, outputs = self._run_cuda_stream_isolated(feeds)
        else:
            # 无独立流时，IOBinding 同步和同步回传也需要避开同卡捕获。
            with self._device_sync_scope():
                outputs = self._runner.run(feeds, keep_outputs_on_device=self._keep_state_on_device)
                valid_arr = _to_host_array(outputs["valid_samples"]).reshape(-1)
                valid_samples = max(0, int(valid_arr[0])) if valid_arr.size > 0 else 0
                if valid_samples > 0:
                    wav_full = _to_host_array(outputs["final_wav"])
                    audio = np.ascontiguousarray(wav_full[0, :valid_samples], dtype=np.float32)
                else:
                    audio = np.empty((0,), dtype=np.float32)

        next_states: dict[str, object] = {}
        for in_name, out_name in STATE_IO_PAIRS:
            next_states[in_name] = outputs[out_name]
        self._state_values = next_states

        # 抵消注入预热状态后首块重复输出的 LOOKAHEAD 采样点，保持与参考音频无缝拼接。
        if self._skip_samples > 0 and audio.size > 0:
            if audio.size <= self._skip_samples:
                self._skip_samples -= int(audio.size)
                audio = np.empty((0,), dtype=np.float32)
            else:
                audio = np.ascontiguousarray(audio[self._skip_samples :], dtype=np.float32)
                self._skip_samples = 0

        # final=True 已输出末尾 lookahead 帧；若该终态被保存供下一段续接，须记录待裁切采样数。
        if is_final and not self.causal:
            self._skip_samples = LOOKAHEAD_FRAMES * SAMPLES_PER_FRAME

        return audio

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """将当前 19 组循环状态与 ``skip_samples`` 导出为主机独立副本（仅用于 ``create_voice`` 预热）。"""
        self._require_ready()
        if self._cuda_stream is not None:
            try:
                self._cuda_stream.synchronize()
            except BaseException:
                self._failed = True
                raise
        if self.backend == "mlx":
            snapshot = {name: np.asarray(self._state_values[name]).copy() for name in STATE_INPUT_NAMES}
        else:
            # 预热和创建音色会在此同步读取 OrtValue，避开其他引擎正在捕获的图。
            with self._device_sync_scope():
                snapshot = {name: _to_host_array(self._state_values[name]) for name in STATE_INPUT_NAMES}
        skipped = self._skip_samples
        if self.causal:
            snapshot.update(self._runner.snapshot())
            skipped = snapshot["latent_buffer"].shape[-1]*SAMPLES_PER_FRAME
        snapshot[SKIP_SAMPLES_KEY] = np.asarray([skipped], dtype=np.int64)
        return snapshot

    def close(self) -> None:
        """幂等释放 19 组显存状态与底层 ONNX 执行器（不关闭外部共享的 ``CudaStream``）。"""
        if self._closed:
            return
        self._closed = True
        if self._cuda_stream is not None and not self._failed:
            try:
                self._cuda_stream.synchronize()
            except Exception:
                pass
        self._state_values.clear()
        self._skip_samples = 0
        self._cuda_run_options = None
        self._valid_pinned = None
        self._wav_pinned = None
        runner = self._runner
        self._runner = None
        if runner is not None:
            runner.close()


__all__ = [
    "DECODER_STATE_KEY_PREFIX",
    "HEAD_DIM",
    "KV_CACHE_WINDOW",
    "LOOKAHEAD_FRAMES",
    "NUM_HEADS",
    "NUM_LAYERS",
    "Qwen3Vocoder",
    "SAMPLES_PER_FRAME",
    "SKIP_SAMPLES_KEY",
    "STATE_INPUT_NAMES",
    "STATE_IO_PAIRS",
    "extract_vocoder_state_from_prompt_arrays",
    "pack_vocoder_state_into_prompt_arrays",
]
