"""提供 MOSS 48kHz 有状态流式声码器：GPU 常驻 52 状态直通 IO Binding + 独立 CudaStream + 零反射执行。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from ...backends.cuda import CudaStream
from ...backends.ort.graph_runner import OrtGraphRunner, StateTensorSpec
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory
from .common import MossOnnxBundle, merge_audio_channels_to_mono


@dataclass(frozen=True, slots=True)
class _CodecStateEntry:
    """描述单个 MOSS Codec 循环状态张量及其初始填充值（0 或 -1）。"""

    spec: StateTensorSpec
    fill_value: int
    nbytes: int


def _resolve_state_dtype(raw_dtype: object, default: type[np.generic]) -> np.dtype:
    """将元数据中的 dtype 字段规范化为 ``np.dtype``，缺失时回退默认值。"""
    if raw_dtype is None:
        return np.dtype(default)
    text = str(raw_dtype).strip().lower()
    if not text:
        return np.dtype(default)
    return np.dtype(text)


def _resolve_memset_fill_byte(entry: _CodecStateEntry) -> int:
    """将状态初值映射为 ``cudaMemsetAsync`` 字节值，并强制校验 -1 仅用于有符号整型。"""
    if entry.fill_value == 0:
        return 0
    if entry.fill_value != -1 or entry.spec.dtype.kind != "i":
        raise TypeError(
            f"仅支持对有符号整型状态执行 0xFF(-1) 显存填充，状态 {entry.spec.input_name!r} "
            f"实际为 fill={entry.fill_value}, dtype={entry.spec.dtype}。"
        )
    return 0xFF


def _build_state_entry(
    *,
    input_name: str,
    output_name: str,
    shape: tuple[int, ...],
    dtype: np.dtype,
    fill_value: int,
) -> _CodecStateEntry:
    """按实际 ``dtype.itemsize`` 计算精确字节数并构造状态条目。"""
    spec = StateTensorSpec(
        input_name=input_name,
        output_name=output_name,
        shape=shape,
        dtype=dtype,
    )
    return _CodecStateEntry(
        spec=spec,
        fill_value=fill_value,
        nbytes=int(np.prod(shape)) * int(dtype.itemsize),
    )


def _parse_codec_state_entries(codec_meta: dict[str, Any]) -> tuple[_CodecStateEntry, ...]:
    """从 ``codec_browser_onnx_meta.json`` 一次性解析全部 52 个固定形状流式状态规格。"""
    streaming = codec_meta.get("streaming_decode", {})
    entries: list[_CodecStateEntry] = []

    for item in streaming.get("transformer_offsets", []):
        shape = tuple(int(d) for d in item["shape"])
        dtype = _resolve_state_dtype(item.get("dtype"), np.int32)
        entries.append(
            _build_state_entry(
                input_name=str(item["input_name"]),
                output_name=str(item["output_name"]),
                shape=shape,
                dtype=dtype,
                fill_value=0,
            )
        )

    for item in streaming.get("attention_caches", []):
        off_shape = tuple(int(d) for d in item["offset_shape"])
        kv_shape = tuple(int(d) for d in item["cache_shape"])
        pos_shape = tuple(int(d) for d in item["positions_shape"])
        off_dtype = _resolve_state_dtype(item.get("offset_dtype"), np.int32)
        kv_dtype = _resolve_state_dtype(item.get("cache_dtype"), np.float32)
        pos_dtype = _resolve_state_dtype(item.get("positions_dtype"), np.int32)
        entries.extend(
            (
                _build_state_entry(
                    input_name=str(item["offset_input_name"]),
                    output_name=str(item["offset_output_name"]),
                    shape=off_shape,
                    dtype=off_dtype,
                    fill_value=0,
                ),
                _build_state_entry(
                    input_name=str(item["cached_keys_input_name"]),
                    output_name=str(item["cached_keys_output_name"]),
                    shape=kv_shape,
                    dtype=kv_dtype,
                    fill_value=0,
                ),
                _build_state_entry(
                    input_name=str(item["cached_values_input_name"]),
                    output_name=str(item["cached_values_output_name"]),
                    shape=kv_shape,
                    dtype=kv_dtype,
                    fill_value=0,
                ),
                # 注意力位置缓存未写入槽位必须初始化为 -1（有符号补码全字节 0xFF），以屏蔽无效 KV 位置。
                _build_state_entry(
                    input_name=str(item["cached_positions_input_name"]),
                    output_name=str(item["cached_positions_output_name"]),
                    shape=pos_shape,
                    dtype=pos_dtype,
                    fill_value=-1,
                ),
            )
        )
    return tuple(entries)


class MossStreamingVocoder:
    """实现 ``StreamingVocoderStage`` 协议的 MOSS 48kHz 流式声码器。

    架构要点：
    1. **CUDA 路径（消除 1.12 GB/句 PCIe 状态拷贝）**：
       - 在独立非阻塞 ``CudaStream``（Stream 1）上运行，与主线程 LLM（Stream 0）真并行；
       - 为全部 52 个固定滑动窗状态（4 偏移 + 48 KV/位置缓存，约 24.22 MB）预分配单组初始显存槽
         ``_init_gpu_bank``，每块执行时通过 ``IoBinding`` 将状态输出留在 CUDA 显存池并直接作为下一块
         ``OrtValue`` 输入（绕过图内 ``/If`` 控制流导致的 CUDA Graph 限制）；
       - 仅每块输入 ``audio_codes``（几十至数百字节）和输出 ``audio`` 经过主机内存，状态 100%
         常驻显存，重置通过纯 GPU ``cudaMemsetAsync``（有符号位置缓存按真实字节数填 ``0xFF`` 即 ``-1``）零拷贝完成。
    2. **CPU / DML 路径**：
       - 使用按 P 核分区的 ``OrtGraphRunner``（CPU 开启 ``allow_spinning=True``）与预缓存输出表，
         彻底消除每块 ``session.get_outputs()`` 反射与多层列表展开。

    Args:
        bundle: MOSS 元数据与路径包。
        backend: 解析后的 Codec ONNX 后端（``cpu`` / ``cuda`` / ``dml`` / ``tensorrt``）。
        device_id: GPU 设备索引。
        intra_op_threads: CPU 线程分区分配给声码器的线程数。
        use_tf32: CUDA 下是否允许 TF32（严格无损默认 False）。
        warmup_chunk_sizes: 初始化预热覆盖的帧数集合（如 ``(1, 4)``）。
        graph_runner: 可选注入的 ``OrtGraphRunner``，供单元测试隔离使用。
    """

    def __init__(
        self,
        *,
        bundle: MossOnnxBundle,
        backend: Literal["cpu", "cuda", "dml", "tensorrt"],
        device_id: int = 0,
        intra_op_threads: int = 0,
        use_tf32: bool = False,
        warmup_chunk_sizes: tuple[int, ...] = (1, 4),
        graph_runner: OrtGraphRunner | None = None,
    ) -> None:
        self.bundle = bundle
        self.codec_meta = bundle.codec_meta
        self.backend = backend
        self.device_id = int(device_id)
        self.sample_rate = int(self.codec_meta["codec_config"]["sample_rate"])
        self.channels = int(self.codec_meta["codec_config"]["channels"])
        self.downsample_rate = int(self.codec_meta["codec_config"].get("downsample_rate", 3840))
        self.num_quantizers = int(self.codec_meta["codec_config"]["num_quantizers"])
        self._warmup_chunk_sizes = tuple(sorted({max(1, int(size)) for size in warmup_chunk_sizes}))

        self._state_entries = _parse_codec_state_entries(self.codec_meta)
        self._state_by_input = {entry.spec.input_name: entry for entry in self._state_entries}
        self._model_path = (bundle.codec_meta_path.parent / self.codec_meta["files"]["decode_step"]).resolve()

        self._stream: CudaStream | None = None
        self._cuda_session: Any | None = None
        self._init_gpu_bank: dict[str, Any] = {}
        self._gpu_states: dict[str, Any] = {}

        self._cpu_runner: OrtGraphRunner | None = None
        self._host_states: dict[str, np.ndarray] = {}
        self._providers: tuple[str, ...] = ()
        self._warmed_up = False
        self._closed = False

        try:
            if graph_runner is not None:
                self._cpu_runner = graph_runner
                self._providers = graph_runner.providers
                self.reset()
                return

            if backend == "cuda":
                self._init_cuda_state_session(use_tf32=use_tf32)
            else:
                self._init_host_runner(intra_op_threads=intra_op_threads, use_tf32=use_tf32)
            self.reset()
        except BaseException:
            self.close()
            raise

    @property
    def providers(self) -> tuple[str, ...]:
        """返回当前声码器会话实际激活的 ORT Provider 元组。"""
        return self._providers

    @property
    def uses_gpu_state_cache(self) -> bool:
        """返回当前声码器是否启用了 GPU 常驻状态直通 ``IoBinding``。"""
        return self._cuda_session is not None

    def _init_cuda_state_session(self, *, use_tf32: bool) -> None:
        """在独立非阻塞 ``CudaStream`` 上初始化 CUDA 会话与单组初始显存状态槽。"""
        import onnxruntime as ort

        self._stream = CudaStream(self.device_id)
        cfg = OrtSessionConfig(
            backend="cuda",
            device_id=self.device_id,
            intra_op_threads=1,
            inter_op_threads=1,
            allow_spinning=False,
            enable_mem_pattern=False,
            deterministic_compute=False,
            use_tf32=use_tf32,
            enable_cuda_graph=False,
            cuda_stream_ptr=self._stream.address,
        )
        self._cuda_session = OrtSessionFactory.create(self._model_path, cfg)
        self._providers = tuple(str(p) for p in self._cuda_session.get_providers())

        for entry in self._state_entries:
            shape = list(entry.spec.shape)
            dtype_cls = entry.spec.dtype.type
            self._init_gpu_bank[entry.spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                shape, dtype_cls, "cuda", self.device_id
            )

    def _init_host_runner(self, *, intra_op_threads: int, use_tf32: bool) -> None:
        """初始化 CPU / DML / TensorRT 路径的缓存式 ``OrtGraphRunner``。"""
        is_cpu = self.backend == "cpu"
        cfg = OrtSessionConfig(
            backend=self.backend,
            device_id=self.device_id,
            intra_op_threads=intra_op_threads if is_cpu else 1,
            inter_op_threads=1,
            # CPU 下开启 spinning 消除每个微算子的线程休眠唤醒抖动。
            allow_spinning=is_cpu,
            enable_mem_pattern=True,
            deterministic_compute=False,
            use_tf32=use_tf32,
        )
        self._cpu_runner = OrtGraphRunner(self._model_path, cfg)
        self._providers = self._cpu_runner.providers

    def _ensure_open(self) -> None:
        """卫语句拦截已关闭后的误用。"""
        if self._closed:
            raise RuntimeError("MossStreamingVocoder 已经关闭。")

    def _normalize_codes_chunk(self, codes: np.ndarray) -> np.ndarray:
        """将输入码本块统一规整为连续 ``[1, T, num_quantizers]`` ``int32`` 数组。"""
        arr = np.asarray(codes, dtype=np.int32)
        if arr.size == 0:
            return np.zeros((1, 0, self.num_quantizers), dtype=np.int32)
        if arr.ndim == 1:
            arr = arr.reshape(1, 1, -1)
        elif arr.ndim == 2:
            arr = arr[None, :, :]
        elif arr.ndim != 3 or arr.shape[0] != 1:
            raise ValueError(f"音频码本块形状必须为 [T, Q] 或 [1, T, Q]，实际为 {arr.shape}。")

        cols = int(arr.shape[2])
        if cols == self.num_quantizers:
            return np.ascontiguousarray(arr, dtype=np.int32)
        padded = np.zeros((1, arr.shape[1], self.num_quantizers), dtype=np.int32)
        copy_cols = min(cols, self.num_quantizers)
        padded[:, :, :copy_cols] = arr[:, :, :copy_cols]
        return padded

    def warmup(self) -> None:
        """在唯一持久 Vocoder 线程中预热首包与稳态分块形状，避免首请求抖动。"""
        self._ensure_open()
        if self._warmed_up:
            return

        # 依次预热首块（1 帧）与稳态块（如 4 帧），让 cuDNN 启发式算法缓存就绪。
        for frame_count in self._warmup_chunk_sizes:
            self.reset()
            dummy = np.zeros((frame_count, self.num_quantizers), dtype=np.int32)
            self.decode_chunk(dummy, frame_offset=0, is_final=False)
        self.reset()
        self._warmed_up = True

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """重置声码器内部全部 52 个流式缓存状态，或恢复指定主机状态快照。

        Args:
            initial_state: 可选状态字典；为空时清零偏移/KV 并以 ``-1`` 填充位置缓存。
        """
        self._ensure_open()
        if self._cuda_session is not None:
            self._reset_cuda_states(initial_state)
            return

        if initial_state is not None:
            self._host_states = {
                entry.spec.input_name: np.ascontiguousarray(
                    initial_state[entry.spec.input_name], dtype=entry.spec.dtype
                )
                for entry in self._state_entries
            }
            return

        self._host_states = {
            entry.spec.input_name: (
                np.full(entry.spec.shape, entry.fill_value, dtype=entry.spec.dtype)
                if entry.fill_value != 0
                else np.zeros(entry.spec.shape, dtype=entry.spec.dtype)
            )
            for entry in self._state_entries
        }

    def _reset_cuda_states(self, initial_state: dict[str, np.ndarray] | None) -> None:
        """在独立非阻塞流上通过纯 GPU ``memset_async``（0 / 0xFF）或原地更新重置初始状态槽。"""
        assert self._stream is not None
        self._stream.activate()
        if initial_state is None:
            for entry in self._state_entries:
                dst_ptr = int(self._init_gpu_bank[entry.spec.input_name].data_ptr())
                # 有符号整型（int8/16/32/64）的 -1 在补码下每字节均为 0xFF，按真实字节数零拷贝填充。
                fill_byte = _resolve_memset_fill_byte(entry)
                self._stream.memset_async(dst_ptr, fill_byte, entry.nbytes)
            self._stream.synchronize()
            self._gpu_states = dict(self._init_gpu_bank)
            return

        for entry in self._state_entries:
            arr = np.ascontiguousarray(initial_state[entry.spec.input_name], dtype=entry.spec.dtype)
            self._init_gpu_bank[entry.spec.input_name].update_inplace(arr)
        self._gpu_states = dict(self._init_gpu_bank)

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """增量解码一批 MOSS 16 通道音频码本帧并返回单声道 ``float32`` PCM。

        Args:
            codes_or_latent: 形状为 ``[T, 16]``（或 ``[1, T, 16]``）的 ``int32`` 音频码本块。
            frame_offset: 当前块首帧在本次请求中的偏移（供协议兼容与诊断）。
            is_final: 是否为最后一块。

        Returns:
            连续一维 ``float32`` 单声道 48kHz PCM 波形数组。
        """
        _ = frame_offset, is_final
        self._ensure_open()
        codes = self._normalize_codes_chunk(codes_or_latent)
        frame_count = int(codes.shape[1])
        if frame_count <= 0:
            return np.zeros((0,), dtype=np.float32)

        lengths = np.asarray([frame_count], dtype=np.int32)
        if self._cuda_session is not None:
            audio, audio_length = self._run_cuda_step(codes, lengths)
        else:
            audio, audio_length = self._run_host_step(codes, lengths)

        if audio_length <= 0:
            return np.zeros((0,), dtype=np.float32)
        return merge_audio_channels_to_mono(audio[0, :, :audio_length])

    def _run_cuda_step(self, codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, int]:
        """在独立非阻塞流上执行一步 GPU 状态常驻解码，全部 52 个状态零 PCIe 拷贝直通下一块。"""
        assert self._cuda_session is not None and self._stream is not None
        self._stream.activate()
        binding = self._cuda_session.io_binding()
        binding.bind_cpu_input("audio_codes", codes)
        binding.bind_cpu_input("audio_code_lengths", lengths)
        for entry in self._state_entries:
            binding.bind_ortvalue_input(entry.spec.input_name, self._gpu_states[entry.spec.input_name])

        # 仅将音频波形与长度输出绑定到主机，52 个循环状态全部保留在 CUDA 设备显存池中。
        binding.bind_output("audio", "cpu", 0)
        binding.bind_output("audio_lengths", "cpu", 0)
        for entry in self._state_entries:
            binding.bind_output(entry.spec.output_name, "cuda", self.device_id)

        self._cuda_session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        outputs = binding.get_outputs()
        audio = outputs[0].numpy()
        audio_length = int(outputs[1].numpy().reshape(-1)[0])
        for idx, entry in enumerate(self._state_entries):
            self._gpu_states[entry.spec.input_name] = outputs[2 + idx]
        return audio, audio_length

    def _run_host_step(self, codes: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, int]:
        """在 CPU/DML 路径执行一步解码，利用预缓存映射零反射更新全部循环状态。"""
        assert self._cpu_runner is not None
        feeds: dict[str, object] = {
            "audio_codes": codes,
            "audio_code_lengths": lengths,
        }
        feeds.update(self._host_states)
        named_outputs = self._cpu_runner.run(feeds, keep_outputs_on_device=False)
        for entry in self._state_entries:
            self._host_states[entry.spec.input_name] = np.asarray(named_outputs[entry.spec.output_name])
        audio = np.asarray(named_outputs["audio"], dtype=np.float32)
        audio_length = int(np.asarray(named_outputs["audio_lengths"], dtype=np.int32).reshape(-1)[0])
        return audio, audio_length

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """导出当前全部 52 个声码器状态张量的主机独立副本。

        Returns:
            输入状态名到 ``np.ndarray`` 独立副本的字典。
        """
        self._ensure_open()
        if self._cuda_session is not None:
            return {
                entry.spec.input_name: np.asarray(self._gpu_states[entry.spec.input_name].numpy()).copy()
                for entry in self._state_entries
            }
        return {name: arr.copy() for name, arr in self._host_states.items()}

    def close(self) -> None:
        """按严格逆序幂等释放 CUDA 状态引用、ONNX 会话与独立 ``CudaStream``。"""
        if self._closed:
            return
        self._closed = True

        if self._stream is not None:
            try:
                self._stream.synchronize()
            except Exception:
                pass

        self._gpu_states.clear()
        self._init_gpu_bank.clear()
        self._cuda_session = None
        self._host_states.clear()

        if self._cpu_runner is not None:
            self._cpu_runner.close()
            self._cpu_runner = None

        if self._stream is not None:
            self._stream.close()
            self._stream = None


__all__ = ["MossStreamingVocoder"]
