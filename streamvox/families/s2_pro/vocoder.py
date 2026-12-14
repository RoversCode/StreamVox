"""S2-Pro 44.1kHz DAC 编码器与同进程流式声码器（按 Stage 拆分确定性与 GPU 状态乒乓）。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

from ...backends.cuda import CudaStream, PinnedBuffer
from ...backends.device import PrecisionPolicy
from ...backends.ort.graph_runner import OrtGraphRunner, StateTensorSpec
from ...backends.ort.session import OrtSessionConfig, OrtSessionFactory
from ...utils.log import logger

# 在 initial_vocoder_state 中透传单参考预热尾帧的保留键名，确保与 24 个 ONNX 状态张量无冲突。
DECODER_TAIL_CODES_KEY = "__decoder_tail_codes__"

_ORT_DTYPE_MAP: dict[str, np.dtype] = {
    "tensor(float)": np.dtype(np.float32),
    "tensor(float16)": np.dtype(np.float16),
    "tensor(double)": np.dtype(np.float64),
    "tensor(int64)": np.dtype(np.int64),
    "tensor(int32)": np.dtype(np.int32),
}


@dataclass(frozen=True, slots=True)
class CodecMetaConfig:
    """从 ``codec_true_streaming_meta.json`` 解析的声码器几何与状态规格。"""

    sample_rate: int
    frame_length: int
    hop_length: int
    num_codebooks: int
    stream_code_frames: int
    state_specs: tuple[StateTensorSpec, ...]


def _ceil_div(numerator: int, denominator: int) -> int:
    """整型向上整除。"""
    return -(-int(numerator) // int(denominator))


def _ort_type_to_dtype(type_name: str) -> np.dtype:
    """将 ONNX Runtime 张量类型字符串映射为 NumPy dtype。"""
    dtype = _ORT_DTYPE_MAP.get(type_name)
    if dtype is None:
        raise ValueError(f"不支持的 ONNX Runtime 张量类型：{type_name!r}")
    return dtype


def load_codec_meta(meta_path: Path) -> CodecMetaConfig:
    """读取 S2-Pro 真流式声码器元数据并构建循环状态规格列表。

    Args:
        meta_path: ``codec_true_streaming_meta.json`` 文件路径。

    Returns:
        包含采样率、帧长、流式窗口帧数与 24 项状态张量规格的 ``CodecMetaConfig``。
    """
    payload = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    raw_specs = payload.get("decode_state_specs", [])
    specs = tuple(
        StateTensorSpec(
            input_name=str(item["name"]),
            output_name=f"{item['name']}_out",
            shape=tuple(int(dim) for dim in item["shape"]),
            dtype=np.dtype(str(item["dtype"])),
        )
        for item in raw_specs
    )
    return CodecMetaConfig(
        sample_rate=int(payload["sample_rate"]),
        frame_length=int(payload["frame_length"]),
        hop_length=int(payload["hop_length"]),
        num_codebooks=int(payload["num_codebooks"]),
        stream_code_frames=int(payload["stream_code_frames"]),
        state_specs=specs,
    )


def build_encoder_session_config(
    *,
    backend: Literal["cpu", "cuda", "dml", "tensorrt"],
    device_id: int = 0,
    precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
    intra_op_threads: int = 0,
) -> OrtSessionConfig:
    """构建 ``CodecEncoder`` 会话配置（强制开启确定性计算，防止参考音频离散 VQ 码本跳变）。

    Args:
        backend: 已解析的 ONNX Runtime 后端名称。
        device_id: 目标 GPU 索引。
        precision: 运行期精度门禁策略（编码器任何档位均强制保持 ``deterministic_compute=True``）。
        intra_op_threads: CPU 算子内线程数，0 表示使用默认值。

    Returns:
        配置完成的 ``OrtSessionConfig``。
    """
    _ = precision
    return OrtSessionConfig(
        backend=backend,
        device_id=int(device_id),
        intra_op_threads=int(intra_op_threads),
        inter_op_threads=1,
        enable_mem_pattern=True,
        # 业务关键契约：离散 VQ 量化对浮点原子归约极度敏感，编码器必须强制确定性以保证参考音色码本可复现。
        deterministic_compute=True,
        use_tf32=False,
        enable_cuda_graph=False,
    )


def build_decoder_session_config(
    *,
    backend: Literal["cpu", "cuda", "dml", "tensorrt"],
    device_id: int = 0,
    precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
    cuda_stream_ptr: int | None = None,
    intra_op_threads: int = 0,
) -> OrtSessionConfig:
    """构建 ``CodecDecoder`` 会话配置（仅 ``STRICT_FP32`` 开启确定性，常规档释放 cuDNN 最快核）。

    Args:
        backend: 已解析的 ONNX Runtime 后端名称。
        device_id: 目标 GPU 索引。
        precision: 运行期精度门禁策略；仅 ``PrecisionPolicy.STRICT_FP32`` 开启 ``deterministic_compute=True``。
        cuda_stream_ptr: CUDA 后端绑定的独立非阻塞 ``CudaStream`` 整数句柄。
        intra_op_threads: CPU 算子内线程数，0 表示使用默认值。

    Returns:
        配置完成的 ``OrtSessionConfig``。
    """
    return OrtSessionConfig(
        backend=backend,
        device_id=int(device_id),
        intra_op_threads=int(intra_op_threads),
        inter_op_threads=1,
        enable_mem_pattern=True,
        # 声码器输出连续波形，非 STRICT_FP32 档关闭确定性归约以启用 cuDNN 最快卷积核。
        deterministic_compute=(precision == PrecisionPolicy.STRICT_FP32),
        use_tf32=False,
        # codec_decode_stream.onnx 内部 post-transformer 依赖 cache_len 做动态 Concat 分配，
        # 不适合 ORT CUDA Graph 捕获，改由固定 GPU OrtValue 双槽乒乓 IO Binding 实现零状态拷贝。
        enable_cuda_graph=False,
        cuda_stream_ptr=cuda_stream_ptr if backend == "cuda" else None,
    )


class S2ProCodecEncoder:
    """封装 44.1kHz 参考音频 VQ 编码器（强制确定性计算，统一经 ``OrtGraphRunner`` 执行）。

    Args:
        model_path: ``codec_encode.onnx`` 路径。
        meta: 声码器几何元数据。
        backend: 解析后的 ONNX 后端名称。
        device_id: GPU 索引。
        precision: 运行期精度策略。
        intra_op_threads: 可选 CPU 线程数。
    """

    def __init__(
        self,
        model_path: Path,
        meta: CodecMetaConfig,
        *,
        backend: Literal["cpu", "cuda", "dml", "tensorrt"],
        device_id: int = 0,
        precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
        intra_op_threads: int = 0,
    ) -> None:
        self.meta = meta
        self.session_config = build_encoder_session_config(
            backend=backend,
            device_id=device_id,
            precision=precision,
            intra_op_threads=intra_op_threads,
        )
        self._runner = OrtGraphRunner(Path(model_path), self.session_config)
        self.providers: tuple[str, ...] = self._runner.providers
        self.encode_input_dtype = _ort_type_to_dtype(self._runner.session.get_inputs()[0].type)  # type: ignore[union-attr]
        self._closed = False
        logger.info(
            "[s2-pro] Codec Encoder 就绪：backend=%s, deterministic=%s, dtype=%s",
            backend,
            self.session_config.deterministic_compute,
            self.encode_input_dtype.name,
        )

    def encode_audio(
        self,
        audio: np.ndarray,
        audio_lengths: np.ndarray | None = None,
    ) -> np.ndarray:
        """将单声道参考音频编码为离散 10 码本序列 ``(1, num_codebooks, T)``。

        Args:
            audio: 一维 ``[T]``、二维 ``[1, T]`` 或三维 ``[1, 1, T]`` 波形数组。
            audio_lengths: 可选有效采样点长度数组 ``[1]``；为空时自动取输入长度。

        Returns:
            形状为 ``(1, num_codebooks, valid_frames)`` 的 ``int64`` 连续码本数组。
        """
        if self._closed:
            raise RuntimeError("S2ProCodecEncoder 已关闭。")

        arr = np.asarray(audio, dtype=self.encode_input_dtype)
        if arr.ndim == 1:
            arr = arr.reshape(1, 1, -1)
        elif arr.ndim == 2 and arr.shape[0] == 1:
            arr = arr.reshape(1, 1, -1)
        if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] != 1:
            raise ValueError(f"期望音频形状为 [1, 1, T]，实际为 {tuple(arr.shape)}。")

        sample_count = int(arr.shape[-1])
        lengths_np = (
            np.asarray([sample_count], dtype=np.int64)
            if audio_lengths is None
            else np.asarray(audio_lengths, dtype=np.int64)
        )

        # 编码器要求输入长度按 frame_length (2048) 对齐；在运行时补零并按输出有效帧数裁剪。
        padded_len = _ceil_div(sample_count, self.meta.frame_length) * self.meta.frame_length
        if padded_len != sample_count:
            padded = np.zeros((1, 1, padded_len), dtype=self.encode_input_dtype)
            padded[..., :sample_count] = arr
            audio_feed = padded
        else:
            audio_feed = np.ascontiguousarray(arr)

        outputs = self._runner.run({"audio": audio_feed, "audio_lengths": lengths_np})
        indices_raw = np.asarray(outputs[self._runner.output_names[0]], dtype=np.int64)
        valid_frames = int(np.asarray(outputs[self._runner.output_names[1]]).reshape(-1)[0])
        return np.ascontiguousarray(indices_raw[..., :valid_frames], dtype=np.int64)

    def close(self) -> None:
        """幂等释放编码器 ONNX 会话资源。"""
        if self._closed:
            return
        self._closed = True
        self._runner.close()


class S2ProStreamingVocoder:
    """S2-Pro 同进程流式声码器，实现 ``StreamingVocoderStage`` 协议。

    核心架构：
    1. 彻底废除跨进程 ``multiprocessing(spawn)`` Worker 与管道 pickle 序列化；
    2. CUDA 下在独立非阻塞 ``CudaStream`` 上构建 24 个状态张量的 GPU ``OrtValue`` 双槽乒乓
       （Slot A <-> Slot B），流式解码期间状态 100% 驻留显存，零 H2D/D2H/D2D 拷贝；
    3. 支持通过 ``DECODER_TAIL_CODES_KEY`` 无缝接续参考音频预热尾帧，并在解码输出中精确裁掉
       预热尾帧对应的采样点，配合 ``ChunkPolicy(initial_buffered_frames=tail_frames)`` 实现比特级等价首包提速。

    Args:
        model_path: ``codec_decode_stream.onnx`` 文件路径。
        meta: 声码器几何与状态规格。
        backend: 已解析的 ONNX 后端名称。
        device_id: GPU 索引。
        precision: 运行期精度策略。
        stream: CUDA 后端专用的独立非阻塞 ``CudaStream``（由外部运行时统一管理生命周期）。
        intra_op_threads: CPU 算子内线程数。
    """

    def __init__(
        self,
        model_path: Path,
        meta: CodecMetaConfig,
        *,
        backend: Literal["cpu", "cuda", "dml", "tensorrt"],
        device_id: int = 0,
        precision: PrecisionPolicy = PrecisionPolicy.LOSSLESS,
        stream: CudaStream | None = None,
        intra_op_threads: int = 0,
    ) -> None:
        self.meta = meta
        self.sample_rate = int(meta.sample_rate)
        self.frame_length = int(meta.frame_length)
        self.num_codebooks = int(meta.num_codebooks)
        self.stream_code_frames = int(meta.stream_code_frames)
        self.backend = backend
        self.device_id = int(device_id)
        self._stream = stream if backend == "cuda" else None
        self._use_cuda_pingpong = backend == "cuda" and self._stream is not None
        self._closed = False
        self._failed = False
        self._warmed_up = False

        self.session_config = build_decoder_session_config(
            backend=backend,
            device_id=device_id,
            precision=precision,
            cuda_stream_ptr=self._stream.address if self._stream is not None else None,
            intra_op_threads=intra_op_threads,
        )

        self._session: object | None = None
        self._cpu_runner: OrtGraphRunner | None = None
        self._output_names: tuple[str, ...] = ()
        self._state_specs: tuple[StateTensorSpec, ...] = meta.state_specs
        self._audio_out_name = "audio_chunk"
        self._valid_samples_out_name = "valid_samples"
        self._audio_dtype = np.dtype(np.float32)

        # GPU 乒乓模式专属资源（所有 24 项状态张量常驻显存，流式热路径零状态回传）。
        self._dev_indices: object | None = None
        self._dev_valid_frames: object | None = None
        self._dev_audio: object | None = None
        self._dev_valid_samples: object | None = None
        self._state_slot_a: dict[str, object] = {}
        self._state_slot_b: dict[str, object] = {}
        self._host_indices: PinnedBuffer | None = None
        self._host_valid_frames: PinnedBuffer | None = None
        self._host_audio: PinnedBuffer | None = None
        self._host_valid_samples: PinnedBuffer | None = None
        self._host_states: dict[str, PinnedBuffer] = {}
        self._binding_0: object | None = None
        self._binding_1: object | None = None
        self._run_options: object | None = None
        self._active_slot = 0

        # CPU / DML 模式复用缓冲。
        self._cpu_states: dict[str, np.ndarray] = {}
        self._cpu_feeds: dict[str, np.ndarray] = {}

        # 流式尾帧拼接与裁样状态（跨 chunk 维持严格 21 帧窗口对齐）。
        self._pending_codes = np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
        self._discard_frames = 0

        try:
            self._init_backend_resources(Path(model_path))
        except BaseException:
            self.close()
            raise

    def _init_backend_resources(self, model_path: Path) -> None:
        """按 CUDA 乒乓或 CPU/DML 路径初始化推理会话与预分配缓冲。"""
        if self._use_cuda_pingpong:
            self._init_cuda_pingpong(model_path)
            return

        runner = OrtGraphRunner(model_path, self.session_config)
        self._cpu_runner = runner
        self.providers: tuple[str, ...] = runner.providers
        self._output_names = runner.output_names
        self._bind_output_metadata(runner.session)
        self._cpu_feeds = {
            "indices_chunk": np.zeros((1, self.num_codebooks, self.stream_code_frames), dtype=np.int64),
            "valid_frames": np.zeros((1,), dtype=np.int64),
        }
        self._reset_cpu_states_zero()
        logger.info(
            "[s2-pro] Codec Decoder 就绪（%s 模式，deterministic=%s）",
            self.backend,
            self.session_config.deterministic_compute,
        )

    def _bind_output_metadata(self, session: object) -> None:
        """从真实 ONNX 图元数据对齐音频输出名、dtype 以及 24 个状态输出张量名。"""
        outputs = list(session.get_outputs())  # type: ignore[attr-defined]
        if len(outputs) < 2 + len(self.meta.state_specs):
            raise RuntimeError(
                f"codec_decode_stream.onnx 输出数不足：期望至少 {2 + len(self.meta.state_specs)}，实际 {len(outputs)}。"
            )
        self._audio_out_name = str(outputs[0].name)
        self._valid_samples_out_name = str(outputs[1].name)
        self._audio_dtype = _ort_type_to_dtype(str(outputs[0].type))
        aligned_specs = [
            StateTensorSpec(
                input_name=spec.input_name,
                output_name=str(out_meta.name),
                shape=spec.shape,
                dtype=spec.dtype,
            )
            for spec, out_meta in zip(self.meta.state_specs, outputs[2:], strict=False)
        ]
        self._state_specs = tuple(aligned_specs)

    def _init_cuda_pingpong(self, model_path: Path) -> None:
        """在独立非阻塞 ``CudaStream`` 上初始化 GPU 常驻双槽状态与固定 ``IoBinding``。"""
        assert self._stream is not None
        import onnxruntime as ort

        session = OrtSessionFactory.create(model_path, self.session_config)
        self._session = session
        self.providers = tuple(str(item) for item in session.get_providers())  # type: ignore[attr-defined]
        self._output_names = tuple(str(item.name) for item in session.get_outputs())  # type: ignore[attr-defined]
        self._bind_output_metadata(session)

        audio_samples = self.stream_code_frames * self.frame_length
        self._dev_indices = ort.OrtValue.ortvalue_from_shape_and_type(
            [1, self.num_codebooks, self.stream_code_frames], np.int64, "cuda", self.device_id
        )
        self._dev_valid_frames = ort.OrtValue.ortvalue_from_shape_and_type([1], np.int64, "cuda", self.device_id)
        self._dev_audio = ort.OrtValue.ortvalue_from_shape_and_type(
            [1, 1, audio_samples], self._audio_dtype.type, "cuda", self.device_id
        )
        self._dev_valid_samples = ort.OrtValue.ortvalue_from_shape_and_type([1], np.int64, "cuda", self.device_id)

        self._host_indices = self._stream.allocate_host((1, self.num_codebooks, self.stream_code_frames), np.int64)
        self._host_valid_frames = self._stream.allocate_host((1,), np.int64)
        self._host_audio = self._stream.allocate_host((1, 1, audio_samples), self._audio_dtype)
        self._host_valid_samples = self._stream.allocate_host((1,), np.int64)

        for spec in self._state_specs:
            self._state_slot_a[spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(spec.shape), spec.dtype.type, "cuda", self.device_id
            )
            self._state_slot_b[spec.input_name] = ort.OrtValue.ortvalue_from_shape_and_type(
                list(spec.shape), spec.dtype.type, "cuda", self.device_id
            )
            self._host_states[spec.input_name] = self._stream.allocate_host(spec.shape, spec.dtype)

        self._binding_0 = self._build_cuda_binding(self._state_slot_a, self._state_slot_b)
        self._binding_1 = self._build_cuda_binding(self._state_slot_b, self._state_slot_a)

        run_opts = ort.RunOptions()
        # 禁用 ORT 默认整卡同步，确保 AR（Stream 0）与声码器（Stream 1）真并行重叠。
        run_opts.add_run_config_entry("disable_synchronize_execution_providers", "1")
        self._run_options = run_opts
        self._reset_cuda_states_zero()
        logger.info(
            "[s2-pro] Codec Decoder 就绪（CUDA GPU 双槽乒乓模式，deterministic=%s，dtype=%s）",
            self.session_config.deterministic_compute,
            self._audio_dtype.name,
        )

    def _build_cuda_binding(self, src_states: dict[str, object], dst_states: dict[str, object]) -> object:
        """构建一套固定显存地址的 ``IoBinding``，避免逐块重绑与状态回拷。"""
        assert self._session is not None
        binding = self._session.io_binding()  # type: ignore[attr-defined]
        binding.bind_ortvalue_input("indices_chunk", self._dev_indices)
        binding.bind_ortvalue_input("valid_frames", self._dev_valid_frames)
        binding.bind_ortvalue_output(self._audio_out_name, self._dev_audio)
        binding.bind_ortvalue_output(self._valid_samples_out_name, self._dev_valid_samples)
        for spec in self._state_specs:
            binding.bind_ortvalue_input(spec.input_name, src_states[spec.input_name])
            binding.bind_ortvalue_output(spec.output_name, dst_states[spec.input_name])
        return binding

    def _guard_ready(self) -> None:
        """卫语句校验声码器未关闭且未进入流同步故障毒化态。"""
        if self._closed:
            raise RuntimeError("S2ProStreamingVocoder 已关闭。")
        if self._failed:
            raise RuntimeError("S2ProStreamingVocoder 曾发生 CUDA 流同步失败，禁止复用残留缓冲。")

    def _drain_after_failure(self, error: BaseException) -> None:
        """入队或前向异常后排空独立 CUDA 流，防止在途 DMA 与下次请求锁页缓冲冲突。"""
        if self._stream is None:
            return
        try:
            self._stream.synchronize()
        except BaseException as cleanup_error:
            self._failed = True
            error.add_note(f"S2-Pro 声码器故障后排空 CUDA 流失败，已毒化禁止复用：{cleanup_error}")

    def _reset_cuda_states_zero(self) -> None:
        """在 GPU 端通过 ``cudaMemsetAsync`` 零拷贝清零 24 个状态槽位 A。"""
        assert self._stream is not None
        self._stream.activate()
        try:
            for spec in self._state_specs:
                pinned = self._host_states[spec.input_name]
                if pinned.nbytes > 0:
                    dst_ptr = int(self._state_slot_a[spec.input_name].data_ptr())  # type: ignore[attr-defined]
                    self._stream.memset_async(dst_ptr, 0, pinned.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise
        self._active_slot = 0

    def _load_cuda_states(self, host_states: dict[str, np.ndarray]) -> None:
        """通过锁页缓冲将主机预热状态一次性异步拷贝到显存槽位 A。"""
        assert self._stream is not None
        missing = [spec.input_name for spec in self._state_specs if spec.input_name not in host_states]
        if missing:
            raise ValueError(f"声码器初始状态缺少张量：{missing}")

        prepared: list[tuple[StateTensorSpec, np.ndarray]] = []
        for spec in self._state_specs:
            arr = np.asarray(host_states[spec.input_name], dtype=spec.dtype)
            if tuple(arr.shape) != spec.shape:
                raise ValueError(
                    f"声码器状态 {spec.input_name} 形状不匹配：期望 {spec.shape}，实际 {tuple(arr.shape)}。"
                )
            prepared.append((spec, arr))

        self._stream.activate()
        try:
            for spec, arr in prepared:
                pinned = self._host_states[spec.input_name]
                np.copyto(pinned.array, arr)
                dst_ptr = int(self._state_slot_a[spec.input_name].data_ptr())  # type: ignore[attr-defined]
                self._stream.copy_h2d_async(dst_ptr, pinned.data_ptr, pinned.nbytes)
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        try:
            self._stream.synchronize()
        except BaseException:
            # 同步失败无法确认设备是否仍在读取锁页缓冲，必须置毒化位阻断后续复用。
            self._failed = True
            raise
        self._active_slot = 0

    def _reset_cpu_states_zero(self) -> None:
        """在 CPU/DML 路径清零全部 24 个循环状态数组。"""
        self._cpu_states = {spec.input_name: np.zeros(spec.shape, dtype=spec.dtype) for spec in self._state_specs}
        for spec in self._state_specs:
            self._cpu_feeds[spec.input_name] = self._cpu_states[spec.input_name]

    def _load_cpu_states(self, host_states: dict[str, np.ndarray]) -> None:
        """在 CPU/DML 路径校验并载入预热初始状态。"""
        missing = [spec.input_name for spec in self._state_specs if spec.input_name not in host_states]
        if missing:
            raise ValueError(f"声码器初始状态缺少张量：{missing}")
        for spec in self._state_specs:
            arr = np.asarray(host_states[spec.input_name], dtype=spec.dtype)
            if tuple(arr.shape) != spec.shape:
                raise ValueError(
                    f"声码器状态 {spec.input_name} 形状不匹配：期望 {spec.shape}，实际 {tuple(arr.shape)}。"
                )
            self._cpu_states[spec.input_name][...] = arr
            self._cpu_feeds[spec.input_name] = self._cpu_states[spec.input_name]

    def _normalize_tail_codes(self, tail_codes: np.ndarray | None) -> np.ndarray:
        """将尾帧码本统一规整为 ``(1, num_codebooks, T_tail)``。"""
        if tail_codes is None:
            return np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
        arr = np.asarray(tail_codes, dtype=np.int64)
        if arr.size == 0:
            return np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
        if arr.ndim == 2:
            if arr.shape[0] != self.num_codebooks:
                raise ValueError(f"decoder_tail_codes 形状应为 ({self.num_codebooks}, T)，实际为 {arr.shape}。")
            arr = arr[None, ...]
        if arr.ndim != 3 or arr.shape[0] != 1 or arr.shape[1] != self.num_codebooks:
            raise ValueError(f"decoder_tail_codes 形状非法：{arr.shape}。")
        return np.ascontiguousarray(arr, dtype=np.int64)

    def _normalize_chunk_codes(self, codes: np.ndarray) -> np.ndarray:
        """将 ``decode_chunk`` 输入规整为 ``(1, num_codebooks, T)``。

        约定：2D 输入始终为时间优先 ``(T, num_codebooks)``（与 ``ChunkScheduler`` 堆叠输出完全一致，
        规避 ``T == num_codebooks`` 时的方向歧义）；3D 输入为原生通道优先 ``(1, num_codebooks, T)``。
        """
        arr = np.asarray(codes, dtype=np.int64)
        if arr.ndim == 2:
            if arr.shape[1] != self.num_codebooks:
                raise ValueError(f"期望 2D 帧块形状为 (T, {self.num_codebooks})，实际为 {arr.shape}。")
            return np.ascontiguousarray(arr.T[None, ...], dtype=np.int64)
        if arr.ndim == 3 and arr.shape[0] == 1 and arr.shape[1] == self.num_codebooks:
            return np.ascontiguousarray(arr, dtype=np.int64)
        raise ValueError(
            f"期望码本块形状为 (T, {self.num_codebooks}) 或 (1, {self.num_codebooks}, T)，实际为 {arr.shape}。"
        )

    def warmup(self) -> None:
        """在唯一持久 Vocoder 线程中预热声码器与双槽绑定，消除首包算法探测抖动。"""
        self._guard_ready()
        if self._warmed_up:
            return
        self.reset(None)
        zero_window = np.zeros((1, self.num_codebooks, self.stream_code_frames), dtype=np.int64)
        # 连续预热两步以同时拉热 CUDA 双槽绑定（Slot A->B 与 Slot B->A）及 cuDNN 算子缓存。
        self._run_single_window(zero_window, self.stream_code_frames)
        if self._use_cuda_pingpong:
            self._run_single_window(zero_window, self.stream_code_frames)
        self.reset(None)
        self._warmed_up = True

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """重置或载入预热声码器状态及可选预热尾帧。

        Args:
            initial_state: 可选状态映射；除 24 项循环状态张量外，支持携带
                ``DECODER_TAIL_CODES_KEY`` 注入参考音频预热残留尾帧。
        """
        self._guard_ready()

        tail_codes: np.ndarray | None = None
        state_tensors: dict[str, np.ndarray] = {}
        if initial_state:
            tail_codes = initial_state.get(DECODER_TAIL_CODES_KEY)
            state_tensors = {k: v for k, v in initial_state.items() if k != DECODER_TAIL_CODES_KEY}

        if self._use_cuda_pingpong:
            if state_tensors:
                self._load_cuda_states(state_tensors)
            else:
                self._reset_cuda_states_zero()
        else:
            if state_tensors:
                self._load_cpu_states(state_tensors)
            else:
                self._reset_cpu_states_zero()

        normalized_tail = self._normalize_tail_codes(tail_codes)
        self._pending_codes = normalized_tail.copy()
        self._discard_frames = int(normalized_tail.shape[-1])

    def _run_cuda_window(self, window_codes: np.ndarray, valid_frames: int) -> np.ndarray:
        """在独立非阻塞 CUDA 流上执行单窗双槽乒乓解码，并做好故障排空与毒化保护。"""
        assert (
            self._stream is not None
            and self._session is not None
            and self._host_indices is not None
            and self._host_valid_frames is not None
            and self._host_audio is not None
            and self._host_valid_samples is not None
            and self._dev_indices is not None
            and self._dev_valid_frames is not None
            and self._dev_audio is not None
            and self._dev_valid_samples is not None
        )
        chunk_frames = int(window_codes.shape[-1])
        self._stream.activate()
        try:
            if chunk_frames < self.stream_code_frames:
                self._host_indices.array.fill(0)
            self._host_indices.array[..., :chunk_frames] = window_codes
            self._host_valid_frames.array[0] = int(valid_frames)

            self._stream.copy_h2d_async(
                int(self._dev_indices.data_ptr()),  # type: ignore[attr-defined]
                self._host_indices.data_ptr,
                self._host_indices.nbytes,
            )
            self._stream.copy_h2d_async(
                int(self._dev_valid_frames.data_ptr()),  # type: ignore[attr-defined]
                self._host_valid_frames.data_ptr,
                self._host_valid_frames.nbytes,
            )

            binding = self._binding_0 if self._active_slot == 0 else self._binding_1
            self._session.run_with_iobinding(binding, self._run_options)  # type: ignore[attr-defined]

            self._stream.copy_d2h_async(
                self._host_audio.data_ptr,
                int(self._dev_audio.data_ptr()),  # type: ignore[attr-defined]
                self._host_audio.nbytes,
            )
            self._stream.copy_d2h_async(
                self._host_valid_samples.data_ptr,
                int(self._dev_valid_samples.data_ptr()),  # type: ignore[attr-defined]
                self._host_valid_samples.nbytes,
            )
        except BaseException as error:
            self._drain_after_failure(error)
            raise

        try:
            self._stream.synchronize()
        except BaseException:
            # 同步失败无法确认设备是否仍在写锁页输出缓冲，必须置毒化位阻断后续复用。
            self._failed = True
            raise

        self._active_slot ^= 1
        valid_samples = int(self._host_valid_samples.array[0])
        return np.array(self._host_audio.array[..., :valid_samples].reshape(-1), dtype=np.float32, copy=True)

    def _run_single_window(self, window_codes: np.ndarray, valid_frames: int) -> np.ndarray:
        """执行单次固定窗口（<= ``stream_code_frames``）流式声码器前向。"""
        chunk_frames = int(window_codes.shape[-1])
        if chunk_frames > self.stream_code_frames:
            raise ValueError(f"单窗帧数 {chunk_frames} 超过 stream_code_frames={self.stream_code_frames}。")

        if self._use_cuda_pingpong:
            return self._run_cuda_window(window_codes, valid_frames)

        assert self._cpu_runner is not None
        if chunk_frames < self.stream_code_frames:
            self._cpu_feeds["indices_chunk"].fill(0)
        self._cpu_feeds["indices_chunk"][..., :chunk_frames] = window_codes
        self._cpu_feeds["valid_frames"][0] = int(valid_frames)

        outputs = self._cpu_runner.run(self._cpu_feeds)
        audio = np.asarray(outputs[self._audio_out_name], dtype=np.float32)
        valid_samples = int(np.asarray(outputs[self._valid_samples_out_name]).reshape(-1)[0])
        for spec in self._state_specs:
            self._cpu_states[spec.input_name][...] = np.asarray(outputs[spec.output_name], dtype=spec.dtype)
        return np.ascontiguousarray(audio[..., :valid_samples].reshape(-1), dtype=np.float32)

    def _drop_discard_samples(self, audio: np.ndarray, window_frames: int) -> np.ndarray:
        """裁去仅用于续接状态而不应播出的参考预热尾帧采样点。"""
        if self._discard_frames <= 0:
            return audio
        drop_frames = min(self._discard_frames, int(window_frames))
        self._discard_frames -= drop_frames
        drop_samples = min(drop_frames * self.frame_length, int(audio.size))
        return audio[drop_samples:]

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """按 21 帧真流式窗口解码码本块，自动拼合预热尾帧并裁去参考尾帧音频。

        Args:
            codes_or_latent: 形状为 ``(T, num_codebooks)`` 或 ``(1, num_codebooks, T)`` 的码本块。
            frame_offset: 当前块首帧在本次请求中的绝对帧序号。
            is_final: 是否为本次请求的最后一块；为 True 时刷出不足 21 帧的尾部码本。

        Returns:
            一维连续 ``float32`` PCM 音频数组。
        """
        _ = frame_offset
        self._guard_ready()

        incoming = self._normalize_chunk_codes(codes_or_latent)
        if incoming.shape[-1] > 0:
            if self._pending_codes.shape[-1] > 0:
                self._pending_codes = np.concatenate((self._pending_codes, incoming), axis=-1)
            else:
                self._pending_codes = incoming

        audio_parts: list[np.ndarray] = []
        while self._pending_codes.shape[-1] >= self.stream_code_frames:
            window = self._pending_codes[..., : self.stream_code_frames]
            self._pending_codes = self._pending_codes[..., self.stream_code_frames :]
            pcm = self._run_single_window(window, self.stream_code_frames)
            pcm = self._drop_discard_samples(pcm, self.stream_code_frames)
            if pcm.size > 0:
                audio_parts.append(pcm)

        if is_final and self._pending_codes.shape[-1] > 0:
            rem_frames = int(self._pending_codes.shape[-1])
            pcm = self._run_single_window(self._pending_codes, rem_frames)
            pcm = self._drop_discard_samples(pcm, rem_frames)
            self._pending_codes = np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
            self._discard_frames = 0
            if pcm.size > 0:
                audio_parts.append(pcm)

        if not audio_parts:
            return np.empty((0,), dtype=np.float32)
        if len(audio_parts) == 1:
            return np.ascontiguousarray(audio_parts[0], dtype=np.float32)
        return np.ascontiguousarray(np.concatenate(audio_parts, axis=0), dtype=np.float32)

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """导出当前 24 个声码器循环状态的主机独立副本（仅用于 ``create_voice`` 预热）。"""
        self._guard_ready()

        if self._use_cuda_pingpong:
            assert self._stream is not None
            active_bank = self._state_slot_a if self._active_slot == 0 else self._state_slot_b
            self._stream.activate()
            try:
                for spec in self._state_specs:
                    pinned = self._host_states[spec.input_name]
                    src_ptr = int(active_bank[spec.input_name].data_ptr())  # type: ignore[attr-defined]
                    self._stream.copy_d2h_async(pinned.data_ptr, src_ptr, pinned.nbytes)
            except BaseException as error:
                self._drain_after_failure(error)
                raise

            try:
                self._stream.synchronize()
            except BaseException:
                self._failed = True
                raise
            return {spec.input_name: self._host_states[spec.input_name].array.copy() for spec in self._state_specs}

        return {spec.input_name: self._cpu_states[spec.input_name].copy() for spec in self._state_specs}

    def close(self) -> None:
        """幂等释放声码器会话、固定绑定与显存槽位（不关闭外部托管的 ``CudaStream``）。"""
        if self._closed:
            return
        self._closed = True

        if self._stream is not None and not self._failed:
            try:
                self._stream.synchronize()
            except Exception:
                pass

        self._binding_0 = None
        self._binding_1 = None
        self._run_options = None
        self._session = None
        self._dev_indices = None
        self._dev_valid_frames = None
        self._dev_audio = None
        self._dev_valid_samples = None
        self._state_slot_a.clear()
        self._state_slot_b.clear()
        self._host_indices = None
        self._host_valid_frames = None
        self._host_audio = None
        self._host_valid_samples = None
        self._host_states.clear()

        if self._cpu_runner is not None:
            self._cpu_runner.close()
            self._cpu_runner = None
        self._cpu_states.clear()
        self._cpu_feeds.clear()
        self._pending_codes = np.zeros((1, self.num_codebooks, 0), dtype=np.int64)
        self._discard_frames = 0
        self._warmed_up = False


__all__ = [
    "CodecMetaConfig",
    "DECODER_TAIL_CODES_KEY",
    "S2ProCodecEncoder",
    "S2ProStreamingVocoder",
    "build_decoder_session_config",
    "build_encoder_session_config",
    "load_codec_meta",
]
