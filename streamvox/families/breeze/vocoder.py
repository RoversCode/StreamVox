"""基于统一 StatefulCudaGraphRunner 与 OrtGraphRunner 实现 Breeze Mimi 24kHz 流式声码器。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np

from ...backends.cuda import CudaStream
from ...backends.ort.graph_runner import OrtGraphRunner, StateTensorSpec, StatefulCudaGraphRunner
from ...backends.ort.session import OrtSessionConfig

_EXPECTED_NUM_CODEBOOKS = 16
_EXPECTED_STATE_COUNT = 37


class BreezeStreamingVocoder:
    """实现 ``StreamingVocoderStage`` 协议的 Breeze Mimi 24kHz 有状态流式声码器。

    架构特性：
    1. **严格 FP32 保护**：Mimi ``decoder_step.onnx`` 包含 1D 卷积与转置卷积，ORT 1.21.1 CUDA EP
       不支持 Conv BF16，因此本声码器始终使用原始 FP32 资产，绝不切换 BF16 变体；
    2. **CUDA 双图 Ping-Pong 零状态回拷**：通过 ``StatefulCudaGraphRunner`` 交替重放
       ``gpu_graph_id=0/1``（消除每帧 37 次共 5.02 MiB D2D 拷贝），并以 ``cudaMemsetAsync``
       在帧 0 纯 GPU 清零状态（消除 5.02 MiB CPU 零分配与 H2D 拷贝）；
    3. **零双拷贝输出**：单帧块直接返回锁定缓冲独立视图，多帧块一次预分配连续数组写入。

    Args:
        model_path: ``decoder_step.onnx`` 文件路径，同目录须存在 ``codec_metadata.json``。
        backend: ONNX 执行后端（``cuda`` / ``cpu`` / ``dml`` / ``tensorrt``）。
        device_id: 目标 GPU 索引。
        use_tf32: CUDA EP 是否启用 TF32（默认 ``False`` 保护声码器波形精度）。
        cpu_threads: CPU 模式下 ORT 算子内线程数，0 表示默认。
    """

    def __init__(
        self,
        model_path: Path,
        *,
        backend: Literal["cpu", "cuda", "dml", "tensorrt", "mlx"],
        device_id: int = 0,
        use_tf32: bool = False,
        cpu_threads: int = 0,
    ) -> None:
        self.backend = backend
        self.device_id = int(device_id)
        self._closed = False
        self._stream: CudaStream | None = None
        self._cuda_runner: StatefulCudaGraphRunner | None = None
        self._sync_runner: OrtGraphRunner | None = None
        self._sync_states: dict[str, np.ndarray] | None = None

        path = Path(model_path).resolve(strict=True)
        metadata_path = path.with_name("codec_metadata.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        self.sample_rate = int(metadata["sample_rate"])
        self.samples_per_frame = int(metadata["samples_per_frame"])
        self.num_codebooks = int(metadata["num_codebooks"])

        raw_specs = metadata.get("state_specs", [])
        if self.num_codebooks != _EXPECTED_NUM_CODEBOOKS or len(raw_specs) != _EXPECTED_STATE_COUNT:
            raise ValueError("Breeze 声码器要求完整 16 码本及 37 份连续状态。")
        if any(item.get("dtype") != "float32" for item in raw_specs):
            raise ValueError("Breeze 声码器状态张量必须保持 FP32。")

        self._state_specs = tuple(
            StateTensorSpec(
                input_name=str(item["name"]),
                output_name=f"next_{item['name']}",
                shape=tuple(int(dim) for dim in item["shape"]),
                dtype=np.float32,
            )
            for item in raw_specs
        )

        try:
            if backend == "mlx":
                # 由持久声码器线程建立并独占图和流。
                self._mlx_path = path
            elif backend == "cuda":
                self._stream = CudaStream(self.device_id)
                config = OrtSessionConfig(
                    backend="cuda",
                    device_id=self.device_id,
                    intra_op_threads=1,
                    inter_op_threads=1,
                    allow_spinning=False,
                    enable_mem_pattern=True,
                    use_tf32=use_tf32,
                    enable_cuda_graph=True,
                    cuda_stream_ptr=self._stream.address,
                    disable_cpu_fallback=True,
                )
                self._cuda_runner = StatefulCudaGraphRunner(
                    path,
                    config,
                    stream=self._stream,
                    input_specs={
                        "codes": ((1, 1, self.num_codebooks), np.int64),
                        "position": ((1,), np.int64),
                    },
                    output_specs={
                        "audio": ((1, self.samples_per_frame), np.float32),
                    },
                    state_specs=self._state_specs,
                )
            else:
                config = OrtSessionConfig(
                    backend=backend,
                    device_id=self.device_id,
                    intra_op_threads=int(cpu_threads) if backend == "cpu" else 1,
                    inter_op_threads=1,
                    allow_spinning=False,
                    enable_mem_pattern=False,
                    use_tf32=False,
                )
                self._sync_runner = OrtGraphRunner(path, config)
        except BaseException:
            self.close()
            raise

    @property
    def providers(self) -> tuple[str, ...]:
        """返回底层声码器 ONNX 会话实际激活的 ExecutionProvider 列表。"""
        if self._cuda_runner is not None:
            return self._cuda_runner.providers
        if self._sync_runner is not None and self.backend != "mlx":
            return self._sync_runner.providers
        return ()

    def warmup(self) -> None:
        """在唯一持久 Vocoder 工作线程中完成双图预捕获（CUDA）或空操作就绪确认。"""
        if self._closed:
            raise RuntimeError("BreezeStreamingVocoder 已关闭。")
        if self.backend == "mlx" and self._sync_runner is None:
            from ...backends.apple.breeze_codec import BreezeCodec

            self._sync_runner = BreezeCodec(self._mlx_path)
            self._decode_single_frame(np.zeros(self.num_codebooks, dtype=np.int64), 0)
            self.reset()
        if self._cuda_runner is not None:
            self._cuda_runner.warmup()

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """重置声码器状态；CUDA 下无初始状态时直接执行纯 GPU ``cudaMemsetAsync`` 零拷贝清零。

        Args:
            initial_state: 可选 37 份初始 FP32 状态字典；为空时清零全部状态。
        """
        if self._closed:
            raise RuntimeError("BreezeStreamingVocoder 已关闭。")
        if self._cuda_runner is not None:
            if initial_state is None:
                self._cuda_runner.reset_states_zero()
            else:
                self._cuda_runner.load_initial_states(initial_state)
            return

        if initial_state is None:
            self._sync_states = {
                spec.input_name: np.zeros(spec.shape, dtype=np.float32)
                for spec in self._state_specs
            }
            return

        expected = {spec.input_name for spec in self._state_specs}
        if set(initial_state.keys()) != expected:
            raise ValueError("Breeze 声码器初始状态键集合不完整。")
        self._sync_states = {
            spec.input_name: np.ascontiguousarray(initial_state[spec.input_name], dtype=np.float32).copy()
            for spec in self._state_specs
        }

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """逐帧解码连续码本块并输出单声道 ``float32`` PCM 波形。

        Args:
            codes_or_latent: 形状为 ``[T, 16]`` 或 ``[16]`` 的 ``int64`` 码本数组。
            frame_offset: 当前块首帧在本次请求中的绝对帧序号。
            is_final: 流水线末块标记（Breeze 声码器无额外 lookahead 缓冲，仅作协议兼容）。

        Returns:
            长度为 ``T * samples_per_frame`` 的一维连续 ``float32`` 音频数组。
        """
        del is_final
        if self._closed:
            raise RuntimeError("BreezeStreamingVocoder 已关闭。")

        codes = np.asarray(codes_or_latent, dtype=np.int64)
        if codes.ndim == 1:
            codes = codes.reshape(1, -1)
        if codes.ndim != 2 or codes.shape[1] != self.num_codebooks:
            raise ValueError(f"Breeze 声码器码本形状必须为 [T, {self.num_codebooks}]，实际为 {codes.shape}。")

        frame_count = int(codes.shape[0])
        if frame_count == 0:
            return np.empty((0,), dtype=np.float32)

        if frame_count == 1:
            return self._decode_single_frame(codes[0], int(frame_offset))

        pcm = np.empty((frame_count * self.samples_per_frame,), dtype=np.float32)
        for idx in range(frame_count):
            start = idx * self.samples_per_frame
            pcm[start : start + self.samples_per_frame] = self._decode_single_frame(codes[idx], int(frame_offset) + idx)
        return pcm

    def _decode_single_frame(self, frame_codes: np.ndarray, position: int) -> np.ndarray:
        """执行单帧声码器前向并返回一维 ``float32`` 独立波形副本。"""
        codes_3d = np.ascontiguousarray(frame_codes, dtype=np.int64).reshape(1, 1, self.num_codebooks)
        pos_1d = np.asarray([position], dtype=np.int64)

        if self._cuda_runner is not None:
            outputs = self._cuda_runner.step(
                {"codes": codes_3d, "position": pos_1d},
                copy_outputs_to_host=("audio",),
            )
            return np.asarray(outputs["audio"], dtype=np.float32).reshape(-1)

        if self._sync_runner is None:
            raise RuntimeError("BreezeStreamingVocoder 执行器未初始化。")
        if self._sync_states is None:
            self.reset(None)
        assert self._sync_states is not None

        decoded = self._sync_runner.run({"codes": codes_3d, "position": pos_1d, **self._sync_states})
        if self.backend == "mlx":
            self._sync_states = {s.input_name: decoded[s.output_name] for s in self._state_specs}
        else:
            self._sync_states = {
                spec.input_name: np.asarray(decoded[spec.output_name], dtype=np.float32)
                for spec in self._state_specs
            }
        return np.ascontiguousarray(decoded["audio"], dtype=np.float32).reshape(-1)

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """导出当前 37 份声码器状态的主机副本。"""
        if self._closed:
            raise RuntimeError("BreezeStreamingVocoder 已关闭。")
        if self._cuda_runner is not None:
            return self._cuda_runner.snapshot_states()
        if self._sync_states is None:
            return {spec.input_name: np.zeros(spec.shape, dtype=np.float32) for spec in self._state_specs}
        return {name: np.asarray(arr, dtype=np.float32).copy() for name, arr in self._sync_states.items()}

    def close(self) -> None:
        """严格按执行器 -> CUDA 流的逆序幂等释放资源。"""
        if self._closed:
            return
        self._closed = True
        if self._cuda_runner is not None:
            self._cuda_runner.close()
            self._cuda_runner = None
        if self._sync_runner is not None:
            self._sync_runner.close()
            self._sync_runner = None
        self._sync_states = None
        if self._stream is not None:
            self._stream.close()
            self._stream = None


__all__ = ["BreezeStreamingVocoder"]
