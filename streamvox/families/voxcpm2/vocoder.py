"""VoxCPM2 48kHz AudioVAE 有状态流式声码器。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ...backends.cuda import CudaStream
from ...backends.ort.graph_runner import OrtGraphRunner, StateTensorSpec, StatefulCudaGraphRunner
from ...backends.ort.session import OrtSessionConfig


@dataclass(frozen=True, slots=True)
class AudioVAEStateMetadata:
    """描述 ``audio_vae_metadata.json`` 中单个流式卷积缓存状态规格。"""

    name: str
    module_name: str
    module_type: str
    channels: int
    state_size: int
    stride: int
    trim: int

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AudioVAEStateMetadata:
        """从 JSON 字典恢复单个状态张量规格。

        Args:
            payload: ``decoder_stateful.state_specs`` 中的单个条目字典。

        Returns:
            解析后的 ``AudioVAEStateMetadata`` 对象。
        """
        return cls(
            name=str(payload["name"]),
            module_name=str(payload["module_name"]),
            module_type=str(payload["module_type"]),
            channels=int(payload["channels"]),
            state_size=int(payload["state_size"]),
            stride=int(payload["stride"]),
            trim=int(payload["trim"]),
        )


def load_audio_vae_state_metadata(metadata_path: str | Path) -> tuple[AudioVAEStateMetadata, ...]:
    """从 ``audio_vae_metadata.json`` 读取全部 26 个流式卷积状态规格。

    Args:
        metadata_path: 导出元数据 JSON 文件路径。

    Returns:
        按图输入顺序排列的 ``AudioVAEStateMetadata`` 元组。
    """
    payload = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    raw_specs = payload["decoder_stateful"]["state_specs"]
    return tuple(AudioVAEStateMetadata.from_dict(item) for item in raw_specs)


class AudioVAEStreamingVocoder:
    """实现 ``StreamingVocoderStage`` 协议的同进程 48kHz AudioVAE 有状态流式声码器。

    核心架构：
    - 彻底废弃旧版 ``multiprocessing(spawn)`` 子进程与 ``self.results`` 内存泄漏；
    - CUDA 后端独占独立 ``CudaStream`` + 统一 ``StatefulCudaGraphRunner`` 双图 Ping-Pong（26 卷积状态全程驻留显存）；
    - CPU / DirectML 后端走 ``OrtGraphRunner`` 并原地复用 26 状态数组列表。

    Args:
        decoder_onnx_path: ``audio_vae_decoder_stateful_fp16.onnx`` 路径。
        metadata_path: ``audio_vae_metadata.json`` 路径。
        session_config: 声码器专用 ORT 会话配置。
        patch_size: 单 patch 潜变量时间步（默认 4）。
        decode_chunk_size: 每潜变量时间步输出采样点数（默认 1920）。
        latent_dim: 潜变量通道数（默认 64）。
        sample_rate: 输出音频采样率（默认 48000 Hz）。
        stream: CUDA 后端下的独立非阻塞 ``CudaStream``（Stream 1）。
        runner: 可选已构造的底层执行器（用于单元测试依赖注入）。
        state_metadata: 可选预解析状态元数据（用于单元测试）。
    """

    def __init__(
        self,
        *,
        decoder_onnx_path: Path,
        metadata_path: Path,
        session_config: OrtSessionConfig,
        patch_size: int,
        decode_chunk_size: int,
        latent_dim: int,
        sample_rate: int = 48000,
        stream: CudaStream | None = None,
        runner: Any | None = None,
        state_metadata: Sequence[AudioVAEStateMetadata] | None = None,
    ) -> None:
        self.patch_size = int(patch_size)
        self.decode_chunk_size = int(decode_chunk_size)
        self.chunk_samples = int(self.patch_size * self.decode_chunk_size)
        self.latent_dim = int(latent_dim)
        self.sample_rate = int(sample_rate)
        self.state_metadata = (
            tuple(state_metadata) if state_metadata is not None else load_audio_vae_state_metadata(metadata_path)
        )
        self._state_specs = tuple(
            StateTensorSpec(
                input_name=item.name,
                output_name="",
                shape=(1, item.channels, item.state_size),
                dtype=np.float32,
            )
            for item in self.state_metadata
        )
        self._closed = False
        self._cpu_states: dict[str, np.ndarray] = {}
        self._is_cuda_graph_runner = False

        if runner is not None:
            self._runner: Any = runner
            self._is_cuda_graph_runner = hasattr(runner, "step") and hasattr(runner, "reset_states_zero")
            self.providers: tuple[str, ...] = tuple(getattr(runner, "providers", ("FakeExecutionProvider",)))
            return

        if session_config.backend == "cuda":
            if stream is None:
                raise ValueError("CUDA 后端下 AudioVAEStreamingVocoder 必须绑定独立 CudaStream。")
            # AudioVAE 有状态解码图含少量 CPU 形状辅助节点，需允许其分区到 CPU EP，
            # 整会话主后端防回退仍由 OrtSessionFactory.verify_session_provider() 严格保障。
            graph_config = replace(session_config, disable_cpu_fallback=False)
            self._runner = StatefulCudaGraphRunner(
                Path(decoder_onnx_path),
                graph_config,
                stream=stream,
                input_specs={"latent_patch": ((1, self.patch_size, self.latent_dim), np.float32)},
                output_specs={"waveform_chunk": ((1, 1, self.chunk_samples), np.float32)},
                state_specs=self._state_specs,
                enforce_single_thread=True,
            )
            self._is_cuda_graph_runner = True
            self.providers = self._runner.providers
            return

        self._runner = OrtGraphRunner(Path(decoder_onnx_path), session_config)
        self.providers = self._runner.providers

    def warmup(self) -> None:
        """在唯一持久 Vocoder 线程完成预热与双图 CUDA Graph 捕获。"""
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")
        if self._is_cuda_graph_runner:
            self._runner.warmup()
            self._runner.reset_states_zero()
            return
        self.reset(None)
        dummy_patch = np.zeros((1, self.patch_size, self.latent_dim), dtype=np.float32)
        self.decode_chunk(dummy_patch, frame_offset=0, is_final=False)
        self.reset(None)

    def reset(self, initial_state: dict[str, np.ndarray] | None = None) -> None:
        """重置 26 路流式卷积缓存状态（CUDA 走 ``cudaMemsetAsync`` 零主机开销清零）。

        Args:
            initial_state: 可选预热状态映射；为 None 时全部置零。
        """
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")
        if self._is_cuda_graph_runner:
            if initial_state is None:
                self._runner.reset_states_zero()
            else:
                self._runner.load_initial_states(initial_state)
            return

        if initial_state is None:
            self._cpu_states = {
                spec.input_name: np.zeros(spec.shape, dtype=np.float32) for spec in self._state_specs
            }
            return
        self._cpu_states = {
            spec.input_name: np.array(initial_state[spec.input_name], dtype=np.float32, copy=True)
            for spec in self._state_specs
        }

    def decode_chunk(
        self,
        codes_or_latent: np.ndarray,
        *,
        frame_offset: int,
        is_final: bool = False,
    ) -> np.ndarray:
        """解码单个或多个连续潜变量 patch 为单声道 48kHz ``float32`` PCM 波形。

        Args:
            codes_or_latent: 形状为 ``[P, D]`` 或 ``[N, P, D]`` 的潜变量 patch 数组。
            frame_offset: 当前块首 patch 序号（满足协议签名，有状态解码依赖内部卷积状态）。
            is_final: 是否为当前段最后一块。

        Returns:
            连续的一维 ``float32`` PCM 音频数组。
        """
        _ = frame_offset, is_final
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")

        arr = np.asarray(codes_or_latent, dtype=np.float32)
        if arr.size == 0:
            return np.empty((0,), dtype=np.float32)
        if arr.ndim == 2:
            patches = arr[None, ...]
        elif arr.ndim == 3:
            patches = arr
        else:
            raise ValueError(f"latent patch 必须为 2D 或 3D 数组，实际形状为 {arr.shape}。")

        if patches.shape[1:] != (self.patch_size, self.latent_dim):
            raise ValueError(
                f"预期 patch 维度 ({self.patch_size}, {self.latent_dim})，实际收到 {patches.shape[1:]}。"
            )

        if patches.shape[0] == 1:
            return self._decode_single_patch(patches)
        chunks = [self._decode_single_patch(patches[idx : idx + 1]) for idx in range(int(patches.shape[0]))]
        return np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32)

    def _decode_single_patch(self, patch_3d: np.ndarray) -> np.ndarray:
        """推进单个 ``[1, P, D]`` patch 并原地更新 26 个流式卷积状态。"""
        contiguous_patch = np.ascontiguousarray(patch_3d, dtype=np.float32)
        if self._is_cuda_graph_runner:
            outputs = self._runner.step({"latent_patch": contiguous_patch}, copy_outputs_to_host=("waveform_chunk",))
            waveform = np.asarray(outputs["waveform_chunk"], dtype=np.float32)
            return np.ascontiguousarray(waveform.reshape(-1), dtype=np.float32)

        if not self._cpu_states and self._state_specs:
            self.reset(None)
        feeds: dict[str, Any] = {"latent_patch": contiguous_patch}
        feeds.update(self._cpu_states)
        outputs = self._runner.run(feeds)
        out_values = list(outputs.values())
        waveform = np.asarray(out_values[0], dtype=np.float32).reshape(-1)
        for spec, next_state in zip(self._state_specs, out_values[1:], strict=True):
            self._cpu_states[spec.input_name] = np.asarray(next_state, dtype=np.float32)
        return np.ascontiguousarray(waveform, dtype=np.float32)

    def snapshot_state(self) -> dict[str, np.ndarray]:
        """导出全部 26 路卷积状态的主机独立副本（仅用于预热快照）。"""
        if self._closed:
            raise RuntimeError("AudioVAEStreamingVocoder 已经关闭。")
        if self._is_cuda_graph_runner:
            return self._runner.snapshot_states()
        return {name: arr.copy() for name, arr in self._cpu_states.items()}

    def close(self) -> None:
        """幂等释放底层声码器推理会话与状态引用。"""
        if self._closed:
            return
        self._closed = True
        self._cpu_states.clear()
        if self._runner is not None:
            self._runner.close()
            self._runner = None


__all__ = [
    "AudioVAEStateMetadata",
    "AudioVAEStreamingVocoder",
    "load_audio_vae_state_metadata",
]
