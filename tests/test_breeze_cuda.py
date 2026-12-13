"""验证 BreezeStreamingVocoder 的状态重置、快照、异常清理、元数据边界与严格逆序释放。"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from streamvox.families.breeze import vocoder as vocoder_mod


def _write_codec_fixture(tmp_path: Path, *, num_codebooks: int = 16, state_count: int = 37, dtype: str = "float32") -> Path:
    """生成最小合法的声码器元数据与占位 ONNX 文件。"""
    tmp_path.mkdir(parents=True, exist_ok=True)
    model_path = tmp_path / "decoder_step.onnx"
    model_path.write_bytes(b"fake-onnx")
    metadata = {
        "sample_rate": 24000,
        "samples_per_frame": 1920,
        "num_codebooks": num_codebooks,
        "state_specs": [{"name": f"state_{idx}", "shape": [1, 2], "dtype": dtype} for idx in range(state_count)],
    }
    (tmp_path / "codec_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return model_path


def test_cuda_vocoder_resets_via_memset_and_closes_runner_before_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA 路径通过双图 Ping-Pong 执行器纯 GPU 清零，关闭时严格先关执行器再关 CUDA 流。"""
    model_path = _write_codec_fixture(tmp_path)
    events: list[str] = []

    class FakeCudaStream:
        def __init__(self, device_id: int) -> None:
            self.device_id = device_id
            self.address = 0x1000 + device_id

        def close(self) -> None:
            events.append("stream_close")

    class FakeStatefulRunner:
        def __init__(self, path, config, *, stream, input_specs, output_specs, state_specs) -> None:
            self.path = path
            self.config = config
            self.stream = stream
            self.state_specs = tuple(state_specs)
            self.providers = ("CUDAExecutionProvider",)
            self.reset_zero_calls = 0
            self.load_state_calls = 0
            self.warmup_calls = 0
            self.step_calls: list[dict[str, np.ndarray]] = []
            assert config.enable_cuda_graph is True
            assert config.cuda_stream_ptr == stream.address
            assert set(input_specs) == {"codes", "position"}
            assert set(output_specs) == {"audio"}
            assert len(self.state_specs) == 37

        def warmup(self) -> None:
            self.warmup_calls += 1

        def reset_states_zero(self) -> None:
            self.reset_zero_calls += 1

        def load_initial_states(self, states: dict[str, np.ndarray]) -> None:
            self.load_state_calls += 1
            assert len(states) == 37

        def step(self, host_inputs: dict[str, np.ndarray], *, copy_outputs_to_host=()) -> dict[str, np.ndarray]:
            assert copy_outputs_to_host == ("audio",)
            self.step_calls.append({k: v.copy() for k, v in host_inputs.items()})
            pos = int(host_inputs["position"][0])
            return {"audio": np.full((1, 1920), float(pos + 1), dtype=np.float32)}

        def snapshot_states(self) -> dict[str, np.ndarray]:
            return {spec.input_name: np.ones(spec.shape, dtype=np.float32) for spec in self.state_specs}

        def close(self) -> None:
            events.append("runner_close")

    monkeypatch.setattr(vocoder_mod, "CudaStream", FakeCudaStream)
    monkeypatch.setattr(vocoder_mod, "StatefulCudaGraphRunner", FakeStatefulRunner)

    vocoder = vocoder_mod.BreezeStreamingVocoder(model_path, backend="cuda", device_id=1)
    assert vocoder.providers == ("CUDAExecutionProvider",)
    vocoder.warmup()
    vocoder.reset(None)
    audio = vocoder.decode_chunk(np.zeros((2, 16), dtype=np.int64), frame_offset=3)
    assert audio.shape == (3840,) and audio.dtype == np.float32
    assert float(audio[0]) == 4.0 and float(audio[1920]) == 5.0
    snap = vocoder.snapshot_state()
    assert len(snap) == 37
    vocoder.reset(snap)
    assert vocoder._cuda_runner.reset_zero_calls == 1
    assert vocoder._cuda_runner.load_state_calls == 1
    assert vocoder._cuda_runner.warmup_calls == 1

    vocoder.close()
    vocoder.close()
    assert events == ["runner_close", "stream_close"]
    with pytest.raises(RuntimeError, match="已关闭"):
        vocoder.decode_chunk(np.zeros((1, 16), dtype=np.int64), frame_offset=0)


def test_cuda_vocoder_partial_init_failure_closes_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA 执行器构造失败时必须立刻关闭已创建的 CudaStream，不泄漏设备流句柄。"""
    model_path = _write_codec_fixture(tmp_path)
    stream_closed = Mock()

    class FakeCudaStream:
        def __init__(self, device_id: int) -> None:
            self.address = 0x2000

        def close(self) -> None:
            stream_closed()

    def fail_runner(*_args, **_kwargs):
        raise RuntimeError("模拟 CUDA Graph 捕获构造失败")

    monkeypatch.setattr(vocoder_mod, "CudaStream", FakeCudaStream)
    monkeypatch.setattr(vocoder_mod, "StatefulCudaGraphRunner", fail_runner)

    with pytest.raises(RuntimeError, match="模拟 CUDA Graph 捕获构造失败"):
        vocoder_mod.BreezeStreamingVocoder(model_path, backend="cuda", device_id=0)
    stream_closed.assert_called_once()


def test_cpu_vocoder_validates_metadata_states_and_frame_shapes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU 路径校验 16 码本与 37 份 FP32 状态契约，异常状态键与坏码本形状均被拦截。"""
    bad_meta_path = _write_codec_fixture(tmp_path / "bad_count", state_count=36)
    with pytest.raises(ValueError, match="37 份连续状态"):
        vocoder_mod.BreezeStreamingVocoder(bad_meta_path, backend="cpu")

    bad_dtype_path = _write_codec_fixture(tmp_path / "bad_dtype", dtype="float16")
    with pytest.raises(ValueError, match="FP32"):
        vocoder_mod.BreezeStreamingVocoder(bad_dtype_path, backend="cpu")

    good_path = _write_codec_fixture(tmp_path / "good")

    class FakeSyncRunner:
        def __init__(self, path, config) -> None:
            self.providers = ("CPUExecutionProvider",)
            self.closed = 0

        def run(self, feeds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
            out = {"audio": np.ones((1, 1920), dtype=np.float32)}
            for idx in range(37):
                out[f"next_state_{idx}"] = feeds[f"state_{idx}"] + 1.0
            return out

        def close(self) -> None:
            self.closed += 1

    monkeypatch.setattr(vocoder_mod, "OrtGraphRunner", FakeSyncRunner)
    vocoder = vocoder_mod.BreezeStreamingVocoder(good_path, backend="cpu")
    try:
        with pytest.raises(ValueError, match="键集合不完整"):
            vocoder.reset({"state_0": np.zeros((1, 2), dtype=np.float32)})
        with pytest.raises(ValueError, match="码本形状"):
            vocoder.decode_chunk(np.zeros((1, 15), dtype=np.int64), frame_offset=0)
        pcm = vocoder.decode_chunk(np.zeros((1, 16), dtype=np.int64), frame_offset=0)
        assert pcm.shape == (1920,) and pcm.dtype == np.float32
        snap = vocoder.snapshot_state()
        assert float(snap["state_0"][0, 0]) == 1.0
    finally:
        vocoder.close()
        vocoder.close()
