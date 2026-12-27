"""无显卡也能验证选择路径。设置 STREAMVOX_TEST_CUDA=1 在独立环境执行 CUDA 数值回归。"""

from __future__ import annotations

import os
from functools import partial

import numpy as np
import pytest

from streamvox.backends.device import BackendStatus, PrecisionPolicy
from streamvox.families import default_registry
from streamvox_runtime import native_loader


def test_voice_libraries_do_not_require_cudnn(tmp_path, monkeypatch):
    monkeypatch.setattr(native_loader.site, "getsitepackages", lambda: [str(tmp_path)])
    monkeypatch.setattr(native_loader.sys, "prefix", str(tmp_path))
    monkeypatch.delenv("STREAMVOX_NVIDIA_LIB_DIRS", raising=False)
    expected = [
        tmp_path / "nvidia" / package / "bin" for package in ("cuda_runtime", "cublas", "cuda_nvrtc")
    ]
    for folder in [*expected, tmp_path / "nvidia" / "cudnn" / "bin"]:
        folder.mkdir(parents=True)
    assert native_loader.nvidia_library_directories(consumer="voice_cuda") == tuple(expected)
    assert native_loader.nvidia_library_directories(consumer="llama") == tuple(expected[:2])


def test_voice_cuda_reports_stages_separately_from_ort():
    backend = BackendStatus(cuda_stages=("flow", "audio_vae"), cuda_device_id=1, onnx_backend="cpu")
    assert backend.to_public_dict() == {
        "cuda": ["flow", "audio_vae"],
        "cuda_device_id": 1,
        "onnx": "cpu",
        "onnx_sessions": {},
    }


@pytest.mark.parametrize("name", ["zonos3-mini-gguf", "ming-3.0-tts-0.5b"])
def test_voice_cuda_auto_and_forced_targets(monkeypatch, name):
    family = default_registry.get(name)
    from streamvox.families import embedding

    detect = []
    monkeypatch.setattr(embedding, "cuda_devices", lambda: detect.append(1) or 2, raising=False)
    lossless = PrecisionPolicy.LOSSLESS
    assert family.validate_execution_options("cpu", lossless, None, None) is None
    assert not detect
    assert family.validate_execution_options("auto", lossless, None, None) == 0
    assert family.validate_execution_options("gpu:1", lossless, None, None) == 1
    assert family.validate_execution_options("gpu", PrecisionPolicy.STRICT_FP32, None, None) == 0
    with pytest.raises(ValueError):
        family.validate_execution_options("gpu:2", lossless, None, None)
    monkeypatch.setattr(embedding, "cuda_devices", lambda: 0)
    assert family.validate_execution_options("auto", lossless, None, None) is None
    with pytest.raises(ValueError, match="CUDA"):
        family.validate_execution_options("gpu", lossless, None, None)


real = pytest.mark.skipif(os.environ.get("STREAMVOX_TEST_CUDA") != "1", reason="real CUDA host only")


@real
def test_cuda_captured_linear_replays_with_new_input_and_cleans_up():
    from streamvox.backends.voice_cuda import Lane

    def run():
        rng = np.random.default_rng(94)
        with Lane(0) as lane:
            w = rng.standard_normal((768, 512), dtype=np.float32) / 64
            lane.weight("test", w)
            x = lane.tensor("x", (3, 512))
            y = lane.tensor("y", (3, 768))
            for _ in range(3):
                data = rng.standard_normal(x.shape, dtype=np.float32)
                lane.write(x, data)
                lane.run("linear", lambda: lane.linear(x, "test", y))
                np.testing.assert_allclose(lane.read(y), data @ w.T, rtol=2e-5, atol=1e-5)
            assert len(lane.graphs) == 1
            with pytest.raises(ValueError):
                lane.write(x, np.ones((5, 512), np.float32))
            with pytest.raises(ValueError):
                lane.linear(y, "test", x)
        lane.close()

    run()
    run()


@real
def test_qwen_graph_matches_causal_numpy_across_chunks():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.families.ming.cuda import CudaQwen
    from streamvox.families.ming.transformer import Qwen
    from streamvox.families.ming.weights import Weights

    rng = np.random.default_rng(1729)
    weights = {}

    def value(shape):
        return rng.standard_normal(shape, dtype=np.float32) * 0.05

    for name, shape in {
        "self_attn.q_proj": (128, 128),
        "self_attn.k_proj": (64, 128),
        "self_attn.v_proj": (64, 128),
        "self_attn.o_proj": (128, 128),
        "mlp.gate_proj": (64, 128),
        "mlp.up_proj": (64, 128),
        "mlp.down_proj": (128, 64),
    }.items():
        weights["test.layers.0." + name + ".weight"] = value(shape)
    for name in "qkv":
        weights[f"test.layers.0.self_attn.{name}_proj.bias"] = value((128 if name == "q" else 64,))
    for name in ["layers.0.input_layernorm", "layers.0.post_attention_layernorm", "norm"]:
        weights[f"test.{name}.weight"] = np.ones(128, np.float32)
    ref = Weights(np, weights)
    seq = value((267, 128))
    with Lane(0) as lane:
        for k, window in enumerate((64, None)):
            expected = Qwen(ref, "test", layers=1, window=window)(seq[None])[0]
            gpu = CudaQwen(
                lane,
                weights,
                "test",
                layers=1,
                window=window,
                dim=128,
                heads=2,
                kv_heads=1,
                ff=64,
                scope=f"test{k}",
            )
            pieces = []
            for offset in range(0, len(seq), 16):
                pieces.append(gpu.process(seq[offset : offset + 16], offset))
            np.testing.assert_allclose(np.concatenate(pieces), expected, rtol=2e-4, atol=1e-4)
            np.testing.assert_allclose(gpu.process(seq[:7], 0), expected[:7], rtol=2e-4, atol=1e-4)


@real
def test_real_cuda_ming_flow():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.families.ming.cuda import CudaFlow
    from streamvox.families.ming.flow import Flow, Noise
    from streamvox.families.ming.weights import Weights
    from streamvox.paths import get_default_model_root

    ckpt = get_default_model_root() / "ming-3.0-tts-0.5b" / "ckpt" / "model.safetensors"
    if not ckpt.is_file():
        pytest.skip("Ming checkpoint not installed")
    w = Weights.load(ckpt, False)
    ref = Flow(w)
    with Lane(0) as lane:
        flow = CudaFlow(w, lane)
        rng = np.random.default_rng(83)
        history = rng.standard_normal((1, 1, 64), dtype=np.float32)
        for steps, temp in ((5, 0.0), (7, 0.35)):
            cond = rng.standard_normal((1, 1, 896), dtype=np.float32)
            kw = {"cfg": 1.4, "sigma": 0.25, "temperature": temp}
            y = flow.sample(cond, history, flow.schedule(steps), Noise(w, 65), **kw)
            x = ref.sample(cond, history, ref.schedule(steps), Noise(w, 65), **kw)
            np.testing.assert_allclose(y, x, rtol=4e-4, atol=4e-4)
        for frames in [1, 8, 1]:
            latent = rng.standard_normal((1, frames, 64), dtype=np.float32)
            np.testing.assert_allclose(flow.project(latent), ref.project(latent), rtol=5e-4, atol=5e-4)


@real
def test_zonos_cuda_backbone_matches_reference_with_and_without_steering():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.families.zonos3.backbone import Backbone, State
    from streamvox.families.zonos3.cuda import CudaBackbone
    from streamvox.families.zonos3.weights import Ops
    from streamvox.paths import get_default_model_root

    ckpt = get_default_model_root() / "zonos3-mini-gguf" / "ckpt" / "gguf" / "backbone-ptq.gguf"
    if not ckpt.is_file():
        pytest.skip("ZONOS3 checkpoint not installed")
    ops = Ops(False)
    ref = Backbone(ckpt, ops)
    rng = np.random.default_rng(42)
    with Lane(0) as lane:
        net = CudaBackbone(ckpt, ops, 512, lane)
        for speaker in (rng.standard_normal(192, dtype=np.float32) * 0.1, None):
            rows = ref.prompt("别急，[laugh] 再来一次！", has_speaker=speaker is not None)
            states = State(), State()
            deltas = {15: rng.standard_normal(1024, dtype=np.float32) * 0.5}
            for i in range(4):
                kw = {"speaker": speaker} if not i else {"deltas": deltas}
                expected = ref.forward(rows, states[0], **kw)
                actual = net.forward(rows, states[1], **kw)
                np.testing.assert_allclose(actual, expected, atol=2.0e-3, rtol=1.0e-3)
                rows = np.array([[*rng.integers(0, 4096, size=10), 8196]], dtype=np.int32)


@real
def test_zac_cuda_streaming_against_whole_and_new_sentence():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.families.zonos3.cuda_vocoder import CudaZac
    from streamvox.families.zonos3.vocoder import ZonosVocoder
    from streamvox.families.zonos3.weights import Ops
    from streamvox.paths import get_default_model_root

    ckpt = get_default_model_root() / "zonos3-mini-gguf" / "ckpt" / "gguf" / "zac-keep2.gguf"
    if not ckpt.is_file():
        pytest.skip("ZAC checkpoint not installed")
    host = Ops(False)
    ref = ZonosVocoder(ckpt, host)
    ref.reset()
    codes = np.random.default_rng(94).integers(0, 4096, (38, 10), dtype=np.int32)
    expected = ref.decode_chunk(codes, frame_offset=0, is_final=True)
    with Lane(0) as lane:
        vocoder = CudaZac(ckpt, host, lane)
        for sizes in [(2, 4, 4, 13, 13, 2), (32, 6)]:
            out = []
            vocoder.reset()
            pos = 0
            for n in sizes:
                out.append(vocoder.decode_chunk(codes[pos : pos + n], frame_offset=pos))
                pos += n
            out.append(vocoder.decode_chunk(codes[:0], frame_offset=pos, is_final=True))
            np.testing.assert_allclose(np.concatenate(out), expected, rtol=1.0e-3, atol=1.0e-4)


@real
def test_zonos_cuda_speaker_returns_raw_embedding_and_frees_scratch():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.families.zonos3.cuda_speaker import CudaSpeaker
    from streamvox.families.zonos3.speaker import SpeakerEncoder
    from streamvox.families.zonos3.weights import Ops
    from streamvox.paths import get_default_model_root

    ckpt = get_default_model_root() / "zonos3-mini-gguf" / "ckpt" / "gguf" / "spk-encoder.gguf"
    if not ckpt.is_file():
        pytest.skip("MECT checkpoint not installed")
    host = Ops(False)
    cpu = SpeakerEncoder(ckpt, host)
    with Lane(0) as lane:
        speaker = CudaSpeaker(ckpt, host, lane)
        held = lane.bytes
        for length in (6615, 32967, 1103):
            pcm = np.random.default_rng(51).normal(0, 0.1, length).astype(np.float32)
            expected = cpu(pcm)
            actual = speaker(pcm)
            assert lane.bytes == held
            np.testing.assert_allclose(actual, expected, atol=8.0e-4, rtol=5.0e-4)


@real
def test_bf16_keeps_weights_and_fp32_accumulation_for_vector_and_prefill():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.backends.voice_kernels import install_bf16

    rng = np.random.default_rng(173)
    with Lane(0) as lane:
        install_bf16(lane)
        # Inputs include values which cannot be represented in BF16.
        for m, k in ((1024, 1024), (4096, 1024), (896, 4864), (128, 97)):
            a = rng.standard_normal((m, k), dtype=np.float32) * 0.04
            b = (a.view(np.uint32) >> 16).astype(np.uint16)
            weight = (b.astype(np.uint32) << 16).view(np.float32)
            key = f"weights.{m}.{k}"
            lane.weight(key, b)
            for batch in (1, 2, 6, 17):
                x = lane.tensor("x", (batch, k))
                y = lane.tensor("y", (batch, m))
                src = rng.standard_normal(x.shape, dtype=np.float32)
                lane.write(x, src)
                lane.run((key, batch), partial(lane.linear, x, key, y))
                np.testing.assert_allclose(lane.read(y), src @ weight.T, atol=1.5e-5, rtol=2.0e-5)


def test_interrupted_capture_ends_stream_and_releases_graph():
    from types import SimpleNamespace

    from streamvox.backends.cuda import CudaGraphGuard
    from streamvox.backends.voice_cuda import Lane

    lane = object.__new__(Lane)
    lane.guard = CudaGraphGuard()
    lane.stream = SimpleNamespace(address=42)
    calls = []
    lane._begin = lambda address, mode: calls.append(("begin", address)) or 0

    def end(address, ptr):
        calls.append(("end", address))
        ptr._obj.value = 17
        return 0

    lane._end = end
    lane._destroy = lambda graph: calls.append(("destroy", graph.value))

    def fail():
        raise ValueError("capture interrupted")

    with pytest.raises(ValueError, match="interrupted"):
        lane._capture([(fail, ())])
    assert calls == [("begin", 42), ("end", 42), ("destroy", 17)]


def test_buffer_view_validation():
    from streamvox.backends.voice_cuda import Buffer

    buffer = Buffer(64, (2, 8), np.dtype("float32"))
    assert buffer.view((1, 4), 12).ptr == 112
    for shape, offset in [((17,), 0), ((4,), 13), ((4,), -1), ((1, -1), 0)]:
        with pytest.raises(ValueError):
            buffer.view(shape, offset)


@real
def test_reference_cuda_projection_and_windowed_convolution():
    from streamvox.backends.voice_cuda import Lane
    from streamvox.families.zonos3.cuda_reference import ReferenceOps
    from streamvox.families.zonos3.reference import ReferenceMath

    rng = np.random.default_rng(342)
    host = ReferenceMath(False)
    with Lane(0) as lane:
        gpu = ReferenceOps(lane)
        x = rng.standard_normal((32800, 4), dtype=np.float32)
        src = gpu.upload("src", x, rounded=True)
        np.testing.assert_array_equal(lane.read(src), host.round(x))
        for taps, stride, dilation in [(7, 1, 9), (8, 4, 1), (1, 1, 1)]:
            weight = rng.standard_normal((taps, 8, 4), dtype=np.float32)
            bias = rng.standard_normal(8, dtype=np.float32)
            dest = lane.tensor("out", (len(x) // stride, 8))
            gpu.conv(src, weight, bias, dest, stride, dilation)
            expected = host.causal(host.round(x), host.round(weight), stride, dilation)
            expected = host.round(host.round(expected) + host.round(bias))
            np.testing.assert_allclose(lane.read(dest), expected, rtol=0.009, atol=1e-5)
