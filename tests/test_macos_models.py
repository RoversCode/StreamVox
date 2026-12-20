"""Apple Silicon 本机回归。只读官方权重，测试音色与缓存使用独立目录。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pytest

from streamvox import TTSEngine

ROOT = Path(os.environ.get("STREAMVOX_TEST_MAC_MODELS", "."))
S2 = ROOT / "s2-pro-4b-gguf/ckpt"
BREEZE = ROOT / "breeze-tts-2-gguf/ckpt"
pytestmark = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64" or not os.getenv("STREAMVOX_TEST_MAC_MODELS"),
    reason="需要 Apple Silicon 及 STREAMVOX_TEST_MAC_MODELS 指向模型根目录",
)


@pytest.mark.parametrize(
    "name,stage",
    [("s2-pro-4b-gguf", "slow"), ("breeze-tts-2-gguf", "backbone"),
     ("qwen3-tts-clone-0.6b-gguf", "codec_decoder"),
     ("qwen3-tts-clone-1.7b-gguf", "codec_decoder"),
     ("voxcpm2-gguf", "locdit")],
)
def test_apple_stream_cancel_replay_and_close(tmp_path, monkeypatch, name, stage):
    path = ROOT / name
    if not path.is_dir() or not os.environ.get("STREAMVOX_TEST_AUDIO"):
        pytest.skip("缺少该模型或参考音频 STREAMVOX_TEST_AUDIO")
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    with TTSEngine(model=path) as engine:
        assert stage in engine.actual_backends.get("mlx", ())
        assert engine.runtime_info.metadata["precision"] == "apple_mixed"
        if name.startswith("qwen3-"):
            talker = engine.runtime.talker
            if "talker" in engine.actual_backends["mlx"]:
                assert "predictor" in engine.actual_backends["mlx"]
                assert "llama" not in engine.actual_backends
                assert "onnx" not in engine.actual_backends
                assert talker.n_ctx == talker.stage.n_ctx == engine.runtime.config.n_ctx
            else:
                context = talker.stage.context.config
                assert context.n_ubatch == 128
                assert context.n_ctx == engine.runtime.config.n_ctx
        engine.create_voice(
            "test", audio_path=os.environ["STREAMVOX_TEST_AUDIO"],
            prompt_text=os.environ["STREAMVOX_TEST_TRANSCRIPT"], persist=True,
        )

        # 参考音色落盘后，合成只依赖提取好的特征，不继续持有编码器权重和会话。
        if name == "s2-pro-4b-gguf":
            assert getattr(engine.runtime.codec_encoder, "_encoder", None) is None
        elif name == "voxcpm2-gguf":
            assert not getattr(engine.runtime.audio_encoder_runner, "w", None)
        elif name == "breeze-tts-2-gguf":
            assert engine.runtime._audio_encoder_runner is None
        else:
            assert engine.runtime.codec_encoder is None
            assert engine.runtime.speaker_encoder is None
        assert not engine.actual_backends["onnx_sessions"]

        def stream():
            return engine.stream("我在这里，听见你说话了。", voice="test", seed=42)

        def render():
            chunks = list(stream())
            assert len(chunks) >= 2
            audio = np.concatenate(chunks)
            assert audio.ndim == 1 and audio.dtype == np.float32
            assert np.isfinite(audio).all() and np.max(np.abs(audio)) > 1e-3
            return audio

        partial = stream()
        prefix = next(partial).copy()
        partial.close()
        if name == "s2-pro-4b-gguf":
            assert engine.last_telemetry.prefix_cache_hit
            engine.runtime.slow_stage.prefix_cache.invalidate_all()
            engine.preload_voice("test")
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(render).result(timeout=120)
        if name == "s2-pro-4b-gguf":
            assert engine.last_telemetry.prefix_cache_hit
        second = render()
        np.testing.assert_allclose(first[:len(prefix)], prefix, atol=2e-4)
        np.testing.assert_allclose(second, first, atol=2e-4)
        if name == "s2-pro-4b-gguf":
            assert engine.last_telemetry.prefix_cache_hit
            assert 0 < prefix.size <= 5 * 2048
        if name == "breeze-tts-2-gguf":
            from contextlib import closing

            with closing(stream()) as default:
                assert next(default).size == 2 * 1920
                assert next(default).size == 1920
            with closing(engine.stream(
                "我在这里，听见你说话了。", voice="test", seed=42,
                cfg_scale=3.0, instruction="清晰自然。", first_chunk_frames=1, chunk_frames=3,
            )) as custom:
                assert next(custom).size == 1920
                assert next(custom).size == 3 * 1920
            np.testing.assert_allclose(render(), second, atol=2e-4)
    engine.shutdown()


def test_moss_gguf_defaults_to_metal(tmp_path, monkeypatch):
    from contextlib import closing

    path = ROOT / "moss-tts-nano-onnx"
    if not (path / "ckpt/gguf/global.gguf").is_file() or not os.getenv("STREAMVOX_TEST_AUDIO"):
        pytest.skip("需要带 GGUF 的 MOSS-TTS-Nano 和参考音频")
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    with TTSEngine(model=path) as engine:
        assert engine.actual_backends["llama"] == "metal"
        assert engine.runtime_info.metadata["engine_mode"] == "gguf"
        voice = engine.create_voice(
            "demo", audio_path=os.environ["STREAMVOX_TEST_AUDIO"],
            prompt_text=os.environ["STREAMVOX_TEST_TRANSCRIPT"], persist=False,
        )
        assert "codec_encode" not in engine.actual_backends["onnx_sessions"]
        assert "codec_decode_step" in engine.actual_backends["onnx_sessions"]
        with closing(engine.stream("请帮我打开日历。", voice=voice, seed=42)) as stream:
            chunks = list(stream)
        assert [x.size for x in chunks[:3]] == [3840, 7680, 15360]
        pcm = np.concatenate(chunks)
        with closing(engine.stream(
            "请帮我打开日历。", voice=voice, seed=42, first_chunk_frames=1, steady_chunk_frames=4,
        )) as stream:
            explicit = list(stream)
        assert [x.size for x in explicit[:3]] == [3840, 15360, 15360]
        baseline = np.concatenate(explicit)
        assert baseline.shape == pcm.shape
        assert np.corrcoef(baseline, pcm)[0, 1] > 0.99999
        assert pcm.ndim == 1 and np.isfinite(pcm).all()
        assert np.max(np.abs(pcm)) > 1e-3


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("group_size", [64, 128])
def test_weight_packing_preserves_row_boundaries_and_improves_error(bits, group_size):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import pack_q8

    rng = np.random.default_rng(2026)
    blocks = rng.integers(-127, 128, (129, 80, 34), dtype=np.int8)
    blocks[..., :2] = (
        rng.uniform(0.0001, 0.002, blocks.shape[:2]).astype(np.float16).view(np.int8).reshape(129, 80, 2)
    )
    blocks[0] = 0
    raw = blocks.view(np.uint8)
    w, scale, offset = pack_q8(raw, bits, group_size=group_size)
    assert w.shape == (129, 80 * bits)
    assert scale.shape == offset.shape == (129, 2560 // group_size)
    decoded = np.asarray(mx.dequantize(w, scale, offset, bits=bits, group_size=group_size))
    original = (blocks[:, :, 2:] * blocks[:, :, :2].view(np.float16)).reshape(129, -1)
    assert decoded.shape == original.shape
    assert np.array_equal(decoded[0], original[0])
    # 每组共享一对比例与偏移。不同组长有不同的误差下限，分别和 MLX 同布局比较。
    standard = mx.quantize(mx.array(original), group_size=group_size, bits=bits)
    reference = np.asarray(mx.dequantize(*standard, group_size=group_size, bits=bits))
    error = np.linalg.norm(decoded.astype("f") - original)
    assert error < 0.95 * np.linalg.norm(reference.astype("f") - original)
    if group_size == 64:
        assert error / np.linalg.norm(original.astype("f")) < (0.14 if bits == 3 else 0.073)


def test_calibrated_packing_does_not_cross_groups_or_mix_rows():
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import pack_q8

    rng = np.random.default_rng(781)
    blocks = rng.integers(-127, 128, (3, 12, 34), dtype=np.int8)
    blocks[..., :2] = np.array([0.001], dtype=np.float16).view(np.int8)
    blocks[1, :4] = 0
    blocks[2, 4:8] = 0
    raw = blocks.view(np.uint8)
    importance = mx.array(np.linspace(0.01, 3, 384, dtype=np.float32))
    packed = pack_q8(raw, 3, importance, group_size=128)
    full = np.asarray(mx.dequantize(*packed, bits=3, group_size=128))
    for start in (0, 4, 8):
        sub = pack_q8(
            raw[:, start : start + 4].copy(), 3, importance[start * 32 : start * 32 + 128], group_size=128
        )
        actual = np.asarray(mx.dequantize(*sub, bits=3, group_size=128))
        np.testing.assert_array_equal(actual, full[:, start * 32 : start * 32 + 128])
    with pytest.raises(ValueError):
        pack_q8(raw[:, :6].copy(), 3, group_size=128)


def test_unrecognized_gguf_cannot_run_specialized_graph(tmp_path):
    from streamvox.backends.apple.voice_transformer import VoiceTransformer

    file = tmp_path / "fast_hf_q8_0.gguf"
    file.write_bytes(b"GGUF" + b"\\0" * 100)
    with pytest.raises(ValueError, match="摘要|版本"):
        VoiceTransformer(file)


def test_qwen_and_ernie_rotary_layout_and_s2_candidate_set():
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer

    def group_sizes(layer):
        return tuple(
            width // layer[index][1].shape[1] for index, width in ((1, 2560), (4, 4096), (6, 2560), (7, 9728))
        )

    model = VoiceTransformer(S2 / "slow_hf_q8_0.gguf")
    try:
        assert model.head_rows == 4097
        assert model.head_dim == 128
        assert model.traditional is False
        assert all(group_sizes(layer) == (32, 32, 32, 32) for layer in model.layers)
        assert mx.get_active_memory() < 4400 * 1024**2
    finally:
        model.close()
    model = VoiceTransformer(S2 / "fast_hf_q8_0.gguf")
    try:
        assert model.head_rows == 4096
        assert model.traditional is True
        assert all(group_sizes(layer) == (32, 32, 32, 32) for layer in model.layers)
    finally:
        model.close()


def test_qwen_flushes_exact_boundary_and_keeps_state_on_device():
    from streamvox.backends.ort.session import OrtSessionConfig
    from streamvox.families.qwen3.vocoder import Qwen3Vocoder, STATE_INPUT_NAMES

    path = ROOT / "qwen3-tts-clone-0.6b-gguf/ckpt/qwen3_tts_decoder.fp16.onnx"
    ref = Qwen3Vocoder(path, OrtSessionConfig(backend="cpu", intra_op_threads=4))
    apple = Qwen3Vocoder(path, OrtSessionConfig(backend="cpu"), use_mlx=True)
    try:
        rng = np.random.default_rng(27)
        codes = rng.integers(0, 2048, size=(11, 16), dtype=np.int64)
        ref.warmup()
        apple.warmup()
        expected = ref.decode_chunk(codes[:7], frame_offset=0)
        actual = apple.decode_chunk(codes[:7], frame_offset=0)
        assert expected.shape == actual.shape == (3 * 1920,)
        assert np.corrcoef(actual, expected)[0, 1] > .985
        ref_tail = ref.decode_chunk(codes[7:], frame_offset=7, is_final=True)
        remaining = apple.decode_chunk(codes[7:], frame_offset=7)
        pending = apple.decode_chunk(codes[:0], frame_offset=11, is_final=True)
        assert remaining.size == pending.size == 4 * 1920
        assert np.corrcoef(np.concatenate([remaining, pending]), ref_tail)[0, 1] > .985
        snapshot = apple.snapshot_state()
        assert all(isinstance(snapshot[n], np.ndarray) for n in STATE_INPUT_NAMES)
        assert not apple.decode_chunk(codes[:0], frame_offset=11, is_final=True).size
        for count in (1, 2, 3, 4):
            apple.reset(snapshot)
            assert not apple.decode_chunk(codes[:count], frame_offset=0).size
            tail = apple.decode_chunk(codes[:0], frame_offset=count, is_final=True)
            assert len(tail) == count * 1920
            assert not apple.decode_chunk(codes[:0], frame_offset=count, is_final=True).size
        apple.reset(snapshot)
        ref.reset(snapshot)
        continued = apple.decode_chunk(codes, frame_offset=0, is_final=True)
        assert continued.size == len(codes) * 1920
        assert np.corrcoef(continued, ref.decode_chunk(codes, frame_offset=0, is_final=True))[0, 1] > .985
    finally:
        ref.close()
        apple.close()


@pytest.mark.parametrize("kind", ["locenc", "locdit_estimator"])
def test_voxcpm_preserves_timestep_grid_and_projection_values(kind):
    import mlx.core as mx
    from streamvox.backends.apple.inference_thread import InferenceThread
    from streamvox.backends.apple.voxcpm import DiffusionEstimator, LocalEncoder
    from streamvox.backends.apple.voxcpm_linear import supports_packed_weights
    from streamvox.backends.ort.graph_runner import OrtGraphRunner
    from streamvox.backends.ort.session import OrtSessionConfig
    from streamvox.stages.flow_dit import FlowDiTStage

    path = ROOT / "voxcpm2-gguf/ckpt" / f"{kind}.onnx"
    config = OrtSessionConfig(backend="cpu", intra_op_threads=4)
    rng = np.random.default_rng(123)
    worker = InferenceThread("vox-test")
    before = mx.get_active_memory()
    actual = ref = None
    try:
        if kind == "locenc":
            ref = OrtGraphRunner(path, config)
            actual = worker.call(LocalEncoder, path, worker)
            for n in (1, 3, 10):
                inputs = {"patches": rng.standard_normal((1, n, 4, 64), dtype=np.float32)}
                expected = ref.run(inputs)["locenc_hidden"]
                np.testing.assert_allclose(actual.run(inputs)["locenc_hidden"], expected, atol=5e-5, rtol=5e-5)
        else:
            ref = FlowDiTStage(stage_id="locdit", estimator_path=path, session_config=config)
            model = worker.call(DiffusionEstimator, path, worker)
            actual = FlowDiTStage(stage_id="locdit", estimator_path=path, base_runner=model,
                                  base_solver=model.solve_euler)
            for steps, cfg in ((10, True), (4, False)):
                opts = dict(
                    noise=rng.standard_normal((1, 64, 4), dtype=np.float32),
                    cond=rng.standard_normal((1, 64, 4), dtype=np.float32),
                    mu=rng.standard_normal((1, 2048), dtype=np.float32),
                    timesteps=steps, cfg_value=2.0, rng=rng, use_cfg_zero_star=cfg,
                )
                expected = ref.solve_patch(**opts)
                np.testing.assert_allclose(actual.solve_patch(**opts), expected, atol=5e-5, rtol=5e-5)
        if supports_packed_weights():
            assert mx.get_active_memory() - before < 500 * 1024**2
    finally:
        if ref is not None:
            ref.close()
        if actual is not None:
            actual.close()
        worker.close()


def test_s2_reference_keeps_original_codes():
    from streamvox.assets.prompt_audio import load_and_resample_audio
    from streamvox.backends.apple.inference_thread import InferenceThread
    from streamvox.families.s2_pro.apple import AppleEncoder
    from streamvox.families.s2_pro.vocoder import S2ProCodecEncoder, load_codec_meta

    if not os.getenv("STREAMVOX_TEST_AUDIO"):
        pytest.skip("需要参考音频")
    audio = load_and_resample_audio(audio_path=os.environ["STREAMVOX_TEST_AUDIO"], target_sample_rate=44100)
    meta = load_codec_meta(S2 / "codec_true_streaming_meta.json")
    source = S2 / "codec_encode.onnx"
    ref = S2ProCodecEncoder(source, meta, backend="cpu", intra_op_threads=4)
    try:
        expected = ref.encode_audio(audio)
    finally:
        ref.close()
    worker = InferenceThread("encoder-test")
    encoder = AppleEncoder(source, meta, worker)
    try:
        np.testing.assert_array_equal(encoder.encode_audio(audio), expected)
    finally:
        encoder.close()
        worker.close()


def test_moss_shared_onnx_matches_native_and_cannot_reuse_a_different_prefix(tmp_path, monkeypatch):
    """对照同一份旧 ONNX 包。带 GGUF 的新版包自动使用另一套实现。"""
    name = "moss-tts-nano-onnx"
    path = ROOT / name
    if (path / "ckpt/gguf/global.gguf").exists() or not os.getenv("STREAMVOX_TEST_AUDIO"):
        pytest.skip("需要未附带 GGUF 的 MOSS 原始 ONNX 包和参考音")
    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    text = "我想听你讲一个关于海边的故事。"

    def render(engine, voice):
        return np.concatenate(list(engine.stream(text, voice=voice, seed=42)))

    with TTSEngine(model=path, device="cpu") as engine:
        voice = engine.create_voice(
            "ref", audio_path=os.environ["STREAMVOX_TEST_AUDIO"],
            prompt_text=os.environ["STREAMVOX_TEST_TRANSCRIPT"], persist=True,
        )
        expected = render(engine, voice)
    with TTSEngine(model=path, precision="apple_mixed") as engine:
        assert engine.runtime_info.metadata["shared_onnx"] == "true"
        np.testing.assert_allclose(render(engine, "ref"), expected, atol=1 / 32768)
        assert not engine.last_telemetry.prefix_cache_hit
        np.testing.assert_allclose(render(engine, "ref"), expected, atol=1 / 32768)
        assert engine.last_telemetry.prefix_cache_hit
        shared = engine.runtime.runner._runners["prefill"]
        assert shared is engine.runtime.runner._runners["decode"]
        from dataclasses import replace
        arrays = {k: a.copy() for k, a in voice.prompt_arrays.items()}
        codes = arrays["prompt_audio_codes"]
        codes.reshape(-1)[0] = (int(codes.reshape(-1)[0]) + 1) % 256
        other = engine.stream(text, voice=replace(voice, prompt_arrays=arrays), seed=42)
        next(other)
        other.close()
        assert not engine.last_telemetry.prefix_cache_hit
        np.testing.assert_allclose(render(engine, "ref"), expected, atol=1 / 32768)


def test_voxcpm_codec_matches_reference_with_history_and_resume():
    from streamvox.backends.apple.inference_thread import InferenceThread
    from streamvox.backends.apple.voxcpm_vae import AudioDecoder, AudioEncoder
    from streamvox.backends.ort.graph_runner import OrtGraphRunner
    from streamvox.backends.ort.session import OrtSessionConfig
    from streamvox.families.voxcpm2.vocoder import AudioVAEStreamingVocoder

    ckpt = ROOT / "voxcpm2-gguf/ckpt"
    config = OrtSessionConfig(backend="cpu", intra_op_threads=4)
    source = ckpt / "audio_vae_encoder_fp16.onnx"
    ref_enc = OrtGraphRunner(source, config)
    worker = InferenceThread("vae-test")
    encoder = worker.call(AudioEncoder, source, worker)
    rng = np.random.default_rng(193)
    try:
        samples = rng.normal(0, .08, (1, 1, 2560 * 16)).astype("f")
        feeds = {"waveform": samples}
        expected = ref_enc.run(feeds)["audio_feat"]
        features = encoder.run(feeds)["audio_feat"]
        assert features.shape == expected.shape == (1, 16, 4, 64)
        assert np.corrcoef(features.ravel(), expected.ravel())[0, 1] > .9999
    finally:
        ref_enc.close()
        encoder.close()
        worker.close()

    path = ckpt / "audio_vae_decoder_stateful_fp16.onnx"
    kwargs = dict(
        decoder_onnx_path=path, metadata_path=ckpt / "audio_vae_metadata.json", session_config=config,
        patch_size=4, decode_chunk_size=1920, latent_dim=64,
    )
    ref = AudioVAEStreamingVocoder(**kwargs)
    fast = AudioVAEStreamingVocoder(**kwargs, runner=AudioDecoder(path))
    try:
        fast.warmup()
        ref.warmup()
        for i, patch in enumerate(expected[0]):
            actual = fast.decode_chunk(patch[None], frame_offset=i)
            target = ref.decode_chunk(patch[None], frame_offset=i)
            assert actual.shape == target.shape == (7680,)
            assert np.corrcoef(actual, target)[0, 1] > .995
            if i == 10:
                state = fast.snapshot_state()
                baseline = ref.snapshot_state()
                assert len(state) == 26 and state.keys() == baseline.keys()
                for name, arr in state.items():
                    assert arr.dtype == np.float32 and arr.shape == baseline[name].shape
                    assert np.isfinite(arr).all()
                    assert np.corrcoef(arr.ravel(), baseline[name].ravel())[0, 1] > .995
                fast.reset(baseline)
                ref.reset(baseline)
        fast.reset()
        ref.reset()
        assert np.corrcoef(fast.decode_chunk(expected[0], frame_offset=0),
                           ref.decode_chunk(expected[0], frame_offset=0))[0, 1] > .995
    finally:
        fast.close()
        ref.close()
