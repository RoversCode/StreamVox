"""可选真机离线回归，设置 STREAMVOX_TEST_VOICE_WAV 后使用已安装的两个检查点。"""

from __future__ import annotations

import os
import socket
import sys
from contextlib import closing

import numpy as np
import pytest

from streamvox import TTSEngine
from streamvox.paths import get_default_model_root


@pytest.mark.parametrize(
    ("alias", "model"),
    [
        ("ZONOS3", "zonos3-mini-gguf"),
        ("Ming-3.0-TTS", "ming-3.0-tts-0.5b"),
    ],
)
def test_local_embedding_stream(alias, model, tmp_path, monkeypatch):
    reference = os.environ.get("STREAMVOX_TEST_VOICE_WAV")
    if not reference:
        pytest.skip("设置 STREAMVOX_TEST_VOICE_WAV 以运行两套真实权重的离线推理")
    assert (get_default_model_root() / model / "manifest.json").exists()

    def offline(*args, **kwargs):
        pytest.fail("本地合成发生联网请求")

    monkeypatch.setattr(socket.socket, "connect", offline)
    line = "原来你还留着那张照片。"
    transcript = os.environ.get("STREAMVOX_TEST_VOICE_TEXT")
    before = set(sys.modules)
    options = {"voice": "sample", "emotion": "高兴", "seed": 42, "max_frames": 100}
    with TTSEngine(alias, fast_verify=True, voice_store_dir=tmp_path) as tts:
        assert tts.model == tts.model_id == model
        if os.environ.get("STREAMVOX_TEST_CUDA") == "1":
            assert tts.actual_backends["cuda_device_id"] == 0
            assert tts.actual_backends["cuda"] == list(tts.family.cuda_stages)
        elif sys.platform == "darwin" and "mlx" in tts.actual_backends:
            assert tts.actual_backends["mlx"] == list(tts.family.stages)
        voice = tts.create_voice("sample", audio_path=reference, prompt_text=transcript)
        assert voice.prompt_arrays["speaker_embedding"].shape == (192,)
        tts.voices.clear_memory_cache()
        with closing(tts.stream(line, **options)) as chunks:
            audio = list(chunks)
        assert tts.sample_rate == 44100
        assert len(audio) >= 2 and all(chunk.dtype == np.float32 and chunk.ndim == 1 for chunk in audio)
        pcm = np.concatenate(audio)
        assert np.isfinite(pcm).all() and np.std(pcm) > 1e-4
        info = tts.last_telemetry
        assert info.chunks_emitted == len(audio)
        assert info.audio_seconds == pytest.approx(len(pcm) / tts.sample_rate)
        assert 0 < info.prefill_ms <= info.first_chunk_ms < info.total_ms
        with closing(tts.stream(line, voice=voice, emotion="悲伤", seed=17, max_frames=100)) as chunks:
            assert next(chunks).size
        (restored,) = tts.stream(line, stream=False, **options)
        np.testing.assert_array_equal(restored, pcm)
        if alias == "Ming-3.0-TTS" and transcript:
            (other,) = tts.stream(line, mode="continuation", stream=False, **options)
            assert np.isfinite(other).all() and not np.array_equal(other, pcm)
    assert not any(key.split(".")[0] in {"torch", "transformers"} for key in sys.modules.keys() - before)


def test_reference_modes_and_reload_offline(tmp_path, monkeypatch):
    """使用包含可选权重的本地检查点，覆盖真实编码、预设、CFG 和缓存隔离。"""
    source = os.environ.get("STREAMVOX_TEST_REFERENCE_BUNDLE")
    reference = os.environ.get("STREAMVOX_TEST_VOICE_WAV")
    if not source or not reference:
        pytest.skip("需提供本地 ZONOS3 检查点、预设、参考编码器和参考音频")
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("参考模式不应联网"))
    with TTSEngine(source, voice_store_dir=tmp_path) as engine:
        voice = engine.create_voice("sample", audio_path=reference, speaker_mode="reference")
        codes = voice.prompt_arrays["speaker_reference_codes"]
        assert codes.shape[1] == 10 and codes.dtype == np.int32

        def render(**kwargs):
            chunks = engine.stream("我们明天再来吧。", seed=42, max_frames=80, **kwargs)
            pcm = np.concatenate(list(chunks))
            assert np.isfinite(pcm).all() and np.max(np.abs(pcm)) > 0.002
            return pcm

        original = render(voice=voice)
        for kwargs in [
            {"preset": "Meilin", "mode": "reference", "decode_context": True},
            {"speaker_blend": ("Haoran", "Meilin"), "speaker_blend_t": 0.4},
            {"speaker_reference_codes": codes, "speaker_cfg_scale": 1.35},
            {"voice": voice, "mode": "embedding", "emotion": "sad", "controls_cfg_scale": 1.2},
            {"speaker_reference_codes": codes, "stream_codebooks": 5},
        ]:
            assert not np.array_equal(original, render(**kwargs))
        with closing(engine.stream("先停一下。", voice=voice, seed=3, speaker_cfg_scale=1.5)) as it:
            assert next(it).size
        engine.voices.clear_memory_cache()
        np.testing.assert_array_equal(original, render(voice="sample", stream=False))
        np.testing.assert_array_equal(original, render(speaker_reference_codes=codes))
        np.testing.assert_array_equal(original, render(voice=voice, stream_decode="whole"))


def test_real_ming_native_tasks_and_reference_switch(tmp_path, monkeypatch):
    reference = os.environ.get("STREAMVOX_TEST_VOICE_WAV")
    transcript = os.environ.get("STREAMVOX_TEST_VOICE_TEXT")
    if not reference or not transcript:
        pytest.skip("需要有转写的参考录音")
    monkeypatch.setattr(socket.socket, "connect", lambda *_: pytest.fail("Ming 推理不应联网"))
    with TTSEngine("Ming-3.0-TTS", voice_store_dir=tmp_path) as engine:
        voice = engine.create_voice("sample", audio_path=reference)
        line = "迈过这条小河，我们就到家了。"

        def read(**kwargs):
            pcm = np.concatenate(list(engine.stream(line, seed=42, max_frames=80, **kwargs)))
            assert np.isfinite(pcm).all() and np.max(np.abs(pcm)) > 0.002
            return pcm

        a = read(voice=voice)
        b = read(voice="sample", task="TTS", prompt_text=transcript, use_spk_emb=False)
        c = read(voice=voice, mode="continuation", prompt_text=transcript)
        assert not np.array_equal(a, b) and not np.array_equal(b, c)
        for options in [
            {"task": "VOICE_DESIGN", "controls": {"style": "一位沉稳的男声。"}},
            {"task": "IP", "preset": "灵小柔"},
            {"task": "FREEFORM", "instruction": "像讲故事一样轻声读。"},
            {"task": "BASIC", "controls": {"pitch": "高"}, "voice": voice},
            {"task": "DIALECT", "controls": {"dialect": "cantonese"}, "voice": voice},
            {"task": "PLAIN", "use_spk_emb": False},
        ]:
            assert not np.array_equal(a, read(**options))
        np.testing.assert_array_equal(a, read(speaker_embedding=voice.prompt_arrays["speaker_embedding"]))
