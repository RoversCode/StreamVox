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
