"""验证参考音频规整哈希、VoiceStore 热冷资产分离、TTSEngine.get_voice 与模型家族 create_voice 契约。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from streamvox.assets.prompt_audio import (
    build_voice_reference,
    compute_prompt_audio_sha256,
    normalize_prompt_audio,
)
from streamvox.assets.voice_bundle import VoiceProfile
from streamvox.assets.voice_store import VoiceStore
from streamvox.engine import TTSEngine
from streamvox.families.base import RuntimeInfo
from streamvox.families.s2_pro import S2Pro4BGGUFFamily, S2ProRuntime
from streamvox.families.voxcpm2 import VoxCPM2Family, VoxCPM2GGUFRuntime


class _FakeS2Tokenizer:
    """最小 S2-Pro 分词器替身，供单测构建前缀长度检查。"""

    semantic_begin_id = 1000

    def encode(self, text: str) -> list[int]:
        return [1, 2, max(3, len(text))]


class _FakeS2Runtime(S2ProRuntime):
    """绕过真实模型加载，仅验证 S2Pro4BGGUFFamily.create_voice 的多参考对齐语义。"""

    def __init__(self) -> None:
        self.model_name = "s2-pro-4b-gguf"
        self.sample_rate = 24000
        self.num_codebooks = 10
        self.tokenizer = _FakeS2Tokenizer()
        self.config = types.SimpleNamespace(n_ctx=2048)
        self.runtime_info = RuntimeInfo(
            model="s2-pro-4b-gguf",
            family="S2Pro4BGGUFFamily",
            bundle_loaded=True,
            asset_count=0,
            compat_fingerprint="s2pro-fp",
        )

    def encode_reference_audio(self, audio: np.ndarray) -> np.ndarray:
        frames = max(1, int(audio.shape[-1]))
        return np.ones((self.num_codebooks, frames), dtype=np.int64)

    def prewarm_vocoder_for_reference(self, prompt_codes: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return {"state_0": np.asarray([prompt_codes.shape[1]], dtype=np.float32)}, np.zeros((self.num_codebooks, 0), dtype=np.int64)


class _FakeVoxInputBuilder:
    def prepare_prompt_source_features(
        self,
        wav_path: str | None,
        audio: np.ndarray | None,
        *,
        padding_mode: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        _ = wav_path, padding_mode
        if audio is None:
            raise ValueError("audio is required in this fake runtime")
        length = max(1, int(np.asarray(audio).size))
        feat = np.ones((length, 2, 3), dtype=np.float32)
        hidden = np.ones((length, 2, 3), dtype=np.float32)
        return feat, hidden


class _FakeVoxRuntime(VoxCPM2GGUFRuntime):
    """绕过真实模型加载，仅验证 VoxCPM2Family.create_voice 的热特征与冷参考隔离语义。"""

    def __init__(self) -> None:
        self.model_name = "voxcpm2-gguf"
        self.assets = types.SimpleNamespace(audio_encode_sample_rate=16000, audio_output_sample_rate=16000)
        self.input_builder = _FakeVoxInputBuilder()
        self.runtime_info = RuntimeInfo(
            model="voxcpm2-gguf",
            family="VoxCPM2Family",
            bundle_loaded=True,
            asset_count=0,
            compat_fingerprint="vox-fp",
        )

    @property
    def sample_rate(self) -> int:
        return 16000


class VoiceReferenceTests(unittest.TestCase):
    def test_build_voice_reference_uses_target_sample_rate_for_hash_only(self) -> None:
        audio = np.asarray([[0.2, -0.2], [0.4, -0.4]], dtype=np.float32)

        reference = build_voice_reference(audio=audio, sample_rate=24000, index=3)
        same = build_voice_reference(audio=audio.copy(), sample_rate=24000, index=3)
        different_rate = build_voice_reference(audio=audio.copy(), sample_rate=48000, index=3)

        self.assertEqual(reference.index, 3)
        self.assertEqual(reference.audio.dtype, np.float32)
        self.assertEqual(reference.audio.ndim, 1)
        self.assertFalse(hasattr(reference, "sample_rate"))
        self.assertFalse(hasattr(reference, "source"))
        self.assertFalse(hasattr(reference, "source_path"))
        self.assertEqual(reference.audio_sha256, same.audio_sha256)
        self.assertNotEqual(reference.audio_sha256, different_rate.audio_sha256)

    def test_compute_prompt_audio_sha256_is_stable(self) -> None:
        audio = np.asarray([0.1, -0.2, 0.3], dtype=np.float32)

        first = compute_prompt_audio_sha256(audio, 24000)
        second = compute_prompt_audio_sha256(audio.copy(), 24000)

        self.assertEqual(first, second)
        self.assertEqual(len(first), 64)

    def test_normalize_prompt_audio_preserves_time_axis_for_common_stereo_layouts(self) -> None:
        channel_first = np.asarray([[0.0, 0.2, 0.4], [1.0, 1.2, 1.4]], dtype=np.float32)
        channel_last = channel_first.T

        first = normalize_prompt_audio(channel_first)
        last = normalize_prompt_audio(channel_last)

        np.testing.assert_allclose(first, np.asarray([0.5, 0.7, 0.9], dtype=np.float32))
        np.testing.assert_allclose(last, np.asarray([0.5, 0.7, 0.9], dtype=np.float32))


class VoiceStoreIsolationTests(unittest.TestCase):
    def test_store_keeps_cold_references_separate_from_hot_prompt_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("streamvox.assets.voice_store.get_streamvox_home", return_value=Path(temp_dir)):
                store = VoiceStore(model="fake-model")
                profile = VoiceProfile(
                    voice_id="demo",
                    model="fake-model",
                    kind="prompt",
                    sample_rate=24000,
                    prompt_arrays={"codes": np.asarray([1, 2, 3], dtype=np.int64)},
                    prompt_meta={"prompt_text": ["第一句", "第二句"], "adapter_text": "模型私有文本"},
                    metadata={"speaker": "demo"},
                    references=(
                        build_voice_reference(
                            audio=np.asarray([0.1, -0.2], dtype=np.float32),
                            sample_rate=24000,
                            index=0,
                            prompt_text="第一句",
                        ),
                        build_voice_reference(
                            audio=np.asarray([0.3, -0.4], dtype=np.float32),
                            sample_rate=24000,
                            index=1,
                            prompt_text="第二句",
                        ),
                    ),
                )

                store.save_profile(profile)
                hot = store.get("demo", include_references=False)
                full = store.get("demo", include_references=True)

        self.assertIsNotNone(hot)
        assert hot is not None
        self.assertEqual(hot.prompt_meta["adapter_text"], "模型私有文本")
        self.assertEqual(hot.references, ())
        np.testing.assert_array_equal(hot.prompt_arrays["codes"], np.asarray([1, 2, 3], dtype=np.int64))

        self.assertIsNotNone(full)
        assert full is not None
        self.assertEqual(len(full.references), 2)
        self.assertEqual([ref.prompt_text for ref in full.references], ["第一句", "第二句"])
        np.testing.assert_allclose(full.references[0].audio, np.asarray([0.1, -0.2], dtype=np.float32))

    def test_store_preserves_none_prompt_text_placeholder(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("streamvox.assets.voice_store.get_streamvox_home", return_value=Path(temp_dir)):
                store = VoiceStore(model="fake-model")
                profile = VoiceProfile(
                    voice_id="audio-only",
                    model="fake-model",
                    kind="prompt",
                    sample_rate=24000,
                    prompt_arrays={"feat": np.asarray([0.5], dtype=np.float32)},
                    prompt_meta={"prompt_text": None},
                    references=(
                        build_voice_reference(
                            audio=np.asarray([0.1, -0.2], dtype=np.float32),
                            sample_rate=24000,
                            index=0,
                            prompt_text=None,
                        ),
                    ),
                )
                store.save_profile(profile)
                restored = store.get("audio-only", include_references=True)

        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(len(restored.references), 1)
        self.assertIsNone(restored.references[0].prompt_text)


class TTSEngineVoiceQueryTests(unittest.TestCase):
    def test_get_voice_returns_none_for_missing_voice(self) -> None:
        engine = TTSEngine.__new__(TTSEngine)
        engine.model = "fake-model"
        engine.voices = types.SimpleNamespace(get=lambda *_args, **_kwargs: None)

        self.assertIsNone(engine.get_voice("missing"))

    def test_get_voice_returns_profile_with_references_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            store = VoiceStore(model="fake-model", root_dir=Path(temp_dir))
            ref = build_voice_reference(
                audio=np.asarray([0.1, -0.1], dtype=np.float32),
                sample_rate=24000,
                index=0,
                prompt_text="参考文本",
            )
            store.save_profile(
                VoiceProfile(
                    voice_id="demo",
                    model="fake-model",
                    kind="prompt",
                    sample_rate=24000,
                    prompt_arrays={"codes": np.asarray([1], dtype=np.int64)},
                    prompt_meta={"adapter_text": "模型私有文本"},
                    references=(ref,),
                )
            )
            engine = TTSEngine.__new__(TTSEngine)
            engine.model = "fake-model"
            engine.voices = store

            voice = engine.get_voice("demo")
            hot_only = engine.get_voice("demo", include_references=False)

        self.assertIsNotNone(voice)
        assert voice is not None
        self.assertEqual(voice.voice_id, "demo")
        self.assertEqual(len(voice.references), 1)
        self.assertEqual(voice.references[0].prompt_text, "参考文本")
        assert hot_only is not None
        self.assertEqual(hot_only.references, ())


class FamilyCreateVoiceReferenceTests(unittest.TestCase):
    def test_s2_pro_preserves_multi_reference_alignment(self) -> None:
        family = S2Pro4BGGUFFamily()
        voice = family.create_voice(
            _FakeS2Runtime(),
            voice_id="demo",
            sample_rate=[24000, 24000],
            audio_data=[
                np.asarray([0.1, 0.2], dtype=np.float32),
                np.asarray([0.3, 0.4], dtype=np.float32),
            ],
            prompt_text="单条文本",
        )

        self.assertEqual(voice.model, "s2-pro-4b-gguf")
        self.assertEqual(voice.prompt_meta["prompt_text"], ["单条文本"])
        self.assertEqual(len(voice.references), 2)
        self.assertEqual([ref.prompt_text for ref in voice.references], ["单条文本", None])

    def test_voxcpm2_create_voice_separates_hot_features_from_cold_references(self) -> None:
        family = VoxCPM2Family()
        audio = np.asarray([0.0, 0.5, -0.5], dtype=np.float32)

        voice = family.create_voice(
            _FakeVoxRuntime(),
            voice_id="demo",
            sample_rate=16000,
            audio_data=audio,
            prompt_text="提示文本",
        )

        self.assertIn("prompt_audio_feat", voice.prompt_arrays)
        self.assertIn("reference_audio_feat", voice.prompt_arrays)
        self.assertNotIn("prompt_audio", voice.prompt_arrays)
        self.assertNotIn("reference_audio", voice.prompt_arrays)
        self.assertNotIn("prompt_wav_path", voice.prompt_meta)
        self.assertNotIn("reference_wav_path", voice.prompt_meta)
        self.assertEqual(len(voice.references), 1)
        self.assertEqual(voice.references[0].prompt_text, "提示文本")
        np.testing.assert_allclose(voice.references[0].audio, audio)

    def test_voxcpm2_create_voice_allows_audio_only_with_none_prompt_text(self) -> None:
        family = VoxCPM2Family()
        audio = np.asarray([0.0, 0.5, -0.5], dtype=np.float32)

        voice = family.create_voice(
            _FakeVoxRuntime(),
            voice_id="audio-only",
            sample_rate=16000,
            audio_data=audio,
            prompt_text=None,
        )

        self.assertEqual(len(voice.references), 1)
        self.assertIsNone(voice.references[0].prompt_text)


if __name__ == "__main__":
    unittest.main()
