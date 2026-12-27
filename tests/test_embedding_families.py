"""以很小的帧生成器验证两个模型的引擎、音色与调度契约。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from streamvox import TTSEngine, VoiceProfile
from streamvox.assets.model_bundle import write_local_manifest
from streamvox.families import default_registry

ZONOS = "zonos3-mini-gguf"
MING = "ming-3.0-tts-0.5b"


class Decoder:
    sample_rate = 44100

    def warmup(self):
        self.warm = True

    def reset(self, initial_state=None):
        self.offset = 0

    def decode_chunk(self, codes_or_latent, *, frame_offset, is_final):
        assert frame_offset == self.offset and self.warm
        self.offset += len(codes_or_latent)
        return np.append(codes_or_latent.reshape(-1), [9] if is_final else []).astype(np.float32)

    def close(self):
        self.closed = True


class Network:
    providers = ()

    def __init__(self):
        self.vocoder = Decoder()
        self.seen = []
        self.count = 0

    def warmup(self):
        self.ready = True

    def speaker(self, pcm):
        assert self.ready and pcm.dtype == np.float32
        return np.arange(192, dtype=np.float32)

    def encode_prompt(self, pcm):
        return np.ones((4, 64), dtype=np.float32)

    def generate(self, text, embedding, cancel, *, prompt_latent, prompt_text, options, telemetry):
        telemetry.prefill_ms = 1.5
        self.seen.append((text, embedding, prompt_latent, prompt_text, options))
        for i in range(12):
            if cancel.is_cancelled:
                return
            self.count += 1
            yield np.array([i], dtype=np.float32)


@pytest.fixture(params=[ZONOS, MING])
def engine(request, monkeypatch, tmp_path):
    from streamvox.assets.upstream import FILES

    model = request.param
    family = default_registry.get(model)
    root = tmp_path / model
    paths = []
    for name in FILES[model]:
        if name == "LICENSE":
            continue
        path = root / "ckpt" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"data")
        paths.append(path)
    write_local_manifest(model=model, root_dir=root, asset_paths=paths, sources=["local"])
    network = Network()
    monkeypatch.setattr(type(family), "load_network", lambda *a, **kw: network)
    with TTSEngine(root, device="cpu", voice_store_dir=tmp_path / "voices") as instance:
        yield instance, network
    assert network.vocoder.closed


def test_saved_voice_uses_only_embedding_by_default(engine):
    tts, net = engine
    wave = np.sin(np.arange(24000, dtype=np.float32) / 33)
    tts.create_voice("demo", audio_data=wave, sample_rate=24000, prompt_text="参考音频。")
    voice = tts.get_voice("demo", include_references=False)
    assert voice.prompt_arrays["speaker_embedding"].shape == (192,)
    assert not voice.references
    stream = tts.stream(
        "[Sigh]原来如此。" if tts.model == MING else "原来如此。",
        voice="demo",
        emotion="高兴",
        seed=42,
        first_chunk_frames=2,
        chunk_frames=4,
    )
    np.testing.assert_array_equal(next(stream), [0, 1])
    assert net.count < 12
    np.testing.assert_array_equal(np.concatenate(list(stream)), [*range(2, 12), 9])
    text, spk, latent, transcript, options = net.seen[0]
    np.testing.assert_array_equal(spk, voice.prompt_arrays["speaker_embedding"])
    assert latent is None and transcript is None
    assert tts.last_telemetry.frames_generated == 12
    assert tts.last_telemetry.audio_seconds == pytest.approx(13 / 44100)
    if tts.model == MING:
        assert text.startswith("[Sigh]")
        assert json.loads(options["instruction"])["audio_sequence"][0]["情感"] == "高兴"
        list(tts.stream("你好。", voice=voice, mode="continuation"))
        assert net.seen[1][2].shape == (4, 64) and net.seen[1][3] == "参考音频。"
    else:
        assert options["controls"] == {"emotions.happy": 2.5}
        assert "prompt_latent" not in voice.prompt_arrays


def test_close_stream_reset_segments_and_bad_voices(engine):
    tts, net = engine
    voice = tts.create_voice("alice", audio_data=np.sin(np.arange(16000)), sample_rate=16000, persist=False)
    stream = tts.stream("第一句话。", voice=voice)
    next(stream)
    with pytest.raises(RuntimeError):
        next(tts.stream("不能重入。", voice=voice))
    stream.close()
    result = list(tts.stream("第一句。第二句。", voice=voice, stream=False, min_length=1, max_length=4))
    assert len(result) == 1 and len(result[0]) == 26
    assert [item[0] for item in net.seen[-2:]] == ["第一句。", "第二句。"]
    assert tts.last_telemetry.prefill_ms == 3.0
    assert tts.last_telemetry.frames_generated == 24 and tts.last_telemetry.chunks_emitted == 1
    if tts.model == MING:
        with pytest.raises(ValueError, match="prompt_text"):
            next(tts.stream("继续。", voice=voice, mode="continuation"))
    for bad in (np.ones(193), np.zeros(192), np.full(192, np.nan)):
        broken = VoiceProfile("bad", tts.model, "prompt", 44100, prompt_arrays={"speaker_embedding": bad})
        with pytest.raises(ValueError, match="speaker_embedding"):
            next(tts.stream("内容", voice=broken))
    assert tts.actual_backends["numpy"]


@pytest.mark.parametrize("model", [ZONOS, MING])
def test_control_validation(model):
    family = default_registry.get(model)
    for opts in [
        {"seed": True},
        {"unknown": 3},
        {"chunk_frames": 0},
        {"max_frames": -1},
        {"emotion": "not_an_emotion"},
        {"controls": {"mystery": 1}},
        {"mode": "bad"},
        {"first_chunk_frames": 2.5},
        {"remove_meaningless_chars": 1},
    ]:
        with pytest.raises((TypeError, ValueError)):
            family.normalize_synthesize_kwargs(**opts)
    if model == MING:
        with pytest.raises(ValueError):
            family.normalize_synthesize_kwargs(instruction="轻声", emotion="happy")
        x = family.normalize_synthesize_kwargs(controls={"speed": "慢速", "pitch": "低"}, emotion="sad")
        row = json.loads(x["instruction"])["audio_sequence"][0]
        assert (row["语速"], row["基频"], row["情感"]) == ("慢速", "低", "悲伤")
        assert family.normalize_synthesize_kwargs(instruction="轻声")["instruction"] == "轻声"
    else:
        with pytest.raises(ValueError):
            family.normalize_synthesize_kwargs(controls={"emotions.sad": float("nan")})
        x = family.normalize_synthesize_kwargs(controls={"delivery.whisper": 2.0}, emotion="sad")
        assert x["controls"] == {"delivery.whisper": 2.0, "emotions.sad": 4.0}


def test_no_reference_design_and_cold_reload(engine):
    tts, net = engine
    list(tts.stream("读一句话。", emotion="中性", seed=0))
    assert net.seen[-1][1] is None
    a = tts.create_voice("my_voice", audio_data=np.sin(np.arange(22050)), sample_rate=22050)
    tts.voices.clear_memory_cache()
    list(tts.stream("读一句话。", voice="my_voice"))
    np.testing.assert_array_equal(a.prompt_arrays["speaker_embedding"], net.seen[-1][1])


@pytest.mark.parametrize(
    "name,kwargs",
    [
        ("ZONOS3", {"llama_backend": "cpu"}),
        ("ZONOS3", {"onnx_provider": "cpu"}),
        ("Ming-3.0-TTS", {"llama_backend": "cuda"}),
        ("Ming-3.0-TTS", {"onnx_provider": "cuda"}),
        ("Ming-3.0-TTS", {"device": "gpu:1"}),
        ("ZONOS3", {"precision": "native_bf16"}),
    ],
)
def test_invalid_backend_fails_before_download(monkeypatch, tmp_path, name, kwargs):
    from streamvox.assets import download

    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    monkeypatch.setattr(download, "download_model", lambda *a, **kw: pytest.fail("unexpected download"))
    with pytest.raises(ValueError):
        TTSEngine(name, **kwargs)


def test_ming_does_not_queue_two_steady_chunks_before_second_packet(engine):
    tts, _ = engine
    options = tts.family.normalize_synthesize_kwargs()
    policy = options["chunk_policy"]
    assert policy.second_chunk_frames <= 2
    assert tts.runtime.pipeline.max_inflight_chunks == 1
    assert (
        tts.family.normalize_synthesize_kwargs(chunk_frames=7)["chunk_policy"].second_chunk_frames is None
    )


@pytest.mark.parametrize("model", ["ZONOS3", "Ming-3.0-TTS"])
def test_example_accepts_voice_vector_without_transcript(monkeypatch, tmp_path, model):
    import runpy
    import sys
    from pathlib import Path

    import streamvox

    script = Path(__file__).resolve().parents[1] / "example" / "synthesize.py"
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"fixture")
    with_reference = ["--reference-audio", str(ref)]

    def record_engine(**kw):
        assert kw["model"] == model
        raise RuntimeError("args accepted")

    monkeypatch.setattr(streamvox, "TTSEngine", record_engine)
    native = (
        ["--preset", "Meilin", "--mode", "reference"]
        if model == "ZONOS3"
        else ["--task", "FREEFORM", "--instruction", "像面对面聊天。"]
    )
    for args in [with_reference, [], native]:
        monkeypatch.setattr(sys, "argv", ["synthesize", "--model", model, "--text", "你好。", *args])
        with pytest.raises(RuntimeError, match="args accepted"):
            runpy.run_path(str(script), run_name="__main__")


def test_precomputed_voice_uses_the_same_projection_and_rejects_conflicts(engine, tmp_path):
    tts, net = engine
    vec = np.arange(192, dtype="f")
    path = tmp_path / "spk.npy"
    np.save(path, vec[None])
    for value in (path, vec):
        list(tts.stream("今天周日。", speaker_embedding=value))
        np.testing.assert_array_equal(net.seen[-1][1], vec)
    with pytest.raises(ValueError, match="speaker_embedding"):
        next(tts.stream("你好", speaker_embedding=np.zeros(192)))
    with pytest.raises(ValueError, match="speaker_embedding"):
        next(
            tts.stream("你好", prompt_audio_data=vec, prompt_audio_sample_rate=44100, speaker_embedding=vec)
        )


def test_native_ming_prompt_routes(engine):
    tts, net = engine
    if tts.model != MING:
        return
    voice = tts.create_voice(
        "m", audio_data=np.sin(np.arange(44100)), sample_rate=44100, prompt_text="前文"
    )
    list(tts.stream("后文。", voice=voice, task="TTS", use_spk_emb=False))
    assert net.seen[-1][1] is None and net.seen[-1][2].shape == (4, 64)
    assert net.seen[-1][3] == "前文" and net.seen[-1][4]["speaker_slots"] == 0
    list(tts.stream("后文。", voice=voice, task="TTS", use_spk_emb=True))
    assert net.seen[-1][1].shape == (192,) and net.seen[-1][3] == "前文"
    list(tts.stream("后文。", voice=voice, mode="embedding", task="TTS"))
    assert net.seen[-1][3] is None
    list(tts.stream("独白。", task="IP", preset="灵小柔", use_zero_spk_emb=True))
    assert net.seen[-1][1] is None and net.seen[-1][4]["speaker_slots"] == 1
    list(tts.stream("独白。", task="plain", use_spk_emb=False))
    assert net.seen[-1][4]["speaker_slots"] == 0
    with pytest.raises(ValueError, match="use_spk_emb"):
        next(tts.stream("文本", use_spk_emb=True))
    with pytest.raises(ValueError, match="use_zero_spk_emb"):
        next(tts.stream("文本", voice=voice, use_zero_spk_emb=True))
    net.seen.clear()
    list(
        tts.stream("第一句。第二句。", task="STYLE", controls={"style": "女生"}, min_length=1, max_length=4)
    )
    assert net.seen[0][1] is None and net.seen[1][1].shape == (192,)
    assert net.seen[1][3] == "第一句。" and net.seen[1][2].shape == (4, 64)
    list(tts.stream("不切。原文。", task="SEED", raw_text=True, max_length=2))
    assert net.seen[-1][0] == "不切。原文。"


def test_reference_bundles_are_portable_and_old_audio_is_encoded_once(engine, monkeypatch):
    tts, net = engine
    if tts.model != ZONOS:
        return
    calls = []
    codes = np.arange(50, dtype=np.int32).reshape(5, 10)

    def encode(self, runtime, pcm):
        calls.append(len(pcm))
        return codes

    monkeypatch.setattr(type(tts.family), "encode_reference", encode)
    audio = np.sin(np.arange(44100))
    tts.create_voice("ref", audio_data=audio, sample_rate=44100, speaker_mode="reference")
    tts.voices.clear_memory_cache()
    saved = tts.get_voice("ref", include_references=False)
    assert not saved.references and saved.prompt_meta["speaker_mode"] == "reference"
    np.testing.assert_array_equal(saved.prompt_arrays["speaker_reference_codes"], codes)
    for voice in ["ref", saved]:
        list(tts.stream("你好。", voice=voice))
        assert net.seen[-1][1] is None
        np.testing.assert_array_equal(net.seen[-1][4]["speaker_reference_codes"], codes)
    assert len(calls) == 1
    list(tts.stream("内容。", voice=saved, mode="embedding"))
    np.testing.assert_array_equal(net.seen[-1][1], saved.prompt_arrays["speaker_embedding"])
    assert net.seen[-1][4].get("speaker_reference_codes") is None
    tts.create_voice("old", audio_data=audio * 0.5, sample_rate=44100)
    tts.voices.clear_memory_cache()
    for _ in range(2):
        list(tts.stream("内容。", voice="old", mode="reference"))
    assert len(calls) == 2
    list(tts.stream("原声。", speaker_reference_codes=codes, decode_context=True))
    assert net.seen[-1][1] is None and len(calls) == 2
    for options in (
        {"speaker_mode": "reference"},
        {"mode": "embedding", "speaker_reference_codes": codes},
        {"speaker_embedding": np.ones(192), "speaker_reference_codes": codes},
        {"voice": saved, "preset": "Meilin"},
        {"mode": "reference", "speaker_blend": ("Meilin", "Haoran")},
        {"speaker_cfg_scale": 1.2, "controls_cfg_scale": 1.3},
        {"mode": "reference", "speaker_reference_codes": codes, "controls": {"texture.husky": 1.5}},
        {"mode": "embedding", "voice": "old", "decode_context": True},
        {"speaker_cfg_scale": 1.2},
        {"controls_cfg_scale": 1.2},
    ):
        with pytest.raises(ValueError):
            next(tts.stream("内容。", **options))


def test_zonos_precomputed_presets_skip_the_encoder_and_support_slerp(engine, monkeypatch, tmp_path):
    tts, net = engine
    if tts.model != ZONOS:
        return
    a, b = np.eye(192, dtype=np.float32)[:2]
    codes = np.full((30, 10), 123, np.int32)
    from streamvox.assets import zonos3

    def ensure(root, names, **kwargs):
        assert len(names) == 1 and names[0].endswith(".npy")
        data = codes if ".codes." in names[0] else (a if "Meilin" in names[0] else b)
        file = tmp_path / Path(names[0]).name
        np.save(file, data)
        return [file]

    from pathlib import Path

    monkeypatch.setattr(zonos3, "ensure", ensure)
    list(tts.stream("早。", preset="Meilin"))
    np.testing.assert_array_equal(net.seen[-1][1], a)
    list(tts.stream("早。", preset="Haoran", mode="reference"))
    np.testing.assert_array_equal(net.seen[-1][4]["speaker_reference_codes"], codes)
    list(tts.stream("早。", speaker_blend=("Meilin", "Haoran"), speaker_blend_t=0.5))
    np.testing.assert_allclose(net.seen[-1][1], (a + b) * np.float32(2**-0.5), atol=1e-6)


def test_reference_splits_full_sentences_without_fragmenting_short_questions(engine):
    tts, net = engine
    if tts.model != ZONOS:
        return
    codes = np.ones((40, 10), np.int32)
    first, second = "先检查一下麦克风，然后打开日历。", "你还可以随时叫我停下来。"
    list(tts.stream(first + second, speaker_reference_codes=codes, seed=1))
    assert [s[0] for s in net.seen] == [first, second]
    assert [s[4]["seed"] for s in net.seen] == [1, 2]
    list(tts.stream(first + second, speaker_reference_codes=codes, split_sentences=False))
    assert net.seen[-1][0] == first + second
    list(tts.stream("现在几点了？我们走吧。", speaker_reference_codes=codes))
    assert net.seen[-1][0] == "现在几点了？我们走吧。"


def test_ming_multiple_recordings_build_slots_and_one_continuation(engine):
    tts, net = engine
    audio = [np.sin(np.arange(16000)), np.cos(np.arange(24000))]
    kw = {"audio_data": audio, "sample_rate": [16000, 24000], "prompt_text": ["第一段。", "第二段。"]}
    if tts.model == ZONOS:
        with pytest.raises(ValueError):
            tts.create_voice("multi", **kw)
        return
    profile = tts.create_voice("multi", **kw)
    assert profile.prompt_arrays["speaker_embedding"].shape == (2, 192)
    assert len(profile.references) == 2 and profile.references[1].index == 1
    assert all(len(r.audio) == 44100 for r in profile.references)
    tts.voices.clear_memory_cache()
    list(tts.stream("继续。", mode="continuation", voice="multi"))
    assert net.seen[-1][1].shape == (2, 192) and net.seen[-1][3] == "第一段。第二段。"
    assert net.seen[-1][4]["speaker_slots"] == 2
    with pytest.raises(ValueError, match="prompt_text"):
        tts.create_voice("partial", **dict(kw, prompt_text=["前一段", ""]))


def test_ming_later_transcript_can_enable_continuation_without_recreating_voice(engine):
    tts, net = engine
    if tts.model != MING:
        return
    tts.create_voice("saved", audio_data=np.sin(np.arange(16000)), sample_rate=16000)
    tts.voices.clear_memory_cache()
    for s in ("原来如此。", "原来，如此。"):
        list(tts.stream("继续。", voice="saved", mode="continuation", prompt_text=s))
        assert net.seen[-1][2] is not None and net.seen[-1][3] == s
    list(tts.stream("默认。", voice="saved"))
    assert net.seen[-1][2] is None and net.seen[-1][3] is None


def test_upstream_npz_embeddings_and_matrix_semantics(engine, tmp_path):
    tts, net = engine
    rows = np.stack([np.arange(192, dtype="f"), np.arange(192, dtype="f")[::-1]])
    named = tmp_path / "named.npz"
    np.savez_compressed(named, description="demo", emb=rows)
    single = tmp_path / "single.npz"
    np.savez(single, speaker=rows)
    structured = np.empty(2, dtype=[("emb", np.float32, (192,)), ("stamp", np.int32)])
    structured["emb"] = rows
    for x in [named, single, rows, structured]:
        list(tts.stream("好。", speaker_embedding=x))
        expected = rows if tts.model == MING else rows.mean(axis=0)
        np.testing.assert_array_equal(net.seen[-1][1], expected)
    multiple = tmp_path / "multi.npz"
    np.savez(multiple, a=rows[0], b=rows[1])
    with pytest.raises(ValueError, match="emb"):
        next(tts.stream("好。", speaker_embedding=multiple))
    np.savez(multiple, emb=np.array([{}], dtype=object))
    with pytest.raises(ValueError):
        next(tts.stream("好。", speaker_embedding=multiple))
