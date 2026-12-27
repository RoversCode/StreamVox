"""独立核对 Kaldi 特征、声纹槽位、逐块插值和 iSTFT。"""

from __future__ import annotations

import numpy as np
import pytest

from streamvox.families import default_registry


def test_ming_frontend_is_available():
    family = default_registry.get("ming-3.0-tts-0.5b")
    opts = family.normalize_synthesize_kwargs(language="ja")
    assert "Japanese" in opts["prompt"]
    assert "Target language" not in family.normalize_synthesize_kwargs()["prompt"]


def test_speaker_filterbank():
    from streamvox.families.ming.speaker import fbank

    pcm = np.random.default_rng(450).standard_normal(16000, dtype=np.float32) * 0.1
    feat = fbank(pcm)
    assert feat.shape == (98, 80) and feat.dtype == np.float32
    assert np.max(np.abs(feat.mean(0))) < 1e-5
    assert np.isfinite(feat).all()
    with pytest.raises(ValueError):
        fbank(pcm[:160])


def test_prompt_slots_are_separate():
    from streamvox.families.ming.network import prompt_ids

    def tokens(text):
        if text == "<|vision_pad|>":
            return [151654]
        if text == "<audio>":
            return [151706]
        return [ord(c) for c in text]

    plain, pos = prompt_ids(tokens, "say", "你好。", "轻声", None, 0)
    assert plain[pos] == 151654 and plain[-1] == 151706 and 151705 not in plain
    continued, _ = prompt_ids(tokens, "say", "你好。", "轻声", "前文。", 3)
    assert continued[-4:] == [151706, 151705, 151705, 151705]
    assert ord("前") not in plain and ord("前") in continued


def test_streaming_interpolation_and_overlap_add():
    from streamvox.families.ming.vocoder import Interpolator, OverlapAdd

    rng = np.random.default_rng(5)
    x = rng.normal(size=(11, 3)).astype(np.float32)
    times = (np.arange(len(x) * 4) + 0.5) / 4 - 0.5
    expected = np.stack([np.interp(times, np.arange(len(x)), c) for c in x.T], axis=-1)

    for step in (1, 2, 4, 11):
        interp = Interpolator(np)
        segments = [interp.push(x[i : i + step], False) for i in range(0, len(x), step)]
        segments.append(interp.push(x[:0], True))
        np.testing.assert_allclose(np.concatenate(segments), expected, atol=1e-6)

    window = np.hanning(3529)[:-1].astype(np.float32)
    frames = rng.normal(size=(44, 3528)).astype(np.float32)
    reference = OverlapAdd(window).push(frames, True)
    assert reference.shape == (44 * 882,)
    for step in (1, 2, 4, 11):
        ola = OverlapAdd(window)
        pcm = [ola.push(frames[i : i + step], False) for i in range(0, len(frames), step)]
        pcm.append(ola.push(frames[:0], True))
        np.testing.assert_allclose(np.concatenate(pcm), reference, atol=1e-6)


def test_causal_attention_matches_incremental_with_sliding_window():
    from streamvox.families.ming.transformer import Qwen
    from streamvox.families.ming.weights import Weights

    rng = np.random.default_rng(777)
    # 单层、单 KV 头，和正式模型相同的 64 维 head。
    weights = {}
    for name, shape in {
        "self_attn.q_proj": (128, 128),
        "self_attn.k_proj": (64, 128),
        "self_attn.v_proj": (64, 128),
        "self_attn.o_proj": (128, 128),
        "mlp.gate_proj": (64, 128),
        "mlp.up_proj": (64, 128),
        "mlp.down_proj": (128, 64),
    }.items():
        weights["test.layers.0." + name + ".weight"] = rng.normal(0, 0.04, shape).astype(np.float32)
    for name in ["layers.0.input_layernorm", "layers.0.post_attention_layernorm", "norm"]:
        weights[f"test.{name}.weight"] = np.ones(128, np.float32)
    q = Qwen(Weights(np, weights), "test", layers=1, window=8)
    x = rng.normal(size=(1, 29, 128)).astype(np.float32)
    expected = q(x)
    state = {}
    output = np.concatenate([q(x[:, i : i + 3], state) for i in range(0, 29, 3)], axis=1)
    np.testing.assert_allclose(output, expected, atol=3e-6)
    assert state[0][0].shape[2] <= 8


def test_ming_grows_audio_buffer_before_large_packets():
    family = default_registry.get("ming-3.0-tts-0.5b")
    policy = family.normalize_synthesize_kwargs()["chunk_policy"]
    # 两帧首包还要扣除插值和 iSTFT 的延迟，后面至少连续两包用小分块。
    assert policy.first_chunk_frames == 2
    assert policy.second_chunk_frames == 2 and policy.second_chunk_count >= 2
    assert policy.steady_frames == 4


@pytest.mark.parametrize(
    "task,fields,key,expected",
    [
        ("BASIC", {"speed": "慢速", "pitch": "中", "volume": "高"}, "语速", "慢速"),
        ("emotion", {"emotion": "happy"}, "情感", "高兴"),
        ("Dialect", {"dialect": "cantonese"}, "dialect", "cantonese"),
        ("IP", {"ip": "UK_George"}, "IP", "UK_George"),
        ("VOICE_DESIGN", {"style": "一位温柔的女声"}, "风格", "一位温柔的女声"),
        ("style", {"style": "轻松自然"}, "风格", "轻松自然"),
    ],
)
def test_ming_native_task_captions(task, fields, key, expected):
    import json

    family = default_registry.get("ming-3.0-tts-0.5b")
    opts = family.normalize_synthesize_kwargs(task=task, controls=fields)
    item = json.loads(opts["instruction"])["audio_sequence"][0]
    assert item[key] == expected
    assert list(item)[-2:] == ["BGM", "ip" if key == "dialect" else "IP"]
    assert "Target language" not in opts["prompt"]


def test_ming_unconditioned_and_multiple_speaker_slots():
    from streamvox.families.ming.network import prompt_ids

    def encode(text):
        return [151654] if text == "<|vision_pad|>" else list(map(ord, text))

    ids, pos = prompt_ids(encode, "prompt", "文本", None, "原声", 4, speakers=0)
    assert pos is None and 151654 not in ids and ids[-4:] == [151705] * 4
    ids, positions = prompt_ids(encode, "prompt", "文本", None, None, 0, speakers=2)
    assert len(positions) == 2 and [ids[i] for i in positions] == [151654, 151654]


def test_ming_aliases_presets_freeform_and_conflicts():
    import json

    norm = default_registry.get("ming-3.0-tts-0.5b").normalize_synthesize_kwargs
    for task in ("seed", "TTS", "plain", "MULTILINGUAL", "multilingual-tts"):
        assert "Target language: Chinese." in norm(task=task, language_id="Chinese")["prompt"]
    assert norm(task="freeform", instruction="  轻轻地读。 ")["instruction"] == "轻轻地读。"
    assert json.loads(norm(preset="灵小柔")["instruction"])["audio_sequence"][0]["IP"] == "灵小柔"
    data = norm(task="emotion", emotion="sad", instruction_schema="en")
    assert json.loads(data["instruction"])["audio_sequence"][0]["emotion"] == "悲伤"
    for bad in [
        {"task": "MULTILINGUAL"},
        {"task": "podcast"},
        {"task": "IP"},
        {"task": "FREEFORM"},
        {"task": "BASIC", "controls": {"style": "轻轻地"}},
        {"task": "VOICE_DESIGN", "instruction": "温柔"},
        {"task": "plain", "emotion": "happy"},
        {"language_id": "ja", "language": "fr"},
        {"use_zero_spk_emb": True, "use_spk_emb": True},
        {"use_spk_emb": 1},
        {"preset": "灵小柔", "controls": {"ip": "UK_George"}},
    ]:
        with pytest.raises((TypeError, ValueError)):
            norm(**bad)


def test_streaming_tail_keeps_first_audio_pauses_and_quiet_endings():
    from streamvox.families.ming.vocoder import SilenceTail

    speech = np.full(4410, 0.2, np.float32)
    pause = np.zeros(4410 * 7, np.float32)
    audio = np.concatenate((speech, pause, speech, np.zeros(4410 * 9, np.float32)))
    for step in (1024, 3969, 4410, 14112, len(audio)):
        state = SilenceTail()
        parts = [state.push(audio[i : i + step]) for i in range(0, len(audio), step)]
        assert parts[0].size >= min(step, 3969)
        assert not state.exhausted
        np.testing.assert_array_equal(np.concatenate(parts), audio[: 12 * 4410])
        assert not state.push(np.zeros(4410 * 15, np.float32)).size and state.exhausted
    state = SilenceTail()
    state.push(speech)
    state.push(np.full(44100 * 3, 0.0007, np.float32))
    assert not state.exhausted
    assert state.push(speech).size > 44100 * 2
