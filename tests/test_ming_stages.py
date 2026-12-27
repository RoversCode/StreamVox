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
