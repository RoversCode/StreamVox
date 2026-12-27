"""ZONOS3 单步采样、延迟码本和张量后端的离线回归测试。"""

from __future__ import annotations

import numpy as np
import pytest

from streamvox.families import default_registry


def test_language_conditions_and_sampling_controls():
    family = default_registry.get("zonos3-mini-gguf")
    opts = family.normalize_synthesize_kwargs(
        language="zh-CN",
        condition_buckets={"speaking_rate": 12},
        speaker_mode="embedding",
        controls={"delivery.tempo": -0.7},
        seed=42,
    )
    assert opts["language"] == "cmn"
    assert opts["condition_buckets"] == {"speaking_rate": 12}
    for invalid in ({"speaking_rate": 30}, {"loudness": -1}, {"x": 1}, {"fmax": True}):
        with pytest.raises(ValueError):
            family.normalize_synthesize_kwargs(condition_buckets=invalid)
    assert family.normalize_synthesize_kwargs(speaker_mode="reference")["mode"] == "reference"
    with pytest.raises(ValueError):
        family.normalize_synthesize_kwargs(speaker_mode="reference", mode="embedding")


def test_exponential_noise_matches_fixed_release_seed_and_is_isolated():
    from streamvox.families.zonos3.sampling import exponential

    rng = np.random.RandomState(42)
    ref = [0.05991402, 0.06497613, 0.13191678, 0.05401295]
    first = exponential(rng, (10, 4098))
    np.testing.assert_allclose(first[0, :4], ref, atol=1e-7)
    assert (first >= 0).all()
    assert not np.array_equal(first, exponential(rng, (10, 4098)))
    np.testing.assert_array_equal(exponential(np.random.RandomState(42), (10, 4098)), first)


def test_causal_undelay_never_leaks_eos_or_drops_last_codebook():
    from streamvox.families.zonos3.sampling import Undelay

    rows = np.zeros((18, 10), dtype=np.int32)
    for t in range(len(rows)):
        for b in range(10):
            rows[t, b] = (t - b) * 10 + b if t >= b else 4097
    rows[7, 0] = 4096
    delay = Undelay()
    frames = []
    for row in rows:
        frame = delay.push(row)
        if frame is not None:
            frames.append(frame)
        if delay.finished:
            break
    assert delay.finished
    np.testing.assert_array_equal(np.stack(frames), np.arange(70).reshape(-1, 10))


def test_repetition_and_eos_masking():
    from streamvox.families.zonos3.sampling import sample

    opts = default_registry.get("zonos3-mini-gguf").normalize_synthesize_kwargs(temperature=0)
    logits = np.zeros((10, 4098), np.float32)
    logits[:, 6] = 2.0
    logits[:, 4] = 3.0
    logits[:, 4097] = 99.0
    logits[:, 4096] = 6.0
    history = np.full((3, 10), 4, np.int32)
    tokens = sample(logits, history, opts, np.random.RandomState(42), block_stop=3)
    np.testing.assert_array_equal(tokens, [6, 6, 6, 6, 6, 6, 4, 4, 4, 4])
    tokens = sample(logits, history, opts, np.random.RandomState(42), block_stop=0)
    assert tokens[0] == 4096 and tokens[1] != 4096


def test_q4_and_q8_reconstruction_preserves_leading_expert_axis():
    from gguf import GGMLQuantizationType, quants

    from streamvox.families.zonos3.weights import repack

    rng = np.random.default_rng(101)
    weight = rng.standard_normal((2, 32, 128), dtype=np.float32)
    for kind in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q8_0):
        data = quants.quantize(weight, kind)
        packed, scale, bias, bits = repack(data, weight.shape, kind)
        group = 32 // bits
        raw = (packed[..., None] >> (np.arange(group) * bits)) & ((1 << bits) - 1)
        result = raw.astype(np.float32).reshape(2, 32, -1, 32) * scale[..., None] + bias[..., None]
        np.testing.assert_allclose(result.reshape(weight.shape), quants.dequantize(data, kind), atol=1e-6)


def test_grouped_cpu_convolution():
    from streamvox.families.zonos3.speaker import grouped_conv

    x = np.arange(1 * 5 * 7 * 4, dtype=np.float32).reshape(1, 5, 7, 4)
    weight = np.arange(8 * 3 * 3 * 2, dtype=np.float32).reshape(8, 3, 3, 2)
    out = grouped_conv(x, weight, (2, 1))
    padded = np.pad(x[0], ((1, 1), (1, 1), (0, 0)))
    expected = np.zeros((1, 3, 7, 8), np.float32)
    for i, j, c in np.ndindex(3, 7, 8):
        offset = c // 4 * 2
        expected[0, i, j, c] = np.sum(weight[c] * padded[2 * i : 2 * i + 3, j : j + 3, offset : offset + 2])
    np.testing.assert_allclose(out, expected)


def test_trim_keeps_a_short_lead_and_does_not_swallow_quiet_speech():
    from streamvox.families.zonos3.vocoder import LeadingSilence

    lead = np.zeros(22050, dtype=np.float32)
    speech = np.full(4410, 0.0009, dtype=np.float32)
    trimmer = LeadingSilence()
    assert trimmer.push(lead[:4410], False).size == 0
    wave = trimmer.push(np.concatenate([lead[4410:], speech]), False)
    np.testing.assert_array_equal(wave[-len(speech) :], speech)
    assert 0.05 * 44100 <= len(wave) - len(speech) <= 0.12 * 44100
    np.testing.assert_array_equal(trimmer.push(speech, True), speech)
    np.testing.assert_array_equal(LeadingSilence().push(speech, True), speech)
    np.testing.assert_array_equal(LeadingSilence().push(lead[:100], True), lead[:100])


def test_sparse_sampler_preserves_release_sequence_and_rng_stride():
    from streamvox.families.zonos3.sampling import sample

    data = np.random.default_rng(440)
    logits = data.normal(size=(10, 4098)).astype(np.float32)
    history = data.integers(0, 4096, size=(40, 10))
    rng = np.random.RandomState(42)
    family = default_registry.get("zonos3-mini-gguf")
    for options, expected in [
        ({}, [60, 637, 1143, 800, 3286, 3126, 4059, 1071, 942, 2194]),
        (
            {"top_k": 35, "top_p": 0.88, "min_p": 0.1},
            [1940, 3767, 3363, 980, 331, 1559, 3775, 1071, 4078, 3081],
        ),
        ({"top_k": 0, "top_p": 1}, [2370, 1534, 1411, 2138, 3959, 586, 2272, 3335, 3858, 2012]),
    ]:
        result = sample(logits, history, family.normalize_synthesize_kwargs(**options), rng, block_stop=-2)
        np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("sparse", [False, True])
def test_streaming_resampler_matches_dense_convolution_including_final_tail(sparse):
    from streamvox.families.zonos3.stream_host import ResamplerStream

    rng = np.random.default_rng(82)
    orig, new, width = 64, 63, 5
    signal = rng.normal(size=791)
    kernel = rng.normal(size=(new, 2 * width + orig))
    if sparse:
        mask = np.abs(np.arange(kernel.shape[1]) - np.arange(new)[:, None] - width) > 4
        kernel[mask] = 0
    compact = ResamplerStream.compact_kernel(kernel)
    assert (compact is not None) == sparse
    stream = ResamplerStream(kernel, orig, new, width, compact)
    chunks = [stream.push(x) for x in np.split(signal, [0, 2, 58, 61, 87, 160, 590, 700, 712])]
    actual = np.concatenate([*chunks, stream.flush()])
    padded = np.pad(signal, (width, orig + width))
    windows = np.lib.stride_tricks.sliding_window_view(padded, kernel.shape[1])[::orig]
    reference = (windows @ kernel.T).reshape(-1)[: -(-new * len(signal) // orig)]
    np.testing.assert_array_equal(actual, reference.astype(np.float32))


def test_zonos_groups_leading_trim_without_changing_explicit_chunking():
    normalize = default_registry.get("zonos3-mini-gguf").normalize_synthesize_kwargs
    assert normalize()["chunk_policy"].first_trigger_frames == 9
    assert normalize(trim_leading_silence=False)["chunk_policy"].first_trigger_frames == 2
    assert normalize(first_chunk_frames=3)["chunk_policy"].first_trigger_frames == 3
    assert normalize(chunk_frames=5)["chunk_policy"].first_trigger_frames == 2


def test_optional_early_decode_waits_for_first_chunk_then_uses_complete_codes():
    from streamvox.families.zonos3.sampling import PartialFrames

    frames = PartialFrames(20, codebooks=2, first=4, first_only=True)
    out = []
    for i in range(20):
        row = np.array([100 * (i - j) + j if i >= j else 4097 for j in range(10)], np.int32)
        out.extend(frames.push(row))
        if i == 3:
            assert not out
        if i == 4:
            assert len(out) == 4
            np.testing.assert_array_equal(out[0], [0, 1, 2, 3, 4, -1, -1, -1, -1, -1])
            np.testing.assert_array_equal(out[3], [300, 301, -1, -1, -1, -1, -1, -1, -1, -1])
        if i == 12:
            assert len(out) == 4
    np.testing.assert_array_equal(out[3], [300, 301, -1, -1, -1, -1, -1, -1, -1, -1])
    np.testing.assert_array_equal(out[4], np.arange(400, 410))
    assert len(out) == 11


def test_early_decode_never_emits_padding_or_end_as_a_semantic_code():
    from streamvox.families.zonos3.sampling import PartialFrames

    frames = PartialFrames(12, codebooks=1, first=3, first_only=False)
    out = []
    for i in range(12):
        row = np.zeros(10, np.int32)
        if i >= 5:
            row[i - 5] = 4096
        out.extend(frames.push(row))
        if frames.finished:
            break
    assert len(out) == 5 and np.all(np.stack(out)[:, 0] == 0)
    assert np.all(np.stack(out) < 4096)


def test_decode_option_validation_uses_full_codebooks_by_default():
    norm = default_registry.get("zonos3-mini-gguf").normalize_synthesize_kwargs
    assert norm()["stream_codebooks"] == 10
    assert norm(stream_codebooks=1, stream_codebooks_scope="all")["stream_codebooks"] == 1
    assert not norm(stream_decode="whole")["stream"]
    for kw in (
        {"stream_codebooks": 0},
        {"stream_codebooks": 11},
        {"stream_codebooks_scope": "unknown"},
        {"stream_decode": "other"},
        {"stream_decode": "whole", "stream_codebooks": 1},
    ):
        with pytest.raises(ValueError):
            norm(**kw)
