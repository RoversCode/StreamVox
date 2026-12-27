"""参考克隆的帧边界、重采样、量化和提示前缀。"""

from __future__ import annotations

import numpy as np
import pytest


def test_reference_prefix_is_delayed_and_padded_without_an_extra_token():
    from streamvox.families.zonos3.reference import reference_prefix

    codes = np.arange(5 * 10, dtype=np.int32).reshape(5, 10)
    rows = reference_prefix(codes)
    assert rows.shape == (14, 11) and rows.dtype == np.int32
    assert np.all(rows[:, 10] == 8196)
    for i in range(10):
        np.testing.assert_array_equal(rows[:, i], np.pad(codes[:, i], (i, 9 - i), constant_values=4097))


def test_reference_codes_boundaries_and_validation(tmp_path):
    from streamvox.families.zonos3.reference import validate_codes

    codes = np.arange(9010, dtype="i8").reshape(901, 10) % 4096
    file = tmp_path / "codes.npy"
    np.save(file, codes)
    np.testing.assert_array_equal(validate_codes(file), codes[:900])
    for invalid in [codes[:, :9], codes[:0], codes.astype("f"), codes * -1, codes + 1, None]:
        with pytest.raises(ValueError, match="speaker_reference_codes"):
            validate_codes(invalid)


def test_teacher_gets_whole_lanes_while_acoustic_uses_only_causal_frames():
    from streamvox.families.zonos3.reference import lane_inputs

    original = np.repeat(np.arange(522, dtype=np.float32), 2940)[:-100]
    internal = np.repeat(np.arange(522, dtype=np.float32), 2944)
    chunks = list(lane_inputs(original, internal))
    assert [a[:3] for a in chunks] == [(0, 0, 300), (300, 150, 150), (450, 150, 72)]
    for start, past, count, teacher, acoustic in chunks:
        assert teacher.shape == (300 * 2940,)
        assert acoustic.shape == ((past + count) * 2944,)
        frames = np.arange(start - past, start + count)
        np.testing.assert_array_equal(teacher[::2940][: past + count], frames)
        np.testing.assert_array_equal(acoustic[::2944], frames)
        assert not teacher[(past + count) * 2940 :].any()


def test_sync_resampler_and_pool_match_closed_form():
    from streamvox.families.zonos3.reference import pool_ssl, resample

    x = np.arange(19, dtype=np.float32)
    kernel = np.array([[0, 1, 0, 0, 0], [0, 0, 1, 0, 0]], dtype="f")
    np.testing.assert_array_equal(
        resample(x, kernel, 3, 2, 1), [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18]
    )
    out = pool_ssl(np.arange(900, dtype=np.float32)[:, None], 1.0)
    np.testing.assert_array_equal(out[:, 0], np.arange(1, 900, 3))


def test_bfloat16_rounding_uses_nearest_even_and_preserves_input():
    from streamvox.families.zonos3.reference import ReferenceMath

    x = np.array([1, 1 + 1 / 256, 1 + 3 / 256, -1 - 3 / 256], np.float32)
    before = x.copy()
    y = ReferenceMath(False).round(x)
    np.testing.assert_array_equal(y, [1, 1, 1 + 1 / 64, -1 - 1 / 64])
    np.testing.assert_array_equal(x, before)


def test_causal_convolution_shape_and_strides():
    from streamvox.families.zonos3.reference import ReferenceMath

    ops = ReferenceMath(False)
    x = np.arange(20, dtype="f").reshape(10, 2)
    weight = np.arange(12, dtype="f").reshape(3, 2, 2)
    for stride, dil in [(1, 1), (1, 3), (2, 1)]:
        out = ops.causal(x, weight, stride, dil)
        expected = []
        for i in range(stride - 1, 10, stride):
            expected.append(sum(weight[2 - j] @ x[i - j * dil] for j in range(3) if i >= j * dil))
        np.testing.assert_array_equal(out, expected)


def test_pinned_optional_encoders_and_preset_catalog():
    from streamvox.assets.zonos3 import ENCODERS, FILES, PRESETS, preset_file

    assert len(PRESETS) == 27
    assert sum(FILES[k][0] for k in ENCODERS) == 5583346368
    assert len(FILES) == 56
    for name, (key, stem) in PRESETS.items():
        for mode, suffix in (("reference", ".codes.npy"), ("embedding", ".embedding.npy")):
            assert preset_file(name, mode) == preset_file(key, mode) == stem + suffix
            assert len(FILES[stem + suffix][1]) == 64
    with pytest.raises(ValueError, match="preset"):
        preset_file("../Meilin", "reference")
    with pytest.raises(ValueError, match="mode"):
        preset_file("Meilin", "wrong")


def test_optional_encoder_offline_copy_verify_and_reuse(tmp_path, monkeypatch):
    import hashlib

    from streamvox.assets import zonos3

    data = b"encoder"
    asset = "gguf/encoder.gguf"
    monkeypatch.setitem(zonos3.FILES, asset, (len(data), hashlib.sha256(data).hexdigest()))
    local, dest = tmp_path / "source", tmp_path / "dest"
    (local / "gguf").mkdir(parents=True)
    (local / asset).write_bytes(data)
    assert zonos3.ensure(dest, [asset], local_snapshot=local) == [dest / asset]
    assert (dest / asset).read_bytes() == data
    assert zonos3.ensure(dest, [asset], offline=True) == [dest / asset]
    (dest / asset).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="校验"):
        zonos3.ensure(dest, [asset], offline=True)
    assert (local / asset).read_bytes() == data
    with pytest.raises(ValueError):
        zonos3.ensure(dest, ["../x"], local_snapshot=local)
    with pytest.raises(FileNotFoundError):
        zonos3.ensure(dest, ["gguf/ssl-teacher.gguf"], offline=True)
    assert not list(dest.rglob("*.part"))


def test_optional_assets_only_for_zonos(tmp_path):
    from streamvox.assets.download import download_model

    with pytest.raises(ValueError, match="ZONOS3"):
        download_model("Ming-3.0-TTS", target=tmp_path, include_reference_encoder=True)


def test_prompt_rows_are_in_the_published_order():
    from types import SimpleNamespace

    from streamvox.families.zonos3.backbone import Backbone

    lm = object.__new__(Backbone)
    lm.silence = np.arange(10)
    lm.conditions = {"speaking_rate": 30, "loudness": 10, "fmax": 10}
    lm.tokenizer = SimpleNamespace(encode=lambda *a, **k: SimpleNamespace(ids=[9]))
    ref = np.full((2, 10), 42, np.int32)
    rows = lm.prompt("好", has_speaker=False, reference=ref, silence_frames=0)
    assert rows.shape == (17, 11)
    assert rows[0, 0] == 42 and rows[10, 9] == 42
    assert list(rows[11:, -1]) == [8196, 8196, 8196, 2, 13, 3]
    assert (rows[11:, :10] == 4097).all()
    more = lm.prompt("好", silence_frames=15)
    assert len(more) == 4 + 3 + 15
    np.testing.assert_array_equal(more[-1, :10], lm.silence)
    with pytest.raises(ValueError):
        lm.prompt("好", has_speaker=True, reference=ref)


def test_guidance_keeps_twins_separate_and_rejects_nonfinite():
    from streamvox.families.zonos3.network import guided_logits

    a = np.array([2.0, 1.0], np.float32)
    b = np.array([-1.0, 2.0], np.float32)
    np.testing.assert_array_equal(guided_logits(a, b, 2.0), [5.0, 0.0])
    np.testing.assert_array_equal(guided_logits(a, b, 0.0), b)
    np.testing.assert_array_equal(guided_logits(a, b, 1.0), a)
    assert guided_logits(a, b, 1.2).dtype == np.float32


def test_prefix_cache_is_bounded_and_does_not_replay_style_or_text():
    from streamvox.families.zonos3.backbone import Backbone, State

    class Recorder(Backbone):
        def __init__(self):
            self.calls = []

        def forward(self, rows, state, *, speaker=None, buckets=None, condition_start=0, **kwargs):
            self.calls.append((state.position, len(rows), condition_start, buckets))
            state.position += len(rows)
            state.recurrent[0] = state.recurrent.get(0, 0) + len(rows)
            return state.recurrent[0]

    net = Recorder()
    rows = np.zeros((127, 11), np.int32)
    for i in (4, 7):
        rows[-1, -1] = i
        state = State()
        assert net.prefill(rows, state, speaker=None, buckets={"fmax": i}, prefix=100) == len(rows)
        state.recurrent[0] += 10000
    assert net.calls == [(0, 100, None, None), (100, 27, 0, {"fmax": 4}), (100, 27, 0, {"fmax": 7})]
    rows[0, 0] = 1
    net.prefill(rows, State(), speaker=None, buckets={}, prefix=100)
    assert len(net.calls) == 5
