"""The opt-in Breeze bundle must not change the default engine or source assets."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import platform
import sys

import numpy as np
import pytest

APPLE = pytest.mark.skipif(
    sys.platform != "darwin" or platform.machine() != "arm64" or not importlib.util.find_spec("mlx"),
    reason="Apple Silicon with MLX",
)


@APPLE
def test_standard_benchmark_rejects_realtime_weights_before_measuring(tmp_path, monkeypatch, capsys):
    import json

    import streamvox
    from streamvox.breeze_realtime import FAMILY, MODE, VARIANT
    from tools.apple_eval.breeze_realtime import main

    spec = {"model": FAMILY, "apple": {"mode": MODE, "variant": VARIANT}}
    (tmp_path / "manifest.json").write_text(json.dumps(spec))
    out = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["bench", "--standard", "--model", str(tmp_path), "--out", str(out)])
    monkeypatch.setattr(streamvox, "TTSEngine", lambda **kw: pytest.fail("wrong baseline accepted"))
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2 and FAMILY in capsys.readouterr().err
    assert not out.exists()


@APPLE
def test_projection_control_uses_realtime_weights_and_stock_family(tmp_path, monkeypatch):
    import json

    import streamvox
    from streamvox.breeze_realtime import FAMILY, MODE, VARIANT
    from streamvox.families import default_registry
    from streamvox.families.breeze.family import BreezeTTS2GGUFFamily
    from tools.apple_eval.breeze_realtime import main

    spec = {"model": FAMILY, "apple": {"mode": MODE, "variant": VARIANT}}
    (tmp_path / "manifest.json").write_text(json.dumps(spec))
    argv = ["bench", "--mlx-projections", "--model", str(tmp_path), "--out", str(tmp_path / "results")]
    monkeypatch.setattr(sys, "argv", argv)

    def check_control(**kwargs):
        assert kwargs["model"] == tmp_path.resolve()
        assert kwargs["registry"] is not default_registry
        assert type(kwargs["registry"].get(FAMILY)) is BreezeTTS2GGUFFamily
        assert kwargs["variant"] == "realtime" and kwargs["precision"] == "apple_mixed"
        raise RuntimeError("control selected")

    monkeypatch.setattr(streamvox, "TTSEngine", check_control)
    with pytest.raises(RuntimeError, match="control selected"):
        main()


def test_realtime_has_an_independent_destination(tmp_path, monkeypatch):
    from streamvox.paths import get_default_model_root

    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    assert importlib.util.find_spec("streamvox.breeze_realtime") is not None
    from streamvox.breeze_realtime import default_path

    assert default_path() == get_default_model_root() / "breeze-tts-2-realtime-apple"
    assert not default_path().exists()


def test_no_overwrite_or_nested_conversion(tmp_path):
    from streamvox.breeze_realtime import build

    src = tmp_path / "studio"
    src.mkdir()
    marker = src / "manifest.json"
    marker.write_text("original bytes")
    dst = tmp_path / "other"
    dst.mkdir()
    for path in (src, src / "inside", dst):
        with pytest.raises((FileExistsError, ValueError)):
            build(src, path)
    assert marker.read_text() == "original bytes"
    assert list(src.iterdir()) == [marker]
    assert not list(dst.iterdir())


def test_rejects_unpinned_source_without_installing(tmp_path):
    from streamvox.breeze_realtime import build

    src = tmp_path / "fake"
    src.mkdir()
    (src / "manifest.json").write_text('{"model":"breeze-tts-2-gguf","assets":[]}')
    with pytest.raises(ValueError, match="Apple"):
        build(src, tmp_path / "new")
    assert set(tmp_path.iterdir()) == {src}


def test_realtime_loader_never_redirects_a_missing_bundle_or_original(tmp_path):
    from streamvox.breeze_realtime import open_engine

    with pytest.raises(FileNotFoundError):
        open_engine(tmp_path / "missing")
    (tmp_path / "manifest.json").write_text(
        '{"model":"breeze-tts-2-gguf","apple":{"mode":"bf16-indexed-depth"}}'
    )
    with pytest.raises(ValueError, match="realtime"):
        open_engine(tmp_path)


@APPLE
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("group", [32, 64])
def test_activation_weighted_pack_matches_mlx_layout_and_improves_error(bits, group):
    import mlx.core as mx
    from streamvox.breeze_realtime.quantize import pack

    rng = np.random.default_rng(505)
    values = rng.normal(0, 0.025, (48, 512)).astype("f2")
    values[0] = 0
    values[1] = -0.25
    values[2, ::32] = 0.75
    w = mx.array(values)
    power = mx.array(np.exp(rng.normal(size=512)).astype("f"))
    encoded = pack(w, power, bits=bits, group_size=group)
    assert encoded[0].dtype == mx.uint32
    assert encoded[0].shape == (48, 512 * bits // 32)
    assert encoded[1].dtype == encoded[2].dtype == mx.float16
    assert encoded[1].shape == encoded[2].shape == (48, 512 // group)
    decoded = mx.dequantize(*encoded, bits=bits, group_size=group).astype(mx.float32)
    assert mx.all(mx.isfinite(decoded)).item()
    assert mx.array_equal(decoded[:2], w[:2].astype(mx.float32)).item()
    base = mx.dequantize(*mx.quantize(w, bits=bits, group_size=group), bits=bits, group_size=group).astype(
        mx.float32
    )

    def error(x):
        return mx.sum(mx.square(w.astype(mx.float32) - x) * power).item()

    assert error(decoded) < error(base)
    x = mx.array(rng.normal(size=(1, 512)).astype("f2"))
    actual = mx.quantized_matmul(x, *encoded, bits=bits, group_size=group)
    np.testing.assert_allclose(
        np.array(actual), np.array(x.astype(mx.float32) @ decoded.T), atol=0.015, rtol=0.003
    )


@APPLE
def test_unpack_dictionary_is_bit_exact_on_original_and_nonstandard_span():
    import mlx.core as mx
    from streamvox.breeze_realtime.quantize import restore
    from tools.apple_checkpoints.dictionary import encode

    for block in (1 << 18, 1 << 16):
        words = np.random.default_rng(9).integers(0, 4000, size=(512, 1024), dtype=np.uint16)
        words[::7] |= np.uint16(1 << 15)
        words = (words & 1023) | (words & 32768) | np.uint16(0x3800)
        arrays = tuple(map(mx.array, encode(words, block=block)))
        actual = restore(arrays)
        assert actual.dtype == mx.bfloat16
        np.testing.assert_array_equal(np.array(actual.view(mx.uint16)), words)
        assert restore((actual,)) is actual


@APPLE
def test_decoder_keeps_float32_codebook_summation():
    import mlx.core as mx
    from streamvox.breeze_realtime.export import decoder_state

    x = mx.array([0.912345], dtype=mx.float32)
    data = decoder_state(dict(books=x, project=[x], mats=[x], w={"conv": x}, snakes=[(x, x)]))
    assert data["books"].dtype == data["project"][0].dtype == mx.float32
    assert data["mats"][0].dtype == data["w"]["conv"].dtype == mx.float16
    assert data["snakes"][0][0].dtype == data["snakes"][0][1].dtype == mx.float16


@APPLE
def test_projection_uses_real_activation_energy_instead_of_peak():
    import mlx.core as mx
    from streamvox.breeze_realtime.calibration import importance

    x = mx.array([[[1, 0, 3], [1, 0, 1]]], dtype=mx.float16)
    weights = np.array(importance(x))
    assert weights.dtype == np.float32
    assert weights.shape == (3,)
    assert np.all(weights > 0)
    assert weights[2] / weights[0] == pytest.approx(5**0.8, rel=1e-5)


@APPLE
def test_guidance_matches_independent_steps_with_unequal_kv_lengths():
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import VoiceTransformer, _swiglu
    from streamvox.breeze_realtime.runtime import paired_step

    rng = np.random.default_rng(601)

    def values(*shape):
        return mx.array((rng.standard_normal(shape) / np.sqrt(shape[-1])).astype("f2"))

    def q(out, width, bits):
        return mx.quantize(values(out, width), bits=bits, group_size=32)

    m = object.__new__(VoiceTransformer)
    m.n_heads, m.n_kv, m.rotary_freqs = 2, 1, None
    m.eps, m.traditional, m.rotary_base = 1e-6, False, 1e6
    m.norm = mx.ones((256,), dtype=mx.float16)
    qn = mx.ones((128,), dtype=mx.float16)
    m.activation = _swiglu
    m.output, m.output_q8 = values(128, 256), None
    m.layers = [(m.norm, q(512, 256, 8), qn, qn, q(256, 256, 8), m.norm, q(1024, 256, 6), q(256, 512, 6))]
    offsets = [mx.array(5), mx.array(19)]
    caches = [[values(1, 1, size, 128), values(1, 1, size, 128)] for size in (16, 32)]
    valid = [mx.arange(c[0].shape[2]) <= off for c, off in zip(caches, offsets)]
    x = values(2, 1, 256)
    h, logits, updated = paired_step(m, x, offsets, caches, valid)
    for i in (0, 1):
        ref, kv = m.forward(x[i : i + 1], offsets[i], caches[i], valid[i])
        assert mx.array_equal(h[i : i + 1], ref).item()
        assert mx.array_equal(logits[i : i + 1], m.logits(ref)).item()
        for a, b in zip(updated[i], kv, strict=True):
            assert mx.array_equal(a, b).item()


def test_realtime_registry_is_local_and_never_replaces_studio():
    from streamvox.families.registry import default_registry
    from streamvox.breeze_realtime import FAMILY, VARIANT

    studio = default_registry.get(FAMILY)
    from streamvox.breeze_realtime.runtime import realtime_registry

    models = realtime_registry()
    assert models is not default_registry
    assert models.get(FAMILY) is not studio
    assert default_registry.get(FAMILY) is studio
    assert VARIANT not in default_registry


def test_pcm_sink_delivers_every_packet_without_waiting_for_the_next():
    import io
    from streamvox.breeze_realtime.__main__ import write_stream

    sink = io.BytesIO()

    def chunks():
        yield np.array([-1, 0, 1], dtype="f")
        assert sink.getvalue() == np.array([-32768, 0, 32767], dtype="<i2").tobytes()
        yield np.array([0.5], dtype="f")

    assert write_stream(chunks(), sink) == 4
    assert np.frombuffer(sink.getvalue(), "<i2").tolist() == [-32768, 0, 32767, 16384]


def test_pcm_sink_rejects_missing_or_invalid_audio():
    import io
    from streamvox.breeze_realtime.__main__ import write_stream

    for chunks in [[], [np.array([np.inf])], [np.ones((4, 2))]]:
        with pytest.raises(ValueError):
            write_stream(chunks, io.BytesIO())


def test_cli_does_not_clobber_existing_audio(tmp_path):
    from streamvox.breeze_realtime.__main__ import main

    dest = tmp_path / "voice.wav"
    dest.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        main(["say", "文本", "--model", str(tmp_path), "--wav", str(dest)])
    assert dest.read_bytes() == b"keep"


def test_cli_requires_input_and_explicit_destination():
    from streamvox.breeze_realtime.__main__ import main

    for args in [["say", " ", "--pcm"], ["say", "hello"], ["say", "text", "--pcm", "--wav", "x"]]:
        with pytest.raises(SystemExit) as failed:
            main(args)
        assert failed.value.code == 2


@APPLE
@pytest.mark.parametrize(
    "width,rows,bits", [(2048, 4096, 8), (2048, 2048, 8), (2048, 12288, 6), (6144, 2048, 6)]
)
def test_real_guidance_projection_is_exact_at_production_shapes(width, rows, bits):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import _linear
    from streamvox.breeze_realtime.runtime import paired_projection

    rng = np.random.default_rng(3)
    x = mx.array(rng.normal(size=(2, 1, width)).astype("f2"))
    w = mx.array((rng.standard_normal((rows, width), dtype="f") * 0.018).astype("f2"))
    weights = mx.quantize(w, bits=bits, group_size=32)
    actual = paired_projection(x, weights)
    expected = mx.concatenate([_linear(x[i : i + 1], weights) for i in (0, 1)])
    assert actual.dtype == mx.float16
    assert mx.array_equal(actual, expected).item()


@APPLE
@pytest.mark.parametrize(
    "n,k,group", [(16384, 1024, 32), (1024, 8192, 64), (16384, 1024, 64), (1024, 8192, 32)]
)
def test_depth_feed_forward_matches_mlx_gemv(n, k, group):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import _linear
    from streamvox.breeze_realtime.depth import project

    rng = np.random.default_rng(12)
    w = mx.array((rng.standard_normal((n, k), dtype="f") * 0.027).astype("f2"))
    q = mx.quantize(w, bits=4, group_size=group)
    for batch in (1, 2):
        x = mx.array(rng.normal(size=(batch, 1, k)).astype("f2"))
        assert mx.array_equal(project(x, q), _linear(x, q)).item()


def test_live_console_reuses_engine_and_stops_on_eof():
    from streamvox.breeze_realtime.__main__ import messages

    lines = iter(["   ", "  第一句 ", "第二句", None])

    def read(_prompt):
        item = next(lines)
        if item is None:
            raise EOFError
        return item

    assert list(messages(read)) == ["第一句", "第二句"]
    assert list(messages(lambda _: "/quit")) == []


def test_wav_cleanup_on_failed_generation(tmp_path):
    from streamvox.breeze_realtime.__main__ import _write_wav

    path = tmp_path / "failed.wav"

    def failed():
        yield np.ones(10, dtype="f")
        raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        _write_wav(failed(), path, 24000)
    assert not path.exists()


def test_wav_cleanup_closes_file_before_unlink():
    from io import BytesIO
    from unittest.mock import Mock

    from streamvox.breeze_realtime.__main__ import _write_wav

    output = BytesIO()
    path = Mock(spec=Path)
    path.open.return_value = output

    def check_closed(**kwargs):
        assert output.closed

    path.unlink.side_effect = check_closed
    with pytest.raises(ValueError, match="没有生成有效音频"):
        _write_wav([], path, 24000)
    path.unlink.assert_called_once()


def test_wav_exclusive_creation_preserves_existing_output(tmp_path):
    from streamvox.breeze_realtime.__main__ import _write_wav

    path = tmp_path / "existing.wav"
    path.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        _write_wav([], path, 24000)
    assert path.read_bytes() == b"existing"


@APPLE
def test_stream_interruption_and_instance_isolation_on_real_apple_bundle(tmp_path):
    """Select the optional hardware fixture only via an existing local directory."""
    import os
    from contextlib import closing
    from streamvox import TTSEngine
    from streamvox.breeze_realtime import open_engine, VARIANT
    from streamvox.families.registry import default_registry

    root = os.environ.get("STREAMVOX_BREEZE_REALTIME_TEST")
    if not root:
        pytest.skip("Set STREAMVOX_BREEZE_REALTIME_TEST to an exported Apple bundle")
    assert (Path(root) / "manifest.json").is_file()
    prompt = "早上好，今天想去哪里？"
    common = dict(seed=52, max_new_tokens=12, first_chunk_frames=1, chunk_frames=2)
    with open_engine(root, voice_store_dir=tmp_path) as fast:
        assert fast.runtime_info.metadata["variant"] == VARIANT
        assert fast.registry is not default_registry
        assert fast.sample_rate == 24000
        with closing(fast.stream(prompt, **common)) as chunks:
            head = next(chunks)
            assert len(head) == 1920
        a = list(fast.stream(prompt, **common))
        b = list(fast.stream(prompt, instruction="语气平静。", cfg_scale=2.0, **common))
        np.testing.assert_array_equal(a[0], head)
        assert all(np.isfinite(c).all() for c in a + b)
        assert fast.last_telemetry.chunks_emitted == len(b)
        np.testing.assert_array_equal(np.concatenate(a), next(fast.stream(prompt, stream=False, **common)))
    # Use an independent family registry to run the stock projection kernels on
    # the exact same quantized weights, bypassing automatic specialization.
    from streamvox.families.registry import FamilyRegistry

    reference_registry = FamilyRegistry()
    reference_registry.register(default_registry.get("breeze-tts-2-gguf"))
    with TTSEngine(
        model=root, precision="apple_mixed", voice_store_dir=tmp_path, registry=reference_registry
    ) as plain:
        assert plain.registry is reference_registry
        assert plain.family is default_registry.get("breeze-tts-2-gguf")
        assert "variant" not in plain.runtime_info.metadata
        np.testing.assert_array_equal(np.concatenate(a), np.concatenate(list(plain.stream(prompt, **common))))
        reference = list(plain.stream(prompt, instruction="语气平静。", cfg_scale=2.0, **common))
        np.testing.assert_array_equal(np.concatenate(b), np.concatenate(reference))


def test_realtime_benchmark_counts_stalls_and_weighs_by_audio_seconds():
    from tools.apple_eval.breeze_realtime import summarize

    # An isolated slow answer cannot outweigh the longer, fast response.
    items = [
        dict(audio_s=1.0, elapsed_s=1.3, deficit_ms=81.0, first_ms=90),
        dict(audio_s=4.0, elapsed_s=2.0, deficit_ms=0.0, first_ms=50),
    ]
    stats = summarize(items)
    assert stats["rtf"] == pytest.approx(3.3 / 5)
    assert stats["first_ms"]["p50"] == 70
    assert stats["interruptions"] == stats["rtf_at_least_one"] == 1
    assert not stats["supported"]
    assert summarize(items[1:])["supported"]
    with pytest.raises(ValueError):
        summarize([])


def test_pcm_export_matches_soundfile_pcm16_for_fractional_samples():
    import io

    import soundfile as sf

    from streamvox.breeze_realtime.__main__ import write_stream

    values = np.array([-1.2, -0.501, -0.00001, 0.00001, 0.127, 1.2], dtype=np.float32)
    expected = io.BytesIO()
    sf.write(expected, values, 24000, format="RAW", subtype="PCM_16", endian="LITTLE")
    actual = io.BytesIO()
    write_stream([values[:2], values[2:]], actual)
    assert actual.getvalue() == expected.getvalue()


def test_mandarin_is_explicit_and_does_not_change_text_or_default_cfg(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from types import SimpleNamespace

    from streamvox.breeze_realtime import __main__ as cli

    seen = []

    class Engine:
        sample_rate = 24000
        last_telemetry = SimpleNamespace(first_chunk_ms=1.0)

        def stream(self, text, **options):
            seen.append((text, options["instruction"], options["cfg_scale"]))
            yield np.zeros(1920, dtype=np.float32)

    monkeypatch.setattr(cli, "open_engine", lambda *a, **kw: nullcontext(Engine()))
    text = "请打开 Wi-Fi，再重新连接。"
    for index, flags in enumerate([[], ["--mandarin"], ["--instruction", "小声。"]]):
        cli.main(["say", text, "--wav", str(tmp_path / f"out{index}.wav"), *flags])
    assert seen == [(text, "", 1.0), (text, "请用标准普通话清楚地朗读。", 1.0), (text, "小声。", 1.0)]
    with pytest.raises(SystemExit) as invalid:
        cli.main(["live", "--mandarin", "--instruction", "小声。"])
    assert invalid.value.code == 2


def test_optional_benchmark_guidance_keeps_input_corpus_unchanged():
    from types import SimpleNamespace

    from tools.apple_eval.breeze_realtime import _cases

    control = SimpleNamespace(mandarin=False, corpus="dialogue", indices=[5])
    guided = SimpleNamespace(mandarin=True, corpus="dialogue", indices=[5])
    a, b = list(_cases(control))[0], list(_cases(guided))[0]
    assert a[:3] == b[:3]
    assert a[3] == {} and b[3] == {"instruction": "请用标准普通话清楚地朗读。"}
    with pytest.raises(ValueError):
        list(_cases(SimpleNamespace(mandarin=True, corpus="style", indices=[0])))


@APPLE
@pytest.mark.parametrize(
    "n,k,bits",
    [
        (1536, 1024, 8),
        (1024, 1024, 8),
        (4096, 2048, 8),
        (2048, 2048, 8),
        (12288, 2048, 6),
        (2048, 6144, 6),
    ],
)
def test_single_projection_is_exact_and_prefill_uses_sdk(n, k, bits):
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import _linear
    from streamvox.breeze_realtime.affine import single_projection

    rng = np.random.default_rng(9616)
    weights = mx.quantize(
        mx.array((rng.standard_normal((n, k), dtype="f") * 0.024).astype("f2")), bits=bits, group_size=32
    )
    for shape in ((1, 1, k), (1, 2, k), (2, 1, k)):
        x = mx.array(rng.normal(size=shape).astype("f2"))
        assert mx.array_equal(single_projection(x, weights), _linear(x, weights)).item()


@APPLE
def test_single_projection_respects_nonstandard_layouts():
    import mlx.core as mx
    from streamvox.backends.apple.voice_transformer import _linear
    from streamvox.breeze_realtime.affine import single_projection

    x = mx.ones((1, 1, 1024), dtype=mx.float16)
    mat = mx.random.normal((1024, 1024)).astype(mx.float16)
    for bits, group in [(8, 64), (4, 32), (6, 32)]:
        weights = mx.quantize(mat, bits=bits, group_size=group)
        assert mx.array_equal(single_projection(x, weights), _linear(x, weights)).item()


def test_realtime_has_a_private_voice_store_unless_requested(tmp_path, monkeypatch):
    from streamvox import breeze_realtime as realtime
    from streamvox.assets.voice_store import VoiceStore

    monkeypatch.setenv("STREAMVOX_HOME", str(tmp_path))
    root = tmp_path / "variant"
    root.mkdir()
    (root / "manifest.json").write_text(
        '{"model":"breeze-tts-2-gguf","apple":{"mode":"realtime-v1","variant":"breeze-tts-2-realtime-apple"}}'
    )
    monkeypatch.setattr(
        realtime,
        "TTSEngine",
        lambda **opts: VoiceStore(realtime.FAMILY, root_dir=opts["voice_store_dir"]),
    )
    private = realtime.open_engine(root)
    assert private.base_dir == tmp_path / realtime.VARIANT / "voices"
    assert private.model_dir.is_dir()
    assert not (tmp_path / "voices").exists()
    shared = realtime.open_engine(root, voice_store_dir=tmp_path / "voices")
    assert shared.model_dir == tmp_path / "voices" / realtime.FAMILY
    assert private.model_dir != shared.model_dir
