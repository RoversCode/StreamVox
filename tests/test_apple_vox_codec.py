"""Use aligned 160 ms patches to compare VoxCPM2 stream and full-sequence decoder."""

import numpy as np
import pytest

from tools.apple_eval.vox_codec import aligned, scores, verify_code


def test_vae_aligns_without_altering_pcm_or_adding_a_full_patch():
    wav = np.arange(2560, dtype="f")
    np.testing.assert_array_equal(aligned(wav).reshape(-1), wav)
    z = aligned(wav[:-10])
    assert z.shape == (1, 1, 2560)
    np.testing.assert_array_equal(z[0, 0, :-10], wav[:-10])
    assert not z[..., -10:].any()
    with pytest.raises(ValueError):
        aligned(np.array([1.0, float("nan")]))


def test_splice_and_late_errors_count_and_empty_windows_do_not():
    y = np.random.default_rng(2).normal(size=7680 * 4)
    z = y.copy()
    z[7680 * 3 - 1] += 0.2
    result = scores(y, z)
    assert result["boundary"]["snr_db"] < result["total"]["snr_db"]
    assert result["late"]["peak"] == result["total"]["peak"]
    assert "boundary" not in scores(y[:7680], y[:7680])
    with pytest.raises(ValueError):
        scores(y, z[:-1])


def test_official_reference_is_digest_pinned(tmp_path):
    file = tmp_path / "audio_vae_v2.py"
    file.write_text("raise SystemExit(15)")
    with pytest.raises(ValueError):
        verify_code(file)


def test_vox_encoder_fp32_sensitive_layers_retain_small_inputs():
    import pytest

    mx = pytest.importorskip("mlx.core")
    from streamvox.backends.apple.voxcpm_vae import _snake
    from tools.apple_checkpoints.vox import encoder_precision

    assert encoder_precision("block.0.weight") == "float32"
    assert encoder_precision("block.2.block.3.alpha") == "float32"
    assert encoder_precision("block.2.block.4.weight") == "float32"
    assert encoder_precision("block.4.block.1.block.0.alpha") == "float32"
    assert encoder_precision("block.4.block.4.weight") == "float16"
    assert encoder_precision("fc_mu.weight") == "float16"
    if not mx.metal.is_available():
        pytest.skip("Requires Apple GPU")
    x = mx.array([3.12e-9, -2.78e-9])
    a = mx.array([0.75, 2.0])
    y = _snake(x, a)
    assert y.dtype == mx.float32 and np.count_nonzero(np.asarray(y)) == 2
    assert _snake(x.astype(mx.float16), a).dtype == mx.float16


@pytest.mark.parametrize("kind", ["float16", "float32"])
def test_vox_decoder_state_and_latents_keep_native_dtype(monkeypatch, kind):
    mx = pytest.importorskip("mlx.core")
    from streamvox.backends.apple import voxcpm_vae as vae

    dt = getattr(mx, kind)
    monkeypatch.setattr(vae, "_weights", lambda *args: {"model.0.weight": mx.zeros(1, dt)})
    model = vae.AudioDecoder(None)
    model.reset_states_zero()
    assert len(model.states) == 26 and all(x.dtype == dt for x in model.states)
    saved = model.snapshot_states()
    model.load_initial_states(saved)
    assert all(x.dtype == dt for x in model.states)

    def step(x, history):
        assert x.dtype == dt
        return x, history

    model._step = step
    model.step({"latent_patch": np.zeros((1, 4, 64), dtype="f")})
    model.close()
