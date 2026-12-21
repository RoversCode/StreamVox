"""Validate single-frame GPU execution, tied candidate ordering and contiguous GGUF views."""

import numpy as np
import pytest


def test_physical_order_preserves_names_and_fuses_both_projections():
    from tools.apple_checkpoints.qwen import predictor_order

    names = ["output.weight", "output_norm.weight", "token_embd.weight"]
    for i in range(5):
        names.extend(
            f"blk.{i}.{n}.weight"
            for n in (
                "attn_norm",
                "attn_k_norm",
                "attn_q_norm",
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "ffn_norm",
                "ffn_gate",
                "ffn_up",
                "ffn_down",
            )
        )
    assert sorted(reversed(names), key=predictor_order) == names
    with pytest.raises(ValueError):
        predictor_order("blk.0.missing.weight")


def test_gpu_2048_candidates_use_the_standard_draws():
    mx = pytest.importorskip("mlx.core")
    from streamvox.backends.apple.sampling import sample
    from streamvox.stages.sampler import UnifiedSampler, SamplingParams

    scores = np.random.default_rng(182).standard_normal((128, 2048)).astype("f")
    scores[:12, :] = 1
    for k, p, t in [(50, 1.0, 0.9), (25, 0.7, 0.71), (0, 0.85, 1.2), (0, 1.0, 0.0)]:
        params = SamplingParams(top_k=k, top_p=p, temperature=t)
        sampler = UnifiedSampler(seed=525)
        uniforms = np.random.default_rng(525).random(128).astype("f")
        expected = np.array([sampler.sample(row.copy(), params) for row in scores])
        test = mx.vmap(lambda row, u: sample(row, u, k, p, t))
        np.testing.assert_array_equal(np.array(test(mx.array(scores), mx.array(uniforms))), expected)


def test_fused_projection_views_reject_gaps_and_wrong_shapes():
    mx = pytest.importorskip("mlx.core")
    from streamvox.backends.apple.qwen_depth import _joined
    from types import SimpleNamespace

    base = mx.arange(16, dtype=mx.float16).view(mx.uint8)
    tensors = {k: SimpleNamespace(data=np.zeros((2, 4), "f2"), data_offset=i * 16) for i, k in enumerate("qk")}
    np.testing.assert_array_equal(
        np.asarray(_joined(base, tensors, ("q", "k"), (4, 4))), np.arange(16).reshape(4, 4)
    )
    for order, shape in [(("k", "q"), (4, 4)), (("k",), (4, 4)), (("q", "k"), (2, 8))]:
        with pytest.raises(ValueError):
            _joined(base, tensors, order, shape)


@pytest.mark.parametrize("rows", [1, 2])
def test_qwen_outlier_accumulates_in_float_without_repacking(rows):
    mx = pytest.importorskip("mlx.core")
    from streamvox.backends.apple.precise import project_half

    rng = np.random.default_rng(418)
    x = rng.normal(size=(1, rows, 3072)).astype(np.float32)
    x[:, :, 104] = 180000
    w = rng.normal(size=(256, 3072)).astype(np.float16)
    expected = x.astype(np.float64) @ w.astype(np.float64).T
    actual = mx.compile(project_half)(mx.array(x), mx.array(w))
    assert actual.dtype == mx.float32
    np.testing.assert_allclose(np.asarray(actual), expected, atol=0.16, rtol=2e-6)
