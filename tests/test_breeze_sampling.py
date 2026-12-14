"""验证统一采样器对 Breeze 官方分布、条件引导、CFG 深度筛选顺序与贪心边界的精确覆盖。"""

from __future__ import annotations

import numpy as np
import pytest

from streamvox.stages.sampler import SamplingParams, UnifiedSampler, apply_cfg_guidance


@pytest.mark.parametrize(
    "scale,expected",
    [
        (0.0, [3.0, -1.0, 2.0]),
        (1.0, [1.0, 5.0, -2.0]),
        (4.0, [-5.0, 23.0, -14.0]),
    ],
)
def test_cfg_uses_official_unconditional_plus_scaled_difference(scale, expected):
    """零、一和增强引导分别对应无条件、条件和外推分数。"""
    positive = np.asarray([1, 5, -2], dtype=np.float32)
    negative = np.asarray([3, -1, 2], dtype=np.float32)
    np.testing.assert_array_equal(apply_cfg_guidance(positive, negative, scale), expected)
    np.testing.assert_array_equal(apply_cfg_guidance(positive, None, scale), positive)


def _probe_cfg_depth_distribution(
    logits: np.ndarray,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    suppressed: tuple[int, ...] = (),
    resolve_all_indices: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """调用 UnifiedSampler._sample_cfg_depth_order 并提取排序后概率分布与可选全词表映射。"""
    sampler = UnifiedSampler(seed=0)
    params = SamplingParams(
        do_sample=True,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        suppressed_tokens=suppressed,
        cfg_depth_order=True,
    )
    scores = np.array(logits, dtype=np.float32, copy=True)
    sampler._apply_penalties_and_mask(scores, 0, (), params, None)
    scores /= float(temperature)

    captured: dict[str, np.ndarray] = {}
    chosen_slot = [0]

    def fake_choice(size: int, p: np.ndarray) -> int:
        assert int(size) == len(p)
        captured["sorted_probs"] = np.asarray(p, dtype=np.float64).copy()
        return chosen_slot[0]

    sampler._rng = type("FakeRng", (), {"choice": staticmethod(fake_choice)})()  # type: ignore[assignment]
    first_token = sampler._sample_cfg_depth_order(scores, params)
    sorted_probs = captured["sorted_probs"]
    if not resolve_all_indices:
        return sorted_probs, np.asarray([first_token], dtype=np.int64)

    full = np.zeros(scores.size, dtype=np.float64)
    full[first_token] = sorted_probs[0]
    for slot in range(1, sorted_probs.size):
        chosen_slot[0] = slot
        tok = sampler._sample_cfg_depth_order(scores, params)
        full[tok] = sorted_probs[slot]
    return sorted_probs, full


def test_standard_top_p_keeps_only_head_above_threshold():
    """标准采样 top-p 截断应只保留累积概率覆盖阈值的前缀候选。"""
    logits = np.log(np.asarray([0.55, 0.25, 0.15, 0.05], dtype=np.float32))
    params = SamplingParams(do_sample=True, temperature=1.0, top_k=0, top_p=0.6)
    sampler = UnifiedSampler(seed=42)
    counts = np.zeros(4, dtype=np.int64)
    for _ in range(400):
        counts[sampler.sample(logits, params)] += 1
    assert counts[2] == 0 and counts[3] == 0
    assert counts[0] > counts[1] > 0


def test_cfg_depth_top_p_preserves_exact_descending_boundary():
    """条件引导深度路径在降序累计恰好等于阈值时继续保留下一项。"""
    _sorted, probs = _probe_cfg_depth_distribution(
        np.asarray([0.0, 0.0], dtype=np.float32), temperature=1.0, top_k=0, top_p=0.5,
    )
    assert probs is not None
    np.testing.assert_allclose(probs, [0.5, 0.5], atol=1e-7)


def test_cfg_depth_top_k_keeps_exact_count_and_renormalizes():
    """条件引导深度采样按概率选取精确数量并重新归一化。"""
    _sorted, probs = _probe_cfg_depth_distribution(
        np.asarray([4, 3, 3, 0], dtype=np.float32), temperature=1.0, top_k=2, top_p=1.0,
    )
    assert probs is not None
    assert np.count_nonzero(probs) == 2
    assert probs[0] > 0
    expected = np.exp(np.asarray([4, 3], dtype=np.float64) - 4)
    expected /= expected.sum()
    np.testing.assert_allclose(np.sort(probs[probs > 0])[::-1], expected, atol=1e-6)


def test_cfg_depth_top_p_keeps_first_probability_crossing_after_top_k():
    """条件引导深度层先重新归一化前若干项，再按累计概率筛选。"""
    _sorted, probs = _probe_cfg_depth_distribution(
        np.log(np.asarray([0.55, 0.25, 0.15, 0.05], dtype=np.float32)),
        temperature=1.0,
        top_k=3,
        top_p=0.6,
    )
    assert probs is not None
    np.testing.assert_allclose(probs, [0.6875, 0.3125, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("scenario", ["random", "ties", "underflow"])
@pytest.mark.parametrize("top_k", [0, 1, 2, 50, 2048, 2051])
@pytest.mark.parametrize("top_p", [1.0, 0.95, 0.5, 1e-6])
def test_cfg_depth_distribution_matches_stable_sort(scenario, top_k, top_p):
    """分区筛选须复现稳定排序的并列、下溢与累积概率边界。"""
    rng = np.random.default_rng(71)
    scenarios = {
        "random": rng.normal(0, 3, 2051).astype(np.float32),
        "ties": rng.integers(-3, 4, 2051).astype(np.float32),
        "underflow": rng.choice(np.asarray([0, -100, -104, -120, -1000], dtype=np.float32), 2051),
    }
    logits = scenarios[scenario]
    suppressed = (2048, 2049, 2050)
    scores = logits.astype(np.float32, copy=True)
    scores[list(suppressed)] = -np.inf
    scores /= np.float32(0.9)
    expected = np.exp(scores.astype(np.float64) - float(scores.max()))
    expected /= expected.sum()
    if 0 < top_k < scores.size:
        keep = np.argsort(-expected, kind="stable")[:top_k]
        filtered = np.zeros_like(expected)
        filtered[keep] = expected[keep]
        expected = filtered / filtered.sum()
    if top_p < 1.0:
        order = np.argsort(-expected, kind="stable")
        cumulative = np.cumsum(expected[order])
        remove = np.concatenate(([False], cumulative[:-1] > top_p))
        expected[order[remove]] = 0.0
        expected /= expected.sum()

    expected_order = np.argsort(-expected, kind="stable")
    keep_len = top_k if 0 < top_k < scores.size else scores.size
    if top_p < 1.0:
        keep_len = int(np.count_nonzero(expected > 0.0))
    else:
        keep_len = min(keep_len, expected_order.size)
    expected_sorted = expected[expected_order[:keep_len]]

    resolve_all = keep_len <= 64
    actual_sorted, extra = _probe_cfg_depth_distribution(
        logits, temperature=0.9, top_k=top_k, top_p=top_p, suppressed=suppressed, resolve_all_indices=resolve_all,
    )
    if resolve_all:
        assert extra is not None
        np.testing.assert_allclose(extra, expected, atol=1e-6, rtol=1e-5)
    else:
        assert extra is not None
        assert int(extra[0]) == int(expected_order[0])
        np.testing.assert_allclose(actual_sorted, expected_sorted, atol=1e-6, rtol=1e-5)


def test_repetition_penalty_uses_unique_history_and_original_logit_sign():
    """同一历史编号只惩罚一次，正负分数按官方公式分别处理且不改写调用方数组。"""
    original = np.asarray([4.0, -2.0, 1.0], dtype=np.float32)
    sampler = UnifiedSampler(seed=3)
    params = SamplingParams(do_sample=False, repetition_penalty=2.0)
    scores = original.copy()
    sampler._apply_penalties_and_mask(scores, 0, (), params, {0, 1})
    np.testing.assert_allclose(scores, [2.0, -4.0, 1.0])
    np.testing.assert_array_equal(original, [4.0, -2.0, 1.0])


def test_greedy_sampling_keeps_penalty_and_suppression_without_temperature_filters():
    """贪心路径仍应用重复惩罚与保留符号屏蔽。"""
    sampler = UnifiedSampler(seed=3)
    params = SamplingParams(
        do_sample=False,
        temperature=0.001,
        top_k=1,
        top_p=0.01,
        repetition_penalty=2.0,
        suppressed_tokens=(2,),
    )
    token = sampler.sample(np.asarray([5, 4, 100], dtype=np.float32), params, history_set={0})
    assert token == 1


def test_greedy_argmax_does_not_lose_small_score_differences_in_softmax():
    """贪心直接比较分数，避免概率舍入把不同分数误变成平局。"""
    sampler = UnifiedSampler(seed=3)
    params = SamplingParams(do_sample=False, temperature=1.0, top_k=0, top_p=1.0)
    token = sampler.sample(np.asarray([0, 1e-8], dtype=np.float32), params)
    assert token == 1
