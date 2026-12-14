"""提供高性能统一采样器，覆盖标准采样、CFG 引导、子词表切片与 S2-Pro RAS 复用。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np

from ..backends.core_native import SvxSamplerConfig

if TYPE_CHECKING:
    from ..backends.core_native import NativeCoreBridge


@dataclass(frozen=True, slots=True)
class SamplingParams:
    """统一离散 token 采样配置。

    Args:
        do_sample: 是否执行随机采样；为 False 时退化为贪心 argmax。
        temperature: 采样温度；小于等于 0 时自动退化为贪心选择。
        top_k: 仅保留分数最高的 k 个候选；小于等于 0 时不截断。
        top_p: Nucleus 累积概率截断阈值，范围 ``(0, 1]``。
        min_p: 相对最高概率的最小概率下限阈值，范围 ``[0, 1)``。
        repetition_penalty: 重复惩罚系数，等于 1.0 时不生效。
        suppressed_tokens: 需要强制屏蔽为 ``-inf`` 的词表索引集合。
        allowed_range: 可选半开连续白名单区间 ``(start, end)``，直接零拷贝切片跳过废词表。
        allowed_extra_tokens: 白名单区间外额外允许的离散 token（如 ``<|im_end|>``）。
        cfg_scale: Classifier-Free Guidance 引导强度，等于 1.0 时不启用引导。
        cfg_depth_order: 为 True 时采用 Breeze 条件引导深度路径的“先 softmax 后 top-k/top-p”精确筛选顺序。
    """

    do_sample: bool = True
    temperature: float = 0.9
    top_k: int = 50
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    suppressed_tokens: tuple[int, ...] = ()
    allowed_range: tuple[int, int] | None = None
    allowed_extra_tokens: tuple[int, ...] = ()
    cfg_scale: float = 1.0
    cfg_depth_order: bool = False


def apply_cfg_guidance(
    positive: np.ndarray,
    negative: np.ndarray | None,
    scale: float,
) -> np.ndarray:
    """按单条件引导公式组合正负分支 logits。

    Args:
        positive: 带条件分支的原始 logits。
        negative: 无条件分支的原始 logits；为空或 ``scale == 1.0`` 时直接返回正分支。
        scale: 引导强度。

    Returns:
        组合后的 logits 数组。
    """
    if negative is None or scale == 1.0:
        return positive
    return negative + scale * (positive - negative)


class UnifiedSampler:
    """无冗余统一采样引擎。

    设计意图：
    1. 优先按 ``allowed_range`` 直接切片子词表，避免在 30,720 / 155,776 全词表上构建掩码和排序；
    2. 接受调用方增量维护的 ``history_set``，避免每步重复 ``np.unique(history)``；
    3. 仅在 ``top_k`` 裁剪后的小集合（通常 30–50 项）上做排序、float64 归一化与 ``rng.choice``；
    4. RAS 触发回退采样时直接复用已排序候选切片，消除二次全词表扫描。
    """

    def __init__(
        self,
        seed: int | None = None,
        *,
        native_core: NativeCoreBridge | None = None,
    ) -> None:
        self._rng = np.random.default_rng(seed)
        self._native_core = native_core

    @property
    def rng(self) -> np.random.Generator:
        """暴露内部随机数生成器以供需要共享随机源的调用方检查。"""
        return self._rng

    @property
    def native_core(self) -> NativeCoreBridge | None:
        """返回可选绑定的 ``streamvox_core`` 原生加速桥接器，未启用时为 None。"""
        return self._native_core

    def reset(self, seed: int | None = None) -> None:
        """按新种子重置当前请求独占的随机数生成器。

        Args:
            seed: 随机种子；为 None 时使用系统熵初始化。
        """
        self._rng = np.random.default_rng(seed)

    def sample(
        self,
        logits: np.ndarray,
        params: SamplingParams,
        *,
        negative_logits: np.ndarray | None = None,
        history_set: set[int] | None = None,
    ) -> int:
        """按给定配置从单步 logits 中采样一个 token 编号。

        Args:
            logits: 一维（或可压平为一维）的原始 logits 数组。
            params: 采样参数配置。
            negative_logits: 可选 CFG 负分支 logits。
            history_set: 可选已生成 token 集合，用于 O(|H|) 重复惩罚。

        Returns:
            被选中的全局词表 token 编号。

        Raises:
            ValueError: 候选集为空时抛出。
            RuntimeError: 分数或归一化分布包含 NaN/正无穷等非有限值时抛出。
        """
        # 存在原生核心且无非连续额外白名单 token 时，直通 C-ABI 单次采样，零拷贝跳过 Python 分支。
        if self._native_core is not None and not params.allowed_extra_tokens:
            return self._sample_native(
                logits,
                params,
                negative_logits=negative_logits,
                history_set=history_set,
            )

        scores, index_offset, extra_indices = self._extract_candidates(logits, negative_logits, params)
        self._apply_penalties_and_mask(scores, index_offset, extra_indices, params, history_set)

        if not params.do_sample or params.temperature <= 0.0:
            if not np.isfinite(scores).any() or np.isnan(scores).any() or np.isposinf(scores).any():
                raise RuntimeError("采样分数包含非有限值，请检查模型数值。")
            local_best = int(np.argmax(scores))
            return self._local_to_global(local_best, index_offset, scores.size, extra_indices)

        scores /= float(params.temperature)
        if params.cfg_depth_order:
            local_choice = self._sample_cfg_depth_order(scores, params)
            return self._local_to_global(local_choice, index_offset, scores.size, extra_indices)

        local_indices, sorted_scores = self._select_and_sort_topk(scores, params.top_k)
        local_choice = self._sample_from_sorted_scores(
            local_indices,
            sorted_scores,
            top_p=params.top_p,
            min_p=params.min_p,
            temperature_already_applied=True,
            temperature=1.0,
        )
        return self._local_to_global(local_choice, index_offset, scores.size, extra_indices)

    def sample_with_ras(
        self,
        logits: np.ndarray,
        params: SamplingParams,
        ras_params: SamplingParams,
        *,
        recent_window: Sequence[int],
        win_size: int = 10,
        tau_r: float = 0.1,
        eos_token: int | None = None,
        history_set: set[int] | None = None,
    ) -> int:
        """执行 S2-Pro Repetition Aware Sampling（复用已排好序的 top-k 候选）。

        Args:
            logits: 主干输出 logits。
            params: 常规采样参数。
            ras_params: 触发重复窗口阈值时的回退采样参数。
            recent_window: 最近已生成的语义 token 序列。
            win_size: 重复检测滑动窗口大小，默认 10。
            tau_r: 窗口内重复占比触发阈值；当 ``win_size=10, tau_r=0.1`` 时等价于出现 1 次即触发。
            eos_token: 结束符编号；命中结束符时不触发 RAS 回退。
            history_set: 可选重复惩罚集合。

        Returns:
            最终选中的全局 token 编号。
        """
        if self._can_use_native_ras(
            params,
            ras_params,
            recent_window=recent_window,
            win_size=win_size,
            eos_token=eos_token,
        ):
            return self._sample_native_ras(
                logits,
                params,
                recent_window=recent_window,
                win_size=win_size,
                tau_r=tau_r,
                history_set=history_set,
            )

        scores, index_offset, extra_indices = self._extract_candidates(logits, None, params)
        self._apply_penalties_and_mask(scores, index_offset, extra_indices, params, history_set)

        # 一次性裁剪并排序出同时覆盖常规与 RAS 所需的 top-k 候选，避免 RAS 触发时二次扫描词表。
        union_k = 0
        if params.top_k > 0 and ras_params.top_k > 0:
            union_k = max(params.top_k, ras_params.top_k)
        local_indices, sorted_scores = self._select_and_sort_topk(scores, union_k)

        primary_k = min(params.top_k, sorted_scores.size) if params.top_k > 0 else sorted_scores.size
        first_local = self._sample_from_sorted_scores(
            local_indices[:primary_k],
            sorted_scores[:primary_k],
            top_p=params.top_p,
            min_p=params.min_p,
            temperature_already_applied=False,
            temperature=params.temperature if params.do_sample else 0.0,
        )
        token = self._local_to_global(first_local, index_offset, scores.size, extra_indices)

        if eos_token is not None and token == eos_token:
            return token
        if win_size <= 0 or not recent_window:
            return token

        window = recent_window[-win_size:]
        repeat_count = sum(1 for item in window if item == token)
        if repeat_count == 0 or (repeat_count / float(win_size)) < tau_r:
            return token

        # RAS 触发：直接复用同一份 sorted_scores，不重扫也不重排。
        ras_k = min(ras_params.top_k, sorted_scores.size) if ras_params.top_k > 0 else sorted_scores.size
        ras_local = self._sample_from_sorted_scores(
            local_indices[:ras_k],
            sorted_scores[:ras_k],
            top_p=ras_params.top_p,
            min_p=ras_params.min_p,
            temperature_already_applied=False,
            temperature=ras_params.temperature if ras_params.do_sample else 0.0,
        )
        return self._local_to_global(ras_local, index_offset, scores.size, extra_indices)

    def _extract_candidates(
        self,
        logits: np.ndarray,
        negative_logits: np.ndarray | None,
        params: SamplingParams,
    ) -> tuple[np.ndarray, int, tuple[int, ...]]:
        """按白名单区间零冗余切片候选分数，并可选执行 CFG 引导。"""
        pos = np.asarray(logits, dtype=np.float32).reshape(-1)
        vocab_size = pos.size
        if vocab_size == 0:
            raise ValueError("logits 不能为空。")

        neg = None if negative_logits is None else np.asarray(negative_logits, dtype=np.float32).reshape(-1)
        if neg is not None and neg.size != vocab_size:
            raise ValueError("negative_logits 长度必须与 logits 一致。")

        if params.allowed_range is None:
            guided = apply_cfg_guidance(pos, neg, params.cfg_scale)
            return np.array(guided, dtype=np.float32, copy=True), 0, ()

        start = max(0, int(params.allowed_range[0]))
        end = min(vocab_size, int(params.allowed_range[1]))
        if start >= end and not params.allowed_extra_tokens:
            raise ValueError(f"allowed_range={params.allowed_range} 在词表 {vocab_size} 上为空。")

        extras = tuple(
            int(token)
            for token in params.allowed_extra_tokens
            if 0 <= int(token) < vocab_size and not (start <= int(token) < end)
        )
        pos_slice = pos[start:end]
        neg_slice = None if neg is None else neg[start:end]
        base_scores = apply_cfg_guidance(pos_slice, neg_slice, params.cfg_scale)

        if not extras:
            return np.array(base_scores, dtype=np.float32, copy=True), start, ()

        extra_idx_arr = np.asarray(extras, dtype=np.intp)
        extra_pos = pos[extra_idx_arr]
        extra_neg = None if neg is None else neg[extra_idx_arr]
        extra_scores = apply_cfg_guidance(extra_pos, extra_neg, params.cfg_scale)
        combined = np.empty(base_scores.size + len(extras), dtype=np.float32)
        combined[: base_scores.size] = base_scores
        combined[base_scores.size :] = extra_scores
        return combined, start, extras

    def _apply_penalties_and_mask(
        self,
        scores: np.ndarray,
        index_offset: int,
        extra_indices: tuple[int, ...],
        params: SamplingParams,
        history_set: set[int] | None,
    ) -> None:
        """原地施加重复惩罚与屏蔽 token，避免全词表临时数组分配。"""
        base_len = scores.size - len(extra_indices)
        extra_lookup = {token: base_len + idx for idx, token in enumerate(extra_indices)} if extra_indices else None

        if history_set and params.repetition_penalty != 1.0:
            penalty = float(params.repetition_penalty)
            for token in history_set:
                local_pos = self._global_to_local(token, index_offset, base_len, extra_lookup)
                if local_pos is None:
                    continue
                val = scores[local_pos]
                scores[local_pos] = val / penalty if val > 0.0 else val * penalty

        if params.suppressed_tokens:
            for token in params.suppressed_tokens:
                local_pos = self._global_to_local(int(token), index_offset, base_len, extra_lookup)
                if local_pos is not None:
                    scores[local_pos] = -np.inf

    @staticmethod
    def _global_to_local(
        token: int,
        index_offset: int,
        base_len: int,
        extra_lookup: dict[int, int] | None,
    ) -> int | None:
        """将全局词表编号映射到候选数组局部下标。"""
        rel = token - index_offset
        if 0 <= rel < base_len:
            return rel
        if extra_lookup is not None:
            return extra_lookup.get(token)
        return None

    @staticmethod
    def _local_to_global(
        local_index: int,
        index_offset: int,
        total_len: int,
        extra_indices: tuple[int, ...],
    ) -> int:
        """将候选数组局部下标还原为全局词表编号。"""
        base_len = total_len - len(extra_indices)
        if local_index < base_len:
            return index_offset + local_index
        return extra_indices[local_index - base_len]

    @staticmethod
    def _select_and_sort_topk(scores: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
        """以 O(V + K log K) 选出并降序稳定排序 top_k 候选，保证并列分数严格按原词表索引升序。"""
        if np.isnan(scores).any():
            raise RuntimeError("采样分数包含 NaN，请检查模型数值。")
        size = scores.size
        if not (0 < top_k < size):
            order = np.argsort(-scores, kind="stable")
            return order, scores[order]

        # 使用阈值切分取代直接 argpartition 下标截取，杜绝阈值处并列分数的分区随机顺序破坏等价性。
        threshold = np.partition(scores, size - top_k)[size - top_k]
        above = np.flatnonzero(scores > threshold)
        if above.size > 0:
            above_scores = scores[above]
            sub_order = np.argsort(-above_scores, kind="stable")
            sorted_above_idx = above[sub_order]
            sorted_above_scores = above_scores[sub_order]
        else:
            sorted_above_idx = np.empty(0, dtype=np.intp)
            sorted_above_scores = np.empty(0, dtype=scores.dtype)

        need = top_k - sorted_above_idx.size
        if need <= 0:
            return sorted_above_idx[:top_k], sorted_above_scores[:top_k]

        # flatnonzero 天然按原词表下标严格升序返回，直接取前 need 项即可与全量 stable argsort 逐位一致。
        tied = np.flatnonzero(scores == threshold)[:need]
        tied_scores = np.full(tied.size, threshold, dtype=scores.dtype)
        return (
            np.concatenate((sorted_above_idx, tied)),
            np.concatenate((sorted_above_scores, tied_scores)),
        )

    def _sample_from_sorted_scores(
        self,
        local_indices: np.ndarray,
        sorted_scores: np.ndarray,
        *,
        top_p: float,
        min_p: float,
        temperature_already_applied: bool,
        temperature: float,
    ) -> int:
        """从已按降序排列的候选子集里应用 top_p / min_p / temperature 并抽样。"""
        if not np.isfinite(sorted_scores[0]) or np.isnan(sorted_scores).any() or np.isposinf(sorted_scores).any():
            raise RuntimeError("采样分布包含非有限值，请检查模型数值。")
        if not temperature_already_applied and temperature <= 0.0:
            return int(local_indices[0])

        finite_mask = np.isfinite(sorted_scores)
        if not finite_mask.all():
            local_indices = local_indices[finite_mask]
            sorted_scores = sorted_scores[finite_mask]

        # 先在当前温度（或未缩放分数）下计算 softmax 概率以执行 top_p / min_p 截断。
        shifted = sorted_scores - sorted_scores[0]
        weights = np.exp(shifted, dtype=np.float64)
        total_w = float(weights.sum())
        if not np.isfinite(total_w) or total_w <= 0.0:
            raise RuntimeError("采样概率和非法，请检查模型数值。")
        probs = weights / total_w

        keep_count = probs.size
        if min_p > 0.0:
            threshold = float(probs[0]) * float(min_p)
            valid_min_p = int(np.count_nonzero(probs >= threshold))
            keep_count = max(1, min(keep_count, valid_min_p))

        if 0.0 < top_p < 1.0:
            cumulative = np.cumsum(probs[:keep_count])
            # 保留累计概率首次覆盖 top_p 的最小前缀，至少保留第 0 项。
            cutoff = int(np.searchsorted(cumulative, top_p, side="right")) + 1
            keep_count = max(1, min(keep_count, cutoff))

        kept_indices = local_indices[:keep_count]
        if temperature_already_applied:
            kept_probs = probs[:keep_count]
            kept_probs = kept_probs / float(kept_probs.sum())
        else:
            scaled = sorted_scores[:keep_count] / max(float(temperature), 1e-5)
            scaled = scaled - scaled[0]
            kept_probs = np.exp(scaled, dtype=np.float64)
            kept_probs = kept_probs / float(kept_probs.sum())

        return int(kept_indices[int(self._rng.choice(kept_indices.size, p=kept_probs))])

    def _sample_cfg_depth_order(self, scaled_scores: np.ndarray, params: SamplingParams) -> int:
        """保留 Breeze 条件引导深度路径先概率化、再 top-k 与 top-p 截断的精确顺序。"""
        if not np.isfinite(scaled_scores).any() or np.isnan(scaled_scores).any() or np.isposinf(scaled_scores).any():
            raise RuntimeError("采样分数包含非有限值，请检查模型数值。")
        shifted = scaled_scores - float(np.max(scaled_scores))
        probs = np.exp(shifted, dtype=np.float64)
        probs /= float(probs.sum())

        if 0 < params.top_k < probs.size:
            local_indices, sorted_probs = self._select_and_sort_topk(probs, params.top_k)
            sorted_probs = sorted_probs / float(sorted_probs.sum())
        else:
            local_indices = np.argsort(-probs, kind="stable")
            sorted_probs = probs[local_indices]

        if 0.0 < params.top_p < 1.0:
            cumulative = np.cumsum(sorted_probs)
            remove = np.concatenate(([False], cumulative[:-1] > params.top_p))
            keep_mask = ~remove
            local_indices = local_indices[keep_mask]
            sorted_probs = sorted_probs[keep_mask]
            sorted_probs = sorted_probs / float(sorted_probs.sum())

        return int(local_indices[int(self._rng.choice(local_indices.size, p=sorted_probs))])

    def _build_native_config(
        self,
        params: SamplingParams,
        vocab_size: int,
        *,
        ras_enabled: bool = False,
        ras_threshold: float = 0.0,
    ) -> SvxSamplerConfig:
        """将 ``SamplingParams`` 翻译为 C-ABI ``SvxSamplerConfig``，并同步推进请求独占 RNG。"""
        slice_offset = 0
        slice_len = 0
        if params.allowed_range is not None:
            start = max(0, int(params.allowed_range[0]))
            end = min(vocab_size, int(params.allowed_range[1]))
            if start >= end:
                raise ValueError(f"allowed_range={params.allowed_range} 在词表 {vocab_size} 上为空。")
            slice_offset = start
            slice_len = end - start

        use_sample = bool(params.do_sample and params.temperature > 0.0)
        # 复用调用方 RNG 提供外部 U(0,1) 样本，保证 reset(seed) 在原生路径与纯 NumPy 下均可复现。
        external_u01 = float(self._rng.random()) if use_sample else 0.0
        rng_state = int(self._rng.integers(1, (1 << 63) - 1)) if ras_enabled else 0
        return SvxSamplerConfig(
            temperature=float(params.temperature),
            top_p=float(params.top_p),
            min_p=float(params.min_p),
            repeat_penalty=float(params.repetition_penalty),
            cfg_scale=float(params.cfg_scale),
            ras_threshold=float(ras_threshold),
            top_k=int(params.top_k),
            do_sample=1 if use_sample else 0,
            cfg_depth_order=1 if params.cfg_depth_order else 0,
            ras_enabled=1 if ras_enabled else 0,
            slice_offset=slice_offset,
            slice_len=slice_len,
            rng_state=rng_state,
            external_u01=external_u01,
            use_external_u01=1 if use_sample else 0,
            _pad0=0,
        )

    def _sample_native(
        self,
        logits: np.ndarray,
        params: SamplingParams,
        *,
        negative_logits: np.ndarray | None,
        history_set: set[int] | None,
    ) -> int:
        """经由 ``streamvox_core.sample_logits_f32`` 执行单步零拷贝原生采样。"""
        assert self._native_core is not None
        pos = np.ascontiguousarray(logits, dtype=np.float32).reshape(-1)
        if pos.size == 0:
            raise ValueError("logits 不能为空。")
        neg: np.ndarray | None = None
        if negative_logits is not None:
            neg_arr = np.ascontiguousarray(negative_logits, dtype=np.float32).reshape(-1)
            if neg_arr.size != pos.size:
                raise ValueError("negative_logits 长度必须与 logits 一致。")
            # 与 apply_cfg_guidance 严格一致：cfg_scale == 1.0 时不向原生核传入负分支。
            if params.cfg_scale != 1.0:
                neg = neg_arr

        cfg = self._build_native_config(params, int(pos.size))
        history_arr = (
            np.fromiter(history_set, dtype=np.int32, count=len(history_set))
            if history_set and params.repetition_penalty != 1.0
            else None
        )
        suppressed_arr = np.asarray(params.suppressed_tokens, dtype=np.int32) if params.suppressed_tokens else None
        return self._native_core.sample_logits_f32(
            pos,
            cfg,
            cfg_uncond_logits=neg,
            history_tokens=history_arr,
            suppressed_tokens=suppressed_arr,
        )

    def _can_use_native_ras(
        self,
        params: SamplingParams,
        ras_params: SamplingParams,
        *,
        recent_window: Sequence[int],
        win_size: int,
        eos_token: int | None,
    ) -> bool:
        """判断当前 RAS 配置是否精确匹配 C-ABI ``svx_sample_logits_f32`` 原生回退语义。"""
        if self._native_core is None or params.allowed_extra_tokens or eos_token is not None:
            return False
        # 贪心模式（do_sample=False / temperature<=0）下 NumPy 仍允许触发 RAS 回退，而 C 侧会直接贪心返回；
        # cfg_depth_order 亦与 sample_with_ras 排序逻辑不同，均回退至 NumPy 保证语义严格一致。
        if not params.do_sample or params.temperature <= 0.0 or params.cfg_depth_order:
            return False
        if win_size <= 0 or len(recent_window) < win_size:
            return False
        return (
            ras_params.do_sample
            and ras_params.temperature == 1.0
            and ras_params.top_p == 1.0
            and ras_params.min_p == 0.0
            and ras_params.top_k == params.top_k
        )

    def _sample_native_ras(
        self,
        logits: np.ndarray,
        params: SamplingParams,
        *,
        recent_window: Sequence[int],
        win_size: int,
        tau_r: float,
        history_set: set[int] | None,
    ) -> int:
        """经由原生 ``svx_sample_logits_f32`` 单次完成 RAS 采样与已排序候选复用。"""
        assert self._native_core is not None
        pos = np.ascontiguousarray(logits, dtype=np.float32).reshape(-1)
        if pos.size == 0:
            raise ValueError("logits 不能为空。")
        cfg = self._build_native_config(params, int(pos.size), ras_enabled=True, ras_threshold=float(tau_r))
        history_arr = (
            np.fromiter(history_set, dtype=np.int32, count=len(history_set))
            if history_set and params.repetition_penalty != 1.0
            else None
        )
        suppressed_arr = np.asarray(params.suppressed_tokens, dtype=np.int32) if params.suppressed_tokens else None
        window_arr = np.asarray(recent_window[-win_size:], dtype=np.int32)
        return self._native_core.sample_logits_f32(
            pos,
            cfg,
            history_tokens=history_arr,
            suppressed_tokens=suppressed_arr,
            ras_window_tokens=window_arr,
        )
