/*
 * sampler.cpp — 高精度统一采样器实现（严格对齐 streamvox/stages/sampler.py）
 *
 * 核心特性：
 * 1. 严格 NaN / +Inf / 全 -Inf 检测（返回 SVX_ERR_NAN）；
 * 2. 精确 tie-breaking（高分优先、同分取较小词表索引），通过唯一索引全序比较保证
 *    O(V + K log K) 截断与全量稳定排序 100% 逐位一致；
 * 3. 支持 CFG 引导、去重重复惩罚、屏蔽词表、Breeze cfg_depth_order 以及 S2-Pro RAS
 *    零二次扫描/零重排回退；
 * 4. 深度解码热循环可通过预分配 SamplerScratch 复用缓冲，实现零 malloc/free。
 */

#include "streamvox_core.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

namespace svx::detail {

struct ScoredIndex {
    double  value;
    int32_t index;
};

struct SamplerScratch {
    std::vector<float>       scores;
    std::vector<int32_t>     dedup_history;
    std::vector<ScoredIndex> cands;
    std::vector<double>      probs;
};

namespace {

inline uint64_t next_splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline double next_u01_from_state(uint64_t* state) {
    /* 生成 53 位尾数精度的 [0.0, 1.0) 均匀分布双精度随机数。 */
    const uint64_t bits = next_splitmix64(state);
    return static_cast<double>(bits >> 11) * (1.0 / 9007199254740992.0);
}

inline double draw_primary_u01(SvxSamplerConfig* cfg) {
    if (cfg->use_external_u01 != 0) {
        return cfg->external_u01;
    }
    return next_u01_from_state(&cfg->rng_state);
}

inline bool candidate_better(const ScoredIndex& a, const ScoredIndex& b) {
    if (a.value != b.value) {
        return a.value > b.value;
    }
    return a.index < b.index;
}

int32_t validate_args(
    const float*            logits,
    int32_t                 vocab_size,
    const int32_t*          history_tokens,
    int32_t                 history_len,
    const int32_t*          suppressed_tokens,
    int32_t                 n_suppressed,
    const int32_t*          ras_window_tokens,
    int32_t                 ras_window_len,
    const SvxSamplerConfig* cfg,
    const int32_t*          out_token,
    int32_t*                out_eff_len) {
    if (logits == nullptr || cfg == nullptr || out_token == nullptr || vocab_size <= 0) {
        return SVX_ERR_INVALID_ARG;
    }
    if (history_len < 0 || (history_len > 0 && history_tokens == nullptr)) {
        return SVX_ERR_INVALID_ARG;
    }
    if (n_suppressed < 0 || (n_suppressed > 0 && suppressed_tokens == nullptr)) {
        return SVX_ERR_INVALID_ARG;
    }
    if (ras_window_len < 0 || (ras_window_len > 0 && ras_window_tokens == nullptr)) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->slice_offset < 0 || cfg->slice_len < 0) {
        return SVX_ERR_INVALID_ARG;
    }
    const int32_t eff_len = (cfg->slice_len == 0) ? (vocab_size - cfg->slice_offset) : cfg->slice_len;
    if (eff_len <= 0 || static_cast<int64_t>(cfg->slice_offset) + eff_len > vocab_size) {
        return SVX_ERR_INVALID_ARG;
    }
    if (!std::isfinite(cfg->temperature) || !std::isfinite(cfg->top_p) ||
        !std::isfinite(cfg->min_p) || !std::isfinite(cfg->repeat_penalty) ||
        !std::isfinite(cfg->cfg_scale) || !std::isfinite(cfg->ras_threshold)) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->repeat_penalty < 0.0f || (history_len > 0 && cfg->repeat_penalty == 0.0f)) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->use_external_u01 != 0) {
        if (!std::isfinite(cfg->external_u01) || cfg->external_u01 < 0.0 || cfg->external_u01 > 1.0) {
            return SVX_ERR_INVALID_ARG;
        }
    }
    *out_eff_len = eff_len;
    return SVX_OK;
}

void build_guided_scores(
    const float* pos,
    const float* neg,
    int32_t      slice_offset,
    int32_t      eff_len,
    float        cfg_scale,
    float*       dst) {
    const float* pos_slice = pos + slice_offset;
    if (neg == nullptr || cfg_scale == 1.0f) {
        std::memcpy(dst, pos_slice, static_cast<size_t>(eff_len) * sizeof(float));
        return;
    }
    const float* neg_slice = neg + slice_offset;
    for (int32_t i = 0; i < eff_len; ++i) {
        const float n = neg_slice[i];
        dst[i] = n + cfg_scale * (pos_slice[i] - n);
    }
}

void apply_penalties_and_masks(
    float*               scores,
    int32_t              slice_offset,
    int32_t              eff_len,
    const int32_t*       history_tokens,
    int32_t              history_len,
    float                repeat_penalty,
    const int32_t*       suppressed_tokens,
    int32_t              n_suppressed,
    std::vector<int32_t>& dedup_buf) {
    /* 对历史 token 按全局 ID 过滤并去重，确保与 Python set 语义完全一致。 */
    if (history_len > 0 && repeat_penalty != 1.0f) {
        dedup_buf.clear();
        for (int32_t i = 0; i < history_len; ++i) {
            const int64_t rel = static_cast<int64_t>(history_tokens[i]) - slice_offset;
            if (rel >= 0 && rel < eff_len) {
                dedup_buf.push_back(static_cast<int32_t>(rel));
            }
        }
        std::sort(dedup_buf.begin(), dedup_buf.end());
        const auto unique_end = std::unique(dedup_buf.begin(), dedup_buf.end());
        for (auto it = dedup_buf.begin(); it != unique_end; ++it) {
            const int32_t pos = *it;
            const float val = scores[pos];
            scores[pos] = (val > 0.0f) ? (val / repeat_penalty) : (val * repeat_penalty);
        }
    }

    if (n_suppressed <= 0) {
        return;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (int32_t i = 0; i < n_suppressed; ++i) {
        const int64_t rel = static_cast<int64_t>(suppressed_tokens[i]) - slice_offset;
        if (rel >= 0 && rel < eff_len) {
            scores[static_cast<int32_t>(rel)] = neg_inf;
        }
    }
}

int32_t check_scores_finite(const float* scores, int32_t eff_len) {
    bool has_finite = false;
    for (int32_t i = 0; i < eff_len; ++i) {
        const float v = scores[i];
        if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
            return SVX_ERR_NAN;
        }
        if (std::isfinite(v)) {
            has_finite = true;
        }
    }
    return has_finite ? SVX_OK : SVX_ERR_NAN;
}

int32_t greedy_argmax(const float* scores, int32_t eff_len) {
    int32_t best_idx = 0;
    float best_val = scores[0];
    for (int32_t i = 1; i < eff_len; ++i) {
        /* 严格大于保证同分时保留较小索引。 */
        if (scores[i] > best_val) {
            best_val = scores[i];
            best_idx = i;
        }
    }
    return best_idx;
}

int32_t select_and_sort_topk(
    std::vector<ScoredIndex>& cands,
    int32_t                   n,
    int32_t                   top_k) {
    const int32_t k = (top_k > 0 && top_k < n) ? top_k : n;
    if (k < n) {
        std::nth_element(cands.begin(), cands.begin() + k, cands.begin() + n, candidate_better);
    }
    std::sort(cands.begin(), cands.begin() + k, candidate_better);
    return k;
}

int32_t compute_softmax_from_sorted(
    const ScoredIndex* cands,
    int32_t            count,
    double             inv_temperature,
    double*            probs) {
    if (count <= 0 || !std::isfinite(cands[0].value)) {
        return SVX_ERR_NAN;
    }
    const double max_v = cands[0].value * inv_temperature;
    if (!std::isfinite(max_v)) {
        return SVX_ERR_NAN;
    }
    double total = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        const double scaled = cands[i].value * inv_temperature;
        const double w = std::exp(scaled - max_v);
        probs[i] = w;
        total += w;
    }
    if (!std::isfinite(total) || total <= 0.0) {
        return SVX_ERR_NAN;
    }
    const double inv_total = 1.0 / total;
    for (int32_t i = 0; i < count; ++i) {
        probs[i] *= inv_total;
    }
    return SVX_OK;
}

int32_t normalize_probs_inplace(double* probs, int32_t count) {
    double total = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        total += probs[i];
    }
    if (!std::isfinite(total) || total <= 0.0) {
        return SVX_ERR_NAN;
    }
    const double inv_total = 1.0 / total;
    for (int32_t i = 0; i < count; ++i) {
        probs[i] *= inv_total;
    }
    return SVX_OK;
}

int32_t apply_min_p_cutoff(const double* probs, int32_t count, float min_p) {
    if (min_p <= 0.0f) {
        return count;
    }
    const double threshold = probs[0] * static_cast<double>(min_p);
    int32_t valid = 0;
    for (int32_t i = 0; i < count; ++i) {
        if (probs[i] >= threshold) {
            ++valid;
        }
    }
    return std::max<int32_t>(1, std::min<int32_t>(count, valid));
}

int32_t apply_top_p_cutoff(const double* probs, int32_t count, float top_p) {
    if (!(top_p > 0.0f && top_p < 1.0f)) {
        return count;
    }
    const double limit = static_cast<double>(top_p);
    double cumulative = 0.0;
    int32_t keep = 0;
    for (int32_t i = 0; i < count; ++i) {
        cumulative += probs[i];
        ++keep;
        if (cumulative > limit) {
            break;
        }
    }
    return std::max<int32_t>(1, std::min<int32_t>(count, keep));
}

int32_t sample_categorical(const double* probs, int32_t count, double u01) {
    double cdf = 0.0;
    for (int32_t i = 0; i < count; ++i) {
        cdf += probs[i];
        if (u01 < cdf) {
            return i;
        }
    }
    return count - 1;
}

bool should_trigger_ras(
    int32_t        token_global,
    const int32_t* ras_window_tokens,
    int32_t        ras_window_len,
    float          ras_threshold) {
    if (ras_window_tokens == nullptr || ras_window_len <= 0) {
        return false;
    }
    int32_t repeat_count = 0;
    for (int32_t i = 0; i < ras_window_len; ++i) {
        if (ras_window_tokens[i] == token_global) {
            ++repeat_count;
        }
    }
    if (repeat_count == 0) {
        return false;
    }
    /* 与 float32 字段 ras_threshold 同精度比较，确保 S2-Pro 典型配置 win_size=10, tau_r=0.1f 精确触发。 */
    const float ratio = static_cast<float>(repeat_count) / static_cast<float>(ras_window_len);
    return ratio >= ras_threshold;
}

int32_t sample_cfg_depth_order_path(
    SamplerScratch*   scratch,
    int32_t           eff_len,
    SvxSamplerConfig* cfg,
    int32_t*          out_local_idx) {
    /* Breeze 深度条件路径：先全量温度缩放与 softmax，再做 top-k 与 top-p 截断。 */
    const double inv_temp = 1.0 / static_cast<double>(cfg->temperature);
    double max_scaled = -std::numeric_limits<double>::infinity();
    for (int32_t i = 0; i < eff_len; ++i) {
        const double scaled = static_cast<double>(scratch->scores[i]) * inv_temp;
        if (std::isnan(scaled) || (std::isinf(scaled) && scaled > 0.0)) {
            return SVX_ERR_NAN;
        }
        if (scaled > max_scaled) {
            max_scaled = scaled;
        }
    }
    if (!std::isfinite(max_scaled)) {
        return SVX_ERR_NAN;
    }

    scratch->cands.resize(static_cast<size_t>(eff_len));
    double total = 0.0;
    for (int32_t i = 0; i < eff_len; ++i) {
        const double scaled = static_cast<double>(scratch->scores[i]) * inv_temp;
        const double w = std::exp(scaled - max_scaled);
        scratch->cands[static_cast<size_t>(i)] = ScoredIndex{w, i};
        total += w;
    }
    if (!std::isfinite(total) || total <= 0.0) {
        return SVX_ERR_NAN;
    }
    const double inv_total = 1.0 / total;
    for (int32_t i = 0; i < eff_len; ++i) {
        scratch->cands[static_cast<size_t>(i)].value *= inv_total;
    }

    const int32_t k = select_and_sort_topk(scratch->cands, eff_len, cfg->top_k);
    scratch->probs.resize(static_cast<size_t>(k));
    for (int32_t i = 0; i < k; ++i) {
        scratch->probs[static_cast<size_t>(i)] = scratch->cands[static_cast<size_t>(i)].value;
    }
    int32_t rc = normalize_probs_inplace(scratch->probs.data(), k);
    if (rc != SVX_OK) {
        return rc;
    }

    int32_t keep = apply_min_p_cutoff(scratch->probs.data(), k, cfg->min_p);
    keep = apply_top_p_cutoff(scratch->probs.data(), keep, cfg->top_p);
    rc = normalize_probs_inplace(scratch->probs.data(), keep);
    if (rc != SVX_OK) {
        return rc;
    }

    const double u01 = draw_primary_u01(cfg);
    const int32_t chosen = sample_categorical(scratch->probs.data(), keep, u01);
    *out_local_idx = scratch->cands[static_cast<size_t>(chosen)].index;
    return SVX_OK;
}

int32_t sample_standard_path(
    SamplerScratch*   scratch,
    int32_t           eff_len,
    bool              ras_active,
    const int32_t*    ras_window_tokens,
    int32_t           ras_window_len,
    SvxSamplerConfig* cfg,
    int32_t*          out_local_idx) {
    const bool apply_temp_before_sort = !ras_active;
    if (apply_temp_before_sort) {
        const float temp = cfg->temperature;
        for (int32_t i = 0; i < eff_len; ++i) {
            scratch->scores[static_cast<size_t>(i)] /= temp;
        }
        const int32_t finite_rc = check_scores_finite(scratch->scores.data(), eff_len);
        if (finite_rc != SVX_OK) {
            return finite_rc;
        }
    }

    scratch->cands.resize(static_cast<size_t>(eff_len));
    for (int32_t i = 0; i < eff_len; ++i) {
        scratch->cands[static_cast<size_t>(i)] = ScoredIndex{
            static_cast<double>(scratch->scores[static_cast<size_t>(i)]),
            i,
        };
    }

    const int32_t k = select_and_sort_topk(scratch->cands, eff_len, cfg->top_k);
    int32_t finite_k = 0;
    while (finite_k < k && std::isfinite(scratch->cands[static_cast<size_t>(finite_k)].value)) {
        ++finite_k;
    }
    if (finite_k == 0) {
        return SVX_ERR_NAN;
    }

    scratch->probs.resize(static_cast<size_t>(finite_k));
    int32_t first_local = scratch->cands[0].index;

    if (cfg->do_sample != 0 && cfg->temperature > 0.0f) {
        int32_t rc = compute_softmax_from_sorted(scratch->cands.data(), finite_k, 1.0, scratch->probs.data());
        if (rc != SVX_OK) {
            return rc;
        }
        int32_t keep = apply_min_p_cutoff(scratch->probs.data(), finite_k, cfg->min_p);
        keep = apply_top_p_cutoff(scratch->probs.data(), keep, cfg->top_p);
        if (apply_temp_before_sort) {
            rc = normalize_probs_inplace(scratch->probs.data(), keep);
        } else {
            const double safe_temp = std::max<double>(static_cast<double>(cfg->temperature), 1e-5);
            rc = compute_softmax_from_sorted(scratch->cands.data(), keep, 1.0 / safe_temp, scratch->probs.data());
        }
        if (rc != SVX_OK) {
            return rc;
        }
        const double u01 = draw_primary_u01(cfg);
        const int32_t chosen = sample_categorical(scratch->probs.data(), keep, u01);
        first_local = scratch->cands[static_cast<size_t>(chosen)].index;
    }

    if (!ras_active) {
        *out_local_idx = first_local;
        return SVX_OK;
    }

    const int32_t first_global = cfg->slice_offset + first_local;
    if (!should_trigger_ras(first_global, ras_window_tokens, ras_window_len, cfg->ras_threshold)) {
        *out_local_idx = first_local;
        return SVX_OK;
    }

    /* RAS 触发：直接复用同一份已排好序的 top-k 候选，以 temperature=1.0 纯 softmax 回退重采样。 */
    const int32_t ras_rc = compute_softmax_from_sorted(scratch->cands.data(), finite_k, 1.0, scratch->probs.data());
    if (ras_rc != SVX_OK) {
        return ras_rc;
    }
    const double u_ras = next_u01_from_state(&cfg->rng_state);
    const int32_t chosen_ras = sample_categorical(scratch->probs.data(), finite_k, u_ras);
    *out_local_idx = scratch->cands[static_cast<size_t>(chosen_ras)].index;
    return SVX_OK;
}

} /* namespace */

SamplerScratch* create_sampler_scratch(int32_t max_vocab) {
    if (max_vocab <= 0) {
        return nullptr;
    }
    try {
        auto* scratch = new SamplerScratch();
        const size_t cap = static_cast<size_t>(max_vocab);
        scratch->scores.reserve(cap);
        scratch->dedup_history.reserve(cap);
        scratch->cands.reserve(cap);
        scratch->probs.reserve(cap);
        return scratch;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

void destroy_sampler_scratch(SamplerScratch* scratch) {
    delete scratch;
}

int32_t sample_logits_with_scratch(
    const float*      logits,
    int32_t           vocab_size,
    const float*      cfg_uncond_logits,
    const int32_t*    history_tokens,
    int32_t           history_len,
    const int32_t*    suppressed_tokens,
    int32_t           n_suppressed,
    const int32_t*    ras_window_tokens,
    int32_t           ras_window_len,
    SvxSamplerConfig* cfg,
    int32_t*          out_token,
    SamplerScratch*   scratch) {
    int32_t eff_len = 0;
    const int32_t valid_rc = validate_args(
        logits,
        vocab_size,
        history_tokens,
        history_len,
        suppressed_tokens,
        n_suppressed,
        ras_window_tokens,
        ras_window_len,
        cfg,
        out_token,
        &eff_len);
    if (valid_rc != SVX_OK) {
        return valid_rc;
    }

    try {
        scratch->scores.resize(static_cast<size_t>(eff_len));
        build_guided_scores(
            logits,
            cfg_uncond_logits,
            cfg->slice_offset,
            eff_len,
            cfg->cfg_scale,
            scratch->scores.data());

        apply_penalties_and_masks(
            scratch->scores.data(),
            cfg->slice_offset,
            eff_len,
            history_tokens,
            history_len,
            cfg->repeat_penalty,
            suppressed_tokens,
            n_suppressed,
            scratch->dedup_history);

        const int32_t finite_rc = check_scores_finite(scratch->scores.data(), eff_len);
        if (finite_rc != SVX_OK) {
            return finite_rc;
        }

        const bool ras_active = (cfg->ras_enabled != 0 && ras_window_tokens != nullptr && ras_window_len > 0);
        if ((cfg->do_sample == 0 || cfg->temperature <= 0.0f) && !ras_active) {
            *out_token = cfg->slice_offset + greedy_argmax(scratch->scores.data(), eff_len);
            return SVX_OK;
        }

        int32_t local_idx = 0;
        if (cfg->cfg_depth_order != 0 && cfg->do_sample != 0 && cfg->temperature > 0.0f) {
            const int32_t rc = sample_cfg_depth_order_path(scratch, eff_len, cfg, &local_idx);
            if (rc != SVX_OK) {
                return rc;
            }
            const int32_t global_choice = cfg->slice_offset + local_idx;
            if (!ras_active || !should_trigger_ras(global_choice, ras_window_tokens, ras_window_len, cfg->ras_threshold)) {
                *out_token = global_choice;
                return SVX_OK;
            }
            /* cfg_depth_order 命中 RAS 时从保留的原始 top-k 概率表重填并重抽，避免二次扫描。 */
            const int32_t k = static_cast<int32_t>(scratch->probs.size());
            for (int32_t i = 0; i < k; ++i) {
                scratch->probs[static_cast<size_t>(i)] = scratch->cands[static_cast<size_t>(i)].value;
            }
            const int32_t renorm_rc = normalize_probs_inplace(scratch->probs.data(), k);
            if (renorm_rc != SVX_OK) {
                return renorm_rc;
            }
            const double u_ras = next_u01_from_state(&cfg->rng_state);
            const int32_t chosen_ras = sample_categorical(scratch->probs.data(), k, u_ras);
            *out_token = cfg->slice_offset + scratch->cands[static_cast<size_t>(chosen_ras)].index;
            return SVX_OK;
        }

        const int32_t rc = sample_standard_path(
            scratch,
            eff_len,
            ras_active,
            ras_window_tokens,
            ras_window_len,
            cfg,
            &local_idx);
        if (rc != SVX_OK) {
            return rc;
        }
        *out_token = cfg->slice_offset + local_idx;
        return SVX_OK;
    } catch (const std::bad_alloc&) {
        return SVX_ERR_OOM;
    }
}

} /* namespace svx::detail */

extern "C" {

SVX_API int32_t svx_sample_logits_f32(
    const float*      logits,
    int32_t           vocab_size,
    const float*      cfg_uncond_logits,
    const int32_t*    history_tokens,
    int32_t           history_len,
    const int32_t*    suppressed_tokens,
    int32_t           n_suppressed,
    const int32_t*    ras_window_tokens,
    int32_t           ras_window_len,
    SvxSamplerConfig* cfg,
    int32_t*          out_token) {
    svx::detail::SamplerScratch scratch;
    return svx::detail::sample_logits_with_scratch(
        logits,
        vocab_size,
        cfg_uncond_logits,
        history_tokens,
        history_len,
        suppressed_tokens,
        n_suppressed,
        ras_window_tokens,
        ras_window_len,
        cfg,
        out_token,
        &scratch);
}

} /* extern "C" */
