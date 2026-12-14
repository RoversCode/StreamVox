/*
 * depth_loop.cpp — 整帧深度码本紧循环执行器（单次 C 调用完成 KV 重置、预填充、多步解码与累加）
 *
 * 设计目标：
 * 1. 消除 Python 侧每帧 15–17 轮 ctypes 跨界调用与临时数组分配；
 * 2. 预分配并复用 SvxDepthWorkspace 内的 llama_batch 与中间缓冲，稳态运行零 malloc/free；
 * 3. 统一覆盖 Qwen3 / S2-Pro / Breeze / MOSS-TTS-Nano：支持 llama 切片 / FP32 拆头 /
 *    Q8_0 拆头、CFG 双分支、嵌入/token 双步进输入、第 0 步 EOS 早停与原地嵌入累加。
 */

#include "streamvox_core.h"

#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

namespace svx::detail {

struct SamplerScratch;

/* 来自 abi_loader.cpp / sampler.cpp / gemv_ops.cpp 的内部协作声明。 */
bool get_llama_vtable(SvxLlamaVtable* out_vtable);
SamplerScratch* create_sampler_scratch(int32_t max_vocab);
void destroy_sampler_scratch(SamplerScratch* scratch);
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
    SamplerScratch*   scratch);
void add_f32_inplace(float* dst, const float* src, int32_t dim);

} /* namespace svx::detail */

struct SvxDepthWorkspace {
    int32_t                      max_tokens = 0;
    int32_t                      hidden_dim = 0;
    int32_t                      max_vocab = 0;
    SvxLlamaBatch                embd_batch{};
    SvxLlamaBatch                token_batch{};
    bool                         has_embd_batch = false;
    bool                         has_token_batch = false;
    SvxLlamaBatchInitFn          owner_init_fn = nullptr;
    SvxLlamaBatchFreeFn          owner_free_fn = nullptr;
    std::vector<float>           logits_buf;
    std::vector<float>           hidden_buf;
    svx::detail::SamplerScratch* sampler_scratch = nullptr;
};

namespace {

constexpr int32_t kMaxBranches = 2;

void release_workspace_batches(SvxDepthWorkspace* ws) {
    if (ws == nullptr || ws->owner_free_fn == nullptr) {
        return;
    }
    if (ws->has_embd_batch) {
        ws->owner_free_fn(ws->embd_batch);
        ws->embd_batch = SvxLlamaBatch{};
        ws->has_embd_batch = false;
    }
    if (ws->has_token_batch) {
        ws->owner_free_fn(ws->token_batch);
        ws->token_batch = SvxLlamaBatch{};
        ws->has_token_batch = false;
    }
    ws->owner_init_fn = nullptr;
    ws->owner_free_fn = nullptr;
}

bool batch_metadata_valid(const SvxLlamaBatch& batch, int32_t capacity) {
    if (batch.pos == nullptr || batch.n_seq_id == nullptr ||
        batch.seq_id == nullptr || batch.logits == nullptr) {
        return false;
    }
    for (int32_t i = 0; i < capacity; ++i) {
        if (batch.seq_id[i] == nullptr) {
            return false;
        }
    }
    return true;
}

int32_t ensure_workspace_batches(
    SvxDepthWorkspace*    ws,
    const SvxLlamaVtable& vtable,
    bool                  need_token_batch) {
    /* 若工作区创建前尚未绑定或测试切换了模拟函数表，先回收旧批再按当前函数表一次性预分配。 */
    if (ws->owner_init_fn != nullptr && ws->owner_init_fn != vtable.llama_batch_init) {
        release_workspace_batches(ws);
    }

    if (!ws->has_embd_batch) {
        SvxLlamaBatch eb = vtable.llama_batch_init(ws->max_tokens, ws->hidden_dim, 1);
        if (eb.embd == nullptr || !batch_metadata_valid(eb, ws->max_tokens)) {
            vtable.llama_batch_free(eb);
            return SVX_ERR_OOM;
        }
        ws->embd_batch = eb;
        ws->has_embd_batch = true;
        ws->owner_init_fn = vtable.llama_batch_init;
        ws->owner_free_fn = vtable.llama_batch_free;
    }

    if (need_token_batch && !ws->has_token_batch) {
        SvxLlamaBatch tb = vtable.llama_batch_init(ws->max_tokens, 0, 1);
        if (tb.token == nullptr || !batch_metadata_valid(tb, ws->max_tokens)) {
            vtable.llama_batch_free(tb);
            return SVX_ERR_OOM;
        }
        ws->token_batch = tb;
        ws->has_token_batch = true;
        ws->owner_init_fn = vtable.llama_batch_init;
        ws->owner_free_fn = vtable.llama_batch_free;
    }
    return SVX_OK;
}

int32_t validate_head_mode_config(
    const SvxDepthFrameConfig* cfg,
    const SvxDepthFrameIO*     io) {
    if (cfg->head_mode == SVX_HEAD_MODE_LLAMA_SLICE) {
        if (cfg->full_vocab_size < cfg->head_vocab_size) {
            return SVX_ERR_INVALID_ARG;
        }
        if (io->head_vocab_offsets == nullptr) {
            return SVX_OK;
        }
        for (int32_t s = 0; s < cfg->n_steps; ++s) {
            const int64_t off = io->head_vocab_offsets[s];
            if (off < 0 || off + cfg->head_vocab_size > cfg->full_vocab_size) {
                return SVX_ERR_INVALID_ARG;
            }
        }
        return SVX_OK;
    }
    if (cfg->head_mode == SVX_HEAD_MODE_F32_SPLIT) {
        return (io->split_heads_ptr != nullptr && cfg->head_stride_bytes >= 0) ? SVX_OK : SVX_ERR_INVALID_ARG;
    }
    if (cfg->head_mode == SVX_HEAD_MODE_Q8_0_SPLIT) {
        const bool ok = (io->split_heads_ptr != nullptr) && (cfg->head_stride_bytes >= 0) && ((cfg->hidden_dim % 32) == 0);
        return ok ? SVX_OK : SVX_ERR_INVALID_ARG;
    }
    return SVX_ERR_UNSUPPORTED;
}

int32_t validate_frame_request(
    const SvxDepthWorkspace*   ws,
    const SvxDepthFrameConfig* cfg,
    const SvxSamplerConfig*    step_cfgs,
    const SvxDepthFrameIO*     io) {
    if (ws == nullptr || cfg == nullptr || step_cfgs == nullptr || io == nullptr) {
        return SVX_ERR_INVALID_ARG;
    }
    if (io->llama_ctx == nullptr || io->prefill_embd == nullptr || io->out_codes == nullptr) {
        return SVX_ERR_INVALID_ARG;
    }
    if (io->n_suppressed_tokens < 0 || (io->n_suppressed_tokens > 0 && io->suppressed_tokens == nullptr)) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->n_steps <= 0 || cfg->n_prefill_tokens <= 0) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->n_branches < 1 || cfg->n_branches > kMaxBranches) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->hidden_dim <= 0 || cfg->hidden_dim > ws->hidden_dim) {
        return SVX_ERR_INVALID_ARG;
    }
    if (cfg->head_vocab_size <= 0 || cfg->head_vocab_size > ws->max_vocab) {
        return SVX_ERR_INVALID_ARG;
    }

    const int64_t prefill_total = static_cast<int64_t>(cfg->n_branches) * static_cast<int64_t>(cfg->n_prefill_tokens);
    if (prefill_total > ws->max_tokens) {
        return SVX_ERR_INVALID_ARG;
    }

    const int32_t head_rc = validate_head_mode_config(cfg, io);
    if (head_rc != SVX_OK) {
        return head_rc;
    }

    if (cfg->step_input_mode == SVX_STEP_INPUT_EMBED) {
        if (cfg->n_steps > 1 && (io->embed_tables_f32 == nullptr || cfg->embed_stride_elems < 0 || cfg->embed_table_vocab <= 0)) {
            return SVX_ERR_INVALID_ARG;
        }
    } else if (cfg->step_input_mode == SVX_STEP_INPUT_TOKEN) {
        if (cfg->token_id_stride < 0) {
            return SVX_ERR_INVALID_ARG;
        }
    } else {
        return SVX_ERR_UNSUPPORTED;
    }

    if (cfg->accumulate_embed != 0) {
        if (io->out_accum_embed_f32 == nullptr || io->embed_tables_f32 == nullptr ||
            cfg->embed_stride_elems < 0 || cfg->embed_table_vocab <= 0) {
            return SVX_ERR_INVALID_ARG;
        }
    }
    return SVX_OK;
}

int32_t decode_prefill_batch(
    SvxDepthWorkspace*         ws,
    const SvxLlamaVtable&      vtable,
    const SvxDepthFrameConfig* cfg,
    const SvxDepthFrameIO*     io) {
    const int32_t n_branches = cfg->n_branches;
    const int32_t n_prefill = cfg->n_prefill_tokens;
    const int32_t total = n_branches * n_prefill;
    const size_t copy_bytes = static_cast<size_t>(total) * static_cast<size_t>(cfg->hidden_dim) * sizeof(float);

    SvxLlamaBatch& batch = ws->embd_batch;
    batch.n_tokens = total;
    std::memcpy(batch.embd, io->prefill_embd, copy_bytes);

    /* 外置拆头（vocab_size=1 隐态模式）全置 logits=1 以契合 b8683 稳态图；内置头仅末位输出。 */
    const bool steady_emb_mode = (cfg->head_mode != SVX_HEAD_MODE_LLAMA_SLICE);
    for (int32_t b = 0; b < n_branches; ++b) {
        for (int32_t p = 0; p < n_prefill; ++p) {
            const int32_t idx = b * n_prefill + p;
            batch.pos[idx] = p;
            batch.n_seq_id[idx] = 1;
            batch.seq_id[idx][0] = b;
            batch.logits[idx] = (steady_emb_mode || p == n_prefill - 1) ? 1 : 0;
        }
    }
    return (vtable.llama_decode(io->llama_ctx, batch) == 0) ? SVX_OK : SVX_ERR_DECODE_FAILED;
}

int32_t decode_single_step_embed(
    SvxDepthWorkspace*    ws,
    const SvxLlamaVtable& vtable,
    void*                 llama_ctx,
    const float*          step_emb,
    int32_t               n_branches,
    int32_t               hidden_dim,
    int32_t               pos) {
    SvxLlamaBatch& batch = ws->embd_batch;
    batch.n_tokens = n_branches;
    const size_t row_bytes = static_cast<size_t>(hidden_dim) * sizeof(float);
    for (int32_t b = 0; b < n_branches; ++b) {
        std::memcpy(batch.embd + static_cast<size_t>(b) * static_cast<size_t>(hidden_dim), step_emb, row_bytes);
        batch.pos[b] = pos;
        batch.n_seq_id[b] = 1;
        batch.seq_id[b][0] = b;
        batch.logits[b] = 1;
    }
    return (vtable.llama_decode(llama_ctx, batch) == 0) ? SVX_OK : SVX_ERR_DECODE_FAILED;
}

int32_t decode_single_step_token(
    SvxDepthWorkspace*    ws,
    const SvxLlamaVtable& vtable,
    void*                 llama_ctx,
    int32_t               token_id,
    int32_t               n_branches,
    int32_t               pos) {
    SvxLlamaBatch& batch = ws->token_batch;
    batch.n_tokens = n_branches;
    for (int32_t b = 0; b < n_branches; ++b) {
        batch.token[b] = token_id;
        batch.pos[b] = pos;
        batch.n_seq_id[b] = 1;
        batch.seq_id[b][0] = b;
        batch.logits[b] = 1;
    }
    return (vtable.llama_decode(llama_ctx, batch) == 0) ? SVX_OK : SVX_ERR_DECODE_FAILED;
}

int32_t extract_llama_slice_logits(
    const SvxLlamaVtable&      vtable,
    const SvxDepthFrameConfig* cfg,
    const SvxDepthFrameIO*     io,
    int32_t                    step,
    const int32_t*             branch_batch_indices,
    const float**              out_pos_logits,
    const float**              out_neg_logits) {
    const int32_t offset = (io->head_vocab_offsets != nullptr) ? io->head_vocab_offsets[step] : 0;
    const float* p0 = vtable.llama_get_logits_ith(io->llama_ctx, branch_batch_indices[0]);
    if (p0 == nullptr) {
        return SVX_ERR_DECODE_FAILED;
    }
    *out_pos_logits = p0 + offset;
    if (cfg->n_branches < 2) {
        *out_neg_logits = nullptr;
        return SVX_OK;
    }
    const float* p1 = vtable.llama_get_logits_ith(io->llama_ctx, branch_batch_indices[1]);
    if (p1 == nullptr) {
        return SVX_ERR_DECODE_FAILED;
    }
    *out_neg_logits = p1 + offset;
    return SVX_OK;
}

int32_t extract_step_logits(
    SvxDepthWorkspace*         ws,
    const SvxLlamaVtable&      vtable,
    const SvxDepthFrameConfig* cfg,
    const SvxDepthFrameIO*     io,
    int32_t                    step,
    const int32_t*             branch_batch_indices,
    const float**              out_pos_logits,
    const float**              out_neg_logits) {
    if (cfg->head_mode == SVX_HEAD_MODE_LLAMA_SLICE) {
        return extract_llama_slice_logits(vtable, cfg, io, step, branch_batch_indices, out_pos_logits, out_neg_logits);
    }

    const int32_t n_branches = cfg->n_branches;
    const int32_t head_vocab = cfg->head_vocab_size;

    const size_t dim_bytes = static_cast<size_t>(cfg->hidden_dim) * sizeof(float);
    for (int32_t b = 0; b < n_branches; ++b) {
        const float* h = vtable.llama_get_embeddings_ith(io->llama_ctx, branch_batch_indices[b]);
        if (h == nullptr) {
            return SVX_ERR_DECODE_FAILED;
        }
        std::memcpy(
            ws->hidden_buf.data() + static_cast<size_t>(b) * static_cast<size_t>(cfg->hidden_dim),
            h,
            dim_bytes);
    }

    const auto* head_ptr = static_cast<const uint8_t*>(io->split_heads_ptr) +
                           static_cast<size_t>(step) * static_cast<size_t>(cfg->head_stride_bytes);
    const float* bias_ptr = (io->split_head_biases != nullptr)
        ? (io->split_head_biases + static_cast<size_t>(step) * static_cast<size_t>(head_vocab))
        : nullptr;

    int32_t rc = SVX_OK;
    if (cfg->head_mode == SVX_HEAD_MODE_F32_SPLIT) {
        rc = svx_linear_f32(
            ws->hidden_buf.data(),
            reinterpret_cast<const float*>(head_ptr),
            bias_ptr,
            ws->logits_buf.data(),
            n_branches,
            cfg->hidden_dim,
            head_vocab);
    } else {
        rc = svx_dequant_q8_0_gemv(
            ws->hidden_buf.data(),
            head_ptr,
            bias_ptr,
            ws->logits_buf.data(),
            n_branches,
            cfg->hidden_dim,
            head_vocab);
    }
    if (rc != SVX_OK) {
        return rc;
    }

    *out_pos_logits = ws->logits_buf.data();
    *out_neg_logits = (n_branches == 2) ? (ws->logits_buf.data() + head_vocab) : nullptr;
    return SVX_OK;
}

const float* lookup_step_embedding(
    const SvxDepthFrameConfig* cfg,
    const SvxDepthFrameIO*     io,
    int32_t                    step,
    int32_t                    code) {
    if (code < 0 || code >= cfg->embed_table_vocab) {
        return nullptr;
    }
    const size_t elem_offset =
        static_cast<size_t>(step) * static_cast<size_t>(cfg->embed_stride_elems) +
        static_cast<size_t>(code) * static_cast<size_t>(cfg->hidden_dim);
    return io->embed_tables_f32 + elem_offset;
}

void init_accum_buffer(const SvxDepthFrameConfig* cfg, const SvxDepthFrameIO* io) {
    if (cfg->accumulate_embed == 0) {
        return;
    }
    const size_t bytes = static_cast<size_t>(cfg->hidden_dim) * sizeof(float);
    if (io->base_accum_embed_f32 == nullptr) {
        std::memset(io->out_accum_embed_f32, 0, bytes);
    } else if (io->base_accum_embed_f32 != io->out_accum_embed_f32) {
        std::memcpy(io->out_accum_embed_f32, io->base_accum_embed_f32, bytes);
    }
}

} /* namespace */

extern "C" {

SVX_API SvxDepthWorkspace* svx_depth_workspace_create(
    int32_t max_tokens,
    int32_t hidden_dim,
    int32_t max_vocab) {
    if (max_tokens <= 0 || hidden_dim <= 0 || max_vocab <= 0) {
        return nullptr;
    }
    try {
        auto* ws = new SvxDepthWorkspace();
        ws->max_tokens = max_tokens;
        ws->hidden_dim = hidden_dim;
        ws->max_vocab = max_vocab;
        ws->logits_buf.resize(static_cast<size_t>(kMaxBranches) * static_cast<size_t>(max_vocab));
        ws->hidden_buf.resize(static_cast<size_t>(kMaxBranches) * static_cast<size_t>(hidden_dim));
        ws->sampler_scratch = svx::detail::create_sampler_scratch(max_vocab);
        if (ws->sampler_scratch == nullptr) {
            delete ws;
            return nullptr;
        }

        /* 若 llama 已绑定则立即预分配复用批次，令第 0 帧即可零分配运行。 */
        SvxLlamaVtable vtable{};
        if (svx::detail::get_llama_vtable(&vtable)) {
            if (ensure_workspace_batches(ws, vtable, /*need_token_batch=*/true) != SVX_OK) {
                svx_depth_workspace_destroy(ws);
                return nullptr;
            }
        }
        return ws;
    } catch (const std::bad_alloc&) {
        return nullptr;
    }
}

SVX_API void svx_depth_workspace_destroy(SvxDepthWorkspace* ws) {
    if (ws == nullptr) {
        return;
    }
    release_workspace_batches(ws);
    svx::detail::destroy_sampler_scratch(ws->sampler_scratch);
    ws->sampler_scratch = nullptr;
    delete ws;
}

SVX_API int32_t svx_depth_decode_frame(
    SvxDepthWorkspace*         ws,
    const SvxDepthFrameConfig* frame_cfg,
    const SvxSamplerConfig*    step_sampler_cfgs,
    const SvxDepthFrameIO*     io) {
    const int32_t valid_rc = validate_frame_request(ws, frame_cfg, step_sampler_cfgs, io);
    if (valid_rc != SVX_OK) {
        return valid_rc;
    }

    SvxLlamaVtable vtable{};
    if (!svx::detail::get_llama_vtable(&vtable)) {
        return SVX_ERR_NOT_BOUND;
    }

    const bool need_token_batch = (frame_cfg->step_input_mode == SVX_STEP_INPUT_TOKEN && frame_cfg->n_steps > 1);
    const int32_t batch_rc = ensure_workspace_batches(ws, vtable, need_token_batch);
    if (batch_rc != SVX_OK) {
        return batch_rc;
    }

    if (io->out_steps_executed != nullptr) {
        *io->out_steps_executed = 0;
    }

    void* memory = vtable.llama_get_memory(io->llama_ctx);
    if (memory == nullptr) {
        return SVX_ERR_DECODE_FAILED;
    }
    vtable.llama_memory_clear(memory, frame_cfg->clear_kv_data != 0);

    int32_t rc = decode_prefill_batch(ws, vtable, frame_cfg, io);
    if (rc != SVX_OK) {
        return rc;
    }

    int32_t prefill_indices[kMaxBranches] = {
        frame_cfg->n_prefill_tokens - 1,
        2 * frame_cfg->n_prefill_tokens - 1,
    };
    const int32_t step_indices[kMaxBranches] = {0, 1};

    int32_t prev_code = 0;
    const float* prev_emb = nullptr;

    for (int32_t step = 0; step < frame_cfg->n_steps; ++step) {
        if (step > 0) {
            const int32_t pos = frame_cfg->n_prefill_tokens + step - 1;
            if (frame_cfg->step_input_mode == SVX_STEP_INPUT_EMBED) {
                rc = decode_single_step_embed(
                    ws,
                    vtable,
                    io->llama_ctx,
                    prev_emb,
                    frame_cfg->n_branches,
                    frame_cfg->hidden_dim,
                    pos);
            } else {
                const int32_t token_id = prev_code + step * frame_cfg->token_id_stride;
                rc = decode_single_step_token(ws, vtable, io->llama_ctx, token_id, frame_cfg->n_branches, pos);
            }
            if (rc != SVX_OK) {
                return rc;
            }
        }

        const float* pos_logits = nullptr;
        const float* neg_logits = nullptr;
        rc = extract_step_logits(
            ws,
            vtable,
            frame_cfg,
            io,
            step,
            (step == 0) ? prefill_indices : step_indices,
            &pos_logits,
            &neg_logits);
        if (rc != SVX_OK) {
            return rc;
        }

        SvxSamplerConfig local_sampler_cfg = step_sampler_cfgs[step];
        int32_t sampled_code = 0;
        rc = svx::detail::sample_logits_with_scratch(
            pos_logits,
            frame_cfg->head_vocab_size,
            neg_logits,
            nullptr,
            0,
            io->suppressed_tokens,
            io->n_suppressed_tokens,
            nullptr,
            0,
            &local_sampler_cfg,
            &sampled_code,
            ws->sampler_scratch);
        if (rc != SVX_OK) {
            return rc;
        }

        io->out_codes[step] = sampled_code;
        if (io->out_steps_executed != nullptr) {
            *io->out_steps_executed = step + 1;
        }

        /* MOSS-TTS-Nano 等第 0 步控制位命中 EOS 时立即早停，跳过累加与后续码本步。 */
        if (step == 0 && frame_cfg->eos_step0_token_id >= 0 && sampled_code == frame_cfg->eos_step0_token_id) {
            return SVX_OK;
        }
        if (step == 0) {
            init_accum_buffer(frame_cfg, io);
        }

        const bool need_emb =
            (frame_cfg->accumulate_embed != 0) ||
            (step + 1 < frame_cfg->n_steps && frame_cfg->step_input_mode == SVX_STEP_INPUT_EMBED);
        if (need_emb) {
            const float* step_emb = lookup_step_embedding(frame_cfg, io, step, sampled_code);
            if (step_emb == nullptr) {
                return SVX_ERR_INVALID_ARG;
            }
            if (frame_cfg->accumulate_embed != 0) {
                svx::detail::add_f32_inplace(io->out_accum_embed_f32, step_emb, frame_cfg->hidden_dim);
            }
            prev_emb = step_emb;
        }
        prev_code = sampled_code;
    }

    return SVX_OK;
}

} /* extern "C" */
