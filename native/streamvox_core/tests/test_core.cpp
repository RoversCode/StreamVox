/*
 * test_core.cpp — streamvox_core 纯 C-ABI 全面单测套件（零外部测试框架依赖）
 *
 * 覆盖范围：
 * 1. ABI v1 结构体 sizeof 与逐字段 offsetof 冻结布局门禁（72 / 64 / 96 / 56 字节）；
 * 2. 动态绑定未绑定保护、vtable 注入与错误校验；
 * 3. 统一采样器（NaN/+Inf/全屏蔽、贪心与 top-k 同分小索引、切片、去重重复惩罚、
 *    CFG 引导、cfg_depth_order、min_p/top_p、splitmix64 推进、RAS 零重排回退）；
 * 4. FP32 线性投影、GGML Q8_0 34 字节块零展开直算 GEMV 与多表 gather_sum；
 * 5. 整帧深度解码循环（F32 拆头+累加、Q8_0 拆头+CFG、llama 切片+token 步进、
 *    MOSS 第 0 步 EOS 早停、跨帧零重复 batch 分配、错误码透传）。
 */

#include "streamvox_core.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

/* ======================== 1. 编译期 ABI 冻结门禁 ======================== */

static_assert(SVX_ABI_VERSION == 1u, "SVX_ABI_VERSION 必须为 1");

static_assert(sizeof(SvxSamplerConfig) == 72, "SvxSamplerConfig 必须为 72 字节");
static_assert(offsetof(SvxSamplerConfig, temperature) == 0, "temperature offset");
static_assert(offsetof(SvxSamplerConfig, top_p) == 4, "top_p offset");
static_assert(offsetof(SvxSamplerConfig, min_p) == 8, "min_p offset");
static_assert(offsetof(SvxSamplerConfig, repeat_penalty) == 12, "repeat_penalty offset");
static_assert(offsetof(SvxSamplerConfig, cfg_scale) == 16, "cfg_scale offset");
static_assert(offsetof(SvxSamplerConfig, ras_threshold) == 20, "ras_threshold offset");
static_assert(offsetof(SvxSamplerConfig, top_k) == 24, "top_k offset");
static_assert(offsetof(SvxSamplerConfig, do_sample) == 28, "do_sample offset");
static_assert(offsetof(SvxSamplerConfig, cfg_depth_order) == 32, "cfg_depth_order offset");
static_assert(offsetof(SvxSamplerConfig, ras_enabled) == 36, "ras_enabled offset");
static_assert(offsetof(SvxSamplerConfig, slice_offset) == 40, "slice_offset offset");
static_assert(offsetof(SvxSamplerConfig, slice_len) == 44, "slice_len offset");
static_assert(offsetof(SvxSamplerConfig, rng_state) == 48, "rng_state offset");
static_assert(offsetof(SvxSamplerConfig, external_u01) == 56, "external_u01 offset");
static_assert(offsetof(SvxSamplerConfig, use_external_u01) == 64, "use_external_u01 offset");
static_assert(offsetof(SvxSamplerConfig, _pad0) == 68, "_pad0 offset");

static_assert(sizeof(SvxDepthFrameConfig) == 64, "SvxDepthFrameConfig 必须为 64 字节");
static_assert(offsetof(SvxDepthFrameConfig, n_steps) == 0, "n_steps offset");
static_assert(offsetof(SvxDepthFrameConfig, n_prefill_tokens) == 4, "n_prefill_tokens offset");
static_assert(offsetof(SvxDepthFrameConfig, n_branches) == 8, "n_branches offset");
static_assert(offsetof(SvxDepthFrameConfig, hidden_dim) == 12, "hidden_dim offset");
static_assert(offsetof(SvxDepthFrameConfig, head_vocab_size) == 16, "head_vocab_size offset");
static_assert(offsetof(SvxDepthFrameConfig, full_vocab_size) == 20, "full_vocab_size offset");
static_assert(offsetof(SvxDepthFrameConfig, clear_kv_data) == 24, "clear_kv_data offset");
static_assert(offsetof(SvxDepthFrameConfig, head_mode) == 28, "head_mode offset");
static_assert(offsetof(SvxDepthFrameConfig, step_input_mode) == 32, "step_input_mode offset");
static_assert(offsetof(SvxDepthFrameConfig, token_id_stride) == 36, "token_id_stride offset");
static_assert(offsetof(SvxDepthFrameConfig, accumulate_embed) == 40, "accumulate_embed offset");
static_assert(offsetof(SvxDepthFrameConfig, eos_step0_token_id) == 44, "eos_step0_token_id offset");
static_assert(offsetof(SvxDepthFrameConfig, head_stride_bytes) == 48, "head_stride_bytes offset");
static_assert(offsetof(SvxDepthFrameConfig, embed_stride_elems) == 52, "embed_stride_elems offset");
static_assert(offsetof(SvxDepthFrameConfig, embed_table_vocab) == 56, "embed_table_vocab offset");
static_assert(offsetof(SvxDepthFrameConfig, _pad0) == 60, "_pad0 offset");

static_assert(sizeof(SvxDepthFrameIO) == 96, "SvxDepthFrameIO 必须为 96 字节");
static_assert(offsetof(SvxDepthFrameIO, llama_ctx) == 0, "llama_ctx offset");
static_assert(offsetof(SvxDepthFrameIO, prefill_embd) == 8, "prefill_embd offset");
static_assert(offsetof(SvxDepthFrameIO, split_heads_ptr) == 16, "split_heads_ptr offset");
static_assert(offsetof(SvxDepthFrameIO, split_head_biases) == 24, "split_head_biases offset");
static_assert(offsetof(SvxDepthFrameIO, embed_tables_f32) == 32, "embed_tables_f32 offset");
static_assert(offsetof(SvxDepthFrameIO, base_accum_embed_f32) == 40, "base_accum_embed_f32 offset");
static_assert(offsetof(SvxDepthFrameIO, head_vocab_offsets) == 48, "head_vocab_offsets offset");
static_assert(offsetof(SvxDepthFrameIO, suppressed_tokens) == 56, "suppressed_tokens offset");
static_assert(offsetof(SvxDepthFrameIO, n_suppressed_tokens) == 64, "n_suppressed_tokens offset");
static_assert(offsetof(SvxDepthFrameIO, _pad0) == 68, "_pad0 offset");
static_assert(offsetof(SvxDepthFrameIO, out_codes) == 72, "out_codes offset");
static_assert(offsetof(SvxDepthFrameIO, out_accum_embed_f32) == 80, "out_accum_embed_f32 offset");
static_assert(offsetof(SvxDepthFrameIO, out_steps_executed) == 88, "out_steps_executed offset");

static_assert(sizeof(SvxLlamaBatch) == 56, "SvxLlamaBatch 必须与 llama.cpp b8683 对齐（56 字节）");
static_assert(offsetof(SvxLlamaBatch, n_tokens) == 0, "batch.n_tokens offset");
static_assert(offsetof(SvxLlamaBatch, token) == 8, "batch.token offset");
static_assert(offsetof(SvxLlamaBatch, embd) == 16, "batch.embd offset");
static_assert(offsetof(SvxLlamaBatch, pos) == 24, "batch.pos offset");
static_assert(offsetof(SvxLlamaBatch, n_seq_id) == 32, "batch.n_seq_id offset");
static_assert(offsetof(SvxLlamaBatch, seq_id) == 40, "batch.seq_id offset");
static_assert(offsetof(SvxLlamaBatch, logits) == 48, "batch.logits offset");

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

SvxSamplerConfig make_default_sampler_cfg() {
    SvxSamplerConfig cfg{};
    cfg.temperature = 1.0f;
    cfg.top_p = 1.0f;
    cfg.min_p = 0.0f;
    cfg.repeat_penalty = 1.0f;
    cfg.cfg_scale = 1.0f;
    cfg.ras_threshold = 0.1f;
    cfg.top_k = 0;
    cfg.do_sample = 1;
    cfg.cfg_depth_order = 0;
    cfg.ras_enabled = 0;
    cfg.slice_offset = 0;
    cfg.slice_len = 0;
    cfg.rng_state = 12345ULL;
    cfg.external_u01 = 0.0;
    cfg.use_external_u01 = 0;
    cfg._pad0 = 0;
    return cfg;
}

/* 测试用 FP32 -> IEEE-754 FP16 编码辅助（覆盖正规、次正规与零）。 */
uint16_t f32_to_fp16(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -14) {
        if (exp < -24) {
            return sign;
        }
        const uint32_t full_mant = 0x00800000u | mant;
        const int32_t shift = (-14 - exp) + 13;
        return static_cast<uint16_t>(sign | (full_mant >> shift));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13));
}

/* 将 FP32 权重矩阵量化打包为 GGML Q8_0 原始 34 字节/块格式，并返回精确反量化后的参考矩阵。 */
void pack_q8_0_matrix(
    const std::vector<float>& src,
    int32_t                   rows,
    int32_t                   cols,
    std::vector<uint8_t>*     out_q8,
    std::vector<float>*       out_dequant_ref) {
    const int32_t n_blocks = cols / 32;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * 34u;
    out_q8->assign(static_cast<size_t>(rows) * row_bytes, 0u);
    out_dequant_ref->assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);

    for (int32_t r = 0; r < rows; ++r) {
        for (int32_t b = 0; b < n_blocks; ++b) {
            const float* src_blk = src.data() + static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 32;
            float amax = 0.0f;
            for (int32_t i = 0; i < 32; ++i) {
                const float av = std::fabs(src_blk[i]);
                if (av > amax) {
                    amax = av;
                }
            }
            const float d_raw = amax / 127.0f;
            const uint16_t d_fp16 = f32_to_fp16(d_raw);
            /* 还原量化块对应的精确 FP16 缩放值以构造逐位参考。 */
            const uint32_t s = static_cast<uint32_t>(d_fp16 & 0x8000u) << 16;
            const uint32_t e = static_cast<uint32_t>((d_fp16 >> 10) & 0x1Fu);
            uint32_t m = static_cast<uint32_t>(d_fp16 & 0x03FFu);
            uint32_t f32_bits = 0;
            if (e == 0u) {
                if (m == 0u) {
                    f32_bits = s;
                } else {
                    int32_t ee = 113;
                    while ((m & 0x0400u) == 0u) {
                        m <<= 1;
                        --ee;
                    }
                    m &= 0x03FFu;
                    f32_bits = s | (static_cast<uint32_t>(ee) << 23) | (m << 13);
                }
            } else {
                f32_bits = s | ((e + 112u) << 23) | (m << 13);
            }
            float d = 0.0f;
            std::memcpy(&d, &f32_bits, sizeof(d));
            const float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;

            uint8_t* dst_blk = out_q8->data() + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(b) * 34u;
            std::memcpy(dst_blk, &d_fp16, sizeof(d_fp16));
            for (int32_t i = 0; i < 32; ++i) {
                int32_t q = static_cast<int32_t>(std::lround(src_blk[i] * inv_d));
                if (q > 127) q = 127;
                if (q < -127) q = -127;
                dst_blk[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
                (*out_dequant_ref)[static_cast<size_t>(r) * cols + static_cast<size_t>(b) * 32 + i] =
                    d * static_cast<float>(static_cast<int8_t>(q));
            }
        }
    }
}

/* ======================== 2. 模拟 llama.cpp 后端 ======================== */

struct MockDecodeCall {
    int32_t              n_tokens = 0;
    bool                 is_embd = false;
    std::vector<int32_t> tokens;
    std::vector<float>   embd;
    std::vector<int32_t> pos;
    std::vector<int32_t> seq_id;
    std::vector<int8_t>  logits;
};

struct MockLlamaState {
    int32_t                     hidden_dim = 32;
    int32_t                     full_vocab = 64;
    int32_t                     batch_init_calls = 0;
    int32_t                     batch_free_calls = 0;
    int32_t                     memory_clear_calls = 0;
    bool                        last_clear_data = false;
    int32_t                     fail_on_decode_call = -1;
    bool                        emit_nan_logits = false;
    std::vector<MockDecodeCall> decode_calls;
    std::vector<float>          last_hidden;
    std::vector<float>          last_logits;
    /* 用于模拟 token/embed 到隐藏态与 logits 的确定性映射。 */
    int32_t                     step_counter = 0;
};

MockLlamaState* g_mock = nullptr;

SvxLlamaBatch mock_batch_init(int32_t n_tokens, int32_t embd, int32_t n_seq_max) {
    ++g_mock->batch_init_calls;
    SvxLlamaBatch b{};
    b.n_tokens = n_tokens;
    if (embd > 0) {
        b.token = nullptr;
        b.embd = new float[static_cast<size_t>(n_tokens) * static_cast<size_t>(embd)]();
    } else {
        b.token = new int32_t[static_cast<size_t>(n_tokens)]();
        b.embd = nullptr;
    }
    b.pos = new int32_t[static_cast<size_t>(n_tokens)]();
    b.n_seq_id = new int32_t[static_cast<size_t>(n_tokens)]();
    b.seq_id = new int32_t*[static_cast<size_t>(n_tokens)]();
    for (int32_t i = 0; i < n_tokens; ++i) {
        b.seq_id[i] = new int32_t[static_cast<size_t>(n_seq_max)]();
    }
    b.logits = new int8_t[static_cast<size_t>(n_tokens)]();
    return b;
}

void mock_batch_free(SvxLlamaBatch b) {
    ++g_mock->batch_free_calls;
    delete[] b.token;
    delete[] b.embd;
    delete[] b.pos;
    delete[] b.n_seq_id;
    if (b.seq_id != nullptr) {
        /* 使用分配上限遍历释放：在测试中直接用固定容量记录不依赖 n_tokens 修改。 */
        for (int32_t i = 0; i < 16; ++i) {
            /* 实际在测试中我们统一用 max_tokens=16 创建工作区。 */
            delete[] b.seq_id[i];
        }
        delete[] b.seq_id;
    }
    delete[] b.logits;
}

int32_t mock_decode(void* ctx, SvxLlamaBatch batch) {
    auto* st = static_cast<MockLlamaState*>(ctx);
    const int32_t call_idx = static_cast<int32_t>(st->decode_calls.size());
    if (st->fail_on_decode_call == call_idx) {
        return -1;
    }

    MockDecodeCall rec{};
    rec.n_tokens = batch.n_tokens;
    rec.is_embd = (batch.embd != nullptr);
    rec.pos.assign(batch.pos, batch.pos + batch.n_tokens);
    rec.logits.assign(batch.logits, batch.logits + batch.n_tokens);
    rec.seq_id.resize(static_cast<size_t>(batch.n_tokens));
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        rec.seq_id[static_cast<size_t>(i)] = batch.seq_id[i][0];
    }
    if (rec.is_embd) {
        rec.embd.assign(batch.embd, batch.embd + static_cast<size_t>(batch.n_tokens) * st->hidden_dim);
    } else {
        rec.tokens.assign(batch.token, batch.token + batch.n_tokens);
    }
    st->decode_calls.push_back(rec);

    /* 为本批每个 token 生成确定性隐态与全词表 logits。 */
    st->last_hidden.assign(static_cast<size_t>(batch.n_tokens) * st->hidden_dim, 0.0f);
    st->last_logits.assign(static_cast<size_t>(batch.n_tokens) * st->full_vocab, -2.0f);

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const int32_t seq = batch.seq_id[i][0];
        float* h = st->last_hidden.data() + static_cast<size_t>(i) * st->hidden_dim;
        if (rec.is_embd) {
            const float* in_e = batch.embd + static_cast<size_t>(i) * st->hidden_dim;
            for (int32_t d = 0; d < st->hidden_dim; ++d) {
                h[d] = in_e[d] + 0.1f * static_cast<float>(st->step_counter + 1) - 0.05f * static_cast<float>(seq);
            }
        } else {
            const int32_t tok = batch.token[i];
            for (int32_t d = 0; d < st->hidden_dim; ++d) {
                h[d] = static_cast<float>((tok + d) % 7) * 0.25f;
            }
        }

        float* lg = st->last_logits.data() + static_cast<size_t>(i) * st->full_vocab;
        if (st->emit_nan_logits) {
            lg[0] = std::numeric_limits<float>::quiet_NaN();
        } else {
            const int32_t target = (st->step_counter * 3 + 2 + seq) % st->full_vocab;
            lg[target] = 8.0f;
            /* 同时在各切片偏移上打标高分，方便验证 head_vocab_offsets。 */
            const int32_t slice_base = (st->step_counter * 16) % st->full_vocab;
            lg[(slice_base + st->step_counter + 1) % st->full_vocab] = 12.0f;
        }
    }
    ++st->step_counter;
    return 0;
}

float* mock_get_logits_ith(void* ctx, int32_t i) {
    auto* st = static_cast<MockLlamaState*>(ctx);
    return st->last_logits.data() + static_cast<size_t>(i) * st->full_vocab;
}

float* mock_get_embeddings_ith(void* ctx, int32_t i) {
    auto* st = static_cast<MockLlamaState*>(ctx);
    return st->last_hidden.data() + static_cast<size_t>(i) * st->hidden_dim;
}

void* mock_get_memory(const void* ctx) {
    return const_cast<void*>(ctx);
}

void mock_memory_clear(void* mem, bool data) {
    auto* st = static_cast<MockLlamaState*>(mem);
    ++st->memory_clear_calls;
    st->last_clear_data = data;
    st->step_counter = 0;
}

SvxLlamaVtable make_mock_vtable() {
    SvxLlamaVtable vt{};
    vt.struct_size = static_cast<uint32_t>(sizeof(SvxLlamaVtable));
    vt.llama_batch_init = &mock_batch_init;
    vt.llama_batch_free = &mock_batch_free;
    vt.llama_decode = &mock_decode;
    vt.llama_get_logits_ith = &mock_get_logits_ith;
    vt.llama_get_embeddings_ith = &mock_get_embeddings_ith;
    vt.llama_get_memory = &mock_get_memory;
    vt.llama_memory_clear = &mock_memory_clear;
    return vt;
}

/* ======================== 3. 分模块测试用例 ======================== */

void test_abi_and_loader() {
    CHECK(svx_abi_version() == SVX_ABI_VERSION);
    const char* info = svx_build_info();
    CHECK(info != nullptr && std::strstr(info, "abi=1") != nullptr);

    /* 未绑定状态下调用 depth_decode 必须返回 SVX_ERR_NOT_BOUND。 */
    CHECK(svx_bind_llama_vtable(nullptr) == SVX_OK);
    CHECK(svx_bind_llama(nullptr) == SVX_ERR_NOT_BOUND);
    CHECK(svx_bind_cublas(nullptr, nullptr) == SVX_ERR_NOT_BOUND);

    SvxLlamaVtable bad_size = make_mock_vtable();
    bad_size.struct_size = 8;
    CHECK(svx_bind_llama_vtable(&bad_size) == SVX_ERR_ABI_MISMATCH);

    SvxLlamaVtable bad_null = make_mock_vtable();
    bad_null.llama_decode = nullptr;
    CHECK(svx_bind_llama_vtable(&bad_null) == SVX_ERR_INVALID_ARG);

    SvxDepthWorkspace* ws = svx_depth_workspace_create(16, 32, 64);
    CHECK(ws != nullptr);
    SvxDepthFrameConfig fcfg{};
    fcfg.n_steps = 1;
    fcfg.n_prefill_tokens = 1;
    fcfg.n_branches = 1;
    fcfg.hidden_dim = 32;
    fcfg.head_vocab_size = 16;
    fcfg.full_vocab_size = 64;
    fcfg.head_mode = SVX_HEAD_MODE_LLAMA_SLICE;
    fcfg.eos_step0_token_id = -1;
    SvxSamplerConfig scfg = make_default_sampler_cfg();
    scfg.do_sample = 0;
    std::vector<float> prefill(32, 0.5f);
    int32_t out_code = -1;
    int dummy_ctx = 1;
    SvxDepthFrameIO io{};
    io.llama_ctx = &dummy_ctx;
    io.prefill_embd = prefill.data();
    io.out_codes = &out_code;
    CHECK(svx_depth_decode_frame(ws, &fcfg, &scfg, &io) == SVX_ERR_NOT_BOUND);
    svx_depth_workspace_destroy(ws);
    svx_depth_workspace_destroy(nullptr);
}

void test_sampler_precision_and_edge_cases() {
    int32_t out = -1;

    /* 1. 贪心同分取小索引（tie-breaking）。 */
    {
        const float logits[6] = {1.0f, 5.0f, 5.0f, 5.0f, 2.0f, 5.0f};
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.do_sample = 0;
        CHECK(svx_sample_logits_f32(logits, 6, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_OK);
        CHECK(out == 1);
    }

    /* 2. NaN / +Inf / 全屏蔽检测。 */
    {
        const float nan_logits[4] = {1.0f, 2.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f};
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.do_sample = 0;
        CHECK(svx_sample_logits_f32(nan_logits, 4, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_ERR_NAN);

        /* 切片避开 NaN 时必须成功且返回全局索引。 */
        cfg.slice_offset = 0;
        cfg.slice_len = 2;
        CHECK(svx_sample_logits_f32(nan_logits, 4, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_OK);
        CHECK(out == 1);

        const float pos_inf[3] = {0.0f, std::numeric_limits<float>::infinity(), 1.0f};
        cfg.slice_offset = 0;
        cfg.slice_len = 0;
        CHECK(svx_sample_logits_f32(pos_inf, 3, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_ERR_NAN);

        const float normal[2] = {1.0f, 2.0f};
        const int32_t all_suppressed[2] = {0, 1};
        CHECK(svx_sample_logits_f32(normal, 2, nullptr, nullptr, 0, all_suppressed, 2, nullptr, 0, &cfg, &out) == SVX_ERR_NAN);
    }

    /* 3. 切片 + 全局 history 去重重复惩罚 + 屏蔽。 */
    {
        /* 全局下标 10..13 对应局部 0..3。 */
        float logits[16] = {};
        logits[10] = 4.0f;  /* 在重复历史中出现 3 次，但只应除一次 2.0 -> 2.0 */
        logits[11] = 2.5f;  /* 被屏蔽 -> -inf */
        logits[12] = -1.0f; /* 负值乘 2.0 -> -2.0 */
        logits[13] = 1.9f;
        const int32_t hist[4] = {10, 10, 10, 12};
        const int32_t supp[1] = {11};
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.do_sample = 0;
        cfg.repeat_penalty = 2.0f;
        cfg.slice_offset = 10;
        cfg.slice_len = 4;
        CHECK(svx_sample_logits_f32(logits, 16, nullptr, hist, 4, supp, 1, nullptr, 0, &cfg, &out) == SVX_OK);
        /* 若误重复惩罚 3 次，logits[10] 会变成 0.5 < 1.9；正确去重后为 2.0 > 1.9，选全局 10。 */
        CHECK(out == 10);
    }

    /* 4. Top-k 阈值处并列分数严格按小索引保序。 */
    {
        const float logits[6] = {2.0f, 3.0f, 2.0f, 2.0f, 1.0f, 2.0f};
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.do_sample = 1;
        cfg.temperature = 1.0f;
        cfg.top_k = 3; /* 必须保留索引 1 (3.0)、0 (2.0)、2 (2.0) */
        cfg.use_external_u01 = 1;
        cfg.external_u01 = 0.999; /* 取 top-3 末尾项，必为索引 2 而非 3 或 5 */
        CHECK(svx_sample_logits_f32(logits, 6, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_OK);
        CHECK(out == 2);
    }

    /* 5. CFG 引导 + cfg_depth_order 精确概率截断。 */
    {
        const float pos[4] = {2.0f, 1.0f, 0.0f, -1.0f};
        const float neg[4] = {0.0f, 2.0f, 0.0f, -1.0f};
        /* scale=2.0 -> guided = neg + 2*(pos - neg) = [4.0, 0.0, 0.0, -1.0] */
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.do_sample = 1;
        cfg.temperature = 1.0f;
        cfg.cfg_scale = 2.0f;
        cfg.cfg_depth_order = 1;
        cfg.top_k = 2;  /* 保留索引 0 (4.0) 与索引 1 (0.0，比索引 2 小) */
        cfg.top_p = 1.0f;
        cfg.use_external_u01 = 1;
        cfg.external_u01 = 0.99; /* 选第 2 候选即索引 1 */
        CHECK(svx_sample_logits_f32(pos, 4, neg, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_OK);
        CHECK(out == 1);
    }

    /* 6. min_p 与 top_p 截断边界。 */
    {
        /* logits = [10, 10, 0, 0] -> probs 约 [0.5, 0.5, ~2e-5, ~2e-5] */
        const float logits[4] = {10.0f, 10.0f, 0.0f, 0.0f};
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.do_sample = 1;
        cfg.temperature = 1.0f;
        cfg.min_p = 0.2f; /* 仅保留 0 与 1 */
        cfg.use_external_u01 = 1;
        cfg.external_u01 = 0.999999;
        CHECK(svx_sample_logits_f32(logits, 4, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_OK);
        CHECK(out == 1);

        /* top_p = 0.4 -> cumulative[0] = 0.5 > 0.4，仅保留第 0 项。 */
        cfg.min_p = 0.0f;
        cfg.top_p = 0.4f;
        cfg.external_u01 = 0.999;
        CHECK(svx_sample_logits_f32(logits, 4, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg, &out) == SVX_OK);
        CHECK(out == 0);
    }

    /* 7. 内置 splitmix64 rng_state 确定性推进。 */
    {
        const float logits[8] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
        SvxSamplerConfig cfg1 = make_default_sampler_cfg();
        SvxSamplerConfig cfg2 = make_default_sampler_cfg();
        cfg1.rng_state = 20260101ULL;
        cfg2.rng_state = 20260101ULL;
        for (int i = 0; i < 16; ++i) {
            int32_t t1 = -1;
            int32_t t2 = -1;
            CHECK(svx_sample_logits_f32(logits, 8, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg1, &t1) == SVX_OK);
            CHECK(svx_sample_logits_f32(logits, 8, nullptr, nullptr, 0, nullptr, 0, nullptr, 0, &cfg2, &t2) == SVX_OK);
            CHECK(t1 == t2);
        }
        CHECK(cfg1.rng_state != 20260101ULL);
        CHECK(cfg1.rng_state == cfg2.rng_state);
    }

    /* 8. RAS 触发回退与未触发保持。 */
    {
        /* 主采样在低温 0.05 下必选索引 0；索引 0 与 1 原始分接近（2.0 vs 1.9），RAS 温度 1.0 会抽到其他候选。 */
        const float logits[4] = {2.0f, 1.9f, 1.8f, 1.7f};
        const int32_t ras_win[10] = {0, 2, 3, 2, 3, 2, 3, 2, 3, 2};
        SvxSamplerConfig cfg = make_default_sampler_cfg();
        cfg.temperature = 0.05f;
        cfg.top_k = 4;
        cfg.ras_enabled = 1;
        cfg.ras_threshold = 0.2f; /* 索引 0 占比 1/10 = 0.1 < 0.2 -> 不触发 */
        cfg.use_external_u01 = 1;
        cfg.external_u01 = 0.01;
        CHECK(svx_sample_logits_f32(logits, 4, nullptr, nullptr, 0, nullptr, 0, ras_win, 10, &cfg, &out) == SVX_OK);
        CHECK(out == 0);

        /* 调低阈值至 0.1 -> 触发 RAS，连续多次运行必出现非 0 token 且推进 rng_state。 */
        cfg.ras_threshold = 0.1f;
        cfg.rng_state = 99ULL;
        bool saw_non_zero = false;
        for (int iter = 0; iter < 16; ++iter) {
            CHECK(svx_sample_logits_f32(logits, 4, nullptr, nullptr, 0, nullptr, 0, ras_win, 10, &cfg, &out) == SVX_OK);
            if (out != 0) {
                saw_non_zero = true;
            }
        }
        CHECK(saw_non_zero);
        CHECK(cfg.rng_state != 99ULL);
    }
}

void test_gemv_and_gather_ops() {
    /* 1. svx_linear_f32（含非 8 对齐尾块与大维度对齐路径）。 */
    {
        const int32_t dims[][3] = {
            {1, 37, 19},
            {2, 1024, 131},
        };
        for (const auto& shape : dims) {
            const int32_t B = shape[0];
            const int32_t K = shape[1];
            const int32_t M = shape[2];
            std::vector<float> x(static_cast<size_t>(B) * K);
            std::vector<float> w(static_cast<size_t>(M) * K);
            std::vector<float> bias(static_cast<size_t>(M));
            std::vector<float> out(static_cast<size_t>(B) * M, 0.0f);

            for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.13f);
            for (size_t i = 0; i < w.size(); ++i) w[i] = std::cos(static_cast<float>(i) * 0.07f) * 0.5f;
            for (int32_t o = 0; o < M; ++o) bias[static_cast<size_t>(o)] = static_cast<float>(o) * 0.01f - 0.5f;

            CHECK(svx_linear_f32(x.data(), w.data(), bias.data(), out.data(), B, K, M) == SVX_OK);
            double max_err = 0.0;
            for (int32_t b = 0; b < B; ++b) {
                for (int32_t o = 0; o < M; ++o) {
                    double ref = bias[static_cast<size_t>(o)];
                    for (int32_t k = 0; k < K; ++k) {
                        ref += static_cast<double>(x[static_cast<size_t>(b) * K + k]) *
                               static_cast<double>(w[static_cast<size_t>(o) * K + k]);
                    }
                    const double err = std::fabs(ref - static_cast<double>(out[static_cast<size_t>(b) * M + o]));
                    if (err > max_err) max_err = err;
                }
            }
            CHECK(max_err < 1e-4);
        }
        CHECK(svx_linear_f32(nullptr, nullptr, nullptr, nullptr, 1, 8, 8) == SVX_ERR_INVALID_ARG);
    }

    /* 2. svx_dequant_q8_0_gemv（严格 34B/块，覆盖零块、次正规与大矩阵）。 */
    {
        const int32_t B = 2;
        const int32_t K = 128;
        const int32_t M = 35;
        std::vector<float> x(static_cast<size_t>(B) * K);
        std::vector<float> w_src(static_cast<size_t>(M) * K);
        std::vector<float> bias(static_cast<size_t>(M));
        for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(static_cast<float>(i) * 0.17f);
        for (size_t i = 0; i < w_src.size(); ++i) w_src[i] = std::cos(static_cast<float>(i) * 0.11f) * 1.3f;
        /* 将第 0 行第 0 块清零、第 1 行第 0 块设为次正规量级，覆盖 FP16 边界路径。 */
        for (int32_t k = 0; k < 32; ++k) {
            w_src[static_cast<size_t>(k)] = 0.0f;
            w_src[static_cast<size_t>(K + k)] = 1e-5f;
        }
        for (int32_t o = 0; o < M; ++o) bias[static_cast<size_t>(o)] = -0.25f + 0.03f * static_cast<float>(o);

        std::vector<uint8_t> q8_bytes;
        std::vector<float> w_ref;
        pack_q8_0_matrix(w_src, M, K, &q8_bytes, &w_ref);

        std::vector<float> out(static_cast<size_t>(B) * M, 0.0f);
        CHECK(svx_dequant_q8_0_gemv(x.data(), q8_bytes.data(), bias.data(), out.data(), B, K, M) == SVX_OK);

        double max_err = 0.0;
        for (int32_t b = 0; b < B; ++b) {
            for (int32_t o = 0; o < M; ++o) {
                double ref = bias[static_cast<size_t>(o)];
                for (int32_t k = 0; k < K; ++k) {
                    ref += static_cast<double>(x[static_cast<size_t>(b) * K + k]) *
                           static_cast<double>(w_ref[static_cast<size_t>(o) * K + k]);
                }
                const double err = std::fabs(ref - static_cast<double>(out[static_cast<size_t>(b) * M + o]));
                if (err > max_err) max_err = err;
            }
        }
        CHECK(max_err < 1e-4);

        /* 非 32 倍数维度必须返回 SVX_ERR_INVALID_ARG。 */
        CHECK(svx_dequant_q8_0_gemv(x.data(), q8_bytes.data(), nullptr, out.data(), 1, 30, 4) == SVX_ERR_INVALID_ARG);
    }

    /* 3. svx_gather_sum_f32（多表偏移、共享表 NULL 偏移、原地 base_add == out）。 */
    {
        const int32_t dim = 19;
        const int32_t rows_per_table = 4;
        std::vector<float> tables(static_cast<size_t>(3 * rows_per_table * dim));
        for (size_t i = 0; i < tables.size(); ++i) {
            tables[i] = static_cast<float>((i % 29) + 1) * 0.1f;
        }
        const int32_t offsets[3] = {0, 4, 8};
        const int32_t ids[3] = {1, 3, 2};
        std::vector<float> base(static_cast<size_t>(dim), 2.0f);
        std::vector<float> out(static_cast<size_t>(dim), 0.0f);

        CHECK(svx_gather_sum_f32(tables.data(), offsets, ids, 3, dim, base.data(), out.data()) == SVX_OK);
        for (int32_t d = 0; d < dim; ++d) {
            const float expected = 2.0f + tables[static_cast<size_t>(1 * dim + d)] +
                                   tables[static_cast<size_t>(7 * dim + d)] +
                                   tables[static_cast<size_t>(10 * dim + d)];
            CHECK(std::fabs(out[static_cast<size_t>(d)] - expected) < 1e-5f);
        }

        /* 原地累加（base_add == out）与共享表（offsets == nullptr）。 */
        std::vector<float> inplace(static_cast<size_t>(dim), 1.5f);
        const int32_t shared_ids[2] = {0, 2};
        CHECK(svx_gather_sum_f32(tables.data(), nullptr, shared_ids, 2, dim, inplace.data(), inplace.data()) == SVX_OK);
        for (int32_t d = 0; d < dim; ++d) {
            const float expected = 1.5f + tables[static_cast<size_t>(0 * dim + d)] + tables[static_cast<size_t>(2 * dim + d)];
            CHECK(std::fabs(inplace[static_cast<size_t>(d)] - expected) < 1e-5f);
        }

        const int32_t bad_ids[1] = {-1};
        CHECK(svx_gather_sum_f32(tables.data(), nullptr, bad_ids, 1, dim, nullptr, out.data()) == SVX_ERR_INVALID_ARG);
    }
}

void test_depth_decode_frame_modes() {
    MockLlamaState mock{};
    mock.hidden_dim = 32;
    mock.full_vocab = 64;
    g_mock = &mock;

    SvxLlamaVtable vt = make_mock_vtable();
    CHECK(svx_bind_llama_vtable(&vt) == SVX_OK);

    SvxDepthWorkspace* ws = svx_depth_workspace_create(16, 32, 64);
    CHECK(ws != nullptr);
    const int32_t init_count_after_create = mock.batch_init_calls;
    CHECK(init_count_after_create == 2); /* embd_batch + token_batch 在 create 时一次性预分配 */

    /* --- 场景 A：Qwen3 风格 F32 外置拆头 + 2-token prefill + 原地嵌入累加 + 多帧零重分配 --- */
    {
        const int32_t n_steps = 4;
        const int32_t D = 32;
        const int32_t V = 8;
        std::vector<float> prefill(static_cast<size_t>(2 * D), 0.2f);
        /* 构造第 s 步拆头：使目标码本 (s + 2) % V 显著最大。 */
        std::vector<float> split_heads(static_cast<size_t>(n_steps * V * D), 0.0f);
        std::vector<float> biases(static_cast<size_t>(n_steps * V), 0.0f);
        for (int32_t s = 0; s < n_steps; ++s) {
            const int32_t target = (s + 2) % V;
            biases[static_cast<size_t>(s * V + target)] = 10.0f;
        }
        std::vector<float> embed_tables(static_cast<size_t>(n_steps * V * D));
        for (size_t i = 0; i < embed_tables.size(); ++i) {
            embed_tables[i] = static_cast<float>((i % 13) + 1) * 0.05f;
        }
        std::vector<float> base_accum(static_cast<size_t>(D), 1.0f);
        std::vector<float> out_accum(static_cast<size_t>(D), 0.0f);
        std::vector<int32_t> out_codes(static_cast<size_t>(n_steps), -1);
        int32_t steps_executed = 0;

        SvxDepthFrameConfig fcfg{};
        fcfg.n_steps = n_steps;
        fcfg.n_prefill_tokens = 2;
        fcfg.n_branches = 1;
        fcfg.hidden_dim = D;
        fcfg.head_vocab_size = V;
        fcfg.full_vocab_size = 1;
        fcfg.clear_kv_data = 0;
        fcfg.head_mode = SVX_HEAD_MODE_F32_SPLIT;
        fcfg.step_input_mode = SVX_STEP_INPUT_EMBED;
        fcfg.token_id_stride = 0;
        fcfg.accumulate_embed = 1;
        fcfg.eos_step0_token_id = -1;
        fcfg.head_stride_bytes = V * D * static_cast<int32_t>(sizeof(float));
        fcfg.embed_stride_elems = V * D;
        fcfg.embed_table_vocab = V;

        std::vector<SvxSamplerConfig> scfgs(static_cast<size_t>(n_steps), make_default_sampler_cfg());
        for (auto& sc : scfgs) sc.do_sample = 0;

        SvxDepthFrameIO io{};
        io.llama_ctx = &mock;
        io.prefill_embd = prefill.data();
        io.split_heads_ptr = split_heads.data();
        io.split_head_biases = biases.data();
        io.embed_tables_f32 = embed_tables.data();
        io.base_accum_embed_f32 = base_accum.data();
        io.out_codes = out_codes.data();
        io.out_accum_embed_f32 = out_accum.data();
        io.out_steps_executed = &steps_executed;

        /* 连续执行 2 帧，验证零额外 llama_batch_init/free 分配。 */
        for (int frame = 0; frame < 2; ++frame) {
            mock.decode_calls.clear();
            CHECK(svx_depth_decode_frame(ws, &fcfg, scfgs.data(), &io) == SVX_OK);
            CHECK(steps_executed == n_steps);
            CHECK(static_cast<int32_t>(mock.decode_calls.size()) == n_steps);
            CHECK(mock.decode_calls[0].n_tokens == 2);
            CHECK(mock.decode_calls[1].pos[0] == 2);
            CHECK(mock.decode_calls[2].pos[0] == 3);
            CHECK(mock.decode_calls[3].pos[0] == 4);
            CHECK(!mock.last_clear_data);
            for (int32_t s = 0; s < n_steps; ++s) {
                CHECK(out_codes[static_cast<size_t>(s)] == (s + 2) % V);
            }
            for (int32_t d = 0; d < D; ++d) {
                float expected = 1.0f;
                for (int32_t s = 0; s < n_steps; ++s) {
                    const int32_t c = (s + 2) % V;
                    expected += embed_tables[static_cast<size_t>((s * V + c) * D + d)];
                }
                CHECK(std::fabs(out_accum[static_cast<size_t>(d)] - expected) < 1e-5f);
            }
        }
        CHECK(mock.batch_init_calls == init_count_after_create);
        CHECK(mock.batch_free_calls == 0);
    }

    /* --- 场景 B：Q8_0 拆头 + CFG 双分支（n_branches = 2） --- */
    {
        mock.decode_calls.clear();
        const int32_t n_steps = 3;
        const int32_t D = 32;
        const int32_t V = 6;
        /* 分支 0 与分支 1 的 prefill 嵌入相反，使 CFG 放大分支 0 对应词表项。 */
        std::vector<float> prefill(static_cast<size_t>(2 * 2 * D), 0.0f);
        for (int32_t d = 0; d < D; ++d) {
            prefill[static_cast<size_t>(1 * D + d)] = 1.0f;       /* branch 0 last token */
            prefill[static_cast<size_t>(3 * D + d)] = -1.0f;      /* branch 1 last token */
        }

        const int32_t head_stride_bytes = V * (D / 32) * 34;
        std::vector<uint8_t> all_q8_heads(static_cast<size_t>(n_steps * head_stride_bytes), 0u);
        for (int32_t s = 0; s < n_steps; ++s) {
            std::vector<float> head_f32(static_cast<size_t>(V * D), 0.0f);
            const int32_t pos_winner = (s + 1) % V;
            for (int32_t d = 0; d < D; ++d) {
                head_f32[static_cast<size_t>(pos_winner * D + d)] = 0.5f;
            }
            std::vector<uint8_t> q8_step;
            std::vector<float> ref_unused;
            pack_q8_0_matrix(head_f32, V, D, &q8_step, &ref_unused);
            std::memcpy(
                all_q8_heads.data() + static_cast<size_t>(s) * head_stride_bytes,
                q8_step.data(),
                q8_step.size());
        }

        std::vector<float> shared_emb(static_cast<size_t>(V * D), 0.3f);
        std::vector<int32_t> out_codes(static_cast<size_t>(n_steps), -1);
        int32_t steps_executed = 0;

        SvxDepthFrameConfig fcfg{};
        fcfg.n_steps = n_steps;
        fcfg.n_prefill_tokens = 2;
        fcfg.n_branches = 2;
        fcfg.hidden_dim = D;
        fcfg.head_vocab_size = V;
        fcfg.full_vocab_size = 1;
        fcfg.clear_kv_data = 1;
        fcfg.head_mode = SVX_HEAD_MODE_Q8_0_SPLIT;
        fcfg.step_input_mode = SVX_STEP_INPUT_EMBED;
        fcfg.accumulate_embed = 0;
        fcfg.eos_step0_token_id = -1;
        fcfg.head_stride_bytes = head_stride_bytes;
        fcfg.embed_stride_elems = 0; /* 共享单表 */
        fcfg.embed_table_vocab = V;

        std::vector<SvxSamplerConfig> scfgs(static_cast<size_t>(n_steps), make_default_sampler_cfg());
        for (auto& sc : scfgs) {
            sc.do_sample = 0;
            sc.cfg_scale = 3.0f;
            sc.cfg_depth_order = 1;
        }

        SvxDepthFrameIO io{};
        io.llama_ctx = &mock;
        io.prefill_embd = prefill.data();
        io.split_heads_ptr = all_q8_heads.data();
        io.embed_tables_f32 = shared_emb.data();
        io.out_codes = out_codes.data();
        io.out_steps_executed = &steps_executed;

        CHECK(svx_depth_decode_frame(ws, &fcfg, scfgs.data(), &io) == SVX_OK);
        CHECK(steps_executed == n_steps);
        CHECK(mock.last_clear_data);
        CHECK(mock.decode_calls.size() == 3u);
        CHECK(mock.decode_calls[0].n_tokens == 4); /* 2 branches * 2 prefill */
        CHECK(mock.decode_calls[0].seq_id[0] == 0 && mock.decode_calls[0].seq_id[2] == 1);
        CHECK(mock.decode_calls[1].n_tokens == 2);
        CHECK(out_codes[0] == 1);
        CHECK(out_codes[1] == 2);
        CHECK(out_codes[2] == 3);
    }

    /* --- 场景 C：llama 内置切片 + token 步进模式（含 token_id_stride 与 head_vocab_offsets） --- */
    {
        mock.decode_calls.clear();
        const int32_t n_steps = 3;
        const int32_t D = 32;
        std::vector<float> prefill(static_cast<size_t>(2 * D), 0.1f);
        const int32_t offsets[3] = {0, 16, 32};
        std::vector<int32_t> out_codes(static_cast<size_t>(n_steps), -1);
        int32_t steps_executed = 0;

        SvxDepthFrameConfig fcfg{};
        fcfg.n_steps = n_steps;
        fcfg.n_prefill_tokens = 2;
        fcfg.n_branches = 1;
        fcfg.hidden_dim = D;
        fcfg.head_vocab_size = 16;
        fcfg.full_vocab_size = 64;
        fcfg.clear_kv_data = 0;
        fcfg.head_mode = SVX_HEAD_MODE_LLAMA_SLICE;
        fcfg.step_input_mode = SVX_STEP_INPUT_TOKEN;
        fcfg.token_id_stride = 16;
        fcfg.accumulate_embed = 0;
        fcfg.eos_step0_token_id = -1;

        std::vector<SvxSamplerConfig> scfgs(static_cast<size_t>(n_steps), make_default_sampler_cfg());
        for (auto& sc : scfgs) sc.do_sample = 0;

        SvxDepthFrameIO io{};
        io.llama_ctx = &mock;
        io.prefill_embd = prefill.data();
        io.head_vocab_offsets = offsets;
        io.out_codes = out_codes.data();
        io.out_steps_executed = &steps_executed;

        CHECK(svx_depth_decode_frame(ws, &fcfg, scfgs.data(), &io) == SVX_OK);
        CHECK(steps_executed == 3);
        /* 验证 prefill 仅末位 logits=1，避免无效 lm_head 废算。 */
        CHECK(mock.decode_calls[0].logits[0] == 0 && mock.decode_calls[0].logits[1] == 1);
        /* mock_decode 在第 s 步将 slice_base + s + 1 置为最高分 12.0。 */
        CHECK(out_codes[0] == 1);
        CHECK(out_codes[1] == 2);
        CHECK(out_codes[2] == 3);
        /* 验证步 s>=1 喂入 token_id = prev_code + s * token_id_stride。 */
        CHECK(!mock.decode_calls[1].is_embd);
        CHECK(mock.decode_calls[1].tokens[0] == 1 + 1 * 16);
        CHECK(mock.decode_calls[2].tokens[0] == 2 + 2 * 16);
    }

    /* --- 场景 D：MOSS 风格第 0 步 EOS 早停 --- */
    {
        mock.decode_calls.clear();
        const int32_t n_steps = 17;
        const int32_t D = 32;
        const int32_t V = 4;
        std::vector<float> prefill(static_cast<size_t>(D), 0.1f);
        std::vector<float> heads(static_cast<size_t>(n_steps * V * D), 0.0f);
        std::vector<float> biases(static_cast<size_t>(n_steps * V), 0.0f);
        biases[1] = 20.0f; /* 第 0 步采样结果强制命中 eos_step0_token_id = 1 */
        std::vector<float> embed_tables(static_cast<size_t>(n_steps * V * D), 1.0f);
        std::vector<int32_t> out_codes(static_cast<size_t>(n_steps), -99);
        int32_t steps_executed = -1;

        SvxDepthFrameConfig fcfg{};
        fcfg.n_steps = n_steps;
        fcfg.n_prefill_tokens = 1;
        fcfg.n_branches = 1;
        fcfg.hidden_dim = D;
        fcfg.head_vocab_size = V;
        fcfg.full_vocab_size = 1;
        fcfg.head_mode = SVX_HEAD_MODE_F32_SPLIT;
        fcfg.step_input_mode = SVX_STEP_INPUT_EMBED;
        fcfg.eos_step0_token_id = 1;
        fcfg.head_stride_bytes = V * D * static_cast<int32_t>(sizeof(float));
        fcfg.embed_stride_elems = V * D;
        fcfg.embed_table_vocab = V;

        std::vector<SvxSamplerConfig> scfgs(static_cast<size_t>(n_steps), make_default_sampler_cfg());
        for (auto& sc : scfgs) sc.do_sample = 0;

        SvxDepthFrameIO io{};
        io.llama_ctx = &mock;
        io.prefill_embd = prefill.data();
        io.split_heads_ptr = heads.data();
        io.split_head_biases = biases.data();
        io.embed_tables_f32 = embed_tables.data();
        io.out_codes = out_codes.data();
        io.out_steps_executed = &steps_executed;

        CHECK(svx_depth_decode_frame(ws, &fcfg, scfgs.data(), &io) == SVX_OK);
        CHECK(steps_executed == 1);
        CHECK(out_codes[0] == 1);
        CHECK(out_codes[1] == -99); /* 后续码本步被完全跳过 */
        CHECK(mock.decode_calls.size() == 1u);
    }

    /* --- 场景 E：错误传播（llama_decode 失败与 NaN） --- */
    {
        std::vector<float> prefill(32, 0.1f);
        int32_t out_code = -1;
        SvxDepthFrameConfig fcfg{};
        fcfg.n_steps = 1;
        fcfg.n_prefill_tokens = 1;
        fcfg.n_branches = 1;
        fcfg.hidden_dim = 32;
        fcfg.head_vocab_size = 16;
        fcfg.full_vocab_size = 64;
        fcfg.head_mode = SVX_HEAD_MODE_LLAMA_SLICE;
        fcfg.eos_step0_token_id = -1;
        SvxSamplerConfig scfg = make_default_sampler_cfg();
        scfg.do_sample = 0;
        SvxDepthFrameIO io{};
        io.llama_ctx = &mock;
        io.prefill_embd = prefill.data();
        io.out_codes = &out_code;

        mock.decode_calls.clear();
        mock.fail_on_decode_call = 0;
        CHECK(svx_depth_decode_frame(ws, &fcfg, &scfg, &io) == SVX_ERR_DECODE_FAILED);
        mock.fail_on_decode_call = -1;

        mock.decode_calls.clear();
        mock.emit_nan_logits = true;
        CHECK(svx_depth_decode_frame(ws, &fcfg, &scfg, &io) == SVX_ERR_NAN);
        mock.emit_nan_logits = false;
    }

    svx_depth_workspace_destroy(ws);
    CHECK(mock.batch_free_calls == init_count_after_create);
    CHECK(svx_bind_llama_vtable(nullptr) == SVX_OK);
    g_mock = nullptr;
}

} /* namespace */

int main() {
    test_abi_and_loader();
    test_sampler_precision_and_edge_cases();
    test_gemv_and_gather_ops();
    test_depth_decode_frame_modes();

    if (g_failures != 0) {
        std::fprintf(stderr, "streamvox_core_tests FAILED with %d error(s).\n", g_failures);
        return 1;
    }
    std::printf("streamvox_core_tests PASSED (ABI v%u, %s).\n", svx_abi_version(), svx_build_info());
    return 0;
}
