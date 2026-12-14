/*
 * gemv_ops.cpp — FP32 线性投影、GGML Q8_0 零展开直算 GEMV 与多表嵌入查表求和
 *
 * 优化策略：
 * 1. 编译期启用 AVX2+FMA 时走 4 行展开向量化快路径（共享输入加载、填满双 FMA 管线）；
 * 2. Q8_0 严格按 GGML 34 字节/32 元素块布局直接计算点积，零 FP32 权重展开与内存复制；
 * 3. 非 AVX2 平台或尾块自动落回零 UB 标准标量实现。
 */

#include "streamvox_core.h"

#include <cstdint>
#include <cstring>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#  define SVX_USE_AVX2_FMA 1
#  include <immintrin.h>
#else
#  define SVX_USE_AVX2_FMA 0
#endif

#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
#  define SVX_USE_F16C 1
#else
#  define SVX_USE_F16C 0
#endif

namespace svx::detail {

namespace {

constexpr int32_t kQ8BlockElems = 32;
constexpr size_t  kQ8BlockBytes = 34;

/* 严格遵循 IEEE-754 binary16 规范的便携 FP16 -> FP32 转换（覆盖正规、次正规、零、Inf、NaN）。 */
inline float fp16_to_f32(uint16_t h) {
#if SVX_USE_F16C
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>((h >> 10) & 0x1Fu);
    uint32_t mant = static_cast<uint32_t>(h & 0x03FFu);
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = 127 - 14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = (mant == 0u)
            ? (sign | 0x7F800000u)
            : (sign | 0x7FC00000u | (mant << 13));
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

#if SVX_USE_AVX2_FMA
inline float hsum256_ps(__m256 v) {
    const __m128 low = _mm256_castps256_ps128(v);
    const __m128 high = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(low, high);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline float dot_f32_avx2(const float* a, const float* b, int32_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int32_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float total = hsum256_ps(_mm256_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

inline void linear_row_block4_avx2(
    const float* x,
    const float* w0,
    const float* w1,
    const float* w2,
    const float* w3,
    int32_t      in_dim,
    const float* bias_base,
    float*       out_base) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    int32_t i = 0;
    for (; i + 8 <= in_dim; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        acc0 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w0 + i), acc0);
        acc1 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w1 + i), acc1);
        acc2 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w2 + i), acc2);
        acc3 = _mm256_fmadd_ps(vx, _mm256_loadu_ps(w3 + i), acc3);
    }

    float s0 = hsum256_ps(acc0);
    float s1 = hsum256_ps(acc1);
    float s2 = hsum256_ps(acc2);
    float s3 = hsum256_ps(acc3);
    for (; i < in_dim; ++i) {
        const float xv = x[i];
        s0 += xv * w0[i];
        s1 += xv * w1[i];
        s2 += xv * w2[i];
        s3 += xv * w3[i];
    }

    if (bias_base != nullptr) {
        s0 += bias_base[0];
        s1 += bias_base[1];
        s2 += bias_base[2];
        s3 += bias_base[3];
    }
    out_base[0] = s0;
    out_base[1] = s1;
    out_base[2] = s2;
    out_base[3] = s3;
}

inline float dot_q8_0_row_avx2(const float* x, const uint8_t* row_bytes, int32_t n_blocks) {
    __m256 acc = _mm256_setzero_ps();
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_bytes + static_cast<size_t>(b) * kQ8BlockBytes;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const __m256 vd = _mm256_set1_ps(fp16_to_f32(d_bits));

        const uint8_t* qs = blk + 2;
        const float* xb = x + static_cast<size_t>(b) * kQ8BlockElems;

        const __m128i q0_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 0));
        const __m128i q1_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 8));
        const __m128i q2_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 16));
        const __m128i q3_8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + 24));

        const __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_8));
        const __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_8));
        const __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2_8));
        const __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3_8));

        __m256 bsum0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + 0));
        __m256 bsum1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xb + 8));
        bsum0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), bsum0);
        bsum1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), bsum1);
        acc = _mm256_fmadd_ps(_mm256_add_ps(bsum0, bsum1), vd, acc);
    }
    return hsum256_ps(acc);
}
#else
inline float dot_f32_scalar(const float* a, const float* b, int32_t n) {
    float s0 = 0.0f;
    float s1 = 0.0f;
    float s2 = 0.0f;
    float s3 = 0.0f;
    int32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i + 0] * b[i + 0];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    float total = (s0 + s1) + (s2 + s3);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

inline float dot_q8_0_row_scalar(const float* x, const uint8_t* row_bytes, int32_t n_blocks) {
    float total = 0.0f;
    for (int32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row_bytes + static_cast<size_t>(b) * kQ8BlockBytes;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, sizeof(d_bits));
        const float d = fp16_to_f32(d_bits);

        const auto* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float* xb = x + static_cast<size_t>(b) * kQ8BlockElems;
        float block_dot = 0.0f;
        for (int32_t i = 0; i < kQ8BlockElems; ++i) {
            block_dot += static_cast<float>(qs[i]) * xb[i];
        }
        total += d * block_dot;
    }
    return total;
}
#endif

} /* namespace */

/* 内部向量化原地累加辅助，供 depth_loop.cpp 嵌入累加复用。 */
void add_f32_inplace(float* dst, const float* src, int32_t dim) {
    int32_t i = 0;
#if SVX_USE_AVX2_FMA
    for (; i + 8 <= dim; i += 8) {
        const __m256 a = _mm256_loadu_ps(dst + i);
        const __m256 b = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(a, b));
    }
#endif
    for (; i < dim; ++i) {
        dst[i] += src[i];
    }
}

} /* namespace svx::detail */

extern "C" {

SVX_API int32_t svx_linear_f32(
    const float* x,
    const float* weight_out_in,
    const float* bias,
    float*       out,
    int32_t      batch,
    int32_t      in_dim,
    int32_t      out_dim) {
    if (x == nullptr || weight_out_in == nullptr || out == nullptr) {
        return SVX_ERR_INVALID_ARG;
    }
    if (batch <= 0 || in_dim <= 0 || out_dim <= 0) {
        return SVX_ERR_INVALID_ARG;
    }

    const size_t stride_in = static_cast<size_t>(in_dim);
    const size_t stride_out = static_cast<size_t>(out_dim);

    for (int32_t b = 0; b < batch; ++b) {
        const float* xb = x + static_cast<size_t>(b) * stride_in;
        float* ob = out + static_cast<size_t>(b) * stride_out;
        int32_t o = 0;
#if SVX_USE_AVX2_FMA
        for (; o + 4 <= out_dim; o += 4) {
            const float* w0 = weight_out_in + static_cast<size_t>(o + 0) * stride_in;
            const float* w1 = weight_out_in + static_cast<size_t>(o + 1) * stride_in;
            const float* w2 = weight_out_in + static_cast<size_t>(o + 2) * stride_in;
            const float* w3 = weight_out_in + static_cast<size_t>(o + 3) * stride_in;
            svx::detail::linear_row_block4_avx2(
                xb,
                w0,
                w1,
                w2,
                w3,
                in_dim,
                (bias != nullptr) ? (bias + o) : nullptr,
                ob + o);
        }
        for (; o < out_dim; ++o) {
            const float* wo = weight_out_in + static_cast<size_t>(o) * stride_in;
            const float sum = svx::detail::dot_f32_avx2(xb, wo, in_dim);
            ob[o] = (bias != nullptr) ? (sum + bias[o]) : sum;
        }
#else
        for (; o < out_dim; ++o) {
            const float* wo = weight_out_in + static_cast<size_t>(o) * stride_in;
            const float sum = svx::detail::dot_f32_scalar(xb, wo, in_dim);
            ob[o] = (bias != nullptr) ? (sum + bias[o]) : sum;
        }
#endif
    }
    return SVX_OK;
}

SVX_API int32_t svx_dequant_q8_0_gemv(
    const float* x,
    const void*  q8_0_weights,
    const float* bias,
    float*       out,
    int32_t      batch,
    int32_t      in_dim,
    int32_t      out_dim) {
    if (x == nullptr || q8_0_weights == nullptr || out == nullptr) {
        return SVX_ERR_INVALID_ARG;
    }
    if (batch <= 0 || in_dim <= 0 || out_dim <= 0 || (in_dim % svx::detail::kQ8BlockElems) != 0) {
        return SVX_ERR_INVALID_ARG;
    }

    const int32_t n_blocks = in_dim / svx::detail::kQ8BlockElems;
    const size_t row_bytes = static_cast<size_t>(n_blocks) * svx::detail::kQ8BlockBytes;
    const auto* weight_bytes = static_cast<const uint8_t*>(q8_0_weights);

    for (int32_t b = 0; b < batch; ++b) {
        const float* xb = x + static_cast<size_t>(b) * static_cast<size_t>(in_dim);
        float* ob = out + static_cast<size_t>(b) * static_cast<size_t>(out_dim);
        for (int32_t o = 0; o < out_dim; ++o) {
            const uint8_t* wrow = weight_bytes + static_cast<size_t>(o) * row_bytes;
#if SVX_USE_AVX2_FMA
            const float sum = svx::detail::dot_q8_0_row_avx2(xb, wrow, n_blocks);
#else
            const float sum = svx::detail::dot_q8_0_row_scalar(xb, wrow, n_blocks);
#endif
            ob[o] = (bias != nullptr) ? (sum + bias[o]) : sum;
        }
    }
    return SVX_OK;
}

SVX_API int32_t svx_gather_sum_f32(
    const float*   tables_concat,
    const int32_t* table_row_offsets,
    const int32_t* token_ids,
    int32_t        n_tables,
    int32_t        dim,
    const float*   base_add,
    float*         out) {
    if (out == nullptr || dim <= 0 || n_tables < 0) {
        return SVX_ERR_INVALID_ARG;
    }
    if (n_tables > 0 && (tables_concat == nullptr || token_ids == nullptr)) {
        return SVX_ERR_INVALID_ARG;
    }

    /* 校验全部索引后再写入 out，保证失败时无部分污染。 */
    for (int32_t t = 0; t < n_tables; ++t) {
        const int64_t offset = (table_row_offsets != nullptr) ? static_cast<int64_t>(table_row_offsets[t]) : 0;
        if (token_ids[t] < 0 || offset < 0) {
            return SVX_ERR_INVALID_ARG;
        }
    }

    const size_t vec_bytes = static_cast<size_t>(dim) * sizeof(float);
    if (base_add == nullptr) {
        std::memset(out, 0, vec_bytes);
    } else if (base_add != out) {
        std::memcpy(out, base_add, vec_bytes);
    }

    for (int32_t t = 0; t < n_tables; ++t) {
        const int64_t base_row = (table_row_offsets != nullptr) ? static_cast<int64_t>(table_row_offsets[t]) : 0;
        const size_t row = static_cast<size_t>(base_row + static_cast<int64_t>(token_ids[t]));
        const float* src = tables_concat + row * static_cast<size_t>(dim);
        svx::detail::add_f32_inplace(out, src, dim);
    }
    return SVX_OK;
}

} /* extern "C" */
