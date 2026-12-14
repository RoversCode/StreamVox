/*
 * streamvox_core.h — StreamVox Phase 2 纯 C-ABI 原生紧循环库公共头文件（ABI v1）
 *
 * 架构红线：
 * 1. 纯 C-ABI 共享库，绝不引入 Python.h 或任何 CPython 扩展 ABI；
 * 2. 绝不静态链接 llama.lib / cudart / cublas，所有外部符号在运行期通过
 *    GetModuleHandleA/GetProcAddress（Windows）或 dlsym（Linux）从宿主已加载库解析；
 * 3. 所有跨 ABI 结构体仅使用显式定宽标量与指针，严禁使用 bool，确保 MSVC x64 与
 *    GCC/Clang x86_64 逐字节布局完全一致。
 */

#ifndef STREAMVOX_CORE_H
#define STREAMVOX_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(SVX_CORE_BUILDING_DLL)
#    define SVX_API __declspec(dllexport)
#  elif defined(SVX_CORE_STATIC)
#    define SVX_API
#  else
#    define SVX_API __declspec(dllimport)
#  endif
#else
#  if defined(__GNUC__) || defined(__clang__)
#    define SVX_API __attribute__((visibility("default")))
#  else
#    define SVX_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

/** 冻结 C-ABI 版本号；宿主机加载后必须校验 svx_abi_version() == SVX_ABI_VERSION。 */
#define SVX_ABI_VERSION 1u

/** 统一返回状态码（0 表示成功，负值表示失败）。 */
typedef enum SvxStatus {
    SVX_OK                =  0, /**< 执行成功 */
    SVX_ERR_INVALID_ARG   = -1, /**< 参数为空、维度非法或越界 */
    SVX_ERR_NOT_BOUND     = -2, /**< 尚未绑定 llama/cublas 动态库句柄 */
    SVX_ERR_ABI_MISMATCH  = -3, /**< 符号缺失或结构体尺寸与预期 ABI 不符 */
    SVX_ERR_DECODE_FAILED = -4, /**< 底层 llama_decode 或输出提取失败 */
    SVX_ERR_NAN           = -5, /**< 分数或概率分布包含 NaN/+Inf 或全 -Inf */
    SVX_ERR_OOM           = -6, /**< 内存或原生批缓冲分配失败 */
    SVX_ERR_UNSUPPORTED   = -7  /**< 不支持的模式枚举或运行期特性 */
} SvxStatus;

/** 深度帧预测器每步 logits 输出头模式。 */
typedef enum SvxHeadMode {
    SVX_HEAD_MODE_LLAMA_SLICE = 0, /**< 读取 llama_get_logits_ith 并按偏移切片 */
    SVX_HEAD_MODE_F32_SPLIT   = 1, /**< 读取隐藏态并乘以外置 FP32 拆头权重 */
    SVX_HEAD_MODE_Q8_0_SPLIT  = 2  /**< 读取隐藏态并直算外置 GGML Q8_0 拆头权重 */
} SvxHeadMode;

/** 深度帧循环第 s >= 1 步输入构造模式。 */
typedef enum SvxStepInputMode {
    SVX_STEP_INPUT_EMBED = 0, /**< 从 embed_tables_f32 查表写入 batch.embd */
    SVX_STEP_INPUT_TOKEN = 1  /**< 按 prev_code + s * token_id_stride 写入 batch.token */
} SvxStepInputMode;

/**
 * 单步离散 token 采样配置（固定 72 字节，8 字节自然对齐，零隐式填充）。
 *
 * 注意：结构体字段顺序冻结，必须与 Python ctypes 侧逐字节一致。
 */
typedef struct SvxSamplerConfig {
    float    temperature;      /**< 采样温度；<= 0 时退化为贪心 argmax */
    float    top_p;            /**< Nucleus 截断阈值，(0, 1) 时生效 */
    float    min_p;            /**< 相对最高概率的最小下限，> 0 时生效 */
    float    repeat_penalty;   /**< 重复惩罚系数，1.0 表示不生效 */
    float    cfg_scale;        /**< CFG 引导强度，1.0 表示不启用引导 */
    float    ras_threshold;    /**< RAS 滑窗重复占比触发阈值（tau_r） */
    int32_t  top_k;            /**< Top-k 截断数，<= 0 表示不截断 */
    int32_t  do_sample;        /**< 非零启用随机采样，0 为贪心 argmax */
    int32_t  cfg_depth_order;  /**< 非零启用 Breeze 深度路径“先 softmax 再 top-k/top-p”顺序 */
    int32_t  ras_enabled;      /**< 非零启用 RAS 滑窗重复检测与零重排回退 */
    int32_t  slice_offset;     /**< 子词表切片起始全局下标 */
    int32_t  slice_len;        /**< 子词表切片长度；0 表示 [slice_offset, vocab_size) */
    uint64_t rng_state;        /**< splitmix64 随机状态；采样时原地推进 */
    double   external_u01;     /**< 外部注入的 [0, 1] 均匀随机值（用于确定性对齐） */
    int32_t  use_external_u01; /**< 非零时主采样使用 external_u01，否则推进 rng_state */
    int32_t  _pad0;            /**< 显式尾部 4 字节对齐填充，置 0 */
} SvxSamplerConfig;

/**
 * 单帧深度码本解码配置（固定 64 字节，4 字节自然对齐，零隐式填充）。
 */
typedef struct SvxDepthFrameConfig {
    int32_t n_steps;            /**< 本帧计划执行的深度步数（>= 1） */
    int32_t n_prefill_tokens;   /**< 每分支预填充 token 数（如 1 或 2） */
    int32_t n_branches;         /**< 分支数（1=无 CFG，2=CFG 正负双分支） */
    int32_t hidden_dim;         /**< 深度模型输入/输出隐藏维度 */
    int32_t head_vocab_size;    /**< 每步输出头的有效词表宽度 */
    int32_t full_vocab_size;    /**< head_mode=0 时 llama 上下文完整词表大小 */
    int32_t clear_kv_data;      /**< 传给 llama_memory_clear 的 clear_data 标志（0=仅清元数据） */
    int32_t head_mode;          /**< 输出头模式，见 SvxHeadMode（0/1/2） */
    int32_t step_input_mode;    /**< 第 s>=1 步输入模式，见 SvxStepInputMode（0/1） */
    int32_t token_id_stride;    /**< token 模式下相邻步偏置步长（prev_code + s * stride） */
    int32_t accumulate_embed;   /**< 非零时原地将各步采样嵌入累加到 out_accum_embed_f32 */
    int32_t eos_step0_token_id; /**< 第 0 步早停 EOS token 编号；< 0 表示禁用早停 */
    int32_t head_stride_bytes;  /**< 外置拆头相邻步的字节步长 */
    int32_t embed_stride_elems; /**< embed_tables_f32 相邻步表的 float 元素步长（共享单表为 0） */
    int32_t embed_table_vocab;  /**< 每张嵌入表的行数上限（用于越界保护） */
    int32_t _pad0;              /**< 显式尾部 4 字节对齐填充，置 0 */
} SvxDepthFrameConfig;

/**
 * 单帧深度码本解码输入输出指针包（64 位平台固定 96 字节，8 字节自然对齐，零隐式填充）。
 */
typedef struct SvxDepthFrameIO {
    void*          llama_ctx;            /**< 已创建的 llama_context* 句柄 */
    const float*   prefill_embd;         /**< 预填充嵌入 [n_branches, n_prefill_tokens, hidden_dim] */
    const void*    split_heads_ptr;      /**< 可选外置拆头连续权重缓冲（F32 或 GGML Q8_0 原始块） */
    const float*   split_head_biases;    /**< 可选外置拆头偏置 [n_steps, head_vocab_size] */
    const float*   embed_tables_f32;     /**< 可选步进/累加 FP32 嵌入表 */
    const float*   base_accum_embed_f32; /**< 可选初始累加基向量 [hidden_dim]；NULL 表示从零累加 */
    const int32_t* head_vocab_offsets;   /**< head_mode=0 时可选每步切片起始偏移 [n_steps] */
    const int32_t* suppressed_tokens;    /**< 可选全局屏蔽 token 列表 */
    int32_t        n_suppressed_tokens;  /**< suppressed_tokens 长度 */
    int32_t        _pad0;                /**< 显式 4 字节对齐填充，置 0 */
    int32_t*       out_codes;            /**< 输出码本数组 [n_steps] */
    float*         out_accum_embed_f32;  /**< accumulate_embed!=0 时的输出累加嵌入 [hidden_dim] */
    int32_t*       out_steps_executed;   /**< 可选输出：本帧实际执行的步数（支持第 0 步早停检测） */
} SvxDepthFrameIO;

/**
 * 与 llama.cpp b8683 逐字段对齐的 llama_batch C 结构体镜像。
 */
typedef struct SvxLlamaBatch {
    int32_t   n_tokens; /**< 本批有效 token 数量 */
    int32_t*  token;    /**< 离散 token ID 数组（嵌入模式下为 NULL） */
    float*    embd;     /**< 连续浮点嵌入数组（token 模式下为 NULL） */
    int32_t*  pos;      /**< 位置数组 */
    int32_t*  n_seq_id; /**< 每 token 关联序列数 */
    int32_t** seq_id;   /**< 每 token 序列编号指针数组 */
    int8_t*   logits;   /**< 输出提取掩码（0/1） */
} SvxLlamaBatch;

typedef SvxLlamaBatch (*SvxLlamaBatchInitFn)(int32_t n_tokens, int32_t embd, int32_t n_seq_max);
typedef void          (*SvxLlamaBatchFreeFn)(SvxLlamaBatch batch);
typedef int32_t       (*SvxLlamaDecodeFn)(void* ctx, SvxLlamaBatch batch);
typedef float*        (*SvxLlamaGetLogitsIthFn)(void* ctx, int32_t i);
typedef float*        (*SvxLlamaGetEmbeddingsIthFn)(void* ctx, int32_t i);
typedef void*         (*SvxLlamaGetMemoryFn)(const void* ctx);
typedef void          (*SvxLlamaMemoryClearFn)(void* mem, bool data);

/**
 * llama.cpp b8683 必需符号函数表，供运行期动态绑定及单元测试注入模拟实现。
 */
typedef struct SvxLlamaVtable {
    uint32_t                   struct_size;              /**< 必须等于 sizeof(SvxLlamaVtable) */
    uint32_t                   _pad0;                    /**< 显式 4 字节对齐填充，置 0 */
    SvxLlamaBatchInitFn        llama_batch_init;         /**< llama_batch_init */
    SvxLlamaBatchFreeFn        llama_batch_free;         /**< llama_batch_free */
    SvxLlamaDecodeFn           llama_decode;             /**< llama_decode */
    SvxLlamaGetLogitsIthFn     llama_get_logits_ith;     /**< llama_get_logits_ith */
    SvxLlamaGetEmbeddingsIthFn llama_get_embeddings_ith; /**< llama_get_embeddings_ith */
    SvxLlamaGetMemoryFn        llama_get_memory;         /**< llama_get_memory */
    SvxLlamaMemoryClearFn      llama_memory_clear;       /**< llama_memory_clear */
} SvxLlamaVtable;

/** 预分配深度解码工作区不透明句柄（单线程复用，消除逐帧 malloc/free）。 */
typedef struct SvxDepthWorkspace SvxDepthWorkspace;

/** 返回当前动态库冻结 C-ABI 版本号（固定返回 SVX_ABI_VERSION）。 */
SVX_API uint32_t svx_abi_version(void);

/** 返回静态编译期构建摘要字符串（包含 ABI、平台、编译器与 SIMD 档位）。 */
SVX_API const char* svx_build_info(void);

/**
 * 从宿主进程已加载的 llama.cpp b8683 动态库动态解析所需 C 符号。
 *
 * @param llama_handle 宿主传入的 HMODULE / dlopen 句柄；为 NULL 时自动探测已加载的 llama.dll 或 RTLD_DEFAULT。
 * @return SVX_OK 成功；SVX_ERR_NOT_BOUND 未找到库；SVX_ERR_ABI_MISMATCH 缺少必需符号。
 */
SVX_API int32_t svx_bind_llama(void* llama_handle);

/**
 * 直接注入 llama.cpp 函数表（主要供无真实 llama.dll 的单元测试模拟或自定义宿主机绑定）。
 *
 * @param vtable 函数表指针；传入 NULL 表示重置为未绑定状态。
 * @return SVX_OK 成功；SVX_ERR_ABI_MISMATCH struct_size 不匹配；SVX_ERR_INVALID_ARG 存在空函数指针。
 */
SVX_API int32_t svx_bind_llama_vtable(const SvxLlamaVtable* vtable);

/**
 * 可选动态解析宿主进程已加载的 cudart / cublas 符号（零静态链接 CUDA Toolkit）。
 *
 * @param cudart_handle 可选 cudart 句柄；NULL 时尝试自动探测已加载模块。
 * @param cublas_handle 可选 cublas 句柄；NULL 时尝试自动探测已加载模块。
 * @return SVX_OK 成功；SVX_ERR_NOT_BOUND 未加载对应 CUDA 库；SVX_ERR_ABI_MISMATCH 符号缺失。
 */
SVX_API int32_t svx_bind_cublas(void* cudart_handle, void* cublas_handle);

/**
 * 高精度离散 token 采样器（对齐 UnifiedSampler：CFG、重复惩罚、屏蔽、精确 tie-break 与 RAS 复用）。
 *
 * @param logits            正分支 logits 数组，长度 vocab_size。
 * @param vocab_size        logits 总长度（> 0）。
 * @param cfg_uncond_logits 可选 CFG 负分支 logits（长度同 vocab_size），NULL 表示无 CFG。
 * @param history_tokens    可选历史全局 token ID 数组（内部自动去重对齐 Python set）。
 * @param history_len       history_tokens 长度（>= 0）。
 * @param suppressed_tokens 可选强制屏蔽为 -inf 的全局 token ID 数组。
 * @param n_suppressed      suppressed_tokens 长度（>= 0）。
 * @param ras_window_tokens 可选 RAS 重复检测滑动窗口全局 token ID 数组。
 * @param ras_window_len    ras_window_tokens 长度（>= 0）。
 * @param cfg               采样配置指针（非空；当 use_external_u01==0 或 RAS 触发时推进 rng_state）。
 * @param out_token         输出选中的全局词表 token ID（含 slice_offset）。
 * @return SVX_OK / SVX_ERR_INVALID_ARG / SVX_ERR_NAN / SVX_ERR_OOM。
 */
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
    int32_t*          out_token);

/**
 * 行主序 FP32 线性投影：out[B, out_dim] = x[B, in_dim] @ weight_out_in[out_dim, in_dim]^T + bias。
 *
 * @param x             输入矩阵 [batch, in_dim]。
 * @param weight_out_in 行主序权重矩阵 [out_dim, in_dim]。
 * @param bias          可选一维偏置 [out_dim]，可为 NULL。
 * @param out           输出矩阵 [batch, out_dim]。
 * @param batch         批大小（> 0）。
 * @param in_dim        输入特征维（> 0）。
 * @param out_dim       输出特征维（> 0）。
 * @return SVX_OK 或 SVX_ERR_INVALID_ARG。
 */
SVX_API int32_t svx_linear_f32(
    const float* x,
    const float* weight_out_in,
    const float* bias,
    float*       out,
    int32_t      batch,
    int32_t      in_dim,
    int32_t      out_dim);

/**
 * GGML Q8_0 原始块直算 GEMV/GEMM（零 FP32 权重展开，严格按 34 字节/32 元素块布局）。
 *
 * 每块布局：2 字节 IEEE-754 FP16 缩放因子 d + 32 字节有符号 int8 量化值。
 *
 * @param x            输入矩阵 [batch, in_dim]。
 * @param q8_0_weights Q8_0 原始字节权重 [out_dim, (in_dim / 32) * 34]。
 * @param bias         可选一维偏置 [out_dim]，可为 NULL。
 * @param out          输出矩阵 [batch, out_dim]。
 * @param batch        批大小（> 0）。
 * @param in_dim       输入特征维（必须为正且是 32 的整数倍）。
 * @param out_dim      输出特征维（> 0）。
 * @return SVX_OK 或 SVX_ERR_INVALID_ARG。
 */
SVX_API int32_t svx_dequant_q8_0_gemv(
    const float* x,
    const void*  q8_0_weights,
    const float* bias,
    float*       out,
    int32_t      batch,
    int32_t      in_dim,
    int32_t      out_dim);

/**
 * 从拼接 FP32 嵌入表按多表索引查表并求和（支持可选基向量及原地累加）。
 *
 * @param tables_concat     连续拼接的二维 FP32 嵌入表，每行宽 dim。
 * @param table_row_offsets 可选各表起始行偏移 [n_tables]；NULL 表示所有表偏移为 0（共享单表）。
 * @param token_ids         各表待查局部行号 [n_tables]（均须 >= 0）。
 * @param n_tables          参与求和的表数量（>= 0）。
 * @param dim               嵌入向量维度（> 0）。
 * @param base_add          可选初始累加基向量 [dim]（可与 out 指向同一缓冲，NULL 表示从 0 开始）。
 * @param out               输出向量 [dim]。
 * @return SVX_OK 或 SVX_ERR_INVALID_ARG。
 */
SVX_API int32_t svx_gather_sum_f32(
    const float*   tables_concat,
    const int32_t* table_row_offsets,
    const int32_t* token_ids,
    int32_t        n_tables,
    int32_t        dim,
    const float*   base_add,
    float*         out);

/**
 * 创建预分配深度码本解码工作区（持有复用 llama_batch 与零分配临时缓冲）。
 *
 * @param max_tokens 单次 llama_decode 最大 token 数（须 >= n_branches * n_prefill_tokens）。
 * @param hidden_dim 深度模型最大隐藏维度。
 * @param max_vocab  单步最大有效词表宽度（head_vocab_size 上限）。
 * @return 成功返回工作区句柄，参数非法或 OOM 返回 NULL。
 */
SVX_API SvxDepthWorkspace* svx_depth_workspace_create(
    int32_t max_tokens,
    int32_t hidden_dim,
    int32_t max_vocab);

/**
 * 销毁深度解码工作区并释放其持有的复用 llama_batch（允许传入 NULL）。
 */
SVX_API void svx_depth_workspace_destroy(SvxDepthWorkspace* ws);

/**
 * 单次 C 调用完成整帧深度码本解码：清 KV -> 预填充 -> 循环 n_steps 步采样/投头/累加。
 *
 * 稳态运行全程零 malloc/free，复用 ws 内预分配的 llama_batch 与采样临时缓冲。
 *
 * @param ws                预分配工作区句柄。
 * @param frame_cfg         帧级结构配置。
 * @param step_sampler_cfgs 长度为 frame_cfg->n_steps 的逐步采样配置数组。
 * @param io                帧输入输出指针包。
 * @return SVX_OK 或负错误码（SVX_ERR_NOT_BOUND / SVX_ERR_DECODE_FAILED / SVX_ERR_NAN 等）。
 */
SVX_API int32_t svx_depth_decode_frame(
    SvxDepthWorkspace*         ws,
    const SvxDepthFrameConfig* frame_cfg,
    const SvxSamplerConfig*    step_sampler_cfgs,
    const SvxDepthFrameIO*     io);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* STREAMVOX_CORE_H */
