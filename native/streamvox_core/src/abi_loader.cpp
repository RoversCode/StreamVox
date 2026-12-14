/*
 * abi_loader.cpp — 运行期纯动态符号加载器（llama.cpp b8683 与可选 cudart/cublas）
 *
 * 绝不静态链接 llama.lib、cudart 或 cublas；仅依赖操作系统原生动态符号查询 API。
 */

#include "streamvox_core.h"

#include <cstring>
#include <mutex>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <dlfcn.h>
#endif

/* 冻结 C-ABI 布局编译期硬门禁，防止结构体填充回归。 */
static_assert(sizeof(SvxSamplerConfig) == 72, "SvxSamplerConfig 必须严格为 72 字节");
static_assert(sizeof(SvxDepthFrameConfig) == 64, "SvxDepthFrameConfig 必须严格为 64 字节");
static_assert(sizeof(SvxDepthFrameIO) == 96, "SvxDepthFrameIO 在 64 位平台必须严格为 96 字节");
static_assert(sizeof(SvxLlamaBatch) == 56, "SvxLlamaBatch 必须与 llama.cpp b8683 布局一致（56 字节）");

namespace svx::detail {

struct CublasVtable {
    int32_t (*cuda_malloc)(void** dev_ptr, size_t size);
    int32_t (*cuda_free)(void* dev_ptr);
    int32_t (*cuda_memcpy_async)(void* dst, const void* src, size_t count, int32_t kind, void* stream);
    int32_t (*cuda_stream_synchronize)(void* stream);
    int32_t (*cublas_create_v2)(void** handle);
    int32_t (*cublas_destroy_v2)(void* handle);
    int32_t (*cublas_set_stream_v2)(void* handle, void* stream);
    int32_t (*cublas_set_math_mode)(void* handle, int32_t mode);
    int32_t (*cublas_sgemm_v2)(
        void* handle,
        int32_t transa,
        int32_t transb,
        int32_t m,
        int32_t n,
        int32_t k,
        const float* alpha,
        const void* A,
        int32_t lda,
        const void* B,
        int32_t ldb,
        const float* beta,
        void* C,
        int32_t ldc);
};

namespace {

std::mutex g_loader_mutex;
bool g_llama_bound = false;
SvxLlamaVtable g_llama_vtable{};
bool g_cublas_bound = false;
CublasVtable g_cublas_vtable{};

/* 跨平台动态符号查询辅助：失败返回 nullptr，不抛出异常。 */
void* lookup_symbol(void* module_handle, const char* symbol_name) {
#if defined(_WIN32)
    if (module_handle == nullptr) {
        return nullptr;
    }
    FARPROC proc = GetProcAddress(static_cast<HMODULE>(module_handle), symbol_name);
    void* result = nullptr;
    static_assert(sizeof(result) == sizeof(proc), "函数指针尺寸不匹配");
    std::memcpy(&result, &proc, sizeof(result));
    return result;
#else
    void* handle = (module_handle != nullptr) ? module_handle : RTLD_DEFAULT;
    return dlsym(handle, symbol_name);
#endif
}

template <typename FnPtr>
bool resolve_fn(void* module_handle, const char* symbol_name, FnPtr* out_fn) {
    void* raw = lookup_symbol(module_handle, symbol_name);
    if (raw == nullptr) {
        *out_fn = nullptr;
        return false;
    }
    static_assert(sizeof(FnPtr) == sizeof(void*), "函数指针必须与 void* 等宽");
    std::memcpy(out_fn, &raw, sizeof(FnPtr));
    return true;
}

#if defined(_WIN32)
void* find_loaded_module(const char* const* names, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        HMODULE mod = GetModuleHandleA(names[i]);
        if (mod != nullptr) {
            return static_cast<void*>(mod);
        }
    }
    return nullptr;
}
#endif

} /* namespace */

/* 内部查询接口：线程安全拷贝当前已绑定的 llama 函数表。 */
bool get_llama_vtable(SvxLlamaVtable* out_vtable) {
    if (out_vtable == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_loader_mutex);
    if (!g_llama_bound) {
        return false;
    }
    *out_vtable = g_llama_vtable;
    return true;
}

/* 内部查询接口：线程安全拷贝当前已绑定的 cuBLAS 函数表。 */
bool get_cublas_vtable(CublasVtable* out_vtable) {
    if (out_vtable == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_loader_mutex);
    if (!g_cublas_bound) {
        return false;
    }
    *out_vtable = g_cublas_vtable;
    return true;
}

} /* namespace svx::detail */

#if defined(_WIN32)
#  define SVX_BUILD_OS "windows"
#elif defined(__linux__)
#  define SVX_BUILD_OS "linux"
#elif defined(__APPLE__)
#  define SVX_BUILD_OS "macos"
#else
#  define SVX_BUILD_OS "unknown"
#endif

#if defined(_M_X64) || defined(__x86_64__)
#  define SVX_BUILD_ARCH "x86_64"
#elif defined(_M_ARM64) || defined(__aarch64__)
#  define SVX_BUILD_ARCH "arm64"
#else
#  define SVX_BUILD_ARCH "unknown"
#endif

#if defined(_MSC_VER)
#  define SVX_BUILD_COMPILER "msvc"
#elif defined(__clang__)
#  define SVX_BUILD_COMPILER "clang"
#elif defined(__GNUC__)
#  define SVX_BUILD_COMPILER "gcc"
#else
#  define SVX_BUILD_COMPILER "unknown"
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#  define SVX_BUILD_SIMD "avx2+fma"
#else
#  define SVX_BUILD_SIMD "scalar"
#endif

extern "C" {

SVX_API uint32_t svx_abi_version(void) {
    return SVX_ABI_VERSION;
}

SVX_API const char* svx_build_info(void) {
    return "streamvox_core abi=1 llama=b8683 os=" SVX_BUILD_OS
           " arch=" SVX_BUILD_ARCH
           " compiler=" SVX_BUILD_COMPILER
           " simd=" SVX_BUILD_SIMD;
}

SVX_API int32_t svx_bind_llama(void* llama_handle) {
    void* resolved_handle = llama_handle;
#if defined(_WIN32)
    if (resolved_handle == nullptr) {
        static const char* const kLlamaNames[] = {"llama.dll"};
        resolved_handle = svx::detail::find_loaded_module(kLlamaNames, 1);
        if (resolved_handle == nullptr) {
            return SVX_ERR_NOT_BOUND;
        }
    }
#endif

    SvxLlamaVtable candidate{};
    candidate.struct_size = static_cast<uint32_t>(sizeof(SvxLlamaVtable));
    int32_t resolved_count = 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_batch_init", &candidate.llama_batch_init) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_batch_free", &candidate.llama_batch_free) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_decode", &candidate.llama_decode) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_get_logits_ith", &candidate.llama_get_logits_ith) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_get_embeddings_ith", &candidate.llama_get_embeddings_ith) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_get_memory", &candidate.llama_get_memory) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(resolved_handle, "llama_memory_clear", &candidate.llama_memory_clear) ? 1 : 0;

    if (resolved_count == 0 && llama_handle == nullptr) {
        return SVX_ERR_NOT_BOUND;
    }
    if (resolved_count != 7) {
        return SVX_ERR_ABI_MISMATCH;
    }

    std::lock_guard<std::mutex> lock(svx::detail::g_loader_mutex);
    svx::detail::g_llama_vtable = candidate;
    svx::detail::g_llama_bound = true;
    return SVX_OK;
}

SVX_API int32_t svx_bind_llama_vtable(const SvxLlamaVtable* vtable) {
    if (vtable == nullptr) {
        std::lock_guard<std::mutex> lock(svx::detail::g_loader_mutex);
        svx::detail::g_llama_vtable = SvxLlamaVtable{};
        svx::detail::g_llama_bound = false;
        return SVX_OK;
    }
    if (vtable->struct_size != sizeof(SvxLlamaVtable)) {
        return SVX_ERR_ABI_MISMATCH;
    }
    if (vtable->llama_batch_init == nullptr ||
        vtable->llama_batch_free == nullptr ||
        vtable->llama_decode == nullptr ||
        vtable->llama_get_logits_ith == nullptr ||
        vtable->llama_get_embeddings_ith == nullptr ||
        vtable->llama_get_memory == nullptr ||
        vtable->llama_memory_clear == nullptr) {
        return SVX_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lock(svx::detail::g_loader_mutex);
    svx::detail::g_llama_vtable = *vtable;
    svx::detail::g_llama_bound = true;
    return SVX_OK;
}

SVX_API int32_t svx_bind_cublas(void* cudart_handle, void* cublas_handle) {
    void* rt_handle = cudart_handle;
    void* blas_handle = cublas_handle;
#if defined(_WIN32)
    if (rt_handle == nullptr) {
        static const char* const kCudartNames[] = {"cudart64_12.dll", "cudart64_110.dll"};
        rt_handle = svx::detail::find_loaded_module(kCudartNames, 2);
    }
    if (blas_handle == nullptr) {
        static const char* const kCublasNames[] = {"cublas64_12.dll", "cublas64_11.dll"};
        blas_handle = svx::detail::find_loaded_module(kCublasNames, 2);
    }
    if (rt_handle == nullptr || blas_handle == nullptr) {
        return SVX_ERR_NOT_BOUND;
    }
#endif

    svx::detail::CublasVtable candidate{};
    int32_t resolved_count = 0;
    resolved_count += svx::detail::resolve_fn(rt_handle, "cudaMalloc", &candidate.cuda_malloc) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(rt_handle, "cudaFree", &candidate.cuda_free) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(rt_handle, "cudaMemcpyAsync", &candidate.cuda_memcpy_async) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(rt_handle, "cudaStreamSynchronize", &candidate.cuda_stream_synchronize) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(blas_handle, "cublasCreate_v2", &candidate.cublas_create_v2) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(blas_handle, "cublasDestroy_v2", &candidate.cublas_destroy_v2) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(blas_handle, "cublasSetStream_v2", &candidate.cublas_set_stream_v2) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(blas_handle, "cublasSetMathMode", &candidate.cublas_set_math_mode) ? 1 : 0;
    resolved_count += svx::detail::resolve_fn(blas_handle, "cublasSgemm_v2", &candidate.cublas_sgemm_v2) ? 1 : 0;

    if (resolved_count == 0 && cudart_handle == nullptr && cublas_handle == nullptr) {
        return SVX_ERR_NOT_BOUND;
    }
    if (resolved_count != 9) {
        return SVX_ERR_ABI_MISMATCH;
    }

    std::lock_guard<std::mutex> lock(svx::detail::g_loader_mutex);
    svx::detail::g_cublas_vtable = candidate;
    svx::detail::g_cublas_bound = true;
    return SVX_OK;
}

} /* extern "C" */
