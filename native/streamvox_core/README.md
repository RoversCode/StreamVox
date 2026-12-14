# `streamvox_core` — Phase 2 纯 C-ABI 原生紧循环库

`streamvox_core` 是 StreamVox Phase 2 的可选原生加速共享库（Windows `streamvox_core.dll` / Linux `libstreamvox_core.so`），用于将高频多码本深度解码循环、离散采样、FP32 拆头投影与 GGML Q8_0 原始块直算 GEMV 下沉至单次 C-ABI 调用，消除 Python 侧每帧十余次 `ctypes` 往返与临时数组分配。

## 架构红线

1. **零 Python ABI 绑定**：纯 C11/C++17 共享库，严禁引入 `Python.h` 或编译 `.pyd`，完全兼容 `cp312-none-win_amd64` 发行契约。
2. **零外部推理库静态链接**：绝不静态链接 `llama.lib`、`cudart`、`cublas` 或 `python312.lib`。运行期通过 `GetModuleHandleA`/`GetProcAddress`（Windows）或 `dlsym`（Linux）直接从宿主进程已加载的 `llama.dll/.so`（`b8683`）及可选 CUDA/cuBLAS 库动态解析符号。
3. **可选透明降级**：未安装 `streamvox_core` 时，SDK 无感回退至现有纯 Python / NumPy / cuBLAS 实现。

## 冻结 C-ABI v1 摘要

头文件：[include/streamvox_core.h](include/streamvox_core.h)

| 结构体 | 大小（x86_64） | 对齐 | 说明 |
| --- | ---: | ---: | --- |
| `SvxSamplerConfig` | 72 字节 | 8 字节 | 采样温度、top-k/p、min-p、重复惩罚、CFG、RAS、切片与 RNG 状态 |
| `SvxDepthFrameConfig` | 64 字节 | 4 字节 | 深度步数、预填充长度、分支数、输出头模式（0/1/2）、步进模式（0/1）、EOS 早停与步长 |
| `SvxDepthFrameIO` | 96 字节 | 8 字节 | `llama_ctx`、预填充嵌入、拆头权重/偏置、嵌入表、输出码本与累加缓冲 |
| `SvxLlamaBatch` | 56 字节 | 8 字节 | 与 `llama.cpp b8683` `llama_batch` 逐字段一致的 C 镜像 |

导出符号（`extern "C" SVX_API`）：

- 元信息与动态绑定：`svx_abi_version`、`svx_build_info`、`svx_bind_llama`、`svx_bind_llama_vtable`、`svx_bind_cublas`
- 采样与矩阵原语：`svx_sample_logits_f32`、`svx_linear_f32`、`svx_dequant_q8_0_gemv`、`svx_gather_sum_f32`
- 深度紧循环工作区：`svx_depth_workspace_create`、`svx_depth_workspace_destroy`、`svx_depth_decode_frame`

## 本地构建与测试

### Windows（MSVC x64 + CMake）

```powershell
cmake -S native/streamvox_core -B build/streamvox_core -A x64 -DSVX_ENABLE_AVX2=ON -DSVX_BUILD_TESTS=ON
cmake --build build/streamvox_core --config Release
ctest --test-dir build/streamvox_core -C Release --output-on-failure
```

若本机仅有 VS 2022 BuildTools（无 CMake），可在 `vcvars64.bat` 环境下直接用 `cl.exe` 编译并运行单测：

```cmd
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cl /nologo /std:c++17 /O2 /arch:AVX2 /W4 /utf-8 /EHsc /LD /DSVX_CORE_BUILDING_DLL ^
   /Inative\streamvox_core\include ^
   native\streamvox_core\src\abi_loader.cpp ^
   native\streamvox_core\src\sampler.cpp ^
   native\streamvox_core\src\gemv_ops.cpp ^
   native\streamvox_core\src\depth_loop.cpp ^
   /Fe:build\streamvox_core.dll /link /IMPLIB:build\streamvox_core.lib
cl /nologo /std:c++17 /O2 /W4 /utf-8 /EHsc ^
   /Inative\streamvox_core\include ^
   native\streamvox_core\tests\test_core.cpp ^
   build\streamvox_core.lib /Fe:build\streamvox_core_tests.exe
build\streamvox_core_tests.exe
```

静态导入表门禁（不得出现 `python312.dll`、`llama.dll`、`cudart*`、`cublas*`）：

```cmd
dumpbin /dependents build\streamvox_core.dll
dumpbin /exports build\streamvox_core.dll
```

### Linux（GCC/Clang x86_64 + CMake）

```bash
cmake -S native/streamvox_core -B build/streamvox_core -DCMAKE_BUILD_TYPE=Release -DSVX_ENABLE_AVX2=ON -DSVX_BUILD_TESTS=ON
cmake --build build/streamvox_core --parallel
ctest --test-dir build/streamvox_core --output-on-failure
ldd build/streamvox_core/bin/libstreamvox_core.so
nm -D --defined-only build/streamvox_core/bin/libstreamvox_core.so
```

## 运行期接入

将编译产物放到 `streamvox/bin/streamvox_core.dll`（Linux 为 `streamvox/bin/libstreamvox_core.so`），或通过环境变量 `STREAMVOX_CORE_LIB` 指向库文件路径即可自动启用。
