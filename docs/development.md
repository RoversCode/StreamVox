# 构建、测试与发行

[返回 README](../README.md) · [使用文档](usage.md) · [模型适配](model-adapter-guide.md)

StreamVox 3.4.0 提供 Windows x64 和 macOS 15+ arm64 的 CPython 3.12 wheel。Windows 归档携带 DLL，Mac 归档携带支持 Metal 的 llama.cpp 动态库。自有 Python 模块以可读源码分发。源码发行包（sdist）含 Windows 运行库，Linux x86_64 请从 Git 仓库配合 Linux 共享库运行。

[开发环境](#macos-开发环境) · [测试命令](#测试矩阵与验证命令) · [模型资源测试](#模型资源测试) · [发行构建](#发行构建) · [模型仓库维护](modelscope-hub-cheatsheet.md)

## 仓库结构与分支策略

项目唯一源码仓库为 `RoversCode/StreamVox`，维护 `dev` 与 `master` 两个分支。日常开发与文档改动提交到 `dev`，验证通过后向 `master` 发起 PR；合并后将 `master` 快进同步回 `dev`，维护者再选择确定的 `master` 提交执行发行构建。[源码仓库](https://github.com/RoversCode/StreamVox) · [参与贡献](../CONTRIBUTING.md)

当前五层架构源码目录布局：

```text
streamvox/
  __init__.py                # 顶层公开导出与 OpenMP 幂等兼容注入
  engine.py                  # TTSEngine 统一门面
  variants.py                # 公开版本、安装 ID 和音色兼容的基础模型名
  realtime.py                # 记录起播和供音缺口，评估持续播放
  breeze_realtime/           # Apple 实时版的离线校准、转换、Metal 投影和命令行
  backends/                  # Layer 1：device/cuda/core_native.py/llama(runtime,lora)/ort(session,graph_runner,lora)
  stages/                    # Layer 2：autoregressive/depth_predictor/flow_dit/prefix_cache/sampler/gpu_ops/vocoder
  pipeline/                  # Layer 3：chunking/scheduler(UnifiedStreamingPipeline)/telemetry
  families/                  # Layer 4：base/registry/builtin/text_processing + 7 个模型家族与 config/*.yaml
  assets/                    # Layer 5：model_bundle/voice_bundle/voice_store/download/pinned_download/safetensors_io
  utils/                     # 日志、Mel 与计时工具
  bin/                       # 平台原生运行库，未收入 Git，由对应平台的准备工具恢复
  build_matrix.py / package_release.py / release_matrix.py / native_assets.py ...
native/
  streamvox_core/            # 可选纯 C-ABI 原生紧循环加速库源码（CMakeLists.txt、include/、src/、tests/）
.github/
  workflows/
    build-streamvox-core.yml # Windows/Linux streamvox_core CI 编译、导入表门禁与 Release 清单组装
tools/
  convert_assets/            # 零额外依赖离线资产转换 CLI（4 个子命令）
  breeze_reference/          # Breeze 独立 Torch 导出与数值对照工具
  voxcpm2_reference/         # VoxCPM2 参考导出与 LocDiT 对照工具
  apple_eval/                # Apple 逐包采集、资源、音质和精度对照
  benchmark_macos.py / benchmark_windows.py   # 单进程流式时序与平台资源测量
  benchmark_streamvox_models.py / resource_probe.py  # Linux 进程树资源测量
  build_macos_wheel.py / assemble_release.py / attach_windows_release.py
tests/                       # 分层单测、原生核心桥接、家族单测与发行契约测试
docs/                        # 使用指南、模型指南、进阶优化、架构文档与实测记录
```

## macOS 开发环境

依照 [macOS 指南](macos.md#安装)准备源码环境和 Metal 运行库。评测正式包时在独立环境运行，并检查 `streamvox.__file__`，防止工作区源码覆盖已安装的 wheel。

3.2.0 增加 `TTSEngine(..., variant=...)`、`engine.model_id`、`list_model_variants()` 和 `breeze-realtime` 命令。模型清单里的 `min_sdk` 记录该权重格式所需的最低 SDK 版本，和新接口引入的版本分别维护。只调整计算内核时无需重发相同的权重。

用已安装的实时版运行下列测试，覆盖版本选择、固定下载、专用投影与通用投影的数值对照、打断后继续合成以及本地启动器。

```sh
STREAMVOX_BREEZE_REALTIME_TEST="${STREAMVOX_HOME:-$HOME/.streamvox}/ckpts/breeze-tts-2-realtime-apple" \
  .venv/bin/python -m pytest -q tests/test_apple_realtime_selection.py tests/test_breeze_realtime*.py
```

没有本地检查点时可省略环境变量，真机模型测试会跳过。速度和音质需要另做[同机对照](models/breeze-tts-2-realtime.md#复测)。

## Windows 开发环境

在仓库根目录同步 CPython 3.12 依赖并恢复固定版本原生 DLL：

```powershell
git clone https://github.com/RoversCode/StreamVox.git
cd StreamVox
uv sync --locked --managed-python --extra cpu --group dev
uv run --no-sync python -m streamvox.native_assets --project-root .
```

如需开发 NVIDIA CUDA 全链路或 DirectML + llama CUDA 组合，按需替换 extra（`cpu`、`directml`、`onnx-cuda` 三选一，`llama-cuda` 可与其中任意一组组合）：

```powershell
# 全 CUDA 开发环境
uv sync --locked --managed-python --extra onnx-cuda --extra llama-cuda --group dev

# DirectML ONNX + CUDA llama 开发环境
uv sync --locked --managed-python --extra directml --extra llama-cuda --group dev
```

SDK 运行环境始终保持**无 PyTorch 依赖**（由 `tests/test_no_torch_runtime.py` 守卫）。上游导出与参考对照工具放在独立虚拟环境中，例如 Breeze 参考导出使用 `tools/breeze_reference/requirements.txt`。[Breeze 上游导出](models/breeze-tts-2.md#6-固定来源与上游导出高级)

## Linux 源码环境

Linux x86_64 使用 `uv sync --no-install-project` 安装依赖（Linux 通过共享库运行源码），直接从仓库根目录导入源码。预编译 `.so` 共享库下载见 [README Linux 安装](../README.md#linux-x86_64从源码运行)。

```bash
uv sync --locked --python 3.12 --managed-python --extra cpu --group dev --no-install-project
source .venv/bin/activate
python -m example.synthesize --help
python -m pytest tests/test_release_artifacts.py -q
```

## Linux 原生库自编译（可选）

需要 Linux CUDA 后端、定制 CPU 指令集或适配系统库版本时，可从固定提交 `b8683` 编译共享库：

```bash
sudo apt-get install -y build-essential cmake ninja-build pkg-config
git clone --depth 1 --branch b8683 https://github.com/ggml-org/llama.cpp.git .artifacts/llama.cpp
test "$(git -C .artifacts/llama.cpp rev-parse HEAD)" = "d0a6dfeb28a09831d904fc4d910ddb740da82834"

cmake -S .artifacts/llama.cpp -B .artifacts/llama.cpp/build-cpu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF \
  -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build .artifacts/llama.cpp/build-cpu --parallel 4

mkdir -p streamvox/bin
cp -a .artifacts/llama.cpp/build-cpu/bin/lib*.so* streamvox/bin/
export LD_LIBRARY_PATH="$PWD/streamvox/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

CUDA / Vulkan 构建分别在独立 `build-cuda` / `build-vulkan` 目录开启 `-DGGML_CUDA=ON` 或 `-DGGML_VULKAN=ON`，复制全部 `lib*.so*` 并保持公共库与后端库来自同一构建。[Linux 源码运行](../README.md#linux-x86_64从源码运行)

## Windows 原生运行库

`streamvox.native_assets` 从官方 llama.cpp `b8683`（提交 `d0a6dfeb28a09831d904fc4d910ddb740da82834`）Windows 归档合并 CPU、CUDA、Vulkan 三套 DLL，并将归档自带 OpenMP 替换为固定版本 conda-forge LLVM OpenMP 15.0.5 的 `libomp.dll`（按 ggml 导入名保存为 `libomp140.x86_64.dll`），随后把来源与摘要写入 `streamvox/bin/native-manifest.json`。

```powershell
uv run --no-sync python -m streamvox.native_assets --project-root . --cache-dir .artifacts/native/b8683
```

缓存文件摘要不符或 `streamvox/bin/` 含未批准未知文件时工具会直接报错（放行旁路共存的可选 `streamvox_core` 动态库与 `streamvox-core-manifest.json`）。完整许可归属见 [第三方声明](../THIRD_PARTY_NOTICES.md) 与 [许可证目录](../third_party/licenses/)。

## 测试矩阵与验证命令

提交前先跑改动对应的分组测试，合并前在 Windows 运行全量套件：

```powershell
# 全量单测
uv run --no-sync python -m pytest tests -q

# 公开 API、发行标签与无 Torch 边界契约
uv run --no-sync python -m pytest tests/test_release_contract.py tests/test_open_source_runtime.py tests/test_no_torch_runtime.py -q

# 分层架构、可选原生核心桥接与引擎集成单测
uv run --no-sync python -m pytest tests/test_backends_layer.py tests/test_core_native.py tests/test_stages_pipeline.py tests/test_assets_layer.py tests/test_engine_integration.py -q

# 七个模型家族与离线资产转换工具单测
uv run --no-sync python -m pytest tests/test_family_qwen3.py tests/test_qwen_cuda_capture.py tests/test_family_s2_pro.py tests/test_family_breeze.py tests/test_family_voxcpm2.py tests/test_family_moss.py tests/test_convert_assets.py -q
uv run --no-sync python -m pytest tests/test_embedding_families.py tests/test_ming_stages.py tests/test_zonos3_stages.py tests/test_zonos3_reference.py tests/test_voice_benchmark.py tests/test_voice_cuda.py tests/test_upstream_checkpoints.py -q
```

各测试分组的覆盖范围：

| 测试组 | 代表文件 | 验证内容 |
| --- | --- | --- |
| 发行与公开契约 | `test_release_contract.py`、`test_open_source_runtime.py`、`test_release_artifacts.py`、`test_no_torch_runtime.py` | `cp312-none-win_amd64` 标签、extras 边界、`MANIFEST.in` 实证记录与 `native/streamvox_core/` 源码声明、离线流式与提前关闭释放、零 Torch 运行依赖。 |
| Layer 1–3 与 Layer 5 | `test_backends_layer.py`、`test_core_native.py`、`test_stages_pipeline.py`、`test_assets_layer.py`、`test_explicit_backend.py` | 设备与 `PrecisionPolicy` 解析、cuBLAS `GpuLinearOps`、`streamvox_core` 纯 C-ABI 桥接与自动降级、GGUF/ORT LoRA 池、`PrefixKVCache` 指纹防污染、`UnifiedStreamingPipeline` 取消排空、ModelBundle v2 与 VoiceBundle v2。 |
| Layer 4 家族与集成 | `test_family_*.py`、`test_engine_integration.py`、`test_breeze_*.py`、`test_s2_deterministic_codec.py` | [Qwen 同卡 CUDA 同步与图捕获互斥](windows-results.md#本机回归)、6 个内置模型规格、参数校验、多 LoRA 叠加、Breeze `[S0..S9]`+CFG 共存、S2-Pro tail-aware 首包与确定性编解码。 |
| 离线资产转换 | `test_convert_assets.py` | `moss-to-gguf`、`split-gguf-heads`、`onnx-cuda-bf16`、`pack-breeze` 参数解析、字节对齐与验证门禁。 |

工具与 CLI 入口快速检查：

```powershell
uv run --no-sync python -m example.synthesize --help
uv run --no-sync python -m tools.convert_assets.cli --help
uv run --no-sync python -m streamvox.assets.voice_bundle --help
uv run --no-sync python tools/benchmark_streamvox_models.py --help
```

### 声纹模型的真机测试

先下载 [ZONOS3](models/zonos3-mini.md) 和 [Ming](models/ming-3.0-tts.md) 的固定权重。两个平台都可用环境变量 `STREAMVOX_TEST_VOICE_WAV` 指向本地参考录音，`STREAMVOX_TEST_VOICE_TEXT` 提供准确转写，再运行 `python -m pytest tests/test_embedding_real.py -q`。测试会禁止网络连接，覆盖音色重载、中途取消、切换情绪、整句和流式结果一致性、Ming 续读与任务切换。

想复测完整参考，再将 `STREAMVOX_TEST_REFERENCE_BUNDLE` 设为已经安装的 ZONOS3 模型目录（含 `manifest.json`），预先装好[参考编码器和预设](models/zonos3-mini.md#离线安装)。这样会实际测试声纹和原声参考切换、混声、引导、解码上下文与提前解码。双平台的计时方法见[分模式实测](voice-modes.md#复测自己的录音)。

在 Windows NVIDIA 隔离环境中启用 CUDA 数值对照。下面的变量仅供当前测试进程使用，限制 BLAS 线程是为了让 NumPy 对照耗时可控。

```powershell
$env:STREAMVOX_TEST_CUDA = "1"
$env:OPENBLAS_NUM_THREADS = "4"
python -m pytest tests/test_voice_cuda.py tests/test_embedding_real.py -q -rs
```

未安装权重时，依赖权重的测试会跳过。检查跳过原因，再运行[首包和总实时率复测](voice-results.md)。路由检查和纯 Python 单测不能代替 GPU 上的真实合成。

## 离线资产转换与验证门禁

通用包的四个转换子命令、`--verify` 校验项和实测阈值统一见[离线权重优化指南](asset-optimization.md)。Apple 检查点的转换、复测和离线评估依赖见 [Apple 评测指南](apple-evaluation.md)。需要 PyTorch 的离线工具请另建环境。

## 发行构建

从确定的 `master` 提交构建，记录 40 位提交号。文档合入后，分支可能继续前移。复核已发布的版本请检出对应标签，并对照附件中的 `release-metadata.json`。

### Windows 构建与安装验证

在 GitHub Actions 手动运行 [Build streamvox_core (C-ABI v1)](../.github/workflows/build-streamvox-core.yml)，选择 `master` 并开启 `windows_sdk`，其余输入保留为空。检查运行的 `head_sha`。下载成功任务的 `streamvox-windows-sdk`，包含一个 Windows wheel、一个 sdist、`SHA256SUMS.txt` 和 `release-metadata.json`。

在 Windows 本地复核时，也可从已准备好的源码环境构建到独立目录。以下命令与工作流使用相同的发布入口。

```powershell
$commit = git rev-parse HEAD
git status --short
.\.venv\Scripts\python.exe -m streamvox.release_matrix --source-commit $commit --release-dir dist/windows-release
$packages = Get-ChildItem dist/windows-release -File | Where-Object { $_.Name -match '(\.whl|\.tar\.gz)$' }
.\.venv\Scripts\python.exe -m twine check --strict $packages.FullName
```

工作流在全新环境安装 Windows wheel，检查依赖、导入位置和原生库。要发布新的性能数据，还需在对应硬件上用真实模型[单独测量](#模型资源测试)。

### 组合 Windows 与 macOS 发行包

把 Windows 的四个文件解压到空目录 `.artifacts/windows`。在 Apple Silicon 上检出与 Windows 构建相同的提交，保持工作区干净。`--outdir` 需要指向尚未创建的目录。

```sh
.venv/bin/python -m tools.assemble_release --windows .artifacts/windows --outdir dist/combined
.venv/bin/python -m twine check --strict dist/combined/*.whl dist/combined/*.tar.gz
(cd dist/combined && shasum -a 256 -c SHA256SUMS.txt)
```

组合工具核对 Windows 包的来源与源码摘要，在本机生成 Mac wheel，并为三个包生成统一的校验文件和元数据。分别用正式包在隔离环境验证安装、后端和合成。检查 sdist 能否在 Windows 上重建相同平台标签的 wheel。

发布时让标签和 GitHub Release 指向构建提交。草稿中需要两个 wheel、sdist 和两份统一清单。若已上传 Mac wheel 及统一清单，可在同一工作流填写 `windows_run` 和 `release_tag`，用[附件核验工具](../tools/attach_windows_release.py)补齐同一提交的 Windows wheel 和 sdist。核验草稿后再公开。发布事件会另外构建 Windows、Linux 可选原生库及其独立清单。

## 可选原生核心（`streamvox_core`）分发契约

Windows wheel 标签为 `cp312-none-win_amd64`，Apple Silicon wheel 为 `cp312-none-macosx_15_0_arm64`。可选核心通过 C ABI 调用，两种 wheel 均不依赖 CPython 扩展 ABI。

C++17 源码见 [native/streamvox_core](../native/streamvox_core/README.md)，Python 通过 [ctypes](../streamvox/backends/core_native.py) 加载。CI 构建 Windows 和 Linux 库，执行 CTest 和导入表检查。`streamvox_core.dll`、`libstreamvox_core.so` 的摘要单独保存在 `streamvox-core-manifest.json`，不列入必需的 llama.cpp 运行库清单。核心缺失或 ABI 不匹配时，SDK 可以回退到对应的 Python、NumPy 或 cuBLAS 路径。

## 模型资源测试

从[跨平台首包示例](usage.md#测量首包与连续性)开始。固定 SDK、权重清单、硬件、实际后端、精度、参考音、文本、随机种子、预热和分包策略。每个模型使用独立进程，分别记录加载、建音色、首次请求和热请求。测量时直接消费音频，不在每一包到来时播放、写盘或打印。

- **Mac** 用 [benchmark_macos](macos.md#检查延迟和连续性)测单句，或按 [3.2.0 批量复测](apple-evaluation.md#复测-320-的首包与资源)记录多句时序和内存。MLX 分配、进程驻留内存与整机 GPU 内存有重叠。
- **Windows** 用 [benchmark_windows.py](../tools/benchmark_windows.py) 在独立进程中测量工作集峰值、CPU 占用、显存增量、整卡负载和功率。准备正式 wheel 和本地模型，按 [Windows 复测步骤](windows-results.md#本机复测)运行。CUDA 测试面向单张 NVIDIA 显卡，其他应用的占用也会反映在整卡读数中。
- **Linux** 可用 [benchmark_streamvox_models.py](../tools/benchmark_streamvox_models.py) 测量本地模型。[进程树 RSS 采样](../tools/resource_probe.py)读取 Linux `/proc`，在 Windows 和 macOS 上不能把返回的 0 当作有效内存数据。

```sh
.venv/bin/python tools/benchmark_streamvox_models.py \
  --model ckpts/voxcpm2-gguf --model-key voxcpm2 --physical-gpu-index 0 \
  --skip-make-prompt --text "请打开窗户。" \
  --stream-kwargs-json '{"mode":"text","control_text":"清晰、平静的成年女声。"}'
```

## 历史数据与验收范围

[3.2.0 Windows 正式包](performance-windows-3.2.0.json)和 [3.2.0 Mac 正式包](performance-macos-3.2.0.json)的克隆组使用相同的合成参考音、语料、种子、计时函数和缺口定义。以各自的 `wheel_sha256`、权重清单、分包方式和实际后端复核具体配置。

- [Windows 2.1.2 开发版](performance-phase1.json)保存 10 项离线转换和 17 个基准用例。`benchmark_cases` 包含每个进程的原始读数，`comparison_summary` 的不同条目可能引用不同启动条件。默认 Qwen、默认 S2-Pro 等早期用例的工作集采样失效，详见各自的 `measurement_note`。
- [Windows 2.0.0 基线](performance-2.0.0.json)只用于历史回归，没有采集内存峰值。
- [Breeze 通用 Q8 验收](models/breeze-tts-2-validation.json)保留了严格数值超限记录。任务试听、数值误差和吞吐分别核对。Apple 版本见[精度与声学对照](models/breeze-tts-2-realtime-results.md)。
