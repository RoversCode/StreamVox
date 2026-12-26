# 构建、测试与发行

[返回 README](../README.md) · [使用文档](usage.md) · [模型适配](model-adapter-guide.md)

本页覆盖 StreamVox 从源码开发、分层测试、离线资产转换门禁到 Windows 发行归档的完整流程。开发环境运行 SDK 源码与单测，离线导出环境承载需要 Torch 的上游参考转换，发行环境从确定的源码提交构建归档，三者依赖边界相互独立。

StreamVox 3.2.0 的 [Apple Silicon 构建](macos.md) 使用 Metal 和 MLX。以下 Windows 发行流程面向 **Windows x64 / CPython 3.12**，Python 模块以可读源码分发，平台标签固定为 **`cp312-none-win_amd64`**（`none` 表示无 CPython 扩展 ABI 依赖，`win_amd64` 对应随包分发的原生动态库）。源码归档（sdist）携带同一套 DLL，可在同类环境中直接重建 wheel。Linux x86_64 直接从仓库源码与 Linux `.so` 共享库运行。

## 仓库结构与分支策略

项目唯一源码仓库为 `RoversCode/StreamVox`，维护 `dev` 与 `master` 两个分支。日常开发与文档改动提交到 `dev`，验证通过后向 `master` 发起 PR；合并后将 `master` 快进同步回 `dev`，维护者再选择确定的 `master` 提交执行发行构建。[源码仓库](https://github.com/RoversCode/StreamVox) · [参与贡献](../CONTRIBUTING.md)

当前五层架构源码目录布局：

```text
streamvox/
  __init__.py                # 顶层公开导出与 OpenMP 幂等兼容注入
  engine.py                  # TTSEngine 统一门面
  variants.py                # 公开版本、安装 ID 和音色兼容的基础模型名
  breeze_realtime/           # Apple 实时版的离线校准、转换、Metal 投影和命令行
  backends/                  # Layer 1：device/cuda/core_native.py/llama(runtime,lora)/ort(session,graph_runner,lora)
  stages/                    # Layer 2：autoregressive/depth_predictor/flow_dit/prefix_cache/sampler/gpu_ops/vocoder
  pipeline/                  # Layer 3：chunking/scheduler(UnifiedStreamingPipeline)/telemetry
  families/                  # Layer 4：base/registry/builtin/text_processing + 5 大模型家族与 config/*.yaml
  assets/                    # Layer 5：model_bundle/voice_bundle/voice_store/download/pinned_download/safetensors_io
  utils/                     # 日志、Mel 与计时工具
  bin/                       # Windows 原生 llama.cpp DLL（公开 Git 省略，由 native_assets 恢复；允许共存可选 streamvox_core）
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
  benchmark_streamvox_models.py / resource_probe.py / regenerate_manifest.py
tests/                       # 分层单测、原生核心桥接、家族单测与发行契约测试
docs/                        # 使用指南、模型指南、进阶优化、架构文档与实测记录
```

## macOS 开发环境

Apple Silicon 支持从源码运行及本地 wheel 打包。参见 [macOS 指南](macos.md)。Mac 归档按目标架构单独构建和核验，Windows 发布流程保持原有平台检查。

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

# 五大模型家族与离线资产转换工具单测
uv run --no-sync python -m pytest tests/test_family_qwen3.py tests/test_family_s2_pro.py tests/test_family_breeze.py tests/test_family_voxcpm2.py tests/test_family_moss.py tests/test_convert_assets.py -q
```

各测试分组的覆盖范围：

| 测试组 | 代表文件 | 验证内容 |
| --- | --- | --- |
| 发行与公开契约 | `test_release_contract.py`、`test_open_source_runtime.py`、`test_release_artifacts.py`、`test_no_torch_runtime.py` | `cp312-none-win_amd64` 标签、extras 边界、`MANIFEST.in` 实证记录与 `native/streamvox_core/` 源码声明、离线流式与提前关闭释放、零 Torch 运行依赖。 |
| Layer 1–3 与 Layer 5 | `test_backends_layer.py`、`test_core_native.py`、`test_stages_pipeline.py`、`test_assets_layer.py`、`test_explicit_backend.py` | 设备与 `PrecisionPolicy` 解析、cuBLAS `GpuLinearOps`、`streamvox_core` 纯 C-ABI 桥接与自动降级、GGUF/ORT LoRA 池、`PrefixKVCache` 指纹防污染、`UnifiedStreamingPipeline` 取消排空、ModelBundle v2 与 VoiceBundle v2。 |
| Layer 4 家族与集成 | `test_family_*.py`、`test_engine_integration.py`、`test_breeze_*.py`、`test_s2_deterministic_codec.py` | 6 个内置模型规格、参数校验、多 LoRA 叠加、Breeze `[S0..S9]`+CFG 共存、S2-Pro tail-aware 首包与确定性编解码。 |
| 离线资产转换 | `test_convert_assets.py` | `moss-to-gguf`、`split-gguf-heads`、`onnx-cuda-bf16`、`pack-breeze` 参数解析、字节对齐与验证门禁。 |

工具与 CLI 入口快速检查：

```powershell
uv run --no-sync python -m example.synthesize --help
uv run --no-sync python -m tools.convert_assets.cli --help
uv run --no-sync python -m streamvox.assets.voice_bundle --help
uv run --no-sync python tools/benchmark_streamvox_models.py --help
```

## 离线资产转换与验证门禁

`tools.convert_assets.cli` 的四个子命令均内建 `--verify` 数值/字节验证门禁，转换失败或未达阈值直接非零退出；所有转换均保持原始模型目录不动。详细用法见 [离线权重优化指南](asset-optimization.md)，完整实测结果归档于 [performance-phase1.json](performance-phase1.json)。

| 子命令 | 适用对象 | `--verify` 验证门禁 | 实测通过结果 |
| --- | --- | --- | --- |
| `moss-to-gguf` | MOSS ONNX → `starcoder2` GGUF | ONNX vs llama.cpp 全局隐藏态余弦相似度（F16 `>= 0.9999`，Q8_0 `>= 0.999`）+ 局部解码检查 | F16: `0.99999996`；Q8_0: `0.999975` |
| `onnx-cuda-bf16` | VoxCPM2 `locdit`/`locenc`、Breeze `text_encoder_trunk` | ORT 1.21.1 `CUDAExecutionProvider` FP32 vs BF16 实测余弦相似度 `>= 0.999` 且输出全有限 | LocDiT: `0.999980`；LocEnc: `0.999945`；Breeze 文本主干: `0.999901` |
| `split-gguf-heads` | S2-Pro Slow、Qwen3 Predictor、Breeze Depth | llama.cpp `b8683` 加载瘦身 GGUF + 外置头对拍，余弦相似度 `>= 0.9999` | S2-Pro: `1.000000`（`max_abs=0.0`）；Qwen3 0.6B/1.7B: `0.999934` / `0.999991`；Breeze Depth: `0.999994` |
| `pack-breeze` | Breeze 290 碎片权重合并为 ModelBundle v2 | 逐张量核对全部 290 个权重的字节级 SHA256 等价性 | 290/290 字节等价，文件数 316 → 23 |

## 发行构建

发行输入包含确定的公开 `master` 40 位提交号、Windows x64 CPython 3.12 环境与固定原生归档：

```powershell
git rev-parse HEAD
git status --short

# 生成 wheel 与 sdist
uv run --no-sync python -m streamvox.package_release --project-root . --python .venv/Scripts/python.exe --source-commit <公开仓库40位提交> --native-cache .artifacts/native/b8683

# 或一次性生成构建产物、SHA256SUMS.txt 与 release-metadata.json
uv run --no-sync python -m streamvox.release_matrix --project-root . --python .venv/Scripts/python.exe --source-commit <公开仓库40位提交> --native-cache .artifacts/native/b8683
```

`package_release` 会核对解释器平台、要求 `--source-commit` 精确等于 `HEAD` 且无已跟踪未提交修改、经 `git archive` 导出干净源码至暂存目录、恢复固定原生 DLL 后执行 `python -m build --sdist --wheel --no-isolation`，并审计 Python 源码摘要、三种 llama 后端、许可材料与平台标签，最终产出 `streamvox-3.2.0-cp312-none-win_amd64.whl` 与 `streamvox-3.2.0.tar.gz`。

发布前检查与干净环境验收：

```powershell
uv run --no-sync python -m twine check dist/windows-py312/3.2.0/artifacts/*
```

1. 在干净 Windows x64 CPython 3.12 环境中安装最终 wheel 及选定 ONNX 依赖组，核对导入路径、原生 DLL、依赖边界与示例入口；
2. 准备目标模型目录与合法参考音频，在目标后端完成端到端流式合成并记录输出与资源峰值；
3. 解包最终 sdist，在干净构建环境中运行 `python -m build --wheel`，验证重建 wheel 仍产出相同标签 `cp312-none-win_amd64` 且功能一致。

## 可选原生核心（`streamvox_core`）分发契约

当前发行包通过 `tests/test_release_contract.py` 强制守护 `cp312-none-win_amd64` 标签：所有自有逻辑以可读 Python 源码发布，不编译 CPython 扩展模块（`.pyd` / `.so` C-API 扩展）。

可选纯 C-ABI 原生加速层的 C++17 源码位于 [native/streamvox_core/](../native/streamvox_core/README.md)，Python `ctypes` 桥接位于 `streamvox/backends/core_native.py`。`DepthPredictorStage`、`SplitHeadProjector`、`UnifiedSampler` 与四个离散深度家族（Qwen3、Breeze、S2-Pro、MOSS-TTS-Nano）会在初始化时自动探测 `load_native_core()`，可用时启用单次整帧 C 紧循环与原始 Q8_0 拆头 GEMV；Windows/Linux 双平台构建、CTest 与静态导入表门禁由 `.github/workflows/build-streamvox-core.yml` 自动化守护，并严格遵守以下分发契约：

1. **纯 C-ABI 边界**：所有导出符号采用稳定 `extern "C"` 接口（冻结 C-ABI v1），仅通过 `ctypes` 从 Python 加载，**严禁链接 `python312.lib`、`llama.dll`、`cudart`、`cublas` 或引入 pybind11 / Cython / CPython C-API 扩展**；
2. **维持 `cp312-none-win_amd64` 标签**：`setup.py` 的 `StreamVoxBdistWheel` 继续保持 `none` ABI 标签，确保单份原生库不绑定 CPython 内部结构体布局；
3. **独立可选清单与零开销优雅降级**：`streamvox_core` 产物与摘要由独立可选清单 `streamvox-core-manifest.json` 单独记录，**绝不纳入**必选的 `NATIVE_DLL_SHA256` 与 `streamvox/bin/native-manifest.json`；`streamvox.native_assets` 放行 `streamvox_core.dll` / `libstreamvox_core.so` / `streamvox-core-manifest.json` 在 `streamvox/bin/` 中的旁路共存；缺失或 ABI 不匹配时自动无感回退至等价的纯 Python / NumPy / cuBLAS 实现。

## 模型资源测试

`tools/benchmark_streamvox_models.py` 通过公开 `TTSEngine` 入口测量初始化、音色准备、首包延迟、完整合成耗时及物理 GPU 显存 / 进程内存峰值：

```powershell
uv run --no-sync python tools/benchmark_streamvox_models.py --model ckpts/voxcpm2-gguf --model-key voxcpm2 --physical-gpu-index 0 --skip-make-prompt --stream-kwargs-json '{"mode":"text","control_text":"清晰、平静的成年女声。"}'
```

报告默认写入 `tests/output/`。每份基准记录应同时保存模型目录清单摘要、SDK 提交、llama.cpp 版本、硬件环境、实际后端、`PrecisionPolicy`、输入文本、参考长度、采样参数与预热策略。

## 当前验收边界

单元测试、安装验收、转换数值门禁、人工试听与性能测量分别回答不同问题，每类结论均须附带模型版本、精度策略、后端与输入范围：

- **全家族基准与转换记录**：覆盖 5 大家族共 10 项离线资产转换与 17 个隔离基准用例（RTX 4090 + i7-13700KF，Windows 11），详细记录见 [performance-phase1.json](performance-phase1.json)。
- **Breeze Q8_0 有损任务验收**：已完成固定语料内容复核与人工试听，同时保留严格数值超限审计（`strict_numerical_gates_passed=false`、`numerical_equivalence_claimed=false`），未宣称 Q8_0 数学等价。[Breeze Q8 性能](models/breeze-tts-2.md#5-当前-q8-性能) · [原始验收记录](models/breeze-tts-2-validation.json)
- 更换权重版本、计算后端、精度策略、长上下文或新硬件后，应针对受影响维度重新执行验证与试听。


### 组合 Windows 与 macOS 发行包

在最终 master 提交上手动运行已有的 `Build streamvox_core` 工作流，勾选 `windows_sdk`。该选项单独在 Windows x64 上构建并检查 SDK wheel 和 sdist，附件保存在本次运行的 `streamvox-windows-sdk` 产物中。默认的原生核心工作流不受影响。

把 Windows 产物解压到一个空目录，例如 `.artifacts/windows`。在相同提交的 Apple Silicon 工作区运行下列命令。工具分别检查 Windows 与 macOS 包中的 Python 源码、原生库及许可，再把三个包与统一的摘要清单输出到新的目录。

```sh
.venv/bin/python -m tools.assemble_release --windows .artifacts/windows --outdir dist/combined
```
