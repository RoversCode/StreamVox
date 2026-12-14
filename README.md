# StreamVox

StreamVox 是一套在本机运行的 Python 流式语音合成库。程序将目标文本、可选参考录音、音色描述或 LoRA 音色包交给 `TTSEngine`，引擎在单进程内以双流异步流水线逐块产出单声道 `float32` PCM 音频，可直接播放、推流或写入 WAV 文件。

项目内置 **Qwen3-TTS（0.6B / 1.7B）、S2-Pro、VoxCPM2、MOSS-TTS-Nano 和 Breeze TTS 2** 五大家族共 6 个模型入口。安装包仅提供运行代码和原生计算库，首次按模型名调用时自动下载并校验对应权重，之后全程离线运行。

当前发行版本为 **2.1.2（CPython 3.12）**。Windows x64 提供预编译 wheel（`cp312-none-win_amd64`），Linux x86_64 从源码运行。StreamVox 自有代码采用 Apache-2.0，模型权重和第三方组件按各自条款使用。[SDK 许可证](LICENSE) · [模型许可](docs/model-licenses.md)

## 文档导航

- [性能与资源占用](#性能与资源占用)
- [支持模型与选型](#支持模型与选型)
- [安装](#安装)（[Windows 发行包](#windows-发行包) · [Linux 源码运行](#linux-源码运行)）
- [快速开始](#快速开始)
- [后端选择](#后端选择)
- [完整使用文档](docs/usage.md)（[TTSEngine API](docs/usage.md#初始化与公开接口) · [LoRA 与 VoiceBundle v2](docs/usage.md#自定义音色与-lora-热切换voicebundle-v2) · [离线资产优化](docs/usage.md#离线最大效果资产优化)）
- [模型指南](#支持模型与选型)（[Qwen3-TTS](docs/models/qwen3-tts-clone.md) · [S2-Pro](docs/models/s2-pro.md) · [Breeze TTS 2](docs/models/breeze-tts-2.md) · [VoxCPM2](docs/models/voxcpm2.md) · [MOSS-TTS-Nano](docs/models/moss-tts-nano.md)）
- [接入新模型（五层架构指南）](docs/model-adapter-guide.md)
- [开发、测试与发行](docs/development.md)
- [模型许可与来源](docs/model-licenses.md) · [ModelScope 仓库维护](docs/modelscope-hub-cheatsheet.md) · [参与贡献](CONTRIBUTING.md)

## 主要特性

- **五层统一架构**：按 `backends` → `stages` → `pipeline` → `families` → `assets` 单向分层，统一管理 llama.cpp、ONNX Runtime、CUDA/cuBLAS、前缀 KV 缓存与采样器，核心运行路径零 PyTorch 依赖。
- **单进程双 CUDA Stream 异步流水线**：`UnifiedStreamingPipeline` 在主线程执行自回归/扩散生成、在独立持久声码器线程与第二条 CUDA Stream 上并行解码，彻底移除旧版跨进程 `multiprocessing(spawn)` Worker，不再强制要求脚本编写 `if __name__ == "__main__":` 入口守卫，同时消除多进程重复 CUDA Context 显存开销。
- **热插拔 LoRA 与 VoiceBundle v2**：同一常驻底座模型支持 L1 参考克隆（`create_voice`）、L2 多阶段 LoRA 动态热切换（`register_voice`、`preload_voice`、请求级多 `AdapterMount` 叠加与 `scale` 调节）以及 L2+L1 混合音色。`PrefixKVCache` 强制将 `adapter_fingerprint` 纳入缓存主键，杜绝跨音色 KV 污染。
- **离线最大效果资产转换**：内建零额外依赖工具链 `tools.convert_assets.cli`（`moss-to-gguf`、`split-gguf-heads`、`onnx-cuda-bf16`、`pack-breeze`），在不修改原始底座包的前提下生成旁路可选优化变体，由运行时按精度策略自动发现启用。
- **统一精度门禁与跨后端组合**：通过 `PrecisionPolicy`（`STRICT_FP32` / `LOSSLESS` / `NATIVE_BF16`）清晰区分严格对拍、默认无损加速与 CUDA BF16 门禁加速；支持按模型分别为 `llama_backend` 和 `onnx_provider` 指定 CPU / CUDA / DirectML / Vulkan，显式后端不可用时拒绝静默回退。
- **多语言与离线复用**：覆盖中、英、日、韩及多语种场景（具体语种与参数见各模型指南），支持按模型名自动下载校验或直接加载本地 ModelBundle 目录。

## 性能与资源占用

### 流式推理速度

下表汇总 **2026-12-14** 在 **Windows 11、NVIDIA GeForce RTX 4090 24 GB、Intel Core i7-13700KF（16 物理核 / 24 逻辑线程）、64 GB 内存** 上通过公开 `TTSEngine` API 测得的最新全家族单请求数据。每组在独立隔离进程中独占执行，预热 1 次后测量 3 次取中位数；表内同时对比**存量默认包（`LOSSLESS` 基线）**与经 `tools.convert_assets.cli` 转换后的**最大效果优化资产**。

| 模型与模式 | 资产配置与精度档位 | 后端 | 首包延迟 (TTFB) | RTF | 相对实时速度 | 显存增量 / 进程工作集 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-TTS 0.6B**（xvec, 12f / 6f） | 存量默认 `LOSSLESS`（`slice_2048`） | CUDA | **141.4 ms** / **78.3 ms** | 0.151 / 0.148 | 6.64× / 6.74× | +1,594 MiB / — |
| Qwen3-TTS 0.6B（xvec, 12f / 6f） | 转换 `split_heads`（`LOSSLESS`） | CUDA | 173.3 ms / 104.0 ms | 0.158 / 0.158 | 6.34× / 6.33× | +1,690 MiB / 2,731 MiB |
| **Qwen3-TTS 1.7B**（xvec, 12f / 6f） | 存量默认 `LOSSLESS`（`slice_2048`） | CUDA | **176.5 ms** / **124.2 ms** | 0.163 / 0.187 | 6.13× / 5.35× | +2,264 MiB / — |
| Qwen3-TTS 1.7B（xvec, 12f / 6f） | 转换 `split_heads`（`LOSSLESS`） | CUDA | 216.6 ms / 122.9 ms | 0.198 / 0.197 | 5.05× / 5.08× | +2,374 MiB / 3,804 MiB |
| S2-Pro 4B（Condition3, 142f tail=16） | 存量默认 `LOSSLESS` | CUDA | 101.8 ms | 0.348 | 2.87× | +9,816 MiB / — |
| **S2-Pro 4B**（Condition3, 142f tail=16） | 转换 `subset_head` 4,097 行（`LOSSLESS`） | CUDA | **96.5 ms** | **0.337** | **2.97×** | **+9,204 MiB** / 6,081 MiB |
| Breeze TTS 2 Q8_0（设计 CFG=4, 2f / 1f） | 存量未打包 `q8-final`（`NATIVE_BF16`） | CUDA | 78.2 ms / 47.9 ms | 0.362 / 0.369 | 2.76× / 2.71× | +6,426 MiB / 3,355 MiB |
| **Breeze TTS 2 Q8_0**（设计 CFG=4, 2f / 1f） | 转换 `q8-max`（`pack-breeze`+拆头+文本 BF16） | CUDA | **76.8 ms** / **46.8 ms** | **0.357** / **0.355** | **2.80×** / **2.82×** | **+5,134 MiB** / 3,677 MiB |
| Breeze TTS 2 Q8_0（克隆 CFG=1, 2f / 1f） | 存量未打包 `q8-final`（`NATIVE_BF16`） | CUDA | 69.5 ms / 41.7 ms | 0.326 / 0.328 | 3.07× / 3.05× | +6,426 MiB / 3,355 MiB |
| **Breeze TTS 2 Q8_0**（克隆 CFG=1, 2f / 1f） | 转换 `q8-max`（`pack-breeze`+拆头+文本 BF16） | CUDA | **69.3 ms** / **42.4 ms** | **0.324** / **0.313** | **3.09×** / **3.19×** | **+5,134 MiB** / 3,677 MiB |
| VoxCPM2（`ref`, seed=42） | 存量默认 `LOSSLESS`（FP32 ONNX） | CUDA | 37.0 ms | 0.177 | 5.64× | +5,732 MiB / 3,503 MiB |
| **VoxCPM2**（`ref`, seed=42） | 转换 `cuda_bf16`（`NATIVE_BF16`） | CUDA | **33.2 ms** | **0.155** | **6.47×** | **+4,950 MiB** / 3,774 MiB |
| MOSS-TTS-Nano（`voice_clone`, seed=42） | 存量默认 ONNX（`LOSSLESS`） | CUDA | 37.1 ms | 0.274 | 3.65× | +5,066 MiB / — |
| **MOSS-TTS-Nano**（`voice_clone`, seed=42） | 转换 `starcoder2` GGUF F16（`LOSSLESS`） | CUDA | **17.6 ms** | **0.100** | **10.01×** | **+1,334 MiB** / 1,400 MiB |
| MOSS-TTS-Nano（`voice_clone`, seed=42） | 存量默认 ONNX（`LOSSLESS`） | CPU | 86.2 ms | 0.243 | 4.11× | — |
| **MOSS-TTS-Nano**（`voice_clone`, seed=42） | 转换 `starcoder2` GGUF F16（`LOSSLESS`） | CPU | **43.3 ms** | 0.167 | 5.98× | — / 1,191 MiB |
| **MOSS-TTS-Nano**（`voice_clone`, seed=42） | 转换 `starcoder2` GGUF Q8_0（`LOSSLESS`） | CPU | 50.7 ms | **0.136** | **7.34×** | — / **1,095 MiB** |

- **指标口径**：首包延迟（TTFB）从调用 `engine.stream()` 计时至首个非空 `float32` 音频块到达，模型初始化与 `create_voice()` 单独计时；RTF = 完整合成耗时 / 生成音频时长，相对实时速度按未舍入原始 RTF 的倒数计算。显存增量为物理 GPU 峰值占用相对加载前冷基线的增量；部分早期存量基线进程工作集未采样，表中以 `—` 标出。
- **与旧 2.0.0 / 2.1.1 基线对比**：相比历史记录，S2-Pro 首包由 400.7 ms 降至 **96.5 ms**（-75.9%）；VoxCPM2 首包由 113.4 ms 降至 **33.2 ms**（-70.7%）、提速 **2.23×**；MOSS CUDA 转换 GGUF F16 后首包由 82.6 ms 降至 **17.6 ms**（-78.7%）、提速 **2.35×** 且显存减 73.7%；MOSS CPU 转换 GGUF Q8_0 达到 **7.34×** 实时（较 2.0.0 提速 1.93×）；Breeze `q8-max` 热校验初始化由 11.60 s 压至 **4.40 s**，设计/克隆 2f 首包由 156.3 / 105.1 ms 降至 **76.8 / 69.3 ms**，显存峰值再降 **1,292 MiB**（-20.1%）。
- **关于 Qwen3 `split_heads` 的真实权衡**：在 RTX 4090（1,008 GB/s 显存带宽、batch=1）上，存量默认 `slice_2048` 的 Q8_0 输出头留在 llama.cpp CUDA Graph 内仅耗 0.121 ms/帧，而 15 次独立 Python/ctypes/cuBLAS 往返耗 0.737 ms/帧且常驻 FP32 外置头多占 ~96–110 MiB 显存；因此 **RTX 4090 单路 CUDA 建议保留存量默认包**，而 `split-gguf-heads` 的收益主要体现在 CPU、DirectML 或低显存带宽设备上。

完整原始数据、转换验证门禁与历史基线：[Phase 1 全家族实测记录](docs/performance-phase1.json) · [SDK 2.0.0 历史基线](docs/performance-2.0.0.json) · [Breeze 2.1.1/2.1.2 历史验收记录](docs/models/breeze-tts-2-validation.json) · [Breeze Q8 精度与验证](docs/models/breeze-tts-2.md#默认-q8-模型与自动下载)

### 硬件资源建议

| 模型 | 显存起步 / 推荐 | 内存起步 / 推荐 | RTX 4090 实测显存增量（默认 / 优化后） |
| --- | ---: | ---: | ---: |
| `qwen3-tts-clone-0.6b-gguf` | 2 / 3 GB | 3 / 5 GB | +1.56 GiB / +1.65 GiB |
| `qwen3-tts-clone-1.7b-gguf` | 3 / 4 GB | 4 / 6 GB | +2.21 GiB / +2.32 GiB |
| `s2-pro-4b-gguf` | 7 / 8 GB | 6 / 8 GB | +9.59 GiB / +8.99 GiB（4,097 子集头） |
| `breeze-tts-2-gguf`（Q8_0） | 起步待实测 / 12 GB | 起步待实测 / 16 GB | +6.28 GiB / +5.01 GiB（`q8-max` + 文本 BF16） |
| `voxcpm2-gguf` | 7 / 8 GB | 8 / 12 GB | +5.60 GiB / +4.83 GiB（`NATIVE_BF16`） |
| `moss-tts-nano-onnx` | CPU 运行，或 GPU 推荐 2 GB | 3 / 5 GB | +4.95 GiB（ONNX） / +1.30 GiB（GGUF F16） |

起步与推荐列来自模型规格档位建议；更长的上下文 `n_ctx`、参考音频或并发程序占用会提高实际需求。其中 S2-Pro 4B 在默认 `n_ctx=12288` 下 RTX 4090 实测增量约 9.0–9.6 GiB，8 GB 显存卡建议开启 `s2_pro_slow` 子集头并适当调低 `n_ctx`。Breeze 资源测量口径见 [Breeze 性能与验证](docs/models/breeze-tts-2.md#当前-q8-性能)。

## 支持模型与选型

| 模型名 | 采样率 | 主要能力与适用场景 | 指南 |
| --- | ---: | --- | --- |
| `qwen3-tts-clone-0.6b-gguf` | 24000 Hz | 单参考音色克隆、多语言与 LoRA 热切，适合轻量低显存部署 | [Qwen3-TTS](docs/models/qwen3-tts-clone.md) |
| `qwen3-tts-clone-1.7b-gguf` | 24000 Hz | 单参考音色克隆、多语言生成与 LoRA 热切，适合通用语音应用 | [Qwen3-TTS](docs/models/qwen3-tts-clone.md) |
| `s2-pro-4b-gguf` | 44100 Hz | 多参考、多说话人对白、内联情绪标签与 LoRA 热切 | [S2-Pro](docs/models/s2-pro.md) |
| `voxcpm2-gguf` | 48000 Hz | 音色设计、参考克隆、续写与 LM+FlowDiT 混合 LoRA | [VoxCPM2](docs/models/voxcpm2.md) |
| `moss-tts-nano-onnx` | 48000 Hz | 100M 轻量路线，支持 `starcoder2` GGUF 加速与存量 ONNX，适合 CPU 与低显存设备 | [MOSS-TTS-Nano](docs/models/moss-tts-nano.md) |
| `breeze-tts-2-gguf` | 24000 Hz | 中英文声音设计、参考克隆、事件标记与 `[S0..S9]`+LoRA+CFG 共存；权重限研究与非商业使用 | [Breeze TTS 2](docs/models/breeze-tts-2.md) · [ModelScope](https://www.modelscope.cn/models/ChengHee/Breeze-TTS-2-GGUF) |

无独立显卡或边缘 CPU 部署优先从 **MOSS-TTS-Nano**（搭配 `moss-to-gguf` Q8_0）入手；低显存参考音色克隆可选 **Qwen3-TTS**；需要文字设计声音或参考续写可看 **VoxCPM2**；中英文声音设计与精细指令引导可选 **Breeze TTS 2**；多说话人对白与细粒度内联情绪标签可选 **S2-Pro**。

S2-Pro 权重适用 Fish Audio Research License，商业用途需 Fish Audio 单独书面许可；Breeze TTS 2 权重、衍生模型及自托管输出限研究与非商业使用；Qwen3-TTS、VoxCPM2 与 MOSS-TTS-Nano 默认转换权重采用 Apache-2.0。完整条款见 [模型许可表](docs/model-licenses.md)。

## 安装

### Windows 发行包

推荐使用 uv 创建隔离的 CPython 3.12 虚拟环境。[uv 安装说明](https://docs.astral.sh/uv/)

```powershell
uv venv --python 3.12 --managed-python
.venv\Scripts\Activate.ps1
```

从发行页下载 `streamvox-2.1.2-cp312-none-win_amd64.whl` 并按硬件选择一行安装命令（`cp312-none-win_amd64` 标明 CPython 3.12、无 Python 扩展 ABI 依赖、Windows x64 平台）。[GitHub Releases v2.1.2](https://github.com/RoversCode/StreamVox/releases/tag/v2.1.2)

| 场景 | 安装命令 |
| --- | --- |
| CPU | `uv pip install "./streamvox-2.1.2-cp312-none-win_amd64.whl[cpu]"` |
| AMD / Intel / 核显，或使用 DirectML | `uv pip install "./streamvox-2.1.2-cp312-none-win_amd64.whl[directml]"` |
| NVIDIA 的 ONNX 与 llama 均使用 CUDA | `uv pip install "./streamvox-2.1.2-cp312-none-win_amd64.whl[onnx-cuda,llama-cuda]"` |
| ONNX 使用 DirectML，llama 使用 CUDA | `uv pip install "./streamvox-2.1.2-cp312-none-win_amd64.whl[directml,llama-cuda]"` |

`cpu`、`directml`、`onnx-cuda` 分别安装不同的 ONNX Runtime 发行包，同一环境只能三选一；`llama-cuda` 补充 llama.cpp 与 cuBLAS 所需的 CUDA 12.4 运行库，可与任一 ONNX 组组合。验证导入：

```powershell
python -c "import streamvox; print(streamvox.__version__)"
```

### Linux 源码运行

以下以 Ubuntu 22.04 及以上的 x86_64 CPU 环境为例。当前 wheel 构建面向 Windows，Linux 直接从仓库源码运行，并搭配同版本 llama.cpp（`b8683`）共享库。

**1. 准备系统依赖与 Python 环境**

```bash
sudo apt-get update
sudo apt-get install -y git curl ca-certificates libsndfile1 libgomp1 libstdc++6

git clone https://github.com/RoversCode/StreamVox.git
cd StreamVox
uv sync --locked --python 3.12 --managed-python --extra cpu --group dev --no-install-project
source .venv/bin/activate
python -c "import streamvox; print(streamvox.__version__)"
```

**2. 下载 GGUF 模型使用的预编译动态库**

Qwen3-TTS、S2-Pro、VoxCPM2、Breeze TTS 2 以及转换后的 MOSS GGUF 路径需要 llama.cpp `b8683` 动态库（仅跑 MOSS 存量 ONNX 时可跳过）。[llama.cpp b8683](https://github.com/ggml-org/llama.cpp/releases/tag/b8683)

```bash
mkdir -p .artifacts/llama-cpu-b8683 streamvox/bin
curl -fL --retry 3 \
  https://github.com/ggml-org/llama.cpp/releases/download/b8683/llama-b8683-bin-ubuntu-x64.tar.gz \
  -o .artifacts/llama-b8683-bin-ubuntu-x64.tar.gz
tar -xzf .artifacts/llama-b8683-bin-ubuntu-x64.tar.gz -C .artifacts/llama-cpu-b8683
cp -a .artifacts/llama-cpu-b8683/llama-b8683/lib*.so* streamvox/bin/
export LD_LIBRARY_PATH="$PWD/streamvox/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

请保留全部共享库与软链接（含 `libllama.so*`、`libggml.so*`、`libggml-base.so*`、`libggml-cpu-*.so`），确保它们来自同一归档。CPU 预编译包要求 glibc >= 2.34 且 C++ 运行库提供 `GLIBCXX_3.4.29`。

**3. 从源码直接运行**

```bash
python -m example.synthesize --help
python -m example.synthesize \
  --model qwen3-tts-clone-0.6b-gguf \
  --reference-audio /path/to/reference.wav \
  --reference-text "参考音频的实际内容。" \
  --text "你好，欢迎使用 StreamVox。" \
  --device cpu --llama-backend cpu --onnx-provider cpu \
  --output output.wav
```

需要 GPU 时按下表选择运行库和依赖组：

| 场景 | 环境与构建调整 | 运行参数 |
| --- | --- | --- |
| llama Vulkan，ONNX CPU | 保留 `--extra cpu`，下载同版 Linux Vulkan 预编译包，将全部 `lib*.so*` 复制到 `streamvox/bin/`（glibc >= 2.34，`GLIBCXX_3.4.30`，系统安装 `libvulkan1` 与驱动）。[预编译包](https://github.com/ggml-org/llama.cpp/releases/download/b8683/llama-b8683-bin-ubuntu-vulkan-x64.tar.gz) | `--device gpu:0 --llama-backend vulkan --onnx-provider cpu` |
| llama CUDA，ONNX CPU | 同步依赖时加 `--extra llama-cuda`，并按可选步骤编译同提交 `b8683` Linux CUDA 共享库。[编译步骤](docs/development.md#linux-原生库自编译可选) | `--device gpu:0 --llama-backend cuda --onnx-provider cpu` |
| llama 与 ONNX 均使用 CUDA | 将 `--extra cpu` 换为 `--extra onnx-cuda --extra llama-cuda`，并准备同提交 Linux CUDA 共享库。 | `--device gpu:0 --llama-backend cuda --onnx-provider cuda` |

自定义 NVIDIA 库目录可通过环境变量 `STREAMVOX_NVIDIA_LIB_DIRS` 指定（Linux 多个目录用冒号分隔）。现有性能数据均测自 Windows，Linux 目标环境请按实际硬件验证。[测试与发行验证](docs/development.md)

## 快速开始

### 1. 参考音色克隆（Qwen3-TTS）

单进程双流流水线不再要求 `if __name__ == "__main__":`，推荐使用 `with TTSEngine(...) as engine:` 自动管理生命周期。将参考录音放在工作目录并填写准确转写即可运行：

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(
    model="qwen3-tts-clone-0.6b-gguf",
    device="cpu",
    llama_backend="cpu",
    onnx_provider="cpu",
) as engine:
    voice = engine.create_voice(
        voice_id="demo",
        audio_path="your-reference.wav",
        prompt_text="请替换为参考音频中实际说出的内容。",
        persist=False,
    )
    chunks = list(engine.stream(
        text="你好，欢迎使用 StreamVox。",
        voice=voice,
        language="chinese",
    ))
    if not chunks:
        raise RuntimeError("本次合成没有生成音频。")
    sf.write("output.wav", np.concatenate(chunks, axis=-1), engine.sample_rate)
```

仓库附带可直接运行的命令行示例脚本，支持参考音频或本地 `VoiceBundle v2` 目录。[命令行示例](example/synthesize.py)

```powershell
python -m example.synthesize --model qwen3-tts-clone-0.6b-gguf --reference-audio C:/audio/reference.wav --reference-text "参考音频的实际内容。" --text "你好，欢迎使用 StreamVox。" --output output.wav
```

### 2. 声音设计与精度档位（Breeze TTS 2）

安装 NVIDIA CUDA 依赖后，首次使用 `model="breeze-tts-2-gguf"` 会从 `ChengHee/Breeze-TTS-2-GGUF` 自动下载并校验 Q8_0 模型包。若已对本地目录执行 `onnx-cuda-bf16` 转换，传入 `precision=PrecisionPolicy.NATIVE_BF16` 即可自动启用 CUDA BF16 文本主干：

```python
import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="breeze-tts-2-gguf",
    device="gpu:0",
    llama_backend="cuda",
    onnx_provider="cuda",
    precision=PrecisionPolicy.NATIVE_BF16,
) as engine:
    chunks = list(engine.stream(
        text="你好，欢迎使用语音合成。",
        instruction="一位声音清晰、语气自然的年轻女性。",
        cfg_scale=4.0,
        seed=42,
    ))
    if not chunks:
        raise RuntimeError("本次合成没有生成音频。")
    sf.write("breeze-output.wav", np.concatenate(chunks), engine.sample_rate)
```

### 3. 热插拔 LoRA 音色包（VoiceBundle v2）

同一常驻引擎可注册本地 L2 LoRA / Hybrid 音色包并在请求级动态叠加多个 `AdapterMount`，底座模型零重载、KV 前缀缓存按适配器指纹自动隔离：

```python
from streamvox import AdapterMount, TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf", device="gpu:0") as engine:
    voice = engine.register_voice("./voices/my_speaker_lora", preload_adapters=True)
    for chunk in engine.stream(
        text="底座模型无需重新加载，即可按请求动态切换或叠加 LoRA 音色。",
        voice=voice,
        adapters=[AdapterMount(voice_id="./voices/style_calm_lora", scale=0.6)],
        language="chinese",
    ):
        pass  # 实时送入播放器或网络推流
    print(engine.last_telemetry.to_dict())
```

音色管理、`streamvox-voice` 打包校验 CLI、三档 `PrecisionPolicy` 与离线资产转换工具详见 [完整使用文档](docs/usage.md)。

## 后端选择

`device` 指定默认设备意图（`auto`、`cpu`、`gpu`、`gpu:<N>`）；`llama_backend` 选择 GGUF 生成后端（`cpu`、`cuda`、`vulkan`、`metal`），`onnx_provider` 选择 ONNX Runtime 执行提供程序（`cpu`、`cuda`、`directml`、`tensorrt`），两者可独立组合。例如在安装 `[directml,llama-cuda]` 的 Windows NVIDIA 环境：

```python
from streamvox import TTSEngine

with TTSEngine(
    model="voxcpm2-gguf",
    device="gpu:0",
    llama_backend="cuda",
    onnx_provider="directml",
) as engine:
    print(engine.actual_backends)
```

显式指定的后端不可用或发生回退时，引擎会自动释放资源并抛出异常。`engine.actual_backends` 在 O(1) 时间内返回初始化完成的静态后端快照（含进程内全部活跃 ONNX 会话）。详情见 [设备与实际后端](docs/usage.md#设备与实际后端)。

## 使用建议

- 频繁复用的音色优先通过 `create_voice(..., persist=True)` 或 `register_voice(..., preload_adapters=True)` 提前入库预热，正式请求零编码、零冷切换。
- 固定本地模型目录重启频繁时，可启用 `fast_verify=True` 复用同清单校验票据，显著缩短启动时间（如 Breeze `q8-max` 热初始化 4.40 s）。
- 对数字、日期、金额和缩写有明确读法要求时，在输入侧改写为期望朗读的文字。
- 遇到安装、后端或合成异常，请先查阅 [故障排查](docs/usage.md#故障排查)，并在 [GitHub Issues](https://github.com/RoversCode/StreamVox/issues) 中提供版本、模型、`engine.actual_backends` 与最小复现脚本。

## 许可证与致谢

StreamVox 自有代码采用 Apache-2.0，原生库和模型权重分别按其对应条款使用。[LICENSE](LICENSE) · [NOTICE](NOTICE) · [第三方声明](THIRD_PARTY_NOTICES.md)

感谢 [llama.cpp](https://github.com/ggml-org/llama.cpp)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)、[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)、[Fish Speech](https://github.com/fishaudio/fish-speech)、[VoxCPM](https://github.com/OpenBMB/VoxCPM)、[MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) 和 [Breeze TTS](https://github.com/breezeblue-ai/breeze-tts) 及其贡献者。

## 支持开发者

如果 StreamVox 对你有帮助，欢迎给开发者一点鼓励。无论是一个 Star，还是一份随心的赞赏，都非常感谢。赞赏完全自愿，不影响 SDK 的任何功能。

<img src="docs/assets/wechat-support.png" alt="微信赞赏码" width="300">
