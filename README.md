# StreamVox

StreamVox 是一个本地运行的 Python 流式语音合成（TTS）库。传入文本和可选的参考音频、音色描述或 LoRA 音色包，引擎会逐块输出单声道 `float32` PCM 波形，可交给播放器、推流或保存为 WAV 文件。

语音推理使用 llama.cpp 和 ONNX Runtime，Apple Silicon 还会使用 MLX。**不需要安装 PyTorch**。首次按模型名调用时会自动从 ModelScope 下载并校验权重，之后全程离线运行。

**StreamVox 3.2.0** 新增模型版本选择。用 Breeze TTS 2 在 Apple Silicon 上做对话时，可以显式选择 [StreamVox 24k Realtime Apple](docs/models/breeze-tts-2-realtime.md)。原有调用继续使用原版，无须重新下载或迁移音色。

支持 CPython 3.12，适用于 Windows x64 和 [macOS 15+ Apple Silicon](docs/macos.md)。Linux x86_64 可从源码运行。两个平台的安装包和校验文件见 [v3.2.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0)。[2.x 迁移指南](docs/migration-3.md) · [SDK 许可证](LICENSE) · [模型许可](docs/model-licenses.md)

## 文档导航

- **快速上手**：[模型怎么选](#模型怎么选) · [Mac 上的原版与实时版](#mac-上的原版与实时版) · [实测速度与资源占用](#实测速度与资源占用) · [安装](#安装) · [快速开始](#快速开始) · [完整使用指南](docs/usage.md)
- **模型指南**：[Qwen3-TTS](docs/models/qwen3-tts-clone.md) · [S2-Pro](docs/models/s2-pro.md) · [Breeze TTS 2](docs/models/breeze-tts-2.md) · [VoxCPM2](docs/models/voxcpm2.md) · [MOSS-TTS-Nano](docs/models/moss-tts-nano.md)
- **进阶与开发**：[离线权重优化（进阶）](docs/asset-optimization.md) · [接入新模型](docs/model-adapter-guide.md) · [构建与测试](docs/development.md) · [模型许可](docs/model-licenses.md) · [参与贡献](CONTRIBUTING.md)

## 核心能力

- **低延迟流式生成**：边生成边解码，首块波形到达后即可开始播放或推流，无需等待整句结束。
- **一套接口覆盖 5 大模型家族**：用同一个 `TTSEngine` 统一调用 6 个内置模型和可选的 Apple 实时版，支持参考音色克隆、自然语言声音设计、上下文续写、多说话人对白与情绪控制。
- **自定义音色与 LoRA 热切换**：支持把参考录音编码复用，也支持在常驻底座上毫秒级切换或叠加多个 LoRA 音色包，底座无需重载。
- **硬件与精度控制**：支持 CPU、NVIDIA CUDA、DirectML、Vulkan 和 Apple Metal。用 `variant` 选模型版本，用 `precision` 控制运行时计算策略。
- **离线运行、无 PyTorch 依赖**：安装包体积轻便，模型下载校验完成后完全断网可用，也支持直接指向本地模型目录。

## 模型怎么选

| 模型名 | 采样率 | 擅长场景 | 推荐硬件 | 权重许可 | 详情 |
| --- | ---: | --- | --- | --- | --- |
| `moss-tts-nano-onnx` | 48 kHz | 100M 超轻量，纯 CPU 或低显存极速合成，支持克隆与续写 | CPU，或 2 GB 显存 | Apache-2.0 | [指南](docs/models/moss-tts-nano.md) |
| `qwen3-tts-clone-0.6b-gguf` | 24 kHz | 轻量多语言参考音色克隆，显存占用低 | 3 GB 显存 / 5 GB 内存 | Apache-2.0 | [指南](docs/models/qwen3-tts-clone.md) |
| `qwen3-tts-clone-1.7b-gguf` | 24 kHz | 通用多语言参考音色克隆，音色还原与自然度更好 | 4 GB 显存 / 6 GB 内存 | Apache-2.0 | [指南](docs/models/qwen3-tts-clone.md) |
| `voxcpm2-gguf` | 48 kHz | 用文字设计音色、参考克隆与续写，48 kHz 高采样率 | 8 GB 显存 / 12 GB 内存 | Apache-2.0 | [指南](docs/models/voxcpm2.md) |
| `breeze-tts-2-gguf` | 24 kHz | 中英文声音设计、参考克隆、事件标记（如 `[笑]`）与指令引导 | 通用包建议 12 GB 显存 / 16 GB 内存，Mac 可选实时版 | 限研究与非商用 | [指南](docs/models/breeze-tts-2.md) · [Mac 选型](#mac-上的原版与实时版) |
| `s2-pro-4b-gguf` | 44.1 kHz | 多说话人对白、多参考克隆与内联情绪标签（如 `[excited]`） | 8–12 GB 显存 / 8 GB 内存 | 限研究与非商用 | [指南](docs/models/s2-pro.md) |

**简单选型建议**：
- 没有独显或追求最低延迟、最低显存：先试 **MOSS-TTS-Nano**。
- 需要多语言参考克隆且商业友好：选 **Qwen3-TTS（0.6B / 1.7B）**。
- 想靠文字描述捏声音或做语音续写：商用选 **VoxCPM2**，中英文非商用场景可对比 **Breeze TTS 2**。
- 需要多人对话和细粒度情绪控制：选 **S2-Pro**（商业用途需另行获得 Fish Audio 书面许可）。

完整许可边界见 [模型许可与来源](docs/model-licenses.md)。

### Mac 上的原版与实时版

用同一个模型名 `breeze-tts-2-gguf` 选择。**录制旁白、跨语种克隆或复现旧结果，先用原版。需要边说边播，先试实时版。** 两版都保留 24 kHz 和 16 个声学码本，可以分别下载安装。

| 选择 | Apple 权重 | 文件大小 | 首包中位数 | 总 RTF ↓ | 合成快于播放 |
| --- | --- | ---: | ---: | ---: | ---: |
| 省略 `variant` 或选 `"original"` | [原版](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Dual-Apple)，BF16 生成网络 | 5.86 GiB | 164 ms | 1.466 | 0 / 288 |
| `variant="realtime"` | [实时版](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Realtime-Apple)，8/6/4 位混合量化 | 3.99 GiB | 81 ms | **0.641** | **288 / 288** |

上表是 M5、16 GB 上预加载后的[同机分时测试](docs/models/breeze-tts-2-realtime-results.md)。首包后每生成 80 ms 音频，原版平均用 114.6 ms，实时版用 50.2 ms。首包时间不含加载和播放缓冲。

实时版同时使用[有损量化和专用 Metal 算子](docs/models/breeze-tts-2-realtime.md#为什么同时做量化和算子融合)，跨语种发音可能退化。另一次[带日常桌面负载的复测](docs/models/breeze-tts-2-realtime-results.md#固定权重比较投影算子)中，实时版普通朗读的总 RTF 为 0.812，32 句中仍有 3 句出现超过 80 ms 的供音缺口。实际对话建议在目标设备上复测。

以下示例需要 StreamVox 3.2.0 或更高版本。

```python
from streamvox import TTSEngine

with TTSEngine(model="breeze-tts-2-gguf", variant="realtime") as engine:
    print(engine.model_id)  # breeze-tts-2-realtime-apple
    for pcm in engine.stream("我在听，接着说吧。", seed=42):
        print(engine.sample_rate, pcm.size)  # 可在这里将每块音频交给播放器
```

目前仅 Breeze TTS 2 提供 `realtime` 选项，需要支持 BF16 SIMD 的 Apple Silicon 和 Metal。两版均限研究与非商业用途。[查看设备要求、切换与音色复用](docs/macos.md#用同一接口选择原版或实时版)

## 实测速度与资源占用

下表为 **Windows 11、RTX 4090 24 GB、Intel Core i7-13700KF** 上的单请求实测中位数（预热 1 次、测量 3 次）。

| 模型 | 典型配置 | 后端 | 首包延迟 (TTFB) | RTF | 实时倍率 | 显存增量 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `moss-tts-nano-onnx` | 参考克隆，默认 GGUF F16 | CUDA | **17.6 ms** | 0.100 | 10.0× | +1.30 GiB |
| `moss-tts-nano-onnx` | 参考克隆，默认 GGUF F16 | CPU | **43.3 ms** | 0.167 | 6.0× | —（内存 1.19 GiB） |
| `voxcpm2-gguf` | 参考克隆，`NATIVE_BF16` | CUDA | **33.2 ms** | 0.155 | 6.5× | +4.83 GiB |
| `breeze-tts-2-gguf` | 声音设计（`v2-q8-max` / `NATIVE_BF16`，2 帧 / 1 帧） | CUDA | **76.8 ms** / **46.8 ms** | 0.357 / 0.355 | 2.8× | +5.01 GiB |
| `qwen3-tts-clone-0.6b-gguf` | xvec 克隆（12 帧 / 6 帧） | CUDA | **141.4 ms** / **78.3 ms** | 0.151 / 0.148 | 6.6× / 6.7× | +1.56 GiB |
| `qwen3-tts-clone-1.7b-gguf` | xvec 克隆（12 帧 / 6 帧） | CUDA | **176.5 ms** / **124.2 ms** | 0.163 / 0.187 | 6.1× / 5.4× | +2.21 GiB |
| `s2-pro-4b-gguf` | 单参考克隆（142 帧参考，子集头） | CUDA | **96.5 ms** | 0.337 | 3.0× | +8.99 GiB |

> **如何理解指标**：**首包延迟（TTFB）** 指从调用 `engine.stream()` 到拿到第一块可播放音频的等待时间；**RTF** 是总耗时除以音频时长，越小越快（例如 RTF = 0.15 代表 1 秒钟能生成约 6.7 秒音频）。

`moss-tts-nano-onnx` 与 `voxcpm2-gguf` 的加速权重均已随默认 ModelScope 仓库直接提供，下载即用；`breeze-tts-2-gguf` 优化包位于 `v2-q8-max` 分支，详见 [Breeze 指南](docs/models/breeze-tts-2.md) 与 [离线权重优化](docs/asset-optimization.md)。完整原始基准数据归档于 [performance-phase1.json](docs/performance-phase1.json) 与 [performance-2.0.0.json](docs/performance-2.0.0.json)。

## 安装

### macOS（Apple Silicon）

从 [v3.2.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0) 下载 arm64 安装包，在文件所在目录用原生 CPython 3.12 执行以下命令。也可[直接运行源码](docs/macos.md#安装)。

```sh
uv venv --python 3.12
uv pip install ./streamvox-3.2.0-cp312-none-macosx_15_0_arm64.whl
```

安装后，`TTSEngine(model=...)` 会在空目录按设备能力选择固定版本的 Apple Silicon 权重，校验后直接使用 Metal 和 MLX。已有的本地目录可以继续使用。升级、回退和 GPU 分工见 [macOS 指南](docs/macos.md)。参见 [M5 的首包、首响、实时对话判断与音质结果](docs/apple-results.md)和[复现说明](docs/apple-evaluation.md)。

**Built with Fish Audio**。S2-Pro 限研究与非商业用途。**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.** 具体限制请看[模型许可表](docs/model-licenses.md)。

### Windows（预编译 wheel）

使用 [uv](https://docs.astral.sh/uv/) 创建隔离的 CPython 3.12 环境：

```powershell
uv venv --python 3.12 --managed-python
.venv\Scripts\Activate.ps1
```

从 [v3.2.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0) 下载 `streamvox-3.2.0-cp312-none-win_amd64.whl`，按你的硬件选一条命令安装。

| 硬件环境 | 安装命令 |
| --- | --- |
| 纯 CPU | `uv pip install "./streamvox-3.2.0-cp312-none-win_amd64.whl[cpu]"` |
| AMD / Intel 显卡或核显（DirectML） | `uv pip install "./streamvox-3.2.0-cp312-none-win_amd64.whl[directml]"` |
| NVIDIA 显卡（全 CUDA，推荐） | `uv pip install "./streamvox-3.2.0-cp312-none-win_amd64.whl[onnx-cuda,llama-cuda]"` |
| NVIDIA 显卡（ONNX 走 DirectML，语言模型走 CUDA） | `uv pip install "./streamvox-3.2.0-cp312-none-win_amd64.whl[directml,llama-cuda]"` |

> `cpu`、`directml`、`onnx-cuda` 对应不同的 ONNX Runtime 安装包，同一环境只能三选一；`llama-cuda` 可与任意一组搭配。

验证安装：

```powershell
python -c "import streamvox; print(streamvox.__version__)"
```

### Linux x86_64（从源码运行）

Linux 直接从源码目录导入运行，并搭配 `llama.cpp` `b8683` 预编译共享库（以下以 Ubuntu 22.04+ CPU 环境为例）：

```bash
sudo apt-get update && sudo apt-get install -y git curl ca-certificates libsndfile1 libgomp1 libstdc++6

git clone https://github.com/RoversCode/StreamVox.git
cd StreamVox
uv sync --locked --python 3.12 --managed-python --extra cpu --group dev --no-install-project
source .venv/bin/activate

# 下载 llama.cpp b8683 共享库放入 streamvox/bin/
mkdir -p .artifacts/llama-cpu-b8683 streamvox/bin
curl -fL --retry 3 \
  https://github.com/ggml-org/llama.cpp/releases/download/b8683/llama-b8683-bin-ubuntu-x64.tar.gz \
  -o .artifacts/llama-b8683-bin-ubuntu-x64.tar.gz
tar -xzf .artifacts/llama-b8683-bin-ubuntu-x64.tar.gz -C .artifacts/llama-cpu-b8683
cp -a .artifacts/llama-cpu-b8683/llama-b8683/lib*.so* streamvox/bin/
export LD_LIBRARY_PATH="$PWD/streamvox/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Linux 下启用 Vulkan 或自编译 CUDA 共享库的步骤见 [构建与测试](docs/development.md#linux-源码环境)。

## 快速开始

### 1. 用参考音频克隆声音（Qwen3-TTS）

准备好一段参考录音和对应的文字转写，使用 `with TTSEngine(...) as engine:` 自动管理资源：

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf", device="auto") as engine:
    voice = engine.create_voice(
        voice_id="demo",
        audio_path="your-reference.wav",
        prompt_text="请替换为参考音频里实际说出的内容。",
        persist=False,
    )
    chunks = list(engine.stream(
        text="你好，欢迎使用 StreamVox。",
        voice=voice,
        language="chinese",
    ))
    sf.write("output.wav", np.concatenate(chunks), engine.sample_rate)
```

也可以直接用内置命令行工具试用（详见 [example/synthesize.py](example/synthesize.py)）：

```powershell
python -m example.synthesize `
  --model qwen3-tts-clone-0.6b-gguf `
  --reference-audio reference.wav `
  --reference-text "参考音频的实际内容。" `
  --text "你好，欢迎使用 StreamVox。" `
  --output output.wav
```

### 2. 用自然语言设计声音（VoxCPM2）

不需要准备参考录音，直接用文字描述你想要的声音风格。在 NVIDIA GPU 上开启 `PrecisionPolicy.NATIVE_BF16` 可直接启用 ModelScope 默认附带的 CUDA BF16 加速图：

```python
import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="voxcpm2-gguf",
    device="gpu:0",
    precision=PrecisionPolicy.NATIVE_BF16,
) as engine:
    chunks = list(engine.stream(
        text="欢迎收听今日科技早报。",
        mode="text",
        control_text="沉稳清晰的年轻男声，语速平稳，吐字自然。",
        seed=42,
    ))
    sf.write("voxcpm2.wav", np.concatenate(chunks), engine.sample_rate)
```

### 3. 动态切换与叠加自定义 LoRA 音色

同一个常驻引擎可注册多个本地 LoRA 音色包，并在单次请求中按需叠加或调节权重，底座模型无需重新加载：

```python
from streamvox import AdapterMount, TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf", device="gpu:0") as engine:
    voice = engine.register_voice("./voices/speaker_lora", preload_adapters=True)
    for chunk in engine.stream(
        text="无需重载底座，即可随时切换或叠加 LoRA 音色。",
        voice=voice,
        adapters=[AdapterMount(voice_id="./voices/calm_style_lora", scale=0.6)],
        language="chinese",
    ):
        pass  # 实时送入播放器或网络推流
```

关于音色打包、后端组合、精度档位、多说话人对白和故障排查，请查阅 [完整使用指南](docs/usage.md)。

## 许可证与致谢

StreamVox 自有代码采用 Apache-2.0，原生库和模型权重分别按其对应条款使用。[LICENSE](LICENSE) · [NOTICE](NOTICE) · [第三方声明](THIRD_PARTY_NOTICES.md)

感谢 [llama.cpp](https://github.com/ggml-org/llama.cpp)、[ONNX Runtime](https://github.com/microsoft/onnxruntime)、[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)、[Fish Speech](https://github.com/fishaudio/fish-speech)、[VoxCPM](https://github.com/OpenBMB/VoxCPM)、[MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano) 和 [Breeze TTS](https://github.com/breezeblue-ai/breeze-tts) 及其贡献者。

## 支持开发者

如果 StreamVox 对你有帮助，欢迎点一个 Star，或随心赞赏支持持续维护。赞赏完全自愿，不影响 SDK 的任何功能。

<img src="docs/assets/wechat-support.png" alt="微信赞赏码" width="300">
