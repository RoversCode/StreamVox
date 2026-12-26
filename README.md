# StreamVox

StreamVox 是一个本地运行的 Python 流式语音合成（TTS）库。传入文本和可选的参考音频、音色描述或 LoRA 音色包，引擎会逐块输出单声道 `float32` PCM 波形，可交给播放器、推流或保存为 WAV 文件。

通用模型使用 llama.cpp 和 ONNX Runtime，Apple Silicon 原生模型使用 MLX 和 Metal。**推理无需 PyTorch**。首次按名称加载且本地没有对应模型时，SDK 从 ModelScope 下载并校验权重。模型就绪后可离线运行。

**StreamVox 3.2.0** 新增模型版本选择。在 Apple Silicon 上用 Breeze TTS 2 做对话时，可以显式选择 [StreamVox 24k Realtime Apple](docs/models/breeze-tts-2-realtime.md)。原有调用继续使用原版，无须重新下载或迁移音色。

支持 CPython 3.12，适用于 Windows x64 和 [macOS 15+ Apple Silicon](docs/macos.md)。Linux x86_64 可从源码运行。两个平台的安装包和校验文件见 [v3.2.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0)。[从 2.x 或 3.x 升级](docs/migration-3.md) · [SDK 许可证](LICENSE) · [模型许可](docs/model-licenses.md)

## 文档导航

- **快速上手**　[模型怎么选](#模型怎么选) · [Mac 上的原版与实时版](#mac-上的原版与实时版) · [Mac 首包与内存](#mac-首包与统一内存) · [Windows 首包与显存](#windows-首包与显存) · [安装](#安装) · [快速开始](#快速开始) · [完整使用指南](docs/usage.md)
- **模型指南**　[Qwen3-TTS](docs/models/qwen3-tts-clone.md) · [S2-Pro](docs/models/s2-pro.md) · [Breeze TTS 2](docs/models/breeze-tts-2.md) · [VoxCPM2](docs/models/voxcpm2.md) · [MOSS-TTS-Nano](docs/models/moss-tts-nano.md)
- **进阶与开发**　[离线权重优化（进阶）](docs/asset-optimization.md) · [接入新模型](docs/model-adapter-guide.md) · [构建与测试](docs/development.md) · [模型许可](docs/model-licenses.md) · [参与贡献](CONTRIBUTING.md)

## 模型怎么选

**对话先看首包，再看后续音频能否跟上播放。** 优先试 MOSS-TTS-Nano。需要多语言克隆时先试 Qwen3-TTS 0.6B，想用文字设计音色可用 VoxCPM2。在 Mac 上用 Breeze TTS 2 做对话时，建议对比原版和实时版。

| 模型名 | 输出 | 适用场景 | Mac 统一内存门槛 | Windows 通用包参考配置 | 权重许可 |
| --- | ---: | --- | ---: | --- | --- |
| [`moss-tts-nano-onnx`](docs/models/moss-tts-nano.md) | 48 kHz | 轻量克隆、语音续写，通用包可用 CPU | 8 GiB | CPU 或 2 GB 显存，5 GB 内存 | Apache-2.0 |
| [`qwen3-tts-clone-0.6b-gguf`](docs/models/qwen3-tts-clone.md) | 24 kHz | 多语言克隆，优先低延迟 | 8 GiB | 3 GB 显存，5 GB 内存 | Apache-2.0 |
| [`qwen3-tts-clone-1.7b-gguf`](docs/models/qwen3-tts-clone.md) | 24 kHz | 多语言克隆，侧重音色还原 | 12 GiB | 4 GB 显存，6 GB 内存 | Apache-2.0 |
| [`voxcpm2-gguf`](docs/models/voxcpm2.md) | 48 kHz | 文字设计音色、参考克隆、续写 | 8 GiB | 8 GB 显存，12 GB 内存 | Apache-2.0 |
| [`breeze-tts-2-gguf`](docs/models/breeze-tts-2.md) | 24 kHz | 中英文克隆、声音设计、语气引导 | 原版 12 GiB，实时版 8 GiB | 12 GB 显存，16 GB 内存 | 限研究与非商用 |
| [`s2-pro-4b-gguf`](docs/models/s2-pro.md) | 44.1 kHz | 多人对白、多参考音色、情绪标签 | 16 GiB | 12 GB 显存，8 GB 内存（默认上下文） | 限研究与非商用 |

Mac 列是 [SDK 推荐原生权重](streamvox/assets/apple-models.json)时要求的设备总内存，还需满足 Metal 工作集和特性要求。Windows 列为配置建议。**实际占用**见[分平台实测](#实测速度与资源占用)，模型用途与再分发限制见[模型许可](docs/model-licenses.md)。

`TTSEngine` 可复用已保存的参考音色。在支持的模型和后端上，还能[切换或叠加 LoRA 音色](docs/usage.md#2-使用自定义-lora-音色包)，无需重新加载底座。

### Mac 上的原版与实时版

`breeze-tts-2-gguf` 默认使用[原版](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Dual-Apple)（BF16 生成网络，文件 5.86 GiB）。做跨语种克隆或复现已有结果时先用原版。需要边说边播时，可选[实时版](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Realtime-Apple)（8/6/4 位混合量化，文件 3.99 GiB）。两版都保留 24 kHz 和 16 个声学码本，按需分别下载。

实时版使用[专用 Metal 算子](docs/models/breeze-tts-2-realtime.md#为什么同时做量化和算子融合)。量化可能改变发音、停顿和音色，跨语种场景请先[对照试听](docs/models/breeze-tts-2-realtime-results.md#发音和音色)。在 3.2.0 中，下面的调用会显式启用实时版。

```python
from streamvox import TTSEngine

with TTSEngine(model="breeze-tts-2-gguf", variant="realtime") as engine:
    print(engine.model_id)  # breeze-tts-2-realtime-apple
    for pcm in engine.stream("我在听，接着说吧。", seed=42):
        print(engine.sample_rate, pcm.size)  # 可在这里将每块音频交给播放器
```

目前仅 Breeze TTS 2 提供 `realtime` 选项，需要支持 BF16 SIMD 的 Apple Silicon 和 Metal。两版均限研究与非商业用途。[查看设备要求、切换与音色复用](docs/macos.md#用同一接口选择原版或实时版)

## 实测速度与资源占用

- **首包延迟（TTFB）** 从发起合成到拿到第一块非空 PCM。模型加载、建音色和下载另计。播放器缓冲和开头静音会让实际听见声音的时间更晚。
- **实时因子（RTF）** 等于合成耗时除以输出音频时长，越低越好。RTF 为 0.5 时，生成 1 秒音频约用 0.5 秒。即使整句 RTF 小于 1，某一包来得太晚仍会卡顿。

两组实测使用了不同的权重、语料、SDK 版本和统计方法，不宜用来比较操作系统快慢。选好配置后，建议在自己的机器上[测量首包与连续性](docs/usage.md#测量首包与连续性)。

### Mac 首包与统一内存

**macOS 26.4 · Apple M5 · 16 GB 统一内存 · StreamVox 3.2.0 正式包**。使用 Apple 原生权重和默认分包，保留日常桌面负载。每款模型启动两次，使用同一条 7.52 秒的参考音。首句一列按测试顺序列出两次首包延迟，均在模型和音色就绪后计时。随后每轮测 20 句中文，合计 40 次热请求。

| 模型 | 首句首包 ms | 热首包 P50 / P95（ms） | 总 RTF ↓ | 缺口 >80 ms | MLX 峰值 GiB | 整机 GPU 内存峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOSS-TTS-Nano | 343 / 160 | 23 / 112 | 0.148 | 0 / 40 | 0.61 | 4.97 |
| Qwen3-TTS 0.6B | 209 / 110 | 85 / 145 | 0.529 | 0 / 40 | 1.71 | 7.24 |
| Qwen3-TTS 1.7B | 179 / 177 | 130 / 216 | 0.825 | 13 / 40 | 3.16 | 8.80 |
| VoxCPM2 | 266 / 297 | 122 / 198 | 0.594 | 0 / 40 | 1.83 | 7.14 |
| Breeze 实时版 | 81 / 81 | 132 / 377 | 0.812 | 5 / 40 | 3.55 | 7.12 |
| Breeze 原版 | 168 / 398 | 350 / 1316 | 1.920 | 40 / 40 | 5.41 | 8.37 |
| S2-Pro 4B | 217 / 18,425 | 147 / 934 | 2.189 | 40 / 40 | 6.59 | 9.20 |

本轮 **MOSS、Qwen 0.6B 和 VoxCPM2** 达到 [SDK 的实时对话标准](docs/usage.md#测量首包与连续性)。Qwen 1.7B 和 Breeze 实时版平均快于播放，部分句子仍需缓冲。Breeze 原版和 S2-Pro 建议预合成。

- **热首包**的 P50 是中位数，P95 表示约 95% 的请求在这个时间内拿到首包。总 RTF 按 40 次热请求的合成总耗时除以音频总时长计算。缺口列统计首包一到就播放时，预计累计缺音超过 80 ms 的请求数。
- S2-Pro 第二轮首句等了 **18.4 秒**才拿到第一包。该次等待发生在音色准备完成后，两次启动不足以估计复现概率。
- **统一内存**由 CPU 和 GPU 共享。MLX 列是分配器峰值，整机 GPU 列还包括其他应用，两列有重叠，不能相加。详见[启动、进程内存与 GPU 功耗](docs/apple-results.md#320-正式包)和[逐句数据](docs/performance-macos-3.2.0.json)。

<details>
<summary>展开查看 Mac 上的模型加载、进程内存和 GPU 负载</summary>

| 模型 | 两次初始化 s | 进程 RSS 峰值 MiB | 整机 GPU 活跃率 | 整机 GPU 平均功率 W |
| --- | ---: | ---: | ---: | ---: |
| MOSS-TTS-Nano | 8.03 / 4.08 | 142 | 94.5% | 6.42 |
| Qwen3-TTS 0.6B | 6.99 / 1.39 | 307 | 99.9% | 9.29 |
| Qwen3-TTS 1.7B | 3.39 / 5.21 | 253 | 99.0% | 8.36 |
| VoxCPM2 | 11.70 / 9.50 | 2118 | 99.8% | 13.50 |
| Breeze 实时版 | 2.55 / 2.18 | 497 | 99.6% | 8.65 |
| Breeze 原版 | 6.57 / 9.60 | 493 | 99.3% | 6.25 |
| S2-Pro 4B | 6.25 / 4.20 | 293 | 99.5% | 5.63 |

初始化包含本地模型校验和引擎预热，不含下载和参考音编码。RSS 是采样到的进程驻留内存，单看 RSS 会漏掉 GPU 占用。GPU 活跃率和功率按合成期间的采样时长加权，包含后台应用。

</details>

### Windows 首包与显存

**Windows 11 · RTX 4090 24 GB · Core i7-13700KF · 64 GB 内存**。这是 [2026-12-14 的 2.1.2 开发版实测](docs/performance-phase1.json)，供选型参考。3.2.0 的 Windows 包已通过[构建和安装检查](https://github.com/RoversCode/StreamVox/actions/runs/51977556416)，尚无同机推理复测。除 CPU 行外均使用 CUDA。每个模式用同一句话预热 1 次、测 3 次，首包和 RTF 分别取中位数。

| 模型与配置 | 初始化 s | 热首包 ms | RTF ↓ | 进程内存峰值 GiB | 显存峰值增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOSS-TTS-Nano · F16，CPU | 1.42 | 43.3 | 0.167 | 1.16 | 不适用 |
| MOSS-TTS-Nano · F16，CUDA | 2.00 | 17.6 | 0.100 | 1.37 | 1.30 |
| Qwen3-TTS 0.6B · xvec，12 / 6 帧 | 4.31 | 141.4 / 78.3 | 0.151 / 0.148 | 未采到 | 1.56 |
| Qwen3-TTS 1.7B · xvec，12 / 6 帧 | 3.58 | 176.5 / 124.2 | 0.163 / 0.187 | 未采到 | 2.21 |
| VoxCPM2 · 参考克隆，BF16 | 4.24 | 33.2 | 0.155 | 3.69 | 4.83 |
| Breeze TTS 2 · 克隆，CFG 1，2 / 1 帧 | 4.40 | 69.3 / 42.4 | 0.324 / 0.313 | 3.59 | 5.01 |
| Breeze TTS 2 · 声音设计，CFG 4，2 / 1 帧 | 4.40 | 76.8 / 55.2 | 0.357 / 0.359 | 3.59 | 5.01 |
| S2-Pro 4B · 默认输出头 | 8.39 | 101.8 | 0.348 | 未采到 | 9.59 |
| S2-Pro 4B · 音频子集头 | 8.07 | 96.4 | 0.337 | 5.94 | 8.99 |

追求低首包可先试 **MOSS**。需要参考音色克隆时，Qwen 0.6B 在本次 CUDA 测试中把 `first_chunk_frames` 从 12 改为 6 后，首包从 141.4 降至 78.3 ms。Mac 原生 Qwen 默认只等 2 帧，建议保留[原生分包](docs/models/qwen3-tts-clone.md#3-克隆模式与常用参数)。

- 表中斜线前后分别为默认首包帧数和缩短后的结果。Breeze 使用 [`v2-q8-max`](docs/models/breeze-tts-2.md#cuda-优化包v2-q8-max-分支) 和 `native_bf16`，初始化命中校验缓存。S2-Pro 两行使用相同的 142 帧参考音，启用[子集头](docs/asset-optimization.md#2-s2-pro无损裁剪-4097-行音频子集头推荐)后显存增量仍接近 9 GiB。
- 进程内存为 Windows 工作集峰值，显存增量为整张显卡相对加载前的最高增量。峰值按进程统计，同进程的多种分包方式共用一组数值。早期采样器未正确记录部分工作集，用“未采到”标记。此表不覆盖 DirectML 或 Vulkan，未测 GPU 功耗。

<details>
<summary>展开查看 Windows 上另测的 Qwen 拆头配置</summary>

[拆分预测器输出头](docs/asset-optimization.md#3-qwen3-tts低带宽设备拆头按硬件按需选用)后的工作集有有效记录。下表仍使用 CUDA 和 xvec 克隆，首包为 12 帧。拆头会改变权重布局和显存占用，这些数字只适用于该配置。

| 模型 | 初始化 s | 热首包 ms | RTF ↓ | 进程内存峰值 GiB | 显存峰值增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-TTS 0.6B | 2.72 | 173.3 | 0.158 | 2.67 | 1.65 |
| Qwen3-TTS 1.7B | 3.67 | 216.6 | 0.198 | 3.72 | 2.32 |

</details>

## 安装

### macOS（Apple Silicon）

从 [v3.2.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0) 下载 arm64 安装包，在文件所在目录用原生 CPython 3.12 执行以下命令。也可[直接运行源码](docs/macos.md#安装)。

```sh
uv venv --python 3.12
uv pip install ./streamvox-3.2.0-cp312-none-macosx_15_0_arm64.whl
source .venv/bin/activate
```

激活虚拟环境后，`TTSEngine(model=...)` 会在空目录按设备能力选择固定版本的 Apple Silicon 权重，校验后直接使用 Metal 和 MLX。已有的本地目录可以继续使用。升级、回退和 GPU 分工见 [macOS 指南](docs/macos.md)。参见 [M5 的首包、首响、实时对话判断与音质结果](docs/apple-results.md)和[复现说明](docs/apple-evaluation.md)。

**Built with Fish Audio**。S2-Pro 限研究与非商业用途。**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.** 具体限制请看[模型许可表](docs/model-licenses.md)。

### Windows（预编译 wheel）

使用 [uv](https://docs.astral.sh/uv/) 创建隔离的 CPython 3.12 环境：

```powershell
uv venv --python 3.12 --managed-python
.\.venv\Scripts\Activate.ps1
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

使用源码仓库时，也可以在仓库根目录运行 [example/synthesize.py](example/synthesize.py)。这个示例脚本仅随源码分发。

```powershell
python -m example.synthesize `
  --model qwen3-tts-clone-0.6b-gguf `
  --reference-audio reference.wav `
  --reference-text "参考音频的实际内容。" `
  --text "你好，欢迎使用 StreamVox。" `
  --output output.wav
```

### 2. 用自然语言设计声音（VoxCPM2）

Mac 和 Windows 都能用文字描述音色。下面的示例沿用平台默认精度。在 Windows 的 NVIDIA CUDA 环境中，可按 [VoxCPM2 指南](docs/models/voxcpm2.md)指定 `precision="native_bf16"` 使用加速图。

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(model="voxcpm2-gguf") as engine:
    chunks = list(engine.stream(
        text="欢迎收听今日科技早报。",
        mode="text",
        control_text="沉稳清晰的年轻男声，语速平稳，吐字自然。",
        seed=42,
    ))
    sf.write("voxcpm2.wav", np.concatenate(chunks), engine.sample_rate)
```

### 3. 动态切换与叠加自定义 LoRA 音色

适配器需要与底座和后端兼容。下面使用两个本地 Qwen3-TTS LoRA 音色包，底座只加载一次。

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
