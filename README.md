# StreamVox

StreamVox 是一个本地运行的 Python 流式语音合成（TTS）库。传入文本和可选的参考音频、音色描述或 LoRA 音色包，引擎会逐块输出单声道 `float32` PCM 波形，可交给播放器、推流或保存为 WAV 文件。

按模型选择 llama.cpp、ONNX Runtime、专用 CUDA 算子或 NumPy，Apple Silicon 支持 MLX 和 Metal。**推理无需 PyTorch**。首次按名称加载且本地没有对应模型时，SDK 从 ModelScope 下载并校验权重。模型就绪后可离线运行。

**3.4.0 新增完整参考和更多声音控制。** 想让同一个人换一种情绪，先试只取声纹。喜欢原录音的停顿和咬字，用 [ZONOS3 完整参考](docs/models/zonos3-mini.md#用自己的录音)。有准确转写，想让下一句接上前文，用 [Ming 续读](docs/models/ming-3.0-tts.md#用同一个音色对照)。**手边没有录音**，也可以直接听[预设和声音设计](#没有录音也能试听)。

| 模型和用法 | Mac M5 首包 → 开口 | MLX 峰值 | Windows 4090 首包 → 开口 | 显存增量峰值 |
| --- | ---: | ---: | ---: | ---: |
| ZONOS3 · 只取声纹 | 85 → 176 ms | 2.00 GiB | 27 → 120 ms | 2.19 GiB |
| ZONOS3 · 完整参考 | 84 → 176 ms | 3.11 GiB | 28 → 121 ms | 2.75 GiB |
| Ming · 只取声纹 | 85 → 131 ms | 2.80 GiB | 19 → 61 ms | 3.11 GiB |
| Ming · 录音加转写续读 | 110 → 254 ms | 3.08 GiB | 28 → 179 ms | 4.02 GiB |

**首包相近，听见人声的时间可能差不少。** Mac 上只取声纹，两款模型都约 85 ms 拿到第一块音频，Ming 的开口中位数早了约 45 ms。生成长段落时，ZONOS3 在这两台机器上都更快。表中时间取音色准备好后的中位数，开口计入音频开头的静音。内存峰值包含建音色，磁盘上的模型大小另计。

[建音色要等多久](#建一次音色要多久) · [Mac 首句、P95 和内存](#mac-首包与统一内存) · [Windows 首句、P95 和显存](#windows-首包与显存) · [逐句数据与复测](docs/voice-modes.md)

支持 CPython 3.12，适用于 Windows x64 和 [macOS 15+ Apple Silicon](docs/macos.md)。Linux x86_64 可从源码运行。两个平台的安装包和校验文件见 [v3.4.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.4.0)。[从 2.x 或 3.x 升级](docs/migration-3.md) · [SDK 许可证](LICENSE) · [模型许可](docs/model-licenses.md)

## 文档导航

- **快速上手**　[模型怎么选](#模型怎么选) · [Mac 上的原版与实时版](#mac-上的原版与实时版) · [Mac 首包与内存](#mac-首包与统一内存) · [Windows 首包与显存](#windows-首包与显存) · [安装](#安装) · [快速开始](#快速开始) · [完整使用指南](docs/usage.md)
- **模型指南**　[Qwen3-TTS](docs/models/qwen3-tts-clone.md) · [S2-Pro](docs/models/s2-pro.md) · [Breeze TTS 2](docs/models/breeze-tts-2.md) · [VoxCPM2](docs/models/voxcpm2.md) · [MOSS-TTS-Nano](docs/models/moss-tts-nano.md) · [ZONOS3-Mini](docs/models/zonos3-mini.md) · [Ming 3.0 TTS](docs/models/ming-3.0-tts.md)
- **进阶与开发**　[离线权重优化（进阶）](docs/asset-optimization.md) · [接入新模型](docs/model-adapter-guide.md) · [构建与测试](docs/development.md) · [模型许可](docs/model-licenses.md) · [参与贡献](CONTRIBUTING.md)

## 模型怎么选

**同一个音色换情绪**　[ZONOS3-Mini](docs/models/zonos3-mini.md) 可以调耳语、语速和声音质感，还能混合两个声纹。[Ming 3.0 TTS 0.5B](docs/models/ming-3.0-tts.md) 可以写表演指令，在文字里放笑声、叹气等标签，也能说粤语和川渝方言。两者都能用一段录音建立角色，无需转写。[用同一条录音比较](docs/usage.md#用同一个音色换情绪)

**对话先看首包，再看后续音频能否跟上播放。** 优先试 MOSS-TTS-Nano。需要多语言克隆时先试 Qwen3-TTS 0.6B，想用文字设计音色可用 VoxCPM2。在 Mac 上用 Breeze TTS 2 做对话时，建议对比原版和实时版。

| 模型名 | 输出 | 适用场景 | Mac 统一内存门槛 | Windows 通用包参考配置 | 权重许可 |
| --- | ---: | --- | ---: | --- | --- |
| [`moss-tts-nano-onnx`](docs/models/moss-tts-nano.md) | 48 kHz | 轻量克隆、语音续写，通用包可用 CPU | 8 GiB | CPU 或 2 GB 显存，5 GB 内存 | Apache-2.0 |
| [`qwen3-tts-clone-0.6b-gguf`](docs/models/qwen3-tts-clone.md) | 24 kHz | 多语言克隆，优先低延迟 | 8 GiB | 3 GB 显存，5 GB 内存 | Apache-2.0 |
| [`qwen3-tts-clone-1.7b-gguf`](docs/models/qwen3-tts-clone.md) | 24 kHz | 多语言克隆，侧重音色还原 | 12 GiB | 4 GB 显存，6 GB 内存 | Apache-2.0 |
| [`voxcpm2-gguf`](docs/models/voxcpm2.md) | 48 kHz | 文字设计音色、参考克隆、续写 | 8 GiB | 8 GB 显存，12 GB 内存 | Apache-2.0 |
| [`breeze-tts-2-gguf`](docs/models/breeze-tts-2.md) | 24 kHz | 中英文克隆、声音设计、[表演指导与副语言事件](docs/models/breeze-tts-2.md#如何控制音色和表演) | 原版 12 GiB，实时版 8 GiB | 12 GB 显存，16 GB 内存 | 限研究与非商用 |
| [`zonos3-mini-gguf`](docs/models/zonos3-mini.md) | 44.1 kHz | 声纹、完整参考、预设、混声、耳语 | 16 GiB 实测 | RTX 4090 实测，支持 CPU | Apache-2.0 |
| [`ming-3.0-tts-0.5b`](docs/models/ming-3.0-tts.md) | 44.1 kHz | 声纹、续读、内置角色、声音设计、副语言 | 16 GiB 实测 | RTX 4090 实测，支持 CPU | MIT |
| [`s2-pro-4b-gguf`](docs/models/s2-pro.md) | 44.1 kHz | 多人对白、多参考音色、情绪标签 | 16 GiB | 12 GB 显存，8 GB 内存（默认上下文） | 限研究与非商用 |

ZONOS3 和 Ming 直接使用上游固定版本的权重，表中列出两端的实测设备，尚未测定最低内存。其余模型的 Mac 列是 [SDK 推荐原生权重](streamvox/assets/apple-models.json)时要求的设备总内存，还需满足 Metal 工作集和特性要求。其余 Windows 配置供选型参考。**实际占用**见[分平台实测](#实测速度与资源占用)，模型用途与再分发限制见[模型许可](docs/model-licenses.md)。

`TTSEngine` 可复用已保存的参考音色。在支持的模型和后端上，还能[切换或叠加 LoRA 音色](docs/usage.md#2-使用自定义-lora-音色包)，无需重新加载底座。

### Mac 上的原版与实时版

`breeze-tts-2-gguf` 默认使用[原版](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Dual-Apple)（BF16 生成网络，文件 5.86 GiB）。做跨语种克隆或复现已有结果时先用原版。需要边说边播时，可选[实时版](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Realtime-Apple)（8/6/4 位混合量化，文件 3.99 GiB）。两版都保留 24 kHz 和 16 个声学码本，按需分别下载。

实时版使用[专用 Metal 算子](docs/models/breeze-tts-2-realtime.md#为什么同时做量化和算子融合)。量化可能改变发音、停顿和音色，跨语种场景请先[对照试听](docs/models/breeze-tts-2-realtime-results.md#发音和音色)。下面的调用会显式启用实时版。

```python
from streamvox import TTSEngine

with TTSEngine(model="breeze-tts-2-gguf", variant="realtime") as engine:
    print(engine.model_id)  # breeze-tts-2-realtime-apple
    for pcm in engine.stream("我在听，接着说吧。", seed=42):
        print(engine.sample_rate, pcm.size)  # 可在这里将每块音频交给播放器
```

目前仅 Breeze TTS 2 提供 `realtime` 选项，需要支持 BF16 SIMD 的 Apple Silicon 和 Metal。两版均限研究与非商业用途。[查看设备要求、切换与音色复用](docs/macos.md#用同一接口选择原版或实时版)

## 实测速度与资源占用

### 建一次音色要多久

首次打开引擎、创建音色和每次合成会分别花时间。以下使用本地已有权重，录音长 7.52 秒。创建时间取两次测量的平均值，包含这次用到的额外权重校验和编码，不含网络下载。

| 模型和用法 | Mac 建音色 | Windows 建音色 | Mac 合成期间 MLX 峰值 | Windows 合成期间显存增量 |
| --- | ---: | ---: | ---: | ---: |
| ZONOS3 · 只取声纹 | 0.23 s | 0.052 s | 1.66 GiB | 2.19 GiB |
| ZONOS3 · 完整参考 | 5.97 s | 4.95 s | 1.68 GiB | 2.20 GiB |
| Ming · 只取声纹 | 0.18 s | 0.073 s | 2.80 GiB | 3.11 GiB |
| Ming · 续读 | 0.33 s | 0.49 s | 2.91 GiB | 4.02 GiB |

**常用的声音建议建好后保存。** ZONOS3 自录音频的完整参考首次另下约 5.20 GiB 编码器。把参考码存进音色包，下次可直接用，合成时也不用让这两份编码器常驻。只用预设或声纹无需下载它们。Ming 的续读编码器包含在基础模型里。[保存和切换示例](docs/models/zonos3-mini.md#用自己的录音)

### 首包有多快，什么时候能听见声音

下方两张大表采用相同的 7.52 秒合成参考音和 20 句中文，沿用同一份[计时代码](tools/apple_eval/generate.py)。ZONOS3 和 Ming 用 3.4.0 发布候选源码实测，ZONOS3 默认等齐 10 层码本，Ming 保留 10 步流匹配。其他模型保留 [3.2.0 正式包](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0) 的实测结果。每种配置分别用种子 42 和 2026 启动独立进程。

- **开口估计**在首包耗时上加上音频中振幅首次超过满幅 1% 前的静音。未计入播放器缓冲、网络和音频设备延迟。
- **首包延迟**从调用 `stream()` 到收到第一块非空 PCM。每轮在模型和音色就绪后测同一句，表中按顺序列出两次首句延迟。再各测 20 句，合并 40 次热请求，报告中位数（P50）和第 95 百分位（P95）。下载、初始化和音色准备另计。
- **首包可播**是第一块 PCM 自身的音频时长，取热请求中位数。首包可能包含静音，播放器也可能预先缓冲，实际听到声音会更晚。
- **总 RTF** 是 40 次热请求的合成总耗时除以输出音频总时长，越低越快。**缺口**统计首包立即起播时，预计累计缺音超过 80 ms 的请求数。[实时对话标准](docs/usage.md#测量首包与连续性)要求总 RTF 小于 1，且 40 句中至多 2 句超过缺口阈值。

### Mac 首包与统一内存

**macOS 26.4 · Apple M5 · 16 GB 统一内存**。使用 Apple 原生权重和默认分包，保留日常桌面负载。

| 模型 | 首包可播 ms | 首句首包 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | MLX 峰值 GiB | 整机 GPU 内存峰值 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZONOS3 · 声纹 | 212 | 102 / 90 | 85 / 88 | 0.110 | 0 / 40 | 2.00 | 2.32 |
| ZONOS3 · 完整参考 | 192 | 298 / 267 | 84 / 90 | 0.111 | 0 / 40 | 3.11 | 2.36 |
| Ming · 声纹 | 90 | 130 / 137 | 85 / 95 | 0.419 | 0 / 40 | 2.80 | 2.75 |
| Ming · 续读 | 90 | 261 / 187 | 110 / 162 | 0.465 | 0 / 40 | 3.08 | 3.58 |
| MOSS-TTS-Nano | 80 | 343 / 160 | 23 / 112 | 0.148 | 0 / 40 | 0.61 | 4.97 |
| Qwen3-TTS 0.6B | 160 | 209 / 110 | 85 / 145 | 0.529 | 0 / 40 | 1.71 | 7.24 |
| Qwen3-TTS 1.7B | 160 | 179 / 177 | 130 / 216 | 0.825 | 13 / 40 | 3.16 | 8.80 |
| VoxCPM2 | 160 | 266 / 297 | 122 / 198 | 0.594 | 0 / 40 | 1.83 | 7.14 |
| Breeze 实时版 | 80 | 81 / 81 | 132 / 377 | 0.812 | 5 / 40 | 3.55 | 7.12 |
| Breeze 原版 | 80 | 168 / 398 | 350 / 1316 | 1.920 | 40 / 40 | 5.41 | 8.37 |
| S2-Pro 4B | 46.4 | 217 / 18,425 | 147 / 934 | 2.189 | 40 / 40 | 6.59 | 9.20 |

本轮 **ZONOS3、Ming、MOSS、Qwen 0.6B 和 VoxCPM2** 达到 [SDK 的实时对话标准](docs/usage.md#测量首包与连续性)。Qwen 1.7B 和 Breeze 实时版平均快于播放，部分句子仍需缓冲。Breeze 原版和 S2-Pro 建议预合成。

- 上表中两款新模型的 40 条热请求都跟上了播放。另一次[多音色与情绪测试](docs/voice-results.md)中，M5 在系统繁忙时跑 Ming 有 18/40 句跟不上。做本地语音助手时，建议连同识别和对话模型一起测。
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

**Windows 11 Pro · RTX 4090 24 GB · i7-13700KF · 64 GB 内存**。主表采用默认分包，MOSS 的 CUDA 和纯 CPU 对照均用 F16。其他模型使用 CUDA。Qwen 使用 xvec 克隆。VoxCPM2 默认用 `lossless`。Breeze 的[优化包](docs/models/breeze-tts-2.md#cuda-优化包v2-q8-max-分支)用 `v2-q8-max` 和 `native_bf16`，与 Apple 实时版使用不同权重。

| 模型与配置 | 首包可播 ms | 首句首包 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZONOS3 · 声纹 | 202 | 30.1 / 30.0 | 27.3 / 29.4 | 0.035 | 0 / 40 | 1.21 | 2.19 |
| ZONOS3 · 完整参考 | 197 | 43.7 / 42.3 | 27.8 / 32.1 | 0.035 | 0 / 40 | 1.21 | 2.75 |
| Ming · 声纹 | 90 | 25.1 / 25.1 | 19.2 / 19.4 | 0.095 | 0 / 40 | 2.38 | 3.11 |
| Ming · 续读 | 90 | 34.8 / 36.0 | 27.9 / 28.6 | 0.103 | 0 / 40 | 3.17 | 4.02 |
| MOSS-TTS-Nano · CUDA | 80 | 46.3 / 41.2 | 27.9 / 30.5 | 0.115 | 0 / 40 | 1.31 | 1.39 |
| MOSS-TTS-Nano · CPU | 80 | 111.3 / 110.4 | 36.5 / 41.0 | 0.171 | 0 / 40 | 1.24 | — |
| Qwen 0.6B · 12 帧 | 640 | 210.0 / 191.0 | 195.4 / 201.2 | 0.178 | 0 / 40 | 2.58 | 1.55 |
| Qwen 1.7B · 12 帧 | 640 | 192.3 / 192.6 | 177.9 / 192.8 | 0.173 | 0 / 40 | 3.67 | 2.22 |
| VoxCPM2 · 默认 | 160 | 64.5 / 65.0 | 37.7 / 39.3 | 0.183 | 0 / 40 | 3.31 | 5.60 |
| Breeze · 通用 Q8 | 160 | 80.4 / 81.6 | 73.1 / 90.3 | 0.347 | 0 / 40 | 3.39 | 6.31 |
| Breeze · 优化包 | 160 | 89.9 / 73.4 | 70.4 / 93.2 | 0.329 | 0 / 40 | 3.65 | 5.05 |
| S2-Pro 4B · 默认 | 278.6 | 156.3 / 160.0 | 118.9 / 133.1 | 0.355 | 40 / 40 | 6.53 | 9.58 |

本轮默认分包下，**ZONOS3、Ming、MOSS、Qwen 两个规格、VoxCPM2 和 Breeze 两个版本**均达到上述实时对话标准。MOSS 在 CPU 上也通过，热首包中位数为 36.5 ms。

- **工作集**是 Windows 进程占用的物理内存峰值。**显存增量**是整卡相对模型加载前的峰值增量。两者各取两轮中的较大值。Mac 的统一内存与这里的独立显存不能直接换算。
- **S2-Pro** 首包中位数 118.9 ms，首包可播约 279 ms，第二包却要再等约 647 ms。按实测时序推算，等第二包再播可将超阈值缺口从 40 句降至 0 句，代价是从请求到起播约需 768 ms（中位数）。换参考音后请复测。

<details>
<summary>展开查看 Windows 上的初始化、音色准备、CPU 和 GPU 负载</summary>

| 模型与配置 | 初始化 s | 建音色 s | 进程 CPU | GPU 活跃率 | 显卡功率 W |
| --- | ---: | ---: | ---: | ---: | ---: |
| MOSS-TTS-Nano · CUDA | 1.87 / 1.90 | 0.08 / 0.08 | 4.8% | 33.6% | 81.0 |
| MOSS-TTS-Nano · CPU | 1.43 / 1.39 | 0.38 / 0.38 | 32.7% | — | — |
| Qwen 0.6B · 12 帧 | 4.18 / 2.55 | 0.76 / 0.68 | 3.6% | 46.6% | 143.0 |
| Qwen 1.7B · 12 帧 | 3.46 / 3.44 | 0.70 / 0.71 | 4.1% | 53.1% | 161.5 |
| VoxCPM2 · 默认 | 4.53 / 4.26 | 0.09 / 0.10 | 4.3% | 85.3% | 229.3 |
| Breeze · 通用 Q8 | 6.40 / 5.85 | 0.62 / 0.58 | 4.5% | 68.4% | 179.5 |
| Breeze · 优化包 | 6.95 / 6.26 | 0.58 / 0.59 | 4.8% | 69.0% | 178.4 |
| S2-Pro 4B · 默认 | 7.26 / 7.26 | 0.21 / 0.23 | 4.1% | 74.1% | 237.9 |

前两列各按种子 42、2026 的顺序列出两次观测。进程 CPU 按 24 个逻辑处理器归一。GPU 活跃率和功率为合成时段的整卡读数，包含后台程序。CPU 对照不采集显卡指标。

</details>

#### Windows 调整首包与精度

| 模型与配置 | 首包可播 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MOSS · CPU Q8_0 | 80 | 37.3 / 44.5 | 0.140 | 0 / 40 | 1.15 | — |
| Qwen 0.6B · 6 帧 | 160 | 102.9 / 124.7 | 0.171 | 38 / 40 | 2.58 | 1.55 |
| Qwen 0.6B · 8 帧 | 320 | 141.6 / 149.8 | 0.178 | 0 / 40 | 2.58 | 1.55 |
| Qwen 1.7B · 6 帧 | 160 | 106.5 / 126.2 | 0.175 | 36 / 40 | 3.67 | 2.22 |
| Qwen 1.7B · 8 帧 † | 320 | 131.4 / 154.8 | 0.179 | 0 / 40 | 3.66 | 2.22 |
| VoxCPM2 · BF16 | 160 | 32.0 / 35.8 | 0.159 | 0 / 40 | 3.56 | 4.84 |
| Breeze · 通用 Q8 1/1 帧 | 80 | 45.7 / 59.8 | 0.349 | 0 / 40 | 3.35 | 6.31 |
| Breeze · 优化包 1/1 帧 | 80 | 42.4 / 47.7 | 0.326 | 0 / 40 | 3.69 | 5.05 |
| S2-Pro 4B · 子集头 | 278.6 | 115.0 / 123.2 | 0.346 | 40 / 40 | 6.10 | 8.99 |

† v3.2.0 的 Qwen 1.7B 在 8 帧测试中有一轮因 CUDA 错误退出，表中采用整轮重跑结果。**3.2.1 已修复这个冲突**。发布前的修复测试包在同一台 4090 上完成 652 次 1.7B、8 帧合成，未再出现此错误。详见[原始记录](docs/windows-results.md#中断与复测)和[原因与修复验证](docs/windows-results.md#qwen-在-cuda-上中断的原因)。

- **Qwen** 建议先用默认 12 帧。在 3.2.1 上，两种规格需要更快响应时可试 `first_chunk_frames=8`。通用解码器预留 4 帧，设为 6 帧时首包可播 160 ms，与 Mac 一致，但 Windows 后续通常每包 960 ms，两款模型分别有 38 和 36 句出现超阈值缺口。[不同帧数的对照](docs/models/qwen3-tts-clone.md#5-实测速度与规格选型)
- **Breeze** 在 `engine.stream(...)` 传入 `first_chunk_frames=1, chunk_frames=1`，即可让首包与后续包都输出 80 ms，与 Apple 默认分包一致。优化包此时热首包中位数为 42.4 ms。
- **VoxCPM2** 可用 `precision="native_bf16"` 启用 CUDA BF16 图。**MOSS** 的 Q8_0 和 **S2-Pro** 的子集头需要[额外转换权重](docs/asset-optimization.md)。

[Windows 全部配置、后端与复测方法](docs/windows-results.md) · [逐句测量记录](docs/performance-windows-3.2.0.json) · [在自己的设备上测速](docs/usage.md#测量首包与连续性)

## 安装

### macOS（Apple Silicon）

从 [v3.4.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.4.0) 下载 arm64 安装包，在文件所在目录用原生 CPython 3.12 执行以下命令。也可[直接运行源码](docs/macos.md#安装)。

```sh
uv venv --python 3.12
uv pip install ./streamvox-3.4.0-cp312-none-macosx_15_0_arm64.whl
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

从 [v3.4.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.4.0) 下载 `streamvox-3.4.0-cp312-none-win_amd64.whl`，按你的硬件选一条命令安装。

| 硬件环境 | 安装命令 |
| --- | --- |
| 纯 CPU | `uv pip install "./streamvox-3.4.0-cp312-none-win_amd64.whl[cpu]"` |
| AMD / Intel 显卡或核显（DirectML） | `uv pip install "./streamvox-3.4.0-cp312-none-win_amd64.whl[directml]"` |
| NVIDIA 显卡（全 CUDA，推荐） | `uv pip install "./streamvox-3.4.0-cp312-none-win_amd64.whl[onnx-cuda,llama-cuda]"` |
| NVIDIA 显卡（ONNX 走 DirectML，语言模型走 CUDA） | `uv pip install "./streamvox-3.4.0-cp312-none-win_amd64.whl[directml,llama-cuda]"` |

只使用 **ZONOS3 或 Ming** 时，在 NVIDIA 机器上安装 `uv pip install "./streamvox-3.4.0-cp312-none-win_amd64.whl[onnx-cuda]"` 即可。两者直接调用 CUDA、cuBLAS 和 NVRTC。无需安装 PyTorch、llama.cpp 或单独的 CUDA Toolkit。没有可用的 CUDA 运行库时，`device="auto"` 使用 CPU。用 `device="gpu"` 可要求必须使用 GPU。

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

### 没有录音也能试听

安装后运行这段 Python，当前目录会生成两个 WAV。第一个用 ZONOS3 的中文预设，第二个让 Ming 根据文字设计声音。初次运行会下载基础权重。

```python
import soundfile as sf
from streamvox import TTSEngine

line = "你来得正好，窗边还给你留着一个位子。"
for model, options in [
    ("ZONOS3", {"preset": "Meilin", "mode": "reference"}),
    ("Ming-3.0-TTS", {"task": "VOICE_DESIGN", "controls": {"style": "温暖、沉稳的青年男声，像在和老朋友聊天。"}}),
]:
    with TTSEngine(model) as engine:
        (audio,) = engine.stream(line, stream=False, seed=42, **options)
        sf.write(f"{model}.wav", audio, engine.sample_rate)
```

想边生成边播，去掉 `stream=False`，用 `for chunk in engine.stream(...)` 逐块接收 PCM。也可以在仓库根目录用示例命令直接试。

```bash
python -m example.synthesize --model ZONOS3 --preset Meilin --mode reference --text "我给你留了个座位。" --output preset.wav
python -m example.synthesize --model Ming-3.0-TTS --task FREEFORM --instruction "声音轻一点，像是怕把人吵醒。" --text "我们明天再说吧。" --output quiet.wav
```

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
