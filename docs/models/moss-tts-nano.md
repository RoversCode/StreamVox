# MOSS-TTS-Nano

[返回 README](../../README.md) · [使用指南](../usage.md) · [离线权重优化](../asset-optimization.md) · [模型许可](../model-licenses.md)

MOSS-TTS-Nano 是一款约 1 亿参数的超轻量流式语音模型，输出 48 kHz 单声道 `float32` PCM 音频，注册名为 `moss-tts-nano-onnx`。它支持参考音色克隆、纯文本生成和带上下文续写，通用包可在纯 CPU 上运行。对话场景建议同时测量首包延迟和整句速度。

在符合条件的 Apple Silicon 设备上，首次按模型名安装到空目录时，SDK 会选择 [MOSS Apple 权重](https://www.modelscope.cn/models/ChengHee/StreamVox-MOSS-TTS-Nano-Apple)。MLX 直接执行来自 OpenMOSS 的 BF16 网络、16 个音频头和 FP32 声码器。用户回合模板包含上游的起始标记。克隆时请使用同一个角色的干净单人录音，并核对提示词转写。长句仍可能出现音色变化、重复或拖尾。参见 [macOS 指南](../macos.md)。

通用仓库 `ChengHee/moss-tts-nano-onnx` 已内置 `starcoder2` F16 GGUF 加速权重，首次下载后引擎会自动启用，无需手动转换（同时保留原始 ONNX 权重作为兼容后备）。模型权重采用 Apache-2.0 许可，详情见 [模型许可与来源](../model-licenses.md)。

## 1. 支持语言与模式

上游列出 19 种支持语言（中、英、日、韩、德、法、西、意、俄、阿、葡等，完整名单见 [官方说明](https://github.com/OpenMOSS/MOSS-TTS-Nano#supported-languages)）。调用时无需传 `language` 参数，直接输入对应语言正文即可。

| 模式（`mode`） | 数字值 | 音频与转写要求 | 默认选择 |
| --- | ---: | --- | --- |
| `voice_clone` | `0` | 需要参考音频；`prompt_text` 可省略。 | 传入含参考音频的 `voice` 时默认使用。 |
| `continuation` | `1` | 可纯文本无参考生成；若要沿参考音频续写，需同时提供准确 `prompt_text`。 | `voice=None` 或纯 LoRA 音色时默认使用。 |

## 2. 快速示例

### 参考音色克隆（`voice_clone`）

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(
    model="moss-tts-nano-onnx",
    device="auto",  # Apple 原生包使用集成 GPU，通用包可指定 "cpu"
) as engine:
    voice = engine.create_voice(
        voice_id="moss_demo",
        audio_path="reference.wav",
        persist=False,
    )
    chunks = list(engine.stream(
        text="好的，下面我继续介绍这个模型的部署流程。",
        voice=voice,
        mode="voice_clone",
        seed=42,
    ))
    sf.write("moss-clone.wav", np.concatenate(chunks), engine.sample_rate)
```

### 纯文本生成与续写（`continuation`）

```python
from streamvox import TTSEngine

with TTSEngine(model="moss-tts-nano-onnx") as engine:
    # 1. 无参考纯文本生成
    text_chunks = list(engine.stream(
        text="这段语音只根据输入文本直接生成。",
        voice=None,
        mode="continuation",
    ))

    # 2. 沿参考音频继续说下去（需填写准确 prompt_text）
    cont_voice = engine.create_voice(
        voice_id="moss_cont",
        audio_path="reference.wav",
        prompt_text="今天我们先介绍运行环境。",
        persist=False,
    )
    continued = list(engine.stream(
        text="接下来，我们把服务启动起来。",
        voice=cont_voice,
        mode="continuation",
    ))
```

## 3. 常用参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `mode` | 自动判断 | `voice_clone` / `continuation`，或 `0` / `1`。 |
| `seed` | `None` | 随机种子（整数）。 |
| `do_sample` | `True` | 设为 `False` 使用贪心解码。 |
| `end_guard` | `False` | MLX 音色克隆采样时可开启。调整结束判断，可能改变停顿或提前收尾。请先用相同文本与种子试听。 |
| `max_new_frames` | `375` | 单段最多生成的音频帧数（每帧 80 ms）。 |
| `first_chunk_frames` / `steady_chunk_frames` | `1` / `4` | 首块和稳态帧数。Apple GPU 默认第二包为 2 帧，显式指定分包参数会改变该行为。 |
| `max_length` / `min_length` | `80` / `12` | 长文本分段上限与短句合并下限（按 token 计）。 |
| `remove_meaningless_chars` | `True` | 过滤控制字符与无意义符号。 |
| `track_performance` | `False` | 开启后在流结束时打印耗时摘要（`engine.last_telemetry` 始终可用）。 |

## 4. 自定义 LoRA 音色

通用包的 GGUF 路径支持为 **`global_lm`** 和 **`local_lm`** 两个阶段挂载 `gguf_lora` 音色包，底座无需重载即可热切换；纯 LoRA 音色（`kind="lora"`）无需参考音频，会自动走 `continuation` 模式直出音频。打包与加载步骤见 [使用指南 — 自定义 LoRA](../usage.md#2-使用自定义-lora-音色包)。

> 如果因为排错需要临时回退到旧版纯 ONNX 路径，或想指定本地单独转换的 `Q8_0` GGUF 目录，可通过 `MossTTSNanoFamily(force_onnx=True)` 或 `MossTTSNanoFamily(gguf_dir=...)` 注册自定义 `FamilyRegistry`。

## 5. 实测速度与资源占用

[Mac 实测](../../README.md#mac-首包与统一内存)使用 3.2.0 正式包和原生权重。下面是 [Windows 历史基准](../performance-phase1.json)（2.1.2 开发版，Windows 11，RTX 4090，i7-13700KF）。每个模式预热一次，首包和 RTF 取接下来三次的中位数。显存为相对加载前的峰值增量。使用 `voice_clone` 和 `seed=42`。内存为进程工作集峰值。

| 后端 | 权重规格 | 初始化 | 首包延迟 (TTFB) | RTF | 实时倍率 | 资源占用 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | 通用包 F16 GGUF | 2.00 s | **17.6 ms** | **0.100** | **10.0×** | 显存 +1.30 GiB / 内存 1.37 GiB |
| CPU | 通用包 F16 GGUF | 1.42 s | **43.3 ms** | 0.167 | 6.0× | 内存 1.16 GiB |
| CPU | 可选 Q8_0 GGUF（本地转换） | 1.43 s | 50.7 ms | **0.136** | **7.3×** | 内存 1.07 GiB |

在这台 CPU 上，F16 首包快约 7 ms。[Q8_0 转换](../asset-optimization.md#1-moss-tts-nano纯-cpu-转-q8_0)可减少工作集并提高整句吞吐。两者都与 Apple 的 MLX 路径分开。

## 6. 参考与致谢

OpenMOSS 团队提供了原始 MOSS-TTS-Nano 与音频编解码器，上游仓库见 [OpenMOSS/MOSS-TTS-Nano](https://github.com/OpenMOSS/MOSS-TTS-Nano)。
