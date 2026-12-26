# VoxCPM2

[返回 README](../../README.md) · [使用指南](../usage.md) · [离线权重优化](../asset-optimization.md) · [模型许可](../model-licenses.md)

VoxCPM2 输出 48 kHz 高采样率单声道 `float32` 语音，注册名为 `voxcpm2-gguf`。它同时支持用自然语言文字设计声音、单参考音色克隆以及沿参考音频续写，适合既要高音质又要灵活控声的应用。

在符合条件的 Apple Silicon 设备上，首次按模型名安装到空目录时，SDK 会选择 [VoxCPM2 Apple 权重](https://www.modelscope.cn/models/ChengHee/StreamVox-VoxCPM2-Apple)。语言模型复用通用 Q8_0 GGUF，由 llama.cpp Metal 直接读取。MLX 使用预排布的参考音编码、局部网络与音频解码参数。扩散时间表保持不变。参见 [macOS 指南](../macos.md)。

通用仓库 `ChengHee/voxcpm2-gguf` 已附带通过数值验证的 CUDA BF16 加速权重，在 NVIDIA 显卡上初始化时传入 `precision=PrecisionPolicy.NATIVE_BF16` 即可自动启用，无需手动转换。默认转换权重采用 Apache-2.0 许可，详情见 [模型许可与来源](../model-licenses.md)。

## 1. 支持语言、模式与非语言标签

上游覆盖 30 种语言（中、英、日、韩、法、德、西、俄、阿拉伯、印地、泰、越等，详见 [官方模型卡](https://huggingface.co/openbmb/VoxCPM2)）。接口没有单独的 `language` 参数，直接输入目标语言正文即可。

### 四种生成模式

| 模式（`mode`） | 数字值 | 参考音频 | `prompt_text` | `control_text` | 适用场景 |
| --- | ---: | --- | --- | --- | --- |
| `text` | `0` | 不需要 | 不需要 | 生效 | 纯文本生成或用文字设计声音（纯 LoRA 音色自动走此模式）。 |
| `ref` | `1` | 必需 | 不需要 | 生效 | 克隆参考音频的音色，可同时用 `control_text` 调整语气。 |
| `continuation` | `2` | 必需 | 必需 | 忽略 | 沿参考音频和对应转写上下文继续生成。 |
| `ref_continuation` | `3` | 必需 | 必需 | 忽略 | 同时保持参考音色并沿上下文续写。 |

省略 `mode` 时引擎会自动选择：无参考音频走 `text`；有参考音频且给了 `prompt_text` 走 `continuation`；仅有参考音频走 `ref`。

### 拟声与情绪标签

文本预处理会原样保留以下 11 个区分大小写的标签，可直接插在正文中：

```text
[laughing] [sigh] [Uhm] [Shh]
[Question-ah] [Question-ei] [Question-en] [Question-oh]
[Surprise-wa] [Surprise-yo] [Dissatisfaction-hnn]
```

## 2. 快速示例

### 用文字设计声音（`mode="text"`）

以下为 NVIDIA CUDA 配置。Apple Silicon 或 CPU 上请使用 `TTSEngine(model="voxcpm2-gguf")`，由引擎选择平台默认精度。

```python
import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="voxcpm2-gguf",
    device="gpu:0",
    precision=PrecisionPolicy.NATIVE_BF16,  # NVIDIA CUDA 下自动启用默认附带的 BF16 加速图
) as engine:
    chunks = list(engine.stream(
        text="欢迎来到语音控制台，接下来我将介绍部署流程。",
        mode="text",
        control_text="沉稳的中年男性讲解员，声音偏低，语速平稳，表达清晰。",
        seed=42,
    ))
    sf.write("voxcpm2-text.wav", np.concatenate(chunks), engine.sample_rate)
```

### 参考音色克隆（`mode="ref"`）与续写（`mode="continuation"`）

```python
from streamvox import TTSEngine

with TTSEngine(model="voxcpm2-gguf") as engine:
    # 1. 参考音色克隆（可配合 control_text 微调表达）
    voice = engine.create_voice(
        voice_id="demo_role",
        audio_path="reference.wav",
        persist=False,
    )
    ref_chunks = list(engine.stream(
        text="您好，您的订单已经发货，预计明天下午送达。",
        voice=voice,
        mode="ref",
        control_text="语速稍快，声音明亮，语气亲切。",
    ))

    # 2. 沿参考音频续写（需填写准确的 prompt_text）
    cont_voice = engine.create_voice(
        voice_id="cont_role",
        audio_path="reference.wav",
        prompt_text="今天我们先讨论两个问题。",
        persist=False,
    )
    continued = list(engine.stream(
        text="接下来，我们继续讨论第三个问题。",
        voice=cont_voice,
        mode="continuation",
    ))
```

## 3. 常用参数

初始化默认上下文长度 `n_ctx=8192`。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `mode` | 自动判断 | `text` / `ref` / `continuation` / `ref_continuation` 或 `0..3`。 |
| `control_text` | `None` | 声音或表达的自然语言描述（仅 `text` 和 `ref` 模式生效）。 |
| `prompt_text` | `None` | 可选覆盖音色里保存的参考转写文本。 |
| `inference_timesteps` | `10` | 扩散采样步数（正整数，越大越慢但细节更稳）。 |
| `cfg_value` | `2.0` | 条件引导强度（`> 0`）。 |
| `seed` | `None` | 随机种子（整数）。 |
| `max_length` / `min_length` | `300` / `20` | 长文本分段上限与短句合并下限。 |
| `remove_meaningless_chars` | `True` | 过滤非法字符，同时保护上面的 11 个拟声标签。 |
| `track_performance` | `False` | 开启后打印耗时摘要（`engine.last_telemetry` 始终可用）。 |

## 4. 自定义 LoRA 音色

通用包可为 `base_lm` 和 `residual_lm` 挂载 `gguf_lora`，为 `locdit` 挂载 `onnx_adapter` 或 `onnx_fixed_slot`。Apple 原生包用 MLX 执行 LocDiT，使用该阶段的 ONNX 适配器需切换到兼容的通用包。

- 底座常驻零重载，切换音色或调节缩放系数时前缀缓存自动隔离；
- 仅挂载 `kind="lora"` 的纯 LoRA 音色包时无需提供参考录音，引擎会自动进入 `text` 模式；
- 若目录中准备了 `locdit_estimator.fixed_slot.onnx`，未挂载 LoRA 时仍走纯底座图无额外开销，挂载 `onnx_fixed_slot` 时可原地更新显存权重、避免重捕 CUDA Graph。

音色打包与叠加方法见 [使用指南 — 自定义 LoRA](../usage.md#2-使用自定义-lora-音色包)。

## 5. 实测速度与资源占用

以下为 [StreamVox 3.2.0 正式包在 Windows 11 上的实测](../windows-results.md)。硬件为 RTX 4090 24 GB、i7-13700KF 和 64 GB 内存。每种配置启动两次，每轮先测首句，再测 20 条中文短句。表中报告 40 次热请求，缺口列为首包即播时预计累计缺音超过 80 ms 的句数。工作集和显存增量分别取两轮峰值。[Mac 同语料结果](../../README.md#mac-首包与统一内存)

| 配置 | 首包可播 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lossless` | 160 | 37.7 / 39.3 | 0.183 | 0 / 40 | 3.31 | 5.60 |
| `native_bf16` | 160 | 32.0 / 35.8 | 0.159 | 0 / 40 | 3.56 | 4.84 |

两行都使用 `mode="ref"`。CUDA 上显式开启 `native_bf16` 后，LocDiT 和 LocEnc 选用了随通用包提供的加速图。通用包建议预留 8 GB 显存与 12 GB 内存。自行导出的 FP32 目录可按[离线权重优化](../asset-optimization.md#5-voxcpm2自建目录生成-cuda-bf16-变体)补齐 BF16 文件。Apple 原生包使用独立的 MLX 路径。

## 6. 参考与致谢

OpenBMB 团队提供了原始 VoxCPM2 模型。更多声音描述提示词技巧可参考 [VoxCPM 官方 Cookbook](https://voxcpm.readthedocs.io/zh-cn/latest/cookbook.html)，调用接口以 StreamVox 文档为准。
