# VoxCPM2 系列能力说明

[返回 README](../../README.md) · [使用文档](../usage.md) · [模型许可与来源](../model-licenses.md)

VoxCPM2 将正文与声音条件（文字描述、参考录音或语音上下文）统一转换为 48,000 Hz 单声道连续语音。StreamVox 接入型号为 `voxcpm2-gguf`，架构由双 GGUF 语言模型（`base_lm` + `residual_lm`）、连续流匹配扩散（`LocEnc` + `LocDiT` ONNX）与同进程双流 `AudioVAE` 声码器组成。

通过 `create_voice()` 提取的 L1 音色资产会一次性预编码 `left`（续写）与 `right`（音色参考）双补零特征并持久化到 `VoiceBundle v2`，正式流式请求热路径零参考编码开销。默认转换权重采用 Apache-2.0，来源与条款见 [模型许可与来源](../model-licenses.md)。

## 1. 模型能力

### 1.1 四种生成模式

| 模式名 | 数字值 | 参考音频 | `prompt_text` | `control_text` | 使用的条件 |
| --- | ---: | --- | --- | --- | --- |
| `text` | `0` | 无需 | 无需 | 生效 | 正文和可选的声音设计描述（纯 LoRA 音色亦自动走此模式）。 |
| `ref` | `1` | 必需 | 无需 | 生效 | 参考录音的音色特征和可选表达描述。 |
| `continuation` | `2` | 必需 | 必需 | 忽略并告警 | 已有录音及其转写上下文，接续生成后续内容。 |
| `ref_continuation` | `3` | 必需 | 必需 | 忽略并告警 | 同一录音的音色特征与续写上下文同时生效。 |

省略 `mode` 时自动推导：无参考音频特征（含纯文本与纯 LoRA 音色）走 `text`；有音频且有非空 `prompt_text` 走 `continuation`；仅有音频则按默认配置走 `ref`。显式请求续写但缺少 `prompt_text` 时告警并回退 `ref`。

### 1.2 多语种与非语言标签

上游模型卡覆盖 30 种语言（中、英、日、韩、法、德、西、俄、阿拉伯、印地、泰、越等，详见 [VoxCPM2 官方模型卡](https://huggingface.co/openbmb/VoxCPM2)），公开接口无单独 `language` 参数，直接输入目标语言正文。文本预处理原样保护以下 11 个区分大小写的非语言拟声标签：

```text
[laughing] [sigh] [Uhm] [Shh]
[Question-ah] [Question-ei] [Question-en] [Question-oh]
[Surprise-wa] [Surprise-yo] [Dissatisfaction-hnn]
```

## 2. 典型使用方式

### 2.1 纯文本声音设计（`mode="text"`）

```python
from pathlib import Path

import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="voxcpm2-gguf",
    device="auto",
    precision=PrecisionPolicy.NATIVE_BF16,  # CUDA 存在 *.cuda_bf16.onnx 时自动加速
    verify_model_sha256=True,
) as engine:
    chunks = list(engine.stream(
        text="欢迎来到语音控制台，接下来我将介绍部署流程。",
        mode="text",
        control_text="沉稳的中年男性讲解员，声音偏低，语速平稳，表达清晰。",
        seed=42,
    ))
    if not chunks:
        raise RuntimeError("本次合成未返回音频。")
    output = Path("voxcpm2-text.wav")
    sf.write(output, np.concatenate(chunks), engine.sample_rate)
    print(output.resolve(), engine.last_telemetry.to_dict())
```

### 2.2 单参考音色克隆（`mode="ref"`）

```python
voice = engine.create_voice(
    voice_id="demo_role",
    audio_path="reference.wav",
    persist=False,
)
chunks = list(engine.stream(
    text="您好，您的订单已经发货，预计明天下午送达。",
    voice=voice,
    mode="ref",
    control_text="语速稍快，声音明亮，语气亲切。",
))
```

### 2.3 续写（`continuation` / `ref_continuation`）

准备准确匹配录音内容的 `prompt_text`，在 `stream()` 中指定 `mode="continuation"` 或 `mode="ref_continuation"`（两者均会忽略 `control_text`）：

```python
voice = engine.create_voice(
    voice_id="continuation_role",
    audio_path="reference.wav",
    prompt_text="今天我们先讨论两个问题。",
    persist=False,
)
chunks = list(engine.stream(
    text="接下来，我们继续讨论第三个问题。",
    voice=voice,
    mode="continuation",
))
```

### 2.4 请求参数一览

初始化 `n_ctx` 默认 `8192`。

| 参数 | 默认值 | 作用与边界 |
| --- | --- | --- |
| `mode` | 自动推导 | `text`/`ref`/`continuation`/`ref_continuation` 或整数/数字串 `0..3`。 |
| `control_text` | `None` | 声音或表达自然语言描述，仅 `text` 与 `ref` 模式生效。 |
| `prompt_text` | `None` | 可选覆盖音色内的参考转写文本。 |
| `inference_timesteps` | `10` | LocDiT Euler 扩散步数（正整数；CFG-Zero-Star 实际执行 `N-1` 步）。 |
| `cfg_value` | `2.0` | LocDiT Classifier-Free Guidance 强度（`> 0`）。 |
| `seed` | `None` | 随机种子（整数）；多段文本在给定种子上逐段递增。 |
| `max_length` / `min_length` | `300` / `20` | 分段 token 上限（同时将每段停止保护上限设为 `max_length * 2` 个 patch）与合并下限。 |
| `remove_meaningless_chars` | `True` | 按白名单清理非法字符并保护上述 11 个非语言标签。 |
| `track_performance` | `False` | 开启结构化性能日志（`engine.last_telemetry` 始终记录）。 |

## 3. 热插拔 LoRA 与 Fixed-Slot 机制

VoxCPM2 声明支持 3 个逻辑适配器阶段：**`("base_lm", "residual_lm", "locdit")`**，实现 GGUF 与 ONNX 混合热切换：

- **`base_lm` / `residual_lm`（GGUF LoRA）**：使用 `GgufAdapterPool` 零重载热切换，且双 LM 共享原子 `PrefixKVCache` 事务与 `adapter_fingerprint` 强隔离，防止跨音色 KV 污染。
- **`locdit`（ONNX 混合 LoRA）**：由 `FlowDiTStage` 同时支持两种模式：
  1. **`onnx_adapter`**：使用 ORT 1.21.1 原生 `RunOptions.add_active_adapter` 动态挂载 `.onnx_adapter`。
  2. **`onnx_fixed_slot`（CUDA Graph 零重捕）**：当模型目录包含旁路 `locdit_estimator.fixed_slot.onnx` 时，**无 LoRA 请求始终执行无槽纯底座图（零空算开销）**；仅当挂载 `onnx_fixed_slot` 权重时切至 Fixed-Slot 图并原地覆写固定 GPU 显存地址槽位，在不重捕 CUDA Graph 的前提下完成毫秒级热切。
- 注册 `kind="lora"` 的纯 LoRA `VoiceBundle v2` 时无需提供参考录音，引擎自动切入 `mode="text"` 直接合成。打包与叠加用法见 [自定义音色与 LoRA 热切换](../usage.md#自定义音色与-lora-热切换voicebundle-v2)。

## 4. Phase 1 实测数据与 CUDA BF16 离线优化

下表来自 [Phase 1 全家族实测记录](../performance-phase1.json)（2026-12-14，Windows 11，RTX 4090 24 GB，i7-13700KF，CUDA，`mode="ref"`, `seed=42`）：

| 资产配置与精度档位 | 初始化 | `create_voice` | 首包 (TTFB) | Prefill | RTF | 相对实时速度 | 显存增量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 SDK 2.0.0 基线 | — | — | 113.4 ms | — | 0.344 | 2.91× | — |
| 存量默认 `LOSSLESS`（FP32 LocDiT/LocEnc） | 4.40 s | 1.06 s | 37.0 ms | 12.5 ms | 0.177 | 5.64× | +5,732 MiB |
| **转换 `cuda_bf16` + `NATIVE_BF16`** | **4.24 s** | **1.06 s** | **33.2 ms** | 12.5 ms | **0.155** | **6.47×** | **+4,950 MiB** |

相比存量默认 FP32 ONNX，转换后的 `cuda_bf16` 变体（融合 25 处 RMSNorm + BF16 MatMul，余弦相似度分别达 0.999980 / 0.999945）进一步减少 **782 MiB 显存（-13.6%）**、降低首包 **10.1%**、提速 **14.6%**；相比 SDK 2.0.0 首包下降 **70.7%**、整体提速 **2.23×**。

**离线优化命令**（在 CUDA 环境中执行，AudioVAE 保持原 FP16 不做转换）：

```powershell
python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locdit_estimator.onnx" `
  --output "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locdit_estimator.cuda_bf16.onnx" --verify

python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locenc.onnx" `
  --output "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locenc.cuda_bf16.onnx" --verify
```

产物落盘同目录后，初始化传入 `precision=PrecisionPolicy.NATIVE_BF16` 即自动启用。

## 5. 参考与致谢

OpenBMB 团队提供了原始 VoxCPM2 模型。更多声音设计与控制提示技巧可参考 [官方最佳实践](https://voxcpm.readthedocs.io/zh-cn/latest/cookbook.html)，调用接口以 StreamVox 当前文档为准。
