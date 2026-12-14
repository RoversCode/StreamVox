# MOSS-TTS-Nano 能力说明

[返回 README](../../README.md) · [使用文档](../usage.md) · [模型许可与来源](../model-licenses.md)

MOSS-TTS-Nano 是一款约 1 亿参数的超轻量流式语音合成模型，输出 48,000 Hz 单声道 `float32` PCM 音频，注册名为 `moss-tts-nano-onnx`。它支持单参考音色克隆、无参考纯文本生成与带上下文续写，兼顾纯 CPU 边缘部署与 GPU 极速高吞吐。

默认转换权重采用 Apache-2.0，原始来源与条款见 [模型许可与来源](../model-licenses.md)。

## 1. 双引擎路径架构（GGUF 主路径 + ONNX 兼容路径）

五层架构下的 MOSS-TTS-Nano 拥有两条并存的执行路径，无需更换模型名即可无缝升级：

1. **`starcoder2` GGUF 主路径（强烈推荐）**：通过 `tools.convert_assets.cli moss-to-gguf` 将本机 ONNX 一键离线转换为 llama.cpp `b8683` `starcoder2` 架构四件套（12 层 `global.gguf` + 1 层 `local.gguf` + `moss_embeddings_and_heads.safetensors` + `moss_gguf_meta.json`）。放于 `<model_dir>/ckpt/gguf/` 后由运行时**自动探测启用**，解锁 `PrefixKVCache`、cuBLAS 16 路码本头、CPU 物理性能核分区以及动态热插拔 GGUF LoRA。
2. **存量 ONNX 兼容路径**：未执行转换的原始模型目录开箱即用，自动走深度优化的 `MossOnnxRunner`；两者共享同进程 `UnifiedStreamingPipeline` 与 GPU 52 状态乒乓声码器（Windows 自动模式下检测到 DirectML 时，Codec Decode Step 会定向回退 CPU 以保证稳定）。

如需显式指定独立转换目录或强制回退存量 ONNX，可通过 `MossTTSNanoFamily` 与 `FamilyRegistry` 配置：

```python
from pathlib import Path
from streamvox import TTSEngine
from streamvox.families.moss_tts_nano import MossTTSNanoFamily
from streamvox.families.registry import FamilyRegistry

registry = FamilyRegistry()
# 显式指定独立 Q8_0 GGUF 目录（或传 force_onnx=True 强制使用存量 ONNX）
registry.register(MossTTSNanoFamily(gguf_dir=Path("./ckpts/moss-tts-nano-gguf-q8")))

with TTSEngine(model="moss-tts-nano-onnx", device="cpu", registry=registry) as engine:
    print(engine.runtime_info.metadata["engine_mode"])  # "gguf"
```

## 2. 支持语言与模式

上游具名列出 19 种语言（中、英、德、西、法、日、意、匈牙利、韩、俄、波斯、阿、波兰、葡、捷克、丹麦、瑞典、希腊、土耳其；[官方语言表](https://github.com/OpenMOSS/MOSS-TTS-Nano#supported-languages)）。公开接口无 `language` 开关，直接输入目标语言文本即可。

| 模式 | 数字值 | 音频与转写要求 | 默认选择规则 |
| --- | ---: | --- | --- |
| `voice_clone` | `0` | 必须有参考音频；`prompt_text` 可省略且不参与该模式生成。 | 传入含参考码本的 `create_voice()` 音色时默认采用。 |
| `continuation` | `1` | 可无参考纯文本生成；带参考续写时必须同时提供音频与非空 `prompt_text`。 | `voice=None` 或纯 LoRA 音色（`kind="lora"`）时默认采用。 |

## 3. 典型示例与请求参数

### 3.1 单参考音色克隆（`voice_clone`）

```python
from pathlib import Path

import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="moss-tts-nano-onnx",
    device="cpu",  # 有 NVIDIA GPU 时可改为 device="gpu:0"
    precision=PrecisionPolicy.LOSSLESS,
    verify_model_sha256=True,
) as engine:
    voice = engine.create_voice(
        voice_id="moss_voice",
        audio_path="reference.wav",
        persist=False,
    )
    chunks = list(engine.stream(
        text="好的，下面我继续介绍这个模型的部署流程。",
        voice=voice,
        mode="voice_clone",
        seed=42,
        track_performance=True,
    ))
    if not chunks:
        raise RuntimeError("本次合成未返回音频。")
    output = Path("moss-clone.wav")
    sf.write(output, np.concatenate(chunks), engine.sample_rate)
    print(output.resolve(), engine.last_telemetry.to_dict())
```

### 3.2 纯文本生成与带参考续写（`continuation`）

```python
# 1. 无参考纯文本生成
chunks = list(engine.stream(
    text="这段语音只使用目标文本生成。",
    voice=None,
    mode="continuation",
))

# 2. 沿参考音频续写（需提供准确 prompt_text）
cont_voice = engine.create_voice(
    voice_id="moss_continuation",
    audio_path="reference.wav",
    prompt_text="今天我们先介绍部署环境。",
    persist=False,
)
chunks = list(engine.stream(
    text="接下来，我们开始安装运行依赖。",
    voice=cont_voice,
    mode="continuation",
))
```

### 3.3 请求参数一览

| 请求参数 | 默认值 | 作用与边界 |
| --- | --- | --- |
| `mode` | 随音色自动选择 | `voice_clone` / `continuation` 或 `0` / `1`。 |
| `seed` | `None` | 随机种子（整数）。 |
| `do_sample` | `True` | 为 `False` 时退化为贪心选择。 |
| `max_length` / `min_length` | `80` / `12` | SentencePiece token 分段上限（正整数）与短句合并下限（非负整数）。 |
| `max_new_frames` | `375` | 单段最大生成音频帧数（每帧 80 ms，正整数）。 |
| `first_chunk_frames` / `steady_chunk_frames` | `1` / `4` | 首块与稳态声码器解码帧数（正整数）。 |
| `remove_meaningless_chars` | `True` | 按允许字符集过滤控制符与无意义符号。 |
| `track_performance` | `False` | 开启结构化性能日志（`engine.last_telemetry` 始终记录）。 |

### 3.4 热插拔 LoRA 挂载层

在 **`starcoder2` GGUF 主路径**下，MOSS-TTS-Nano 支持 **`("global_lm", "local_lm")`** 两个逻辑阶段的 `gguf_lora` 动态热切换，并由 `PrefixKVCache` 按 `adapter_fingerprint` 隔离前缀。注册 `kind="lora"` 的纯 LoRA 音色包时无需参考录音，运行时自动切入 `continuation` 模式跳过参考前缀以压低首包。详见 [自定义音色与 LoRA 热切换](../usage.md#自定义音色与-lora-热切换voicebundle-v2)。

多说话人对白请参考 [S2-Pro](s2-pro.md)，自然语言声音设计请参考 [VoxCPM2](voxcpm2.md) 或 [Breeze TTS 2](breeze-tts-2.md)。

## 4. Phase 1 实测数据与离线 `moss-to-gguf` 优化

下表来自 [Phase 1 全家族实测记录](../performance-phase1.json)（2026-12-14，Windows 11，RTX 4090 24 GB，Intel Core i7-13700KF，`voice_clone`, `seed=42`）：

| 后端 | 资产引擎 | 初始化 | 首包 (TTFB) | Prefill | RTF | 相对实时速度 | 显存增量 / 进程工作集 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CUDA | 历史 2.0.0 ONNX 基线 | — | 82.6 ms | — | 0.234 | 4.27× | — |
| CUDA | 存量 ONNX 基线 | 3.25 s | 37.1 ms | 7.0 ms | 0.274 | 3.65× | +5,066 MiB / — |
| **CUDA** | **转换 `starcoder2` GGUF F16** | **2.00 s** | **17.6 ms** | **3.2 ms** | **0.100** | **10.01×** | **+1,334 MiB** / 1,400 MiB |
| CPU | 历史 2.0.0 ONNX 基线 | — | 90.4 ms | — | 0.262 | 3.81× | — |
| CPU | 存量 ONNX 基线 | 2.86 s | 86.2 ms | 62.9 ms | 0.243 | 4.11× | — |
| **CPU** | **转换 `starcoder2` GGUF F16** | **1.42 s** | **43.3 ms** | **19.2 ms** | 0.167 | 5.98× | — / 1,191 MiB |
| **CPU** | **转换 `starcoder2` GGUF Q8_0** | **1.43 s** | 50.7 ms | 28.1 ms | **0.136** | **7.34×** | — / **1,095 MiB** |

- **CUDA 收益**：转换 GGUF F16 后显存骤降 **3,732 MiB（-73.7%）**，首包压至 **17.6 ms**（-52.6%），速度达到 **10.01× 实时**（较存量 ONNX 提速 2.74×、较 2.0.0 提速 2.35×）。
- **CPU 收益**：转换 GGUF Q8_0 在 i7-13700KF 上达到 **7.34× 实时**（较存量 ONNX 提速 1.78×、较 2.0.0 提速 1.93×），进程内存仅 1,095 MiB；F16 兼顾更低首包（43.3 ms）与 0.99999996 余弦相似度。

**离线转换命令**（零额外依赖，转换耗时约 3.3–3.7 秒，原始 ONNX 保持不变）：

```powershell
# 推荐用于 GPU 或高保真 CPU：输出到 ckpt/gguf 后由默认引擎自动发现
python -m tools.convert_assets.cli moss-to-gguf `
  --source "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx" `
  --output "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx/ckpt/gguf" `
  --precision f16 --verify

# 推荐用于纯 CPU 最高吞吐：输出为 Q8_0（体积较原 ONNX 缩小 55.4%）
python -m tools.convert_assets.cli moss-to-gguf `
  --source "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx" `
  --output "%APPDATA%/StreamVox/ckpts/moss-tts-nano-gguf-q8" `
  --precision q8_0 --verify
```

## 5. 参考与致谢

OpenMOSS 团队提供了原始 MOSS-TTS-Nano 及配套音频编解码器。上游详情见 [MOSS-TTS-Nano 官方仓库](https://github.com/OpenMOSS/MOSS-TTS-Nano)。
