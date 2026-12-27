# Breeze TTS 2

[返回 README](../../README.md) · [使用指南](../usage.md) · [离线权重优化](../asset-optimization.md) · [模型许可](../model-licenses.md)

Breeze TTS 2 可以从文字设计中英文声音，也可以让同一个参考说话人用不同的情绪、语速和语气说新台词。StreamVox 的注册名为 `breeze-tts-2-gguf`，输出 24 kHz 单声道 `float32` 波形。这里的流式合成指提交文字后逐块返回音频，参考录音用于指定说话人。当前接口不提供麦克风实时变声。

> **许可提醒**：SDK 与上游源码采用 Apache-2.0，但 **Breeze TTS 2 模型权重、衍生模型及自托管输出仅供研究与非商业用途**。完整条款见 [模型许可与来源](../model-licenses.md#breeze-tts-2)。

## 如何控制音色和表演

除了直接朗读，[官方模型卡](https://huggingface.co/BreezeBlue/Breeze-TTS-2)还介绍了三种控声方式。在 `engine.stream()` 中组合使用 `voice` 和 `instruction` 即可选择，无需传 `mode`。

| 目的 | 参考音色 `voice` | 表演指令 `instruction` | 适用场景 |
| --- | --- | --- | --- |
| 直接朗读 | 无 | 无 | 先听文字的读音和断句。 |
| 声音设计（Voice Design） | 无 | 描述说话人和说话方式 | 尝试不同的年龄感、音高、声音质感和节奏。 |
| 参考克隆（Voice Clone） | 单条录音和完整转写创建的音色 | 无 | 尽量保留参考音的音色、节奏、情绪和说话风格。 |
| 表演指导（Voice Direction） | 同上 | 描述这次怎么说 | 尽量保持同一人的声音，改变情绪、力度、语速或停顿。 |

设计声音时，建议让指令和目标台词使用同一种语言。想反复使用选中的声音，可先核对样音读出的内容，再用样音和实际转写创建参考音色。单靠同一段描述或固定 `seed` 无法保证换句后听起来还是同一个人。

### 语气与副语言事件

**整句语气写进 `instruction`，局部动作写进 `text`。** 例如，希望对方听出笑意，可以写“轻快一点，忍着笑说”。希望听到一声笑，再接下半句，可以写 `"原来是你。[笑]我就知道。"`。两种方式可以一起用。

| 事件 | 中文台词用方括号 | 英文台词用圆括号 |
| --- | --- | --- |
| 笑 | `[笑]` | `(laugh)` |
| 咳嗽 | `[咳嗽]` | `(cough)` |
| 清嗓 | `[清嗓子]` | `(clears throat)` |
| 叹气 | `[叹气]` | `(sigh)` |

这是上游列出的示例。SDK 保留标记，由模型生成相应声音。实际动作的强弱、时长和位置可能变化，甚至听不出动作。平静、兴奋、难过、耳语等可以用自然语言描述，参见[同句情绪对照](../apple-evaluation.md#跨句与情绪对照)。Breeze 接口没有独立的 `emotion`、`speed` 或 `language` 参数。

**试听时先固定参考音和台词。** 先听无指令的版本，再改变指令或只加一个事件。用 `cfg_scale=1.0` 就能启用指令，想加强引导可试上游示例的 `4.0`，会增加计算量。最后更换台词和种子，分别检查音色、读音和动作是否稳定。[查看对照示例](#参考音色克隆与表演指导)

## 1. 按平台选择检查点

**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.**

### Apple Silicon

在符合条件的 Mac 上，SDK 3.2.0 通过同一模型名选择以下两组权重。两版均使用 MLX、Metal、全部 16 个码本和 24 kHz 输出。

| 用途 | `variant` | 首次按名称安装的检查点 |
| --- | --- | --- |
| 离线合成、保留原始精度、比较跨语种发音 | `"original"`，也可省略 | [StreamVox 24k Dual Apple](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Dual-Apple)，保留 BF16 生成权重和 FP32 解码 |
| 实时对话、减少内存占用 | `"realtime"` | [StreamVox 24k Realtime Apple](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Realtime-Apple)，校准的 8/6/4 位投影、专用 Metal 内核和混合精度解码 |

```python
from streamvox import TTSEngine

with TTSEngine(model="breeze-tts-2-gguf", variant="realtime") as engine:
    for pcm in engine.stream("今天的会议改到下午三点。", seed=42):
        print(engine.sample_rate, pcm.size)
```

基础模型名中的 `gguf` 沿用历史命名。Apple 原版保留原始生成权重，通用包默认采用 Q8_0。若已安装通用包，按名称加载原版会继续复用原目录。实时版有独立目录，首次使用只需下载实时版。两版的参考音色格式相同，默认音色库分开。

在 M5 16 GB 的 288 组历史对照中，原版总 RTF 为 1.466，实时版为 0.641。英文参考音读中文时，转写编辑数从 1/330 增至 18/330。建议优先用目标语种的参考音，跨语种场景先试听，也可以试用普通话指令。参见[实时版安装与调用](breeze-tts-2-realtime.md)、[速度与音质对照](breeze-tts-2-realtime-results.md)和[设备要求](../macos.md)。

### 通用模型（`master` 分支）

使用通用路径时，引擎会从 [ChengHee/Breeze-TTS-2-GGUF](https://www.modelscope.cn/models/ChengHee/Breeze-TTS-2-GGUF) 自动下载默认 Q8_0 模型包并校验运行资产。已有本地目录时，先检查 `engine.model_dir` 和 `engine.actual_backends` 确认加载来源。

### CUDA 优化包（`v2-q8-max` 分支）

NVIDIA CUDA 用户可以把 `v2-q8-max` 的固定提交下载到独立目录。此版本合并了 290 个文本权重，并提供 CUDA BF16 文本主干和拆分的输出头。Mac 的 `variant="realtime"` 使用另一套权重。

```python
from streamvox.assets.download import download_model

bundle = download_model(
    model="breeze-tts-2-gguf",
    target="./ckpts-cuda",
    variant="universal",
    revision="cf43d037879fb7c878d8a71ed63f39c2a7974f04",
    expected_manifest_sha256="8c46bc569f9157df091115f55efca1aae2d6aaba8d3ae1704764a5fbefa50d7b",
)
# 随后直接传 TTSEngine(model=bundle.target_dir, precision="native_bf16", fast_verify=True)
```

> **通用 Q8_0 的历史验证**仅覆盖以下小样本，无法据此推断 macOS 检查点的音质。Q8_0 量化会引入近似误差，不宣称与原模型严格数学等价（`strict_numerical_gates_passed=false`）。该包通过了六条真实中英文任务验收（Whisper-small 归一化字错率 Q8 为 8/198，BF16 基线为 12/198）及人工试听核对，完整记录见 [breeze-tts-2-validation.json](breeze-tts-2-validation.json)。

## 2. 快速示例

### 声音设计与低首包流式输出

每帧包含 80 ms 音频。以下 CUDA 示例将首包从默认 2 帧缩短到 1 帧。Apple 原生路径在未传分包参数时默认每包 1 帧。显式设置任一分包参数后，其他参数沿用通用默认值。包内的音频时长和收到这包音频所需的时间是两个指标。

```python
import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="breeze-tts-2-gguf",  # 若已下载 v2-q8-max，可传入对应本地目录
    device="gpu:0",
    llama_backend="cuda",
    onnx_provider="cuda",
    precision=PrecisionPolicy.NATIVE_BF16,
    fast_verify=True,
) as engine:
    chunks = list(engine.stream(
        text="[笑] 欢迎来到今晚的故事时间。",
        instruction="一位温柔、清晰的年轻女性，语气亲切。",
        cfg_scale=4.0,
        seed=42,
        first_chunk_frames=1,
    ))
    sf.write("breeze-design.wav", np.concatenate(chunks), engine.sample_rate)
```

### 参考音色克隆与表演指导

准备一段干净的单人录音 `reference.wav`。将 `prompt_text` 换成整段录音的实际内容，重复的词也保留。下面固定参考音和随机种子，生成四段 WAV 供对照。

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(model="breeze-tts-2-gguf") as engine:
    voice = engine.create_voice(
        voice_id="breeze_voice",
        audio_path="reference.wav",
        prompt_text="这里必须是整段参考音频的准确转录。",
        persist=False,
    )
    line = "我还以为，今天见不到你了呢。"
    cases = [
        ("clone", line, "", 1.0),
        ("smile", line, "带着笑意，轻快一点，像见到了很久没见的朋友。", 4.0),
        ("laugh", "[笑]" + line, "", 1.0),
        ("sigh", "[叹气]" + line, "", 1.0),
    ]
    for name, text, instruction, scale in cases:
        chunks = list(engine.stream(
            text, voice=voice, instruction=instruction, cfg_scale=scale, seed=42,
        ))
        sf.write(f"breeze-{name}.wav", np.concatenate(chunks), engine.sample_rate)
```

若需跨进程复用，把 `persist` 设为 `True`。加载已保存的音色时，可在发起请求前调用 `engine.preload_voice("breeze_voice")` 预热参考前缀。

### 显存紧张时把文本编码器放到 CPU

通用包的文本编码器支持独立指定运行在 CPU 上，可再省出约 1.3–2.6 GiB 显存。Apple 原生包使用 MLX 文本编码器。

```python
from streamvox import TTSEngine
from streamvox.families.breeze import BreezeTTS2GGUFFamily
from streamvox.families.registry import FamilyRegistry

registry = FamilyRegistry()
registry.register(BreezeTTS2GGUFFamily(text_encoder_backend="cpu", audio_encoder_backend="cpu"))

with TTSEngine(model="breeze-tts-2-gguf", device="gpu:0", registry=registry) as engine:
    ...
```

## 3. 采样与流式边界

初始化默认上下文长度 `n_ctx=40960`（允许 `1..40960`）。Breeze 会原样保留 `[笑]`、`[叹气]`、`(laugh)` 等标记，不做通用切段或字符过滤，生成长度由 `max_new_tokens` 控制。

| 参数 | 默认值与范围 | 说明 |
| --- | --- | --- |
| `instruction` | `""` | 声音设计或表现指令；当 `cfg_scale != 1.0` 时必填。 |
| `cfg_scale` | `1.0`（`>= 0`） | 引导强度。无指令时必须为 `1.0`；有指令时 `0.0` 仅无条件分支、`1.0` 仅带指令分支、其余值并行双分支引导。 |
| `temperature` / `top_k` / `top_p` | `0.9` / `50` / `1.0` | 主干首码本采样参数。 |
| `depth_temperature` / `depth_top_k` / `depth_top_p` | `0.9` / `50` / `1.0` | 深度解码器其余 15 码本的采样参数。 |
| `repetition_penalty` | `1.1`（`> 0`） | 首码本重复惩罚系数。 |
| `do_sample` | `True` | 设为 `False` 时走贪心选择。 |
| `seed` | `None` | 随机种子（非负整数）。 |
| `max_new_tokens` | `750`（`1..750`） | 单次最大生成帧数（750 帧约 60 秒音频）。 |
| `chunk_frames` / `first_chunk_frames` | 通用路径 `2` / `None`，Apple 原生路径 `1` / `1` | 稳态每块帧数与首块帧数，取值 `1..25`。首块为 `None` 时沿用稳态帧数。 |
| `speaker_slot` | `None`（沿用音色槽位，默认 `[S0]`） | 可用 `[S0]` 至 `[S9]` 覆盖本次调用的说话人槽位。 |
| `stream` | `True` | 设为 `False` 时合并为单块完整波形返回。 |

### `PrecisionPolicy` 档位差异

- `APPLE_MIXED` 是 Apple Silicon 默认策略。原版和实时版使用相同的策略名，实际权重由 `variant` 和模型目录确定。
- `LOSSLESS` 是通用路径默认策略。Q8_0/BF16 包自动开启高速解码和 FlashAttention，不使用 BF16 文本图。
- `NATIVE_BF16`（推荐 CUDA）：在 `LOSSLESS` 基础上自动启用 `v2-q8-max` 中的 CUDA BF16 文本主干（声码器与音频编码器保持 FP32）。
- `STRICT_FP32`：严格 FP32 守卫，仅用于数值回归对拍。

## 4. 自定义 LoRA 与说话人槽位

StreamVox 负责加载已训练好的适配器。通用包可在 `backbone` 和 `depth` 挂载 `gguf_lora`，在 `backbone` 挂载 `soft_embedding` 软前缀。两套 Apple 原生检查点均不支持挂载这两种适配器，仍可使用参考克隆和表演指导。

`[S0]` 至 `[S9]` 是说话人槽位。一次调用的参考与目标台词共用一个槽位，不能靠切换槽位调用十套固定音色或在同一请求中分配多人对白。适配器训练时若使用了特定槽位，打包时可用 `streamvox-voice pack --trigger-slot "[S1]"` 绑定，合成时可用 `speaker_slot` 覆盖。槽位、适配器和指令引导可同时使用。详见[音色包打包与加载](../usage.md#2-使用自定义-lora-音色包)。

## 5. Windows Q8 基准

以下为 [StreamVox 3.2.0 正式包在 Windows 11 上的实测](../windows-results.md)。硬件为 RTX 4090 24 GB、i7-13700KF 和 64 GB 内存。每种配置启动两次，每轮先测首句，再测 20 条中文短句。表中报告 40 次热请求，缺口列为首包即播时预计累计缺音超过 80 ms 的句数。工作集和显存增量分别取两轮峰值。[Mac 同语料结果](../../README.md#mac-首包与统一内存)

通用包使用 `lossless`，优化包使用 `v2-q8-max` 和 `native_bf16`。以下每对帧数依次为 `first_chunk_frames` 和 `chunk_frames`。1/1 表示每包最多 80 ms，和 Apple 默认分包一致。不同平台的权重和精度仍有差异。

| 参考克隆，CFG 1 | 首包可播 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 通用 Q8 2/2 帧 | 160 | 73.1 / 90.3 | 0.347 | 0 / 40 | 3.39 | 6.31 |
| 通用 Q8 1/2 帧 | 80 | 43.2 / 58.4 | 0.345 | 0 / 40 | 3.39 | 6.31 |
| 通用 Q8 1/1 帧 | 80 | 45.7 / 59.8 | 0.349 | 0 / 40 | 3.35 | 6.31 |
| 优化包 2/2 帧 | 160 | 70.4 / 93.2 | 0.329 | 0 / 40 | 3.65 | 5.05 |
| 优化包 1/2 帧 | 80 | 45.5 / 62.0 | 0.332 | 0 / 40 | 3.70 | 5.05 |
| 优化包 1/1 帧 | 80 | 42.4 / 47.7 | 0.326 | 0 / 40 | 3.69 | 5.05 |

另测声音设计。保持同一套语料和种子，使用优化包和 `cfg_scale=4.0`，去掉参考音，使用 `instruction="一位声音清晰、语气自然的年轻女性。"`。两组均需两路引导。

| 声音设计，CFG 4 | 首包可播 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 优化包 2/2 帧 | 160 | 85.1 / 97.9 | 0.365 | 0 / 40 | 3.49 | 4.68 |
| 优化包 1/2 帧 | 80 | 48.3 / 63.4 | 0.362 | 0 / 40 | 3.53 | 4.68 |

所有进程均全量校验本地模型。完整的[加载时间与资源表](../windows-results.md#进程启动与资源)单列了建音色的时间。Windows 通用包建议预留 12 GB 显存和 16 GB 内存。已有通用目录时，也可以[在新目录构建优化包](../asset-optimization.md#4-breeze-tts-2本地生成-v2-q8-max-优化目录)。

## 6. 固定来源与上游导出（高级）

| 来源 | 固定提交 |
| --- | --- |
| [Breeze 源码](https://github.com/breezeblue-ai/breeze-tts/tree/daa6cb2efe5471f09369229f322d20bb956cb3c3) | `daa6cb2efe5471f09369229f322d20bb956cb3c3` |
| [BreezeBlue/breeze-tts-2 检查点](https://huggingface.co/BreezeBlue/breeze-tts-2/tree/3e28c5151381a722f1d8661b4118c298caa77aa4) | `3e28c5151381a722f1d8661b4118c298caa77aa4` |
| [llama.cpp b8683](https://github.com/ggml-org/llama.cpp/tree/d0a6dfeb28a09831d904fc4d910ddb740da82834) | `d0a6dfeb28a09831d904fc4d910ddb740da82834` |

日常推理无需 PyTorch。仅当你需要从上游检查点自行重新导出 FP32 / BF16 基准目录时，按下面步骤在独立导出环境中执行：

```powershell
git clone https://github.com/breezeblue-ai/breeze-tts.git .artifacts/breeze-source
git -C .artifacts/breeze-source checkout daa6cb2efe5471f09369229f322d20bb956cb3c3

uv venv --managed-python --python 3.12 .artifacts/breeze-export
uv pip install --python .artifacts/breeze-export/Scripts/python.exe -r tools/breeze_reference/requirements.txt

.artifacts/breeze-export/Scripts/python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BreezeBlue/breeze-tts-2', revision='3e28c5151381a722f1d8661b4118c298caa77aa4', local_dir='.artifacts/breeze-checkpoint')"

.artifacts/breeze-export/Scripts/python.exe -m tools.breeze_reference.export `
  --source-dir .artifacts/breeze-source `
  --checkpoint .artifacts/breeze-checkpoint `
  --output ckpts/breeze-tts-2-gguf `
  --precision bfloat16 `
  --runtime-python .venv/Scripts/python.exe `
  --llama-backend cpu
```

在 Mac 上只想验证导出链路时，可在仓库根目录用下列命令导出随机小模型。先准备上面指定提交的上游源码和[SDK 运行环境](../macos.md#安装)。`--runtime-python` 指向 SDK 环境的 Python，导出依赖单独安装。`--tiny` 使用 FP32，不接受 `--checkpoint`、`--audio-tokenizer` 或 BF16 精度。真实音频编解码器可另用 `tools.breeze_reference.verify_codec` 检查。

```sh
uv venv --python 3.12 .artifacts/breeze-export
uv pip install --python .artifacts/breeze-export/bin/python -r tools/breeze_reference/requirements.txt
.artifacts/breeze-export/bin/python -m tools.breeze_reference.export \
  --tiny --source-dir .artifacts/breeze-source --output .artifacts/breeze-tiny \
  --runtime-python .venv/bin/python --llama-backend cpu
```
