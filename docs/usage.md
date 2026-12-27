# StreamVox 使用指南

[返回 README](../README.md) · [模型指南](../README.md#模型怎么选) · [离线权重优化](asset-optimization.md) · [模型许可](model-licenses.md)

本文面向日常使用 StreamVox 的开发者，按实际使用流程介绍流式合成、后端与精度配置、参考克隆、自定义 LoRA 音色包、模型版本固定与故障排查。安装步骤见 [README](../README.md#安装)。

顶层包 `streamvox` 公开导出 `TTSEngine`、`list_model_variants`、`VoiceProfile`、`VoiceReference`、`AdapterMount`、`MountedAdapter`、`PrecisionPolicy`、`StreamTelemetry` 和 `__version__`。

## 基本工作流

使用 `TTSEngine` 通常分三步：初始化引擎、准备音色（可选）、调用 `stream()` 迭代获取音频块。推荐始终使用 `with TTSEngine(...) as engine:`，退出或出错时会自动释放显存与原生资源。

```python
from contextlib import closing
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf", device="auto") as engine:
    voice = engine.create_voice(
        voice_id="demo",
        audio_path="your-reference.wav",
        prompt_text="请填写参考录音中实际说出的内容。",
        persist=False,
    )

    # 边生成边写盘，长音频也能保持极低内存占用
    with closing(engine.stream(
        text="你好，这是一段流式生成的语音示例。",
        voice=voice,
        language="chinese",
    )) as stream:
        with sf.SoundFile(
            "result.wav",
            mode="w",
            samplerate=engine.sample_rate,
            channels=1,
            subtype="PCM_16",
        ) as wav:
            for chunk in stream:
                wav.write(chunk.reshape(-1))

    # 查看本次生成的延迟与速度统计
    print(engine.last_telemetry.to_dict())
```

### 流式输出细节

- **惰性执行**：`engine.stream()` 返回生成器，只有开始迭代消费时才会真正启动合成。
- **音频格式**：每块输出都是单声道 `float32` NumPy 数组，采样率统一读 `engine.sample_rate`。如需网络发送原始 PCM，可直接传 `chunk.tobytes()` 并附带采样率和小端 `float32` 元信息。
- **提前停止**：在流未结束前跳出循环时，务必配合 `contextlib.closing(...)` 或显式调用 `stream.close()` 释放请求锁，否则后续请求会因并发重入报错。
- **性能统计**：每次流式请求结束后，结果都会自动记录在 `engine.last_telemetry`（包含 `prefill_ms`、`first_chunk_ms`、`total_ms`、`audio_seconds`、`rtf`、`frames_generated`、`chunks_emitted`、`prefix_cache_hit`、`active_adapters` 等字段）；传入 `track_performance=True` 会额外打印一行汇总日志。

完整命令行调用示例见 [example/synthesize.py](../example/synthesize.py)。

## 用同一个音色换情绪

[ZONOS3-Mini](models/zonos3-mini.md) 和 [Ming 3.0 TTS](models/ming-3.0-tts.md) 都支持一条录音建音色。下面每个模型只提取一次声纹，随后在这个模型内复用。固定同一个种子便于对照。同一个整数在不同模型中对应的噪声不同。

```python
from contextlib import closing
import soundfile as sf
from streamvox import TTSEngine

for model in ("ZONOS3", "Ming-3.0-TTS"):
    with TTSEngine(model) as engine:
        voice = engine.create_voice("demo", audio_path="reference.wav", persist=False)
        for emotion in ("中性", "高兴", "悲伤", "愤怒"):
            stream = engine.stream("原来你还留着那张照片。", voice=voice, emotion=emotion, seed=42)
            with closing(stream), sf.SoundFile(f"{model}-{emotion}.wav", "w", engine.sample_rate, 1) as out:
                for chunk in stream:
                    out.write(chunk)
```

上例都只取声纹，默认无需转写。还可以按需要改用以下方式。

| 想做什么 | 用法 |
| --- | --- |
| 让下一句保留录音中的气口、节奏 | [ZONOS3 原声参考](models/zonos3-mini.md#用自己的录音)用 `mode="reference"`，无需转写。想下次也省去编码，在 `create_voice()` 里加 `speaker_mode="reference"` |
| 用参考原文接着往下读 | [Ming 续读](models/ming-3.0-tts.md#用同一个音色对照)用 `mode="continuation"`，在建音色或合成时提供准确的 `prompt_text`。可再加 `use_spk_emb=False`，单独比较原声与转写的效果 |
| 没有录音，先找个合适的声音 | ZONOS3 试 `preset="Meilin"`，Ming 试 `preset="灵楷"`。也可以在 Ming 里写 `instruction="像在安慰一个刚醒来的孩子。"` |
| 用自己已有的特征 | 直接传 `speaker_embedding`。ZONOS3 也允许传 `speaker_reference_codes`。均可用 NumPy 数组或单个 `.npy` 文件 |

遇到角色音色漂移，先换种子或减弱控制强度，再比较完整参考或续读。两款模型的音色包不可混用，也不接受动态 LoRA。

两个平台直接读取同一套模型文件。Apple Silicon 默认使用 MLX / Metal。Windows NVIDIA 环境安装 `[onnx-cuda]` 后，`device="auto"` 会探测 CUDA 设备，缺少运行库或设备时走 NumPy CPU。指定 `device="gpu:0"` 可以让设备不可用时直接报错。指定 `device="cpu"` 可以在同一台机器对照。

```python
from streamvox import TTSEngine

with TTSEngine("Ming-3.0-TTS", device="gpu") as engine:
    print(engine.actual_backends)
    # Windows NVIDIA 上应有 cuda 字段，包含 backbone、flow、audio_vae。
    # speaker_encoder 单独使用 CPUExecutionProvider。
```

ZONOS3 的声纹、主干和 ZAC 都能使用 CUDA。两款模型均不走 llama.cpp，不能指定 `llama_backend`。Ming 的 `onnx_provider` 只用于声纹提取，可省略或选 `"cpu"`。在 `actual_backends` 里看到 `onnx: cpu` 时，仍要看 `cuda` 或 `mlx` 字段确认生成后端。没有 `cuda` 和 `mlx` 时，生成后端显示在 `numpy`。

Windows 使用默认的 `lossless`。Ming 按原始 BF16 位模式读取主干、流匹配和续读编码器的矩阵，乘加使用 FP32。设为 `strict_fp32` 会先把这些矩阵展开成 FP32，再交给 cuBLAS。ZONOS3 保留 GGUF 原有的专家量化。两款模型都不接受 `native_bf16`。控制方式、首包延迟和音色稳定性见[分模式实测](voice-modes.md)和[情绪对照](voice-results.md)。

## 测量首包与连续性

[Mac 实测](../README.md#mac-首包与统一内存)和 [Windows 实测](../README.md#windows-首包与显存)均从调用 `stream()` 开始计时。下载、引擎初始化、创建和预加载音色单独计时。第一个非空 PCM 块就是首包，里面可能有静音。如果播放器还要预缓冲，用户听见声音会更晚。

下面用 MOSS 纯文本模式在两个平台上测一次首次请求和三次热请求。示例按首包到达立即播放估算缺口，计时期间不写文件、不打印每个音频块。复测克隆场景时，先准备同一段参考音，再给 `stream()` 传入 `voice`，并保持采样参数不变。

```python
from contextlib import closing
from time import perf_counter

from streamvox import TTSEngine
from streamvox.realtime import PlaybackMeter

start = perf_counter()
with TTSEngine(model="moss-tts-nano-onnx") as engine:
    print("初始化（首次使用含下载）", round(perf_counter() - start, 2), "s")
    print(engine.model_id, engine.actual_backends)
    for i in range(4):
        meter = PlaybackMeter()
        start = perf_counter()
        with closing(engine.stream("先检查一下麦克风，然后打开日历。", seed=42)) as audio:
            for pcm in audio:
                elapsed_ms = (perf_counter() - start) * 1000
                meter.push(elapsed_ms, pcm.size * 1000 / engine.sample_rate)
        total_ms = (perf_counter() - start) * 1000
        turn = meter.finish()
        if turn is None:
            raise RuntimeError("没有收到有效音频")
        print("首次" if i == 0 else "预热后",
              f"首包 {turn.onset_ms:.1f} ms，RTF {total_ms / turn.audio_ms:.3f}，"
              f"预计缺口 {turn.gap_ms:.1f} ms")
```

这里没有给 `PlaybackMeter` 传入前导静音时长，因此 `onset_ms` 等于首包时间。`gap_ms` 为后续音频供应跟不上播放的累计时长。要评估实际应用，请按播放器释放音频的时刻计量，并纳入起播缓冲和静音处理。单句重复三次只适合快速检查。正式评测要覆盖不同长度和音色，分别记录首包中位数、P95 和有缺口的句数。

[SDK 的对话判断](../streamvox/realtime.py)要求总 RTF 小于 1，且累计缺口超过 80 ms 的句子占比不超过 5%。首包和首响单独报告。Mac 上可用[逐包测速工具](macos.md#检查延迟和连续性)查看时序和内存。Windows 上可用[同语料复测工具](windows-results.md#本机复测)分开记录进程工作集与显卡读数。

## 选择模型版本

从 3.2.0 起，可以在创建引擎时用 `variant` 选择同一模型的不同权重和推理实现。先用 `list_model_variants` 查看 SDK 支持的选项。它返回版本名到安装 ID 的映射，不检测设备、不下载模型。

```python
from streamvox import TTSEngine, list_model_variants

model = "breeze-tts-2-gguf"
print(list_model_variants(model))
# {'original': 'breeze-tts-2-gguf', 'realtime': 'breeze-tts-2-realtime-apple'}

with TTSEngine(model=model, variant="realtime") as engine:
    print(engine.model, engine.model_id, engine.model_dir)
    for pcm in engine.stream("今天有什么计划？", seed=42):
        print(pcm.size)
```

| 创建方式 | 选择规则 |
| --- | --- |
| 省略 `variant` 或传 `"auto"` | 保留给定名称或目录指向的版本。基础模型名仍选原版，即使已安装实时版。 |
| `variant="original"` | 显式选原版。首次安装沿用平台选择逻辑，符合条件的 Mac 可用 Apple 原版，其他平台使用通用包。 |
| `variant="realtime"` | 目前仅适用于支持相应 Metal 特性的 Apple Silicon 上的 Breeze TTS 2。也可直接传 `model="breeze-tts-2-realtime-apple"`。 |

传入本地路径时以清单为准。显式版本与路径冲突、模型没有该版本或设备无法运行实时版时会报错。其他内置模型目前只列出 `original`，其中一些已能实时合成。实际速度请在[目标设备上复测](#测量首包与连续性)。

`engine.model` 是兼容音色的基础模型名，`engine.model_id` 是实际安装 ID。切换时先关闭旧引擎，再用新版本创建引擎。两版 Breeze 可共用参考音色格式，默认分开存放。要沿用已有音色，给两个引擎传相同的 `voice_store_dir`，例如 `Path.home() / ".streamvox/voices"`。详见 [Mac 使用说明](models/breeze-tts-2-realtime.md)。

## 设备、后端与精度选择

### 设备与计算后端组合

通用包使用 `llama.cpp` 和 ONNX Runtime。Apple Silicon 原生检查点可以直接在 MLX 和 Metal 上运行。通常只需设置 `device` 让引擎自动分配，通用包也支持分别指定 `llama_backend` 和 `onnx_provider`。

| 参数 | 可选值 | 说明 |
| --- | --- | --- |
| `device` | `"auto"` / `"cpu"` / `"gpu"` / `"gpu:<N>"` | 默认设备意图；`auto` 优先使用可用 GPU，无 GPU 时走 CPU。 |
| `llama_backend` | `"cpu"` / `"cuda"` / `"vulkan"` / `"metal"` | 显式指定 GGUF 语言模型后端。 |
| `onnx_provider` | `"cpu"` / `"cuda"` / `"directml"` / `"tensorrt"` | 显式指定 ONNX 执行后端。 |

例如在安装了 `[directml,llama-cuda]` 的 Windows NVIDIA 机器上混合使用 CUDA 和 DirectML：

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

如果你显式指定了某个后端，但当前环境无法运行，引擎会直接抛出 `RuntimeError` 而不会静默回退到 CPU。`engine.actual_backends` 可用来确认实际生效的后端与每个 ONNX 会话的执行设备（个别轻量辅助预处理会话会按模型设计留在 CPU）。

### 精度档位（`PrecisionPolicy`）

初始化参数 `precision` 控制所选模型的运行时计算策略，支持传枚举或小写字符串。Apple 原版和实时版都用 `apple_mixed`，位宽已由下载的检查点确定。切换 `precision` 不会把原版转换为实时版，也无法从量化权重还原原始参数。

| 档位 | 字符串 | 说明与适用场景 |
| --- | --- | --- |
| `PrecisionPolicy.APPLE_MIXED` | `"apple_mixed"` | Apple Silicon 上内置模型的默认策略。分阶段使用 MLX、Metal 和 ONNX，支持范围见 [macOS 指南](macos.md)。 |
| `PrecisionPolicy.LOSSLESS` | `"lossless"` | 通用包默认策略。按现有权重精度启用无损或同量化加速。 |
| `PrecisionPolicy.NATIVE_BF16` | `"native_bf16"` | NVIDIA CUDA 推荐。若模型目录包含通过校验的 CUDA BF16 图（如 VoxCPM2 默认包、Breeze `v2-q8-max`），自动启用以加快速度并节省显存。 |
| `PrecisionPolicy.STRICT_FP32` | `"strict_fp32"` | 严格数值对拍档。关闭 BF16/F16 加速与快路径，用于精度回归排查。 |

### 加快重复启动（`fast_verify`）

默认加载时会核对运行资产的 SHA-256。可信的本地模型目录可启用 `fast_verify=True`。首次全量校验通过后写入校验记录，后续命中时可以跳过重复哈希。模型加载、设备初始化和预热仍需时间。

## 音色管理：参考克隆与自定义 LoRA

StreamVox 将参考克隆音色和自定义微调 LoRA 统一管理为 `VoiceProfile`，默认持久化到 `<STREAMVOX_HOME>/voices/<model>`。Mac 实时版的默认音色库根目录为 `<STREAMVOX_HOME>/breeze-tts-2-realtime-apple/voices`。通用 GGUF LoRA 不适用于这两套 Breeze Apple 检查点。

### 1. 用参考录音克隆音色

`create_voice()` 支持传音频文件路径，或直接传内存里的单声道波形数组（两者二选一）：

```python
import numpy as np
import soundfile as sf

# 方式一：从文件创建并持久化保存，下次启动可直接用 voice="saved_voice"
voice = engine.create_voice(
    voice_id="saved_voice",
    audio_path="your-reference.wav",
    prompt_text="请填写参考录音里实际说出的内容。",
    persist=True,
    overwrite=True,
)

# 方式二：从内存波形创建临时音色（不落盘）
wav, sr = sf.read("your-reference.wav", dtype="float32", always_2d=True)
temp_voice = engine.create_voice(
    voice_id="memory_voice",
    audio_data=wav.mean(axis=1, dtype=np.float32),
    sample_rate=sr,
    prompt_text="请填写参考录音里实际说出的内容。",
    persist=False,
)

# 查询、读取与删除已保存音色
print(engine.list_voices())
detail = engine.get_voice("saved_voice")
engine.delete_voices("saved_voice")
```

> **提示**：`stream()` 也支持临时传入 `prompt_audio_path` / `prompt_audio_data` 和 `prompt_text` 即时合成，但每次都会现场编码参考音频。高频使用的声音建议先通过 `create_voice(..., persist=True)` 预编码入库，正式请求首包更快。

#### 多说话人参考（仅 S2-Pro）

S2-Pro 支持一次传入多条参考音频与等长转写列表，然后在正文中用 `<|speaker:0|>`、`<|speaker:1|>` 自由切换角色：

```python
voice = engine.create_voice(
    voice_id="two_speakers",
    audio_path=["speaker-a.wav", "speaker-b.wav"],
    prompt_text=[
        "<|speaker:0|>第一位说话人的实际转写。",
        "<|speaker:1|>第二位说话人的实际转写。",
    ],
    persist=False,
)
chunks = list(engine.stream(
    text="<|speaker:0|>你好。<|speaker:1|>很高兴见到你。",
    voice=voice,
))
```

其余四个模型家族每次 `create_voice()` 接收单条参考音频。

### 2. 使用自定义 LoRA 音色包

如果你为某个底座模型训练了自定义 LoRA 音色（或将 LoRA 与参考特征组合为混合音色包），可以打包为标准的 **VoiceBundle v2** 目录，注册到引擎中。底座模型无需重载，切换音色或调整 `scale` 时前缀缓存会自动隔离。首次加载适配器的耗时取决于权重大小和后端。

```python
from streamvox import AdapterMount

# 注册本地 LoRA 音色包（preload_adapters=True 提前载入句柄，消除首次切换抖动）
speaker = engine.register_voice(
    "./voices/alice_lora",
    voice_id="alice",
    verify_sha256=True,
    copy_to_store=False,
    preload_adapters=True,
)

# 生成时可额外叠加风格 LoRA，并按需调节缩放系数和生效阶段
chunks = list(engine.stream(
    text="今天测试一下音色和风格双 LoRA 动态叠加的效果。",
    voice="alice",
    adapters=[
        AdapterMount(voice_id="./voices/story_style_lora", scale=0.65, stages=("talker",)),
    ],
    language="chinese",
))

# 不再常用时可释放显存句柄（不会删除磁盘上的音色包）
engine.evict_voice_adapters("alice")
```

#### 各模型支持挂载的阶段与格式

下表对应通用包。Apple 原生权重的支持范围见 [Mac GPU 分工](macos.md#gpu-分工)。例如两套 Breeze Apple 权重均不接受通用 GGUF LoRA。

| 模型家族 | 支持的 `stage` | 支持的适配器格式 |
| --- | --- | --- |
| Qwen3-TTS (`0.6B` / `1.7B`) | `talker`, `predictor` | `gguf_lora`, `soft_embedding` |
| S2-Pro (`4B`) | `slow`, `fast` | `gguf_lora` |
| [Breeze TTS 2](models/breeze-tts-2.md#4-自定义-lora-与说话人槽位) | `backbone`, `depth` | `gguf_lora`（两个阶段）、`soft_embedding`（仅 `backbone`），可与槽位、CFG 共用 |
| VoxCPM2 | `base_lm`, `residual_lm`, `locdit` | `gguf_lora`（双 LM）；`onnx_adapter` / `onnx_fixed_slot`（`locdit`） |
| MOSS-TTS-Nano（GGUF 路径） | `global_lm`, `local_lm` | `gguf_lora` |

#### 用 `streamvox-voice` 打包与校验音色包

安装 SDK 后可直接使用命令行工具 `streamvox-voice`（源码环境可用 `python -m streamvox.assets.voice_bundle`）把训练好的 LoRA 权重打成标准目录，其中 `--compat-fingerprint` 从目标引擎的 `engine.runtime_info.compat_fingerprint` 获取，用来防止把不匹配的 LoRA 错挂到其他底座：

```powershell
# 打包纯 LoRA 音色包（--adapter 格式为 stage:format:path[@scale]，可重复多次）
streamvox-voice pack `
  --output ./voices/alice_lora `
  --voice-id alice `
  --base-model qwen3-tts-clone-0.6b-gguf `
  --sample-rate 24000 `
  --kind lora `
  --compat-fingerprint "<engine.runtime_info.compat_fingerprint>" `
  --adapter talker:gguf_lora:./lora/alice_talker.gguf@1.0 `
  --adapter predictor:gguf_lora:./lora/alice_predictor.gguf@0.8 `
  --overwrite

# 校验音色包结构、指纹与 SHA256
streamvox-voice verify ./voices/alice_lora --model qwen3-tts-clone-0.6b-gguf --compat-fingerprint "<compat_fp>"
```

打包后的目录结构简洁明了：

```text
alice_lora/
  voice_manifest.json          # 音色清单与底座兼容性指纹
  adapters/                    # LoRA 权重（L2 / Hybrid）
    talker_lora.gguf
  prompt/                      # 参考特征（L1 / Hybrid，可选）
  references/                  # 参考原音归档（可选，推理时不读取）
```

> 如果你是离线把 LoRA 权重直接合并进了底座权重文件，只需用 `streamvox-model-manifest --derived-from <base>` 生成新模型目录的 `manifest.json`，然后直接传给 `TTSEngine(model=...)` 加载即可。

## 模型下载与固定版本

首次按模型名初始化 `TTSEngine` 时，SDK 会自动从 ModelScope 下载对应权重并校验，默认存放在：
- Windows 使用 `%APPDATA%/StreamVox/ckpts/<model_id>`
- Linux 和 macOS 使用 `~/.streamvox/ckpts/<model_id>`

启动前设置环境变量 `STREAMVOX_HOME` 可统一重定向模型目录（`ckpts/`）和音色仓库（`voices/`）。如果已经下载好完整模型目录，直接把路径传给 `TTSEngine(model="./ckpts/...")` 即可完全离线启动。

### 手动下载、选择分支或锁定版本

`download_model()` 也接受 `variant="auto"`、`"original"` 和 `"realtime"`。例如，在 Mac 上可先用下列命令把实时版装到独立目录，保留已有原版。

```sh
.venv/bin/python -m streamvox.assets.download --model breeze-tts-2-gguf \
  --variant realtime --target "${STREAMVOX_HOME:-$HOME/.streamvox}/ckpts"
```

下载器另外接受 `"apple"` 和 `"universal"`，用于指定安装原生包或通用包。这两个值只用于下载。要保留同一安装 ID 的两种包，请使用不同的 `target`。固定通用仓库提交时需要同时指定 `revision` 与 `expected_manifest_sha256`。

```python
from streamvox.assets.download import download_model

# 1. 按平台选择默认包
result = download_model(model="qwen3-tts-clone-0.6b-gguf", target="./ckpts")
print(result.target_dir)

# 2. 锁定精确提交哈希与 manifest.json 摘要（两者须成对传入）
# 将 Breeze TTS 2 的 v2-q8-max 固定提交保存到独立目录
pinned = download_model(
    model="breeze-tts-2-gguf",
    target="./ckpts-cuda",
    variant="universal",
    revision="cf43d037879fb7c878d8a71ed63f39c2a7974f04",
    expected_manifest_sha256="8c46bc569f9157df091115f55efca1aae2d6aaba8d3ae1704764a5fbefa50d7b",
)
print(pinned.target_dir)
```

下载完成后，把 `pinned.target_dir` 传给 `TTSEngine(model=pinned.target_dir)` 即可加载。该函数还支持 `progress_callback`、`cancel_event` 和 `cache_dir`，固定版本下载会一并拉取并校验该提交对应的许可文件。[下载实现](../streamvox/assets/download.py) · [再分发许可](model-licenses.md#下载与再分发)

## 参数与接口速查

### `TTSEngine` 初始化参数

除 `model` 外其余均为关键字参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `model` | 必填 | 注册模型名、安装 ID 或本地模型目录路径。 |
| `variant` | `"auto"` | 保留指定版本，或显式选择 `"original"`、`"realtime"`。见[版本选择](#选择模型版本)。 |
| `device` | `"auto"` | 设备选择：`auto`、`cpu`、`gpu`、`gpu:<N>`。 |
| `llama_backend` | `None` | 可选覆盖 GGUF 后端：`cpu`、`cuda`、`vulkan`、`metal`。 |
| `onnx_provider` | `None` | 可选覆盖 ONNX 后端：`cpu`、`cuda`、`directml`、`tensorrt`。 |
| `precision` | `None` | 由运行平台选择。可显式指定 `apple_mixed`、`lossless`、`native_bf16` 或 `strict_fp32`。 |
| `n_ctx` | `None` | 可选覆盖模型上下文长度，合法范围由各模型决定。 |
| `verify_model_sha256` | `True` | 启动前是否核对模型资产 SHA256。 |
| `fast_verify` | `False` | 是否复用上次全量校验生成的快速校验票据。 |
| `voice_store_dir` | `None` | 自定义音色存储根目录。 |
| `registry` | `None` | 自定义 `FamilyRegistry`（用于注册扩展模型或定制家族参数）。 |

### 常用属性与方法

- **属性**：`engine.model`、`engine.model_id`、`engine.model_dir`、`engine.sample_rate`、`engine.actual_backends`、`engine.runtime_info`、`engine.last_telemetry`、`engine.voices`。
- **音色管理**：`create_voice(...)`、`register_voice(...)`、`preload_voice(...)`、`evict_voice_adapters(...)`、`list_voices()`、`get_voice(...)`、`delete_voices(...)`。
- **合成与关闭**：`stream(text, *, voice=None, adapters=None, ...)`、`shutdown()`。

### 各模型常用 `stream()` 参数

所有模型共享 `voice`、`adapters`、`track_performance`；除 Breeze 外，其余四个模型还支持 `max_length`、`min_length`、`remove_meaningless_chars` 控制长文本切段和字符清洗。各模型专属常用参数如下（完整边界见各自指南）：

| 模型 | 常用私有参数 | 模型指南 |
| --- | --- | --- |
| Qwen3-TTS | `language`（中文/英文等）、`icl`（是否结合转写上下文）、`first_chunk_frames`（Windows 先看[分包对照](models/qwen3-tts-clone.md#5-实测速度与规格选型)，Apple 原生包建议保留默认值）、采样参数与 `seed` | [Qwen3-TTS](models/qwen3-tts-clone.md) |
| S2-Pro | `temperature`、`top_p`、`top_k`、`seed`、`ras_win_size`、`ras_tau_r`；正文中用 `<\|speaker:i\|>` 和 `[emotion]` 控制 | [S2-Pro](models/s2-pro.md) |
| VoxCPM2 | `mode`（`text`/`ref`/`continuation`/`ref_continuation`）、`control_text`、`inference_timesteps`、`cfg_value`、`seed` | [VoxCPM2](models/voxcpm2.md) |
| MOSS-TTS-Nano | `mode`（`voice_clone`/`continuation`）、`do_sample`、`max_new_frames`、`first_chunk_frames`、`steady_chunk_frames`、`seed` | [MOSS-TTS-Nano](models/moss-tts-nano.md) |
| Breeze TTS 2 | `instruction`、`cfg_scale`、`speaker_slot`（`[S0]..[S9]`）、`chunk_frames`、`first_chunk_frames`（通用包可试 `1`，Apple 原生包默认已是 `1`）、`max_new_tokens`、`seed` | [Breeze TTS 2](models/breeze-tts-2.md) |

## 进阶：离线权重优化

MOSS 通用包内置 F16 GGUF。VoxCPM2 通用包附带 CUDA BF16 图，需选择 `native_bf16` 才会启用。[离线权重优化指南](asset-optimization.md)介绍以下通用包转换。Mac 原生权重已按平台预转换。

- MOSS-TTS-Nano 在 CPU 上可用 `Q8_0` 降低内存占用。[i7-13700KF 实测](models/moss-tts-nano.md#5-实测速度与资源占用)中总 RTF 更低，热首包中位数增加 0.8 ms。
- S2-Pro 在 CUDA 上可用子集头减少显存占用。4090 实测中默认上下文仍需约 9 GiB 显存增量。
- Breeze 可合并文本权重，并生成 CUDA BF16 文本主干。

## 故障排查

提交 Issue 前请附上 SDK 版本、`engine.model_id`、`engine.actual_backends` 与最小复现脚本。

| 常见问题 | 排查与解决 |
| --- | --- |
| 安装报错或导入冲突 | 确认环境为 CPython 3.12（Windows x64 或 macOS arm64）。`cpu`、`directml`、`onnx-cuda` 只能选装其一。Linux 源码运行需带 `--no-install-project`。 |
| 提示不认识 `variant` 或无法导入 `list_model_variants` | 检查当前解释器中的 `streamvox.__version__` 和 `streamvox.__file__`。公开的 3.1.2 安装包没有这些入口。请在独立环境使用 3.4.0，避免混装旧的独立扩展。 |
| 找不到 DLL 或 `.so` 共享库 | Windows 源码环境运行 `python -m streamvox.native_assets --project-root .`；Linux 确认 `b8683` 共享库已复制到 `streamvox/bin/` 且配置了 `LD_LIBRARY_PATH`。 |
| 模型校验报错 | 确认下载完整无中断；如果手动替换过模型文件，先关闭 `fast_verify` 或删除目录里的 `.streamvox_verified.json` 重新校验。 |
| 音色找不到或指纹不匹配 | 跨进程复用的音色需在 `create_voice()` 时传 `persist=True`，或先调用 `register_voice()`；LoRA 音色包的 `base_compat_fingerprint` 必须与当前底座一致。 |
| 显式指定 GPU 后端报错 | 检查是否安装了对应的依赖组与显卡驱动；使用 TensorRT 需本机已安装 `nvinfer_10` 运行库。 |
| 提示并发重入错误 | 单个 `TTSEngine` 实例同一时刻只处理一条流；提前中止循环时务必先 `stream.close()` 再发下一条请求。 |
| 吞字、杂音或音色偏离 | 核对参考转写与音频内容是否逐字一致，检查对应模型的语言/模式参数，先用短句和固定 `seed` 定位。 |
