# StreamVox 使用指南

[返回 README](../README.md) · [模型指南](../README.md#模型怎么选) · [离线权重优化](asset-optimization.md) · [模型许可](model-licenses.md)

本文面向日常使用 StreamVox 的开发者，按实际使用流程介绍流式合成、后端与精度配置、参考克隆、自定义 LoRA 音色包、模型版本固定与故障排查。安装步骤见 [README](../README.md#安装)。

顶层包 `streamvox` 公开导出 `TTSEngine`、`VoiceProfile`、`VoiceReference`、`AdapterMount`、`MountedAdapter`、`PrecisionPolicy`、`StreamTelemetry` 和 `__version__`。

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

## 设备、后端与精度选择

### 设备与计算后端组合

StreamVox 内部包含语言模型（`llama.cpp`）和计算图/声码器（ONNX Runtime）两部分。你可以只设 `device` 让引擎自动分配，也可以分别指定 `llama_backend` 和 `onnx_provider`：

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

通过初始化参数 `precision` 选择速度与数值精度的平衡点（支持传枚举或小写字符串）：

| 档位 | 字符串 | 说明与适用场景 |
| --- | --- | --- |
| `PrecisionPolicy.APPLE_MIXED` | `"apple_mixed"` | Apple Silicon 上内置模型的默认策略。分阶段使用 MLX、Metal 和 ONNX，支持范围见 [macOS 指南](macos.md)。 |
| `PrecisionPolicy.LOSSLESS` | `"lossless"` | 日常推荐。启用全部无损或同量化加速，保证音质稳定。 |
| `PrecisionPolicy.NATIVE_BF16` | `"native_bf16"` | NVIDIA CUDA 推荐。若模型目录包含通过校验的 CUDA BF16 图（如 VoxCPM2 默认包、Breeze `v2-q8-max`），自动启用以加快速度并节省显存。 |
| `PrecisionPolicy.STRICT_FP32` | `"strict_fp32"` | 严格数值对拍档。关闭 BF16/F16 加速与快路径，用于精度回归排查。 |

### 加快重复启动（`fast_verify`）

默认每次初始化都会校验模型目录的 SHA256，确保权重完整。如果你的本地模型目录固定不变、需要频繁重启服务，可以开启 `fast_verify=True`：首次全量校验通过后会在模型目录写入票据，之后只要清单和文件大小、修改时间未变即可秒级跳过重复哈希。

## 音色管理：参考克隆与自定义 LoRA

StreamVox 将参考克隆音色和自定义微调 LoRA 统一管理为 `VoiceProfile`，持久化存放在 `<STREAMVOX_HOME>/voices/<model>`，同一常驻引擎可随时在多个音色之间切换。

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

如果你为某个底座模型训练了自定义 LoRA 音色（或将 LoRA 与参考特征组合为混合音色包），可以打包为标准的 **VoiceBundle v2** 目录，注册到引擎中实现毫秒级热切换与多 LoRA 叠加。底座模型全程无需重载，切换音色或调整 `scale` 时前缀缓存会自动隔离，不会串音。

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

| 模型家族 | 支持的 `stage` | 支持的适配器格式 |
| --- | --- | --- |
| Qwen3-TTS (`0.6B` / `1.7B`) | `talker`, `predictor` | `gguf_lora`, `soft_embedding` |
| S2-Pro (`4B`) | `slow`, `fast` | `gguf_lora` |
| Breeze TTS 2 | `backbone`, `depth` | `gguf_lora`, `soft_embedding`（可与 `[S0]..[S9]` 槽位、CFG 共存） |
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
- Windows：`%APPDATA%/StreamVox/ckpts/<model>`
- Linux 和 macOS 使用 `~/.streamvox/ckpts/<model>`

启动前设置环境变量 `STREAMVOX_HOME` 可统一重定向模型目录（`ckpts/`）和音色仓库（`voices/`）。如果已经下载好完整模型目录，直接把路径传给 `TTSEngine(model="./ckpts/...")` 即可完全离线启动。

### 手动下载、选择分支或锁定版本

生产部署需要固定精确模型版本，或想下载特定优化分支（例如 Breeze 的 `v2-q8-max` 分支）时，可使用 `download_model()`：

```python
from streamvox.assets.download import download_model

# 1. 下载默认仓库最新快照
result = download_model(model="qwen3-tts-clone-0.6b-gguf", target="./ckpts")
print(result.target_dir)

# 2. 锁定精确提交哈希与 manifest.json 摘要（两者须成对传入）
# 示例：下载 Breeze TTS 2 的 v2-q8-max 优化分支固定提交
pinned = download_model(
    model="breeze-tts-2-gguf",
    target="./ckpts",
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
| `model` | 必填 | 注册模型名，或本地模型目录路径。 |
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

- **属性**：`engine.model`、`engine.model_dir`、`engine.sample_rate`、`engine.actual_backends`、`engine.runtime_info`、`engine.last_telemetry`、`engine.voices`。
- **音色管理**：`create_voice(...)`、`register_voice(...)`、`preload_voice(...)`、`evict_voice_adapters(...)`、`list_voices()`、`get_voice(...)`、`delete_voices(...)`。
- **合成与关闭**：`stream(text, *, voice=None, adapters=None, ...)`、`shutdown()`。

### 各模型常用 `stream()` 参数

所有模型共享 `voice`、`adapters`、`track_performance`；除 Breeze 外，其余四个模型还支持 `max_length`、`min_length`、`remove_meaningless_chars` 控制长文本切段和字符清洗。各模型专属常用参数如下（完整边界见各自指南）：

| 模型 | 常用私有参数 | 模型指南 |
| --- | --- | --- |
| Qwen3-TTS | `language`（中文/英文等）、`icl`（是否结合转写上下文）、`first_chunk_frames`（设 `6` 可降首包）、采样参数与 `seed` | [Qwen3-TTS](models/qwen3-tts-clone.md) |
| S2-Pro | `temperature`、`top_p`、`top_k`、`seed`、`ras_win_size`、`ras_tau_r`；正文中用 `<|speaker:i|>` 和 `[emotion]` 控制 | [S2-Pro](models/s2-pro.md) |
| VoxCPM2 | `mode`（`text`/`ref`/`continuation`/`ref_continuation`）、`control_text`、`inference_timesteps`、`cfg_value`、`seed` | [VoxCPM2](models/voxcpm2.md) |
| MOSS-TTS-Nano | `mode`（`voice_clone`/`continuation`）、`do_sample`、`max_new_frames`、`first_chunk_frames`、`steady_chunk_frames`、`seed` | [MOSS-TTS-Nano](models/moss-tts-nano.md) |
| Breeze TTS 2 | `instruction`、`cfg_scale`、`speaker_slot`（`[S0]..[S9]`）、`chunk_frames`、`first_chunk_frames`（设 `1` 可降首包）、`max_new_tokens`、`seed` | [Breeze TTS 2](models/breeze-tts-2.md) |

## 进阶：离线权重优化

`moss-tts-nano-onnx`（F16 GGUF）和 `voxcpm2-gguf`（CUDA BF16）的加速权重已直接内置在默认 ModelScope 仓库中，下载即可使用。如果你有下面这些特定诉求，可以查阅独立的 [离线权重优化指南](asset-optimization.md)：

- 在 **纯 CPU** 上把 MOSS-TTS-Nano 转成更小更快的 `Q8_0`；
- 在 **8 GB 显存显卡** 上给 S2-Pro 裁剪音频子集头，省出 612 MiB 显存；
- 对本地存量 Breeze 目录执行单文件打包和 BF16 文本主干转换。

## 故障排查

提交 Issue 前请附上 SDK 版本、模型名、`engine.actual_backends` 与最小复现脚本。

| 常见问题 | 排查与解决 |
| --- | --- |
| 安装报错或导入冲突 | 确认环境为 CPython 3.12（Windows x64 或 macOS arm64）。`cpu`、`directml`、`onnx-cuda` 只能选装其一。Linux 源码运行需带 `--no-install-project`。 |
| 找不到 DLL 或 `.so` 共享库 | Windows 源码环境运行 `python -m streamvox.native_assets --project-root .`；Linux 确认 `b8683` 共享库已复制到 `streamvox/bin/` 且配置了 `LD_LIBRARY_PATH`。 |
| 模型校验报错 | 确认下载完整无中断；如果手动替换过模型文件，先关闭 `fast_verify` 或删除目录里的 `.streamvox_verified.json` 重新校验。 |
| 音色找不到或指纹不匹配 | 跨进程复用的音色需在 `create_voice()` 时传 `persist=True`，或先调用 `register_voice()`；LoRA 音色包的 `base_compat_fingerprint` 必须与当前底座一致。 |
| 显式指定 GPU 后端报错 | 检查是否安装了对应的依赖组与显卡驱动；使用 TensorRT 需本机已安装 `nvinfer_10` 运行库。 |
| 提示并发重入错误 | 单个 `TTSEngine` 实例同一时刻只处理一条流；提前中止循环时务必先 `stream.close()` 再发下一条请求。 |
| 吞字、杂音或音色偏离 | 核对参考转写与音频内容是否逐字一致，检查对应模型的语言/模式参数，先用短句和固定 `seed` 定位。 |
