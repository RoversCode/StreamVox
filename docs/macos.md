# 在 Apple Silicon 上流式合成

[返回首页](../README.md) · [3.2.0 首包和统一内存](../README.md#mac-首包与统一内存) · [实测与音质报告](apple-results.md) · [合成接口](usage.md) · [权重许可](model-licenses.md)

使用 macOS 15 或更高版本和原生 arm64 CPython 3.12。独立安装不需要 NearMate、PyTorch 或 CUDA。做 Breeze 对话可直接看[原版与实时版的选择](#用同一接口选择原版或实时版)。

## 安装

从 [v3.3.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.3.0) 下载 Apple Silicon wheel 和 `SHA256SUMS.txt`。在 wheel 所在目录执行以下命令，也可以按下方步骤直接运行源码。

```sh
grep -F '  streamvox-3.3.0-cp312-none-macosx_15_0_arm64.whl' SHA256SUMS.txt | shasum -a 256 -c -
uv venv --python 3.12
.venv/bin/python -c 'import platform; assert platform.machine() == "arm64"'
uv pip install "./streamvox-3.3.0-cp312-none-macosx_15_0_arm64.whl"
.venv/bin/python -c 'import streamvox; print(streamvox.__version__, streamvox.__file__)'
```

也可以直接在 StreamVox 仓库根目录运行源码。下列命令会从 llama.cpp 的 b8683 发行归档准备 Metal 动态库，需安装 Xcode 命令行工具。准备工具校验 SHA-256、调整相对库路径并重新做本机签名。

```sh
uv sync --locked --python 3.12 --group dev --no-install-project
.venv/bin/python -m streamvox.native_assets --project-root .
```

两种安装方式都会安装 MLX 和 ONNX Runtime。模型文件单独下载，首次按名称加载会访问 ModelScope。默认目录为 `~/.streamvox/ckpts/`，可用 `STREAMVOX_HOME` 指定包含 `ckpts/` 和 `voices/` 的目录。已有完整的离线包时，直接把含 `manifest.json` 和 `ckpt/` 的目录路径传给 `model`。

## 从第一个音频块开始输出

把已有使用授权的参考录音放在当前目录，将 `prompt_text` 改成与录音一致的转写。在上述环境里用 `.venv/bin/python` 运行以下代码。

```python
from contextlib import closing
import soundfile as sf
from streamvox import TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf") as engine:
    print(engine.precision.value, engine.actual_backends)
    voice = engine.create_voice(
        "demo", audio_path="reference.wav",
        prompt_text="这是参考录音的原文。", persist=False,
    )
    with sf.SoundFile("output.wav", mode="w", samplerate=engine.sample_rate,
                      channels=1, subtype="PCM_16") as output:
        with closing(engine.stream("日历已经打开了。", voice=voice, seed=42)) as stream:
            for pcm in stream:
                output.write(pcm)
```

对话时让引擎和音色常驻，把每个 `pcm` 交给同采样率的播放队列。打断时关闭当前迭代器并清空播放队列，随后再提交下一句。示例中的 `persist=False` 使本次音色只保存在内存里。已持久化的音色可以在对话前调用 `engine.preload_voice("demo")`，S2-Pro 和 Breeze 会提前处理参考前缀。Qwen3-TTS 在预加载旧音色时可以从参考声码恢复因果解码历史，原音色文件保持不变。

新建音色时会临时加载参考编码器，声音特征提取完成后释放权重和工作区。需要频繁使用的音色可以设置 `persist=True`，在下次启动时按 ID 加载。保存的音色可能包含参考录音，请按私人语音数据保管。

## 用同一接口选择原版或实时版

3.2.0 把 Breeze TTS 2 的两个 Apple 检查点接到同一个 `TTSEngine`。两版都输出 24 kHz 单声道音频，每帧 80 ms。下列选项适用于首次按名称安装、满足对应硬件条件的 Mac。

| 用途 | 传给引擎的 `variant` | 安装 ID | 文件大小 | M5 历史对照 RTF |
| --- | --- | --- | ---: | ---: |
| 保留原始生成权重、离线合成、跨语种对照 | 省略或 `"original"` | `breeze-tts-2-gguf` | 5.86 GiB | 1.466 |
| 优先连续播放，可接受发音、停顿和音色变化 | `"realtime"` | `breeze-tts-2-realtime-apple` | 3.99 GiB | 0.641 |

表中的 RTF 来自 [3.1.0 原版与 3.1.2 独立扩展的 288 组对照](models/breeze-tts-2-realtime-results.md)。[3.2.0 正式包复测](apple-results.md#320-正式包)使用不同的参考音、语料和负载。实时版混合量化并使用专用 Metal 投影，权重已预转换。已有原版的用户无须自行量化。两版均限研究和非商业使用。

```python
from streamvox import TTSEngine, list_model_variants

family = "breeze-tts-2-gguf"
print(list_model_variants(family))
with TTSEngine(model=family, variant="realtime") as engine:
    print(engine.model_id, engine.precision.value, engine.actual_backends)
    for pcm in engine.stream("我在听，接着说吧。", seed=42):
        print(pcm.size)
```

- **查看设备条件。** `list_model_variants` 列出 SDK 支持的版本。可以用下节的 `recommended("breeze-tts-2-realtime-apple")` 查询本机是否适合自动安装。实时版要求 Metal 通过 BF16 SIMD 检查，清单中的自动选择门槛为统一内存 8 GiB、Metal 建议工作集 4,608 MiB。原版分别为 12 GiB 和 6,800 MiB。达到门槛不保证能实时播放。
- **切回原版。** 先关闭引擎，再传基础模型名和 `variant="original"`。两个安装目录可以并存。直接传入路径时按清单加载，版本冲突会报错。`"auto"` 保留传入名称或路径的版本，基础名不会自动切到实时版。实时版不可用时也不会悄悄改用原版。
- **复用音色。** 两版的 `engine.model` 均为 `breeze-tts-2-gguf`，默认音色库各自独立。将 `voice_store_dir` 指向已有音色库根目录即可使用以前的参考音色。安装与示例见[实时版指南](models/breeze-tts-2-realtime.md)。
- **从旧版升级。** 3.1.2 正式版没有版本选择接口。此前试用 `3.1.2+realtime.1` 的调用和已安装权重可继续使用。3.2.0 已包含 `breeze-realtime` 命令，使用独立环境可避免与旧版扩展包的同名文件冲突。

## 按设备选择权重

默认策略仍叫 `apple_mixed`。在空目录按模型名加载时，SDK 检查原生 arm64、Metal 特性和设备统一内存总量，然后查阅[随版本发布的模型清单](../streamvox/assets/apple-models.json)。清单固定模型仓库、提交号、清单及所有运行文件的 SHA-256、最小 SDK 版本和兼容条件。瞬时可用内存会随其他进程改变，程序单独报告，不会因为上一个模型还在内存里就切换到另一个精度。

可以在下载前检查将会安装的内容。

```python
from streamvox.assets.apple import detect, recommended

print(detect())
pin = recommended("breeze-tts-2-realtime-apple")
if pin is not None:
    print(pin["repository"], pin["revision"], pin["precision"], pin["size_bytes"])
else:
    print("当前环境未匹配到实时版，请检查架构、MLX、Metal 和统一内存。")
```

Mac 专用包将完整的原生计算布局保存在权重中。正式路径无需在首次打开、每次启动或切换音色时转换模型、采集激活或重新量化。SDK 支持安全的只读映射，更新时先在独立目录校验再切换。相同版本重复安装可以完全离线完成。两个 Qwen3-TTS 版本共享的相同文件经校验后优先用 APFS 写时复制，后续可以独立更新。

- 已有默认目录或明确传入本地路径时，保留用户的选择。`TTSEngine` 不会自动替换现有模型。通用包继续使用原来的模型格式兼容路径。
- 内置的 S2-Pro 和 Breeze 通用 GGUF 保留原有 Q8_0 码值。3.0 曾经在加载时对通用包做低位再量化，现已移除。Breeze 实时版由 Apple BF16 原版离线校准得到，保存在独立的 ModelScope 仓库。
- 下载器的 `variant="apple"` 与 `"universal"` 用来选择原生包或通用包，不能传给 `TTSEngine`。对 Breeze 基础名指定 `"apple"` 下载的是 Apple 原版。要下载实时版，请用 `"realtime"`。
- 同一安装 ID 的通用包和 Apple 包共用目标路径。需要同时保留时，给它们指定不同的 `target`。回退前先关闭使用该目录的引擎，可用 `precision="lossless"` 加载通用包。追溯通用提交时同时传入 40 位 `revision` 和 64 位 `expected_manifest_sha256`。

```sh
# 将已有目录升级到当前设备的推荐权重
.venv/bin/python -m streamvox.assets.download --model moss-tts-nano-onnx --target "$HOME/.streamvox/ckpts" --variant auto
# 确需回退时才运行下一条命令
.venv/bin/python -m streamvox.assets.download --model moss-tts-nano-onnx --target "$HOME/.streamvox/ckpts" --variant universal
```

### 从离线目录安装

已下载的人声模型可以从另一处本地目录直接安装，校验使用当前 SDK 清单中声明的完整文件列表，包含独立的许可和署名文件。模型的目标目录包含用户文件时，切换 Apple 版本会保留未由模型包管理的普通文件，遇到符号链接会停止。音色、角色卡和自定义配置请始终单独保存，不要放进 `ckpt/` 内部。

```python
from streamvox.assets import download_model
from pathlib import Path

download_model(
    "moss-tts-nano-onnx",
    target=Path.home() / ".streamvox/ckpts",
    variant="apple",
    local_snapshot=Path("/Volumes/Models/moss-tts-nano-onnx"),
)
```

使用流式识别时请安装 3.1.1 或更高版本。它会在当前 Metal 流里完成卷积缓存的计算，允许后续请求在另一个工作线程串行继续。仍应对同一个编码器的调用串行化。原有 3.1.0 原生检查点可以直接复用。

## GPU 分工

[查看 ZONOS3 和 Ming 的首包、总实时率与音色对照](voice-results.md)。两者各自复用跨平台的上游权重，首次加载会下载并校验。保持引擎常驻可以复用编译好的逐帧计算，换句时会清空音频状态。

[ZONOS3-Mini](models/zonos3-mini.md) 的声纹网络、主干与 ZAC 解码器都使用 MLX。[Ming 3.0 TTS](models/ming-3.0-tts.md) 的声纹网络使用 CPU ONNX Runtime，Qwen2、流匹配和 AudioVAE 使用 MLX。两者直接读取[上游原始文件](../streamvox/assets/upstream.py)，无需单独的 Apple 变体。可传 `device="cpu"` 走 NumPy。

`engine.actual_backends` 中的 `mlx` 列出在 Metal 上执行的计算图，`llama` 标示 llama.cpp 后端，`onnx_sessions` 记录当前驻留的 ONNX 会话。下面描述原生检查点的运行方式。支持的精度和硬件要求以该 SDK 版本的固定清单为准。

| 模型 ID | 主要 GPU 阶段 | 权重与输出 |
| --- | --- | --- |
| `moss-tts-nano-onnx` | MLX 全局、局部模型、16 个音频头及音频编码和解码 | BF16 存储，FP32 累加，声码器 FP32，48 kHz。既有模型名用于保持音色兼容。 |
| `qwen3-tts-clone-0.6b-gguf`、`qwen3-tts-clone-1.7b-gguf` | MLX 执行 Talker、15 级预测器和因果声码器 | 两个生成网络按块无损保存 BF16 投影，FP32 累加。MLX 执行 ECAPA-TDNN 声纹和 Mimi 参考音编码，24 kHz。 |
| `voxcpm2-gguf` | Metal 双语言模型，MLX 参考编码、局部编码、扩散和音频解码 | 复用通用 Q8_0 GGUF，参考编码、局部网络和波形解码保留 FP32 计算，保留扩散时间表和 48 kHz 输出。 |
| `s2-pro-4b-gguf` | MLX Slow、Fast、音频编码与解码 | 从上游权重离线校准的 8 位投影、独立输出头和全部 10 个码本。FP32 编解码，44.1 kHz。 |
| `breeze-tts-2-gguf` | MLX 文本编码、主干、深度模型及声码器 | 原始 BF16 生成权重和完整的 16 个码本。深度网络使用可逆查表，保留稠密主干和上游 FP32 Mimi 参考音编码，FP32 流式解码，24 kHz。 |
| `breeze-tts-2-realtime-apple` | MLX 文本编码、主干与深度模型，专用 Metal 投影及流式解码 | 注意力 8 位，前馈 6/4 位，保留 BF16 文本编码、FP32 参考音编码、16 个码本和 24 kHz 输出。 |
| `qwen3-asr-0.6b` | MLX 分块卷积、注意力，llama.cpp Metal 语言解码 | 预合并的 FP16 编码器和原 F16 GGUF。提供给识别运行时，不能作为 TTS 模型传给 `TTSEngine`。 |

Qwen3-TTS 把每 262,144 个投影参数中出现的 BF16 位模式存成字典，用 12 位地址查表。Metal 在矩阵乘法中直接取值，加载时无须展开整块矩阵。投影矩阵的存储减少 23.4%，可逐位还原。文本投影结果离线保存为 FP32，流式声码器使用 FP32。无损指投影权重的存储，整条语音链路仍受后端计算顺序和采样影响。Talker 和预测器均支持相应的 GGUF LoRA 注意力、前馈和输出投影，适配器矩阵使用 F16、BF16 或 F32。通用包的加载方式维持不变。

在 M5 16 GB 的[实测](apple-results.md#320-正式包)中，MOSS 和 Qwen 0.6B 延迟较低。Qwen 1.7B 和 Breeze 实时版受负载影响，建议按实际应用测量供音缺口。S2-Pro 和原版 Breeze 建议预合成。需要 S2-Pro、Breeze 或 MOSS 的自定义 GGUF LoRA、外接子集头或 VoxCPM2 的 LocDiT LoRA 时，请选择兼容的通用包并显式设置 `precision="lossless"`。

**Built with Fish Audio**。S2-Pro 仅限研究和非商业使用，见 [Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/1de9996b6be38b745688de084d87a5633f714e4e/LICENSE.md)。

**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.** 见 [BreezeBlue 模型许可](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/3e28c5151381a722f1d8661b4118c298caa77aa4/LICENSE)。SDK 的代码许可不替代模型许可。

参阅[各模型的使用和再分发条件](model-licenses.md)与[离线构建、实测及盲听方法](apple-evaluation.md)。

## MOSS 音色与句尾

当前 Apple 检查点包含 OpenMOSS 用户回合起始标记。旧版通用包与早期 Apple 包的用户前缀缺少这个标记。对照同一参考音时，应先记录模型清单的 SHA-256、种子、文本和分句方式。换人、打断或更新参考音后，不能沿用上一句生成的音频上下文。

在 MLX 的 MOSS 音色克隆模式下，遇到偶尔漏掉后半句或末尾重复说话，可以单独试用下列选项。

```python
with closing(engine.stream(text, voice=voice, seed=42, end_guard=True)) as audio:
    for pcm in audio:
        output.write(pcm)
```

`end_guard` 默认关闭。开启时会根据最近六帧的结束概率，推迟证据很弱的结束，或在错过明显的结束峰后停止生成。这会改变结束位置及后续分段的随机序列，遇到戏剧性停顿仍有提前结束的风险。它保留 16 路声码的采样参数，不剪裁已生成的波形。只适用于 `do_sample=True`。评估时固定其余参数，完整听到句尾，并对比多个随机种子。

## 检查延迟和连续性

先在实际应用的负载下试几轮，包含会同时运行的语音识别和渲染。SDK 按总耗时除以音频总时长计算持续 RTF。持续 RTF 小于 1 且累计缺口超过 80 ms 的句子占比不超过 5% 时，判为支持实时对话。首包记录第一块 PCM 到达的时间，首响还要算入起播缓冲和前导静音，两者单独报告。

以下命令从仓库根目录运行，每个模型使用单独进程。省略设备和精度参数即可测量引擎默认行为。

```sh
for version in original realtime; do
  .venv/bin/python -m tools.benchmark_macos \
    --model breeze-tts-2-gguf --variant "$version" --reference-audio reference.wav \
    --reference-text "这是参考录音的原文。" --rounds 3 \
    --json "results/$version.json" --wav "results/$version.wav"
done
```

- `model` 是音色兼容的基础模型名，`model_id` 是实际安装 ID。比较两组结果时先核对 `model_id`。其他模型可省略 `--variant`，单独执行一次命令。
- `load_and_verify_s` 和 `prepare_voice_s` 单列模型加载校验与参考音准备耗时。
- `first_request` 是准备后的第一句。`warm_median` 是随后多轮的中位数。`first_ms` 从请求开始到第一个非空 PCM 块，不含语音识别、语言模型和声卡缓冲。
- `rtf` 是合成耗时除以音频时长，小于 1 表示整体生成速度快于播放。`extra_buffer_ms` 按每个块的到达时间计算首包后还需要等待多久才能连续播放本句。数值越小越好。
- `process_peak_rss_mib` 与 `mlx_peak_mib` 统计口径有重叠，不能相加。与其他程序共享统一内存时，首包和连续性可能波动。

从 3.1.2 起，原生 Qwen3-TTS 默认先输出六个 160 ms 短包，再输出 320 ms 的包。显式设置 `first_chunk_frames` 时保留原有分包约定。读取第一包后可通过 `engine.last_telemetry.packet_schedule_ms` 查看计划时长，最后一项是稳态时长。尾包可能更短。未公布计划的模型返回空元组，应按实际到包时刻和样本数估算。VoxCPM2 也可以在第一包读取 `first_chunk_ms` 和 `prefill_ms`。

[实时性 API](../streamvox/realtime.py) 可以复用应用实际播放的 PCM 计时。每轮创建一个 `PlaybackMeter`。将可播放块送入队列时调用 `push(elapsed_ms, audio_ms, leading_ms=...)`，传入从提交文本到送入队列的累计毫秒、该块可播时长和首块保留的前导静音。完整一轮后调用 `finish()`，忽略中断、取消及无声结果。用 `assess_realtime(turns).supported` 判断，参见[指标定义和本机数据](apple-results.md)。这些调用不执行推理。

### 诊断启动提示

在部分 M5 机器上，llama.cpp b8683 会尝试编译可选的 Tensor API 测试内核。若日志随后显示 `the tensor API is not supported`，运行库会关闭该特性。请检查后续的 `MTL0` 日志和 `engine.actual_backends` 确认实际设备。[上游检测逻辑](https://github.com/ggml-org/llama.cpp/blob/b8683/ggml/src/ggml-metal/ggml-metal-device.m#L600-L659)

## 本地打包

从已提交的 `HEAD` 导出源码，在独立目录构建，并核验 wheel 标签、动态库、归档摘要和许可文件。输出默认写入 `dist/macos/`。已有同名 wheel 时请换用新的本地版本号。

```sh
.venv/bin/python -m tools.build_macos_wheel
```

3.3.0 的 Mac wheel 使用本机签名的动态库。单独构建结果可用于本地验证。向 GitHub 发布两个平台的安装包时，按[双平台发行流程](development.md#组合-windows-与-macos-发行包)核对同一个源码提交和校验文件。
