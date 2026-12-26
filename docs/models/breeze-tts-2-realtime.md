# StreamVox 24k Realtime Apple

[Breeze TTS 2 选型](breeze-tts-2.md) · [Mac 安装与设备要求](../macos.md) · [速度与音质实测](breeze-tts-2-realtime-results.md) · [ModelScope 权重](https://www.modelscope.cn/models/ChengHee/StreamVox-24k-Realtime-Apple)

实时版适合在 Apple Silicon 上逐句对话。它和原版共用 `TTSEngine` 与参考音色格式，各自安装权重。两版都生成 16 个声学码本，解码为 24 kHz 单声道波形。实时版使用有损混合量化，可能改变发音、停顿和音色。跨语种克隆建议先对照原版试听。

**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.** 权重及输出的使用范围见随模型提供的 `MODEL_LICENSE` 和 `NOTICE`。SDK 代码采用 Apache-2.0。

M5 16 GB 上预加载后，288 条实测总 RTF 为 0.641，首包中位数 81 ms。原版相同题目的历史记录为 1.466 和 164 ms。应用还需留出识别、渲染或其他模型的计算时间。建议在实际并发负载下[检查连续播放](../macos.md#检查延迟和连续性)。

## 本机运行

使用 macOS 15 或更高版本、原生 arm64 CPython 3.12 和支持 BF16 SIMD 的 Metal 设备。3.2.0 已集成推理和命令行工具。已安装的实时版模型可以复用。从公开的 3.1.2 wheel 或旧的独立扩展升级时，建议新建环境，避免同名文件冲突。

从 [v3.2.0 Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.2.0) 下载 macOS arm64 wheel，在文件所在目录执行下列命令。若使用[仓库源码](../macos.md#安装)，完成环境准备后从下载命令开始。实时版权重约 3.99 GiB，可以直接下载，无须安装原版。最后一条命令会新建一个 WAV 文件。

```sh
uv venv --python 3.12
uv pip install ./streamvox-3.2.0-cp312-none-macosx_15_0_arm64.whl
.venv/bin/python -m streamvox.assets.download \
  --model breeze-tts-2-gguf --variant realtime --target "${STREAMVOX_HOME:-$HOME/.streamvox}/ckpts"
.venv/bin/python -m streamvox.breeze_realtime say "我在听，接着说吧。" --wav demo.wav
```

### 在 SDK 里指定版本

```python
from streamvox import TTSEngine, list_model_variants

family = "breeze-tts-2-gguf"
print(list_model_variants(family))
# {'original': 'breeze-tts-2-gguf', 'realtime': 'breeze-tts-2-realtime-apple'}
with TTSEngine(model=family, variant="realtime") as engine:
    assert engine.model_id == engine.runtime_info.metadata["variant"]
    for packet in engine.stream("我在听，接着说吧。", seed=42):
        print(engine.sample_rate, packet.size)
```

- `variant="original"` 或只传基础模型名时使用原版。`TTSEngine(model="breeze-tts-2-realtime-apple")` 等价于显式选实时版。
- 首次按名称使用时，SDK 按固定提交和文件摘要下载模型。也可用上面的命令提前下载。使用 `example/synthesize.py` 克隆已有音色时同样支持 `--variant realtime`。
- 传入现有目录时，SDK 根据清单启用相应的计算路径。路径与显式版本冲突时会报错。`engine.model_id` 表示实际版本，`engine.model` 仍为共用的音色家族名 `breeze-tts-2-gguf`。切换前先关闭原引擎，避免两套权重同时驻留。
- 预先安装之外，也可以从原始精度的 Apple 检查点[离线转换](#离线转换)。实时版已经量化，推理时无须重新校准。

### 复用原版参考音色

默认根目录为 `~/.streamvox`，也可以用 `STREAMVOX_HOME` 修改。两个版本可以并存。

| 版本 | 模型目录（相对根目录） | 默认音色库根目录 |
| --- | --- | --- |
| 原版 | `ckpts/breeze-tts-2-gguf` | `voices` |
| 实时版 | `ckpts/breeze-tts-2-realtime-apple` | `breeze-tts-2-realtime-apple/voices` |

要复用已保存的参考音色，给实时版的 `TTSEngine` 传入 `voice_store_dir`，或在命令行传入 `--voice-dir`。指定包含 `breeze-tts-2-gguf/` 的音色库根目录。两版不需要各自重新编码一份参考音。

### 在终端朗读

安装 wheel 后可运行 `.venv/bin/breeze-realtime live`。连续朗读需要本机的 `ffplay`。每次回车提交一句，使用同一个常驻引擎。Ctrl+C 可打断当前朗读，输入 `/quit` 退出。从仓库源码运行时也可以使用启动脚本。

```sh
./example/breeze_realtime.command
```

本机可以在 Finder 双击 `example/breeze_realtime.command`。本地试听目录 `dist/breeze-realtime-macos/voices` 中有六个虚构音色时，启动器会显示菜单。按回车选择 1 号中文女声，也可输入 2 或 3 切换中文声音，4 到 6 为英文声音，0 为无参考音。选用英文音色时，输入 `y` 可开启普通话引导。命令行传参、标准输入为管道或未部署试听音色时跳过菜单。可在同一试听目录双击 `index.html` 离线对照原版与实时版。试听音色和音频不随 wheel 分发。

也可以通过 Python 模块保存文件，或将音频流交给自己的播放器。

```sh
.venv/bin/python -m streamvox.breeze_realtime live
.venv/bin/python -m streamvox.breeze_realtime say "要不要一起下楼走走？" --wav walk.wav
.venv/bin/python -m streamvox.breeze_realtime say "今天的天气真不错。" --pcm > weather.s16le
```

`--pcm` 使用 24 kHz 单声道小端有符号 16 位 PCM，每 80 毫秒音频为一包 1,920 个采样点，发送后立即刷新。日志和时间统计写入标准错误。管道接收方的阻塞会计入用时。`--wav` 只允许新建文件。两个命令均可使用以下选项。

- `--model` 指定实时版模型目录。该目录必须已存在，不会按名称下载模型或替换原版。
- `--voice-dir` 指向包含 `breeze-tts-2-gguf/` 子目录的音色库，`--voice` 指定已保存的音色 ID。省略时可直接朗读。
- `--mandarin` 增加「请用标准普通话清楚地朗读。」这一指令。适合英文参考音读中文。它会影响口音和节奏，不改待合成的文字。和自定义指令二选一。
- `--instruction` 可描述语气或音色。`--cfg-scale 1` 为默认单分支。设置大于 1 的引导系数时还要提供指令，双分支会增加计算量。
- `--seed` 固定采样种子，默认 42。权重变化可能改变后续采样轨迹和语音时长。

例如，将 `VOICES` 设为本地试听目录下的 `voices`，用已有英文参考音读中文。在代码里可以将 `streamvox.breeze_realtime.MANDARIN_INSTRUCTION` 传给 `engine.stream` 的 `instruction` 参数。

```sh
./example/breeze_realtime.command --voice-dir "$VOICES" --voice design5 --mandarin
```

## 接入常驻对话引擎

```python
from contextlib import closing
from streamvox.breeze_realtime import open_engine

with open_engine() as engine:
    print(engine.runtime_info.metadata["variant"], engine.sample_rate)
    for text in ("我在听。", "你刚才说到哪儿了？"):
        with closing(engine.stream(text, seed=42)) as stream:
            for packet in stream:
                # packet 是 24 kHz 单声道 float32 的 NumPy 数组，在这里交给播放队列。
                print(packet.size)
        print(engine.last_telemetry.to_dict())
```

使用已保存的音色时，传入 `open_engine(voice_store_dir=...)`，先执行 `engine.preload_voice(voice_id)`，再执行 `engine.stream(text, voice=voice_id)`。参考音、指令和说话人槽位沿用原有 Breeze API。单个引擎串行服务各轮请求，打断时关闭流并清空播放器的队列。短句可直接提交，长内容建议按自然停顿分句。每次请求最多 750 帧，约 60 秒。原有通用 GGUF LoRA 不适用于这套 MLX 检查点。

`open_engine()` 只打开已安装的实时版目录。要让 SDK 自动下载，请使用 `TTSEngine(model="breeze-tts-2-gguf", variant="realtime")`。两个入口都启用专用 Metal 内核。`engine.model_id` 显示所加载的版本，实时版还会在 `engine.runtime_info.metadata["weight_precision"]` 中报告 `mlx-affine-8/6/4`。

## 离线转换

输入固定为 `ChengHee/StreamVox-24k-Dual-Apple` 的 Apple BF16 原版，模型提交 `0e2e10568f56788db84b92cd6217266bdc0aec34`。输入目录应含原始清单、全部分片和许可文件。不要使用通用 GGUF 或已量化的副本。示例使用环境变量指向本地原模型，输出默认写入独立目录。

```sh
.venv/bin/python -m streamvox.breeze_realtime build --source "$BREEZE_APPLE"
```

可用 `--output` 选择新的空路径。转换会拒绝现有路径、原版目录名称和原版内部的路径。先按 SDK 固定清单校验源文件，用六句内置中英文本做校准，再按层写出权重。只使用原模型生成的中间结果，不需要个人录音、额外模型、PyTorch 或网络。导出时逐分片回读，并在临时目录完成校验后整体移入目标路径。未改动的文件优先使用 APFS 写时复制。运行时不需要原版目录或重新量化。

## 推理实现

### 为什么同时做量化和算子融合

每生成 80 ms 音频，主干给出第一个码，深度网络再按顺序预测其余 15 个码。下一步用到上一步的采样结果。把整帧放进 [MLX 编译图](../../streamvox/backends/apple/breeze_depth.py)可以减少逐步调用 Python 的开销，15 步之间的依赖仍然存在。

**量化减少每一步要读取的权重。** 按两个固定检查点的分片统计各层 QKV、注意力输出、门控与上投影、下投影，计入索引与字典或量化比例与偏移。单路稳态每帧按一次主干和十五次深度投影估算。

| 投影权重 | Apple 原版 | 实时版 |
| --- | ---: | ---: |
| 主干每步 | 2,688 MiB | 1,260 MiB |
| 深度网络每步 | 486.94 MiB | 205.75 MiB |
| 一帧的投影数据量 | 9.76 GiB | 4.24 GiB |
| 若每步从内存读一遍，80 ms 内所需的带宽 | 约 131 GB/s | 约 57 GB/s |

作为量级参考，[M5 标称内存带宽](https://support.apple.com/zh-cn/125405)为 153 GB/s，由整机共享。上表只按张量大小计算，缓存命中和重复读取都会影响实际流量。表中不含输出头、KV 缓存、激活和声码器，不能当作实测带宽或内存占用。

**算子融合减少中间结果的读写。** 两版都将 Q、K、V 合在一次投影中，门控和上投影也共用输入。原版的[查表内核](../../streamvox/backends/apple/indexed.py)边取 BF16 权重边做乘加。实时版的 [6/8 位投影](../../streamvox/breeze_realtime/affine.py)和 [4 位投影](../../streamvox/breeze_realtime/depth.py)在同一个 Metal 内核中读取打包码值、计算点积并应用比例和偏移，省去写出整块解量化矩阵的步骤。

**双路语气引导还能共享读权重的开销。** 当 `cfg_scale=2` 时，[主干双路计算](../../streamvox/breeze_realtime/runtime.py)一次读入权重，分别累加有指令和无指令的向量。两路仍有各自的旋转位置、掩码和 KV 缓存。默认 `cfg_scale=1` 只算一路，不享受这一项收益。多帧前缀和不匹配的形状继续使用 MLX 通用算子。

### 各模块的精度

| 组件 | 选择 |
| --- | --- |
| 文本、参考音 | 保留原版 BF16 文本编码、FP32 归一化与 FP32 Mimi 参考编码 |
| 主干 28 层 | 注意力 8 位，前馈 6 位，每 32 个权重一组 |
| 深度网络 12 层 | 注意力 8 位，前馈主要为 4 位。第 6 至 9 层用更细的 32 元素分组，第 7 层的门控和上投影用 6 位。其他前馈层每组 64 个权重 |
| 采样与声码器 | 输出头、生成网络激活及主要声码器运算用 FP16，保留 FP32 码本求和与投影。采样规则、语速、码本数和采样率不变 |

层号从 1 开始。离线转换先从可逆查表恢复原始 BF16 位模式，使用输入通道二阶矩给权重误差加权。每组尝试多组初始范围，交替确定整数码值和仿射参数，比较参数舍入到 FP16 后的误差。

具体位宽和分组见[离线转换方案](../../streamvox/breeze_realtime/export.py)。更低位宽可能节省时间，也可能让跨语种发音变差。选型时同时检查[合成速度、播放缺口和发音](breeze-tts-2-realtime-results.md#为什么使用这组精度)。

## 仅供 3.1.2 复现的独立扩展

3.2.0 用户跳过本节。旧版扩展与 3.2.0 包含相同的模块路径，请勿混装。

使用安装有 `build`、`setuptools>=77`、`wheel` 的仓库虚拟环境。扩展构建器只读取官方 Mac wheel 的文件清单并校验是否重叠，验证扩展内的 Python 源文件与仓库逐字节一致。若输出文件已存在，改用新的 `--outdir`。本地扩展不需要改动 SDK 的默认模型列表。

```sh
.venv/bin/python -m tools.build_breeze_realtime_wheel \
  --base-wheel dist/3.1.2/streamvox-3.1.2-cp312-none-macosx_15_0_arm64.whl \
  --outdir dist/breeze-realtime-macos
```

## 复测

从 3.2.0 仓库根目录运行。假设已经安装两套 Apple 权重，下面的命令无需额外录音。按顺序运行，每次使用新输出目录。第一个命令测原版，后两个使用**同一套实时版权重**，分别走通用 MLX 投影和 SDK 专用投影。

```sh
CKPTS="${STREAMVOX_HOME:-$HOME/.streamvox}/ckpts"
.venv/bin/python -m tools.apple_eval.breeze_realtime --standard \
  --model "$CKPTS/breeze-tts-2-gguf" --corpus dialogue --indices 0 2 3 4 6 8 9 16 \
  --seeds 17 --out .artifacts/breeze-original
.venv/bin/python -m tools.apple_eval.breeze_realtime --mlx-projections \
  --corpus dialogue --indices 0 2 3 4 6 8 9 16 --seeds 17 --out .artifacts/breeze-mlx
.venv/bin/python -m tools.apple_eval.breeze_realtime \
  --corpus dialogue --indices 0 2 3 4 6 8 9 16 --seeds 17 --out .artifacts/breeze-realtime
```

对比后两组时，核对 `results.json` 中的 `manifest` 和每个 `clip-*.json` 中的 `sha256`。用 `--corpus style` 取代 `--corpus dialogue --indices ...` 可复测双分支引导（CFG = 2）。`--mlx-projections` 只用于评测，双路主干会串行运行，仍使用实时版的量化权重、编译图和解码器。

复现 288 条主表时改用 `--corpus language --seeds 17 2026`，去掉 `--indices`，再为两版添加 `--voice-dir "$VOICES" --voices design1 design2 design3 design4 design5 design6`。需要事先准备[六个参考音色](../apple-evaluation.md)，换成自己的音色时结果会变化。中文补测使用 `--corpus dialogue --indices 0 1 2 5 6 8 9 14 16 17 25 26 --seeds 60411`。选英文参考音 `design4 design5 design6`，分别使用默认选项与 `--mandarin` 可对照普通话引导效果。

每条记录包含 WAV、分包到达时间和样本数。总 RTF 为总合成用时除以实际生成的音频总长。首包从提交文本计到第一块非空 PCM。按首包到达后立即播放计算供音缺口，超过 80 毫秒的请求单独计数。首包不代表听到首个字的时间，未含声卡、识别、对话模型和网络耗时。结果随设备、并发负载、音色和输入变化。
