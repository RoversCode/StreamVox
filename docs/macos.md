# 在 Apple Silicon 上流式合成

[返回首页](../README.md) · [合成接口](usage.md) · [权重许可](model-licenses.md)

使用 macOS 15 或更高版本和原生 arm64 CPython 3.12。从 [GitHub Releases](https://github.com/RoversCode/StreamVox/releases/tag/v3.0.0) 下载 Apple Silicon wheel，或从同一版本的 Git 提交运行。独立安装不需要 NearMate、PyTorch 或 CUDA。

## 安装

已有本地 wheel 时，在 wheel 所在目录运行下列命令。

```sh
uv venv --python 3.12
.venv/bin/python -c 'import platform; assert platform.machine() == "arm64"'
uv pip install "./streamvox-3.0.0-cp312-none-macosx_15_0_arm64.whl"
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

with TTSEngine(model="s2-pro-4b-gguf") as engine:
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

对话时让引擎和音色常驻，把每个 `pcm` 交给同采样率的播放队列。打断时关闭当前迭代器并清空播放队列，随后再提交下一句。示例中的 `persist=False` 使本次音色只保存在内存里。已持久化的音色可以在对话前调用 `engine.preload_voice("demo")`，S2-Pro 和 Breeze 会提前处理参考前缀。

新建音色时会临时加载参考编码器，声音特征提取完成后释放权重和工作区。需要频繁使用的音色可以设置 `persist=True`，在下次启动时按 ID 加载。保存的音色可能包含参考录音，请按私人语音数据保管。

## GPU 分工

内置模型默认选择 `apple_mixed`。读取 `engine.actual_backends` 时，`mlx` 列出通过 MLX 在 Metal 上执行的阶段，`llama` 表示 llama.cpp 的后端，`onnx_sessions` 单独列出仍需 ONNX Runtime 的会话。

| 模型名 | GPU 上的主要计算 | 使用说明 |
| --- | --- | --- |
| `s2-pro-4b-gguf` | MLX 执行 Slow、Fast 和音频编解码 | 原始 Q8_0 的部分矩阵在内存中按组转为 3 或 4 位。参考编码保留 FP32，输出 44.1 kHz。 |
| `breeze-tts-2-gguf` | MLX 执行文本编码、主干、深度网络和声码器 | 主干保留 Q8，深度网络使用 4 位投影。参考音频编码使用 ONNX，输出 24 kHz。 |
| `qwen3-tts-clone-0.6b-gguf`、`qwen3-tts-clone-1.7b-gguf` | Metal 执行 Talker 和 Predictor，MLX 流式解码 | 说话人和参考音频编码使用 ONNX，输出 24 kHz。 |
| `voxcpm2-gguf` | Metal 执行双语言模型，MLX 执行参考编码、局部编码、扩散和音频解码 | 保持原扩散步数和时间表，输出 48 kHz。 |
| `moss-tts-nano-onnx` | 完整包中的 `ckpt/gguf/` 通过 Metal 运行全局和局部模型 | 音频编解码使用 ONNX，输出 48 kHz。默认前两包分别为 1、2 帧，之后每包 4 帧。仅有旧 ONNX 文件时会使用传统路径，通过 `engine.runtime_info.metadata["engine_mode"]` 确认当前模式。 |

混合精度在加载时处理权重，不修改磁盘模型。相同种子在不同后端可能产生不同韵律。S2-Pro 和 Breeze 的专用图会核对权重版本。若使用定制拆分头、这两个模型的 LoRA 或 VoxCPM2 的 LocDiT LoRA，请显式设置 `precision="lossless"`。其他平台及自定义注册表沿用原精度策略。各权重的使用和分发条件见[模型许可表](model-licenses.md)。

## 检查延迟和连续性

以下命令从仓库根目录运行，每个模型使用单独进程。省略设备和精度参数即可测量引擎默认行为。

```sh
.venv/bin/python -m tools.benchmark_macos \
  --model s2-pro-4b-gguf --reference-audio reference.wav \
  --reference-text "这是参考录音的原文。" --rounds 3 \
  --json results/s2.json --wav results/s2.wav
```

- `load_and_verify_s` 和 `prepare_voice_s` 单列模型加载校验与参考音准备耗时。
- `first_request` 是准备后的第一句。`warm_median` 是随后多轮的中位数。`first_ms` 从请求开始到第一个非空 PCM 块，不含语音识别、语言模型和声卡缓冲。
- `rtf` 是合成耗时除以音频时长，小于 1 表示整体生成速度快于播放。`extra_buffer_ms` 按每个块的到达时间计算首包后还需要等待多久才能连续播放本句。数值越小越好。
- `process_peak_rss_mib` 与 `mlx_peak_mib` 统计口径有重叠，不能相加。与其他程序共享统一内存时，首包和连续性可能波动。

### 诊断启动提示

在部分 M5 机器上，llama.cpp b8683 会尝试编译可选的 Tensor API 测试内核。若日志随后显示 `the tensor API is not supported`，运行库会关闭该特性。请检查后续的 `MTL0` 日志和 `engine.actual_backends` 确认实际设备。[上游检测逻辑](https://github.com/ggml-org/llama.cpp/blob/b8683/ggml/src/ggml-metal/ggml-metal-device.m#L600-L659)

## 本地打包

从已提交的 `HEAD` 导出源码，在独立目录构建，并核验 wheel 标签、动态库、归档摘要和许可文件。输出默认写入 `dist/macos/`。已有同名 wheel 时请换用新的本地版本号。

```sh
.venv/bin/python -m tools.build_macos_wheel
```

本地签名适用于本机开发验证。正式对外分发前应完成目标发布渠道的签名、安装和运行验收。
