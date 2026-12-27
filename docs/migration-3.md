# 升级到 StreamVox 3.4.0

[安装](../README.md#安装) · [首包与资源占用](../README.md#实测速度与资源占用) · [使用指南](usage.md)

## 从 3.3.0 升级

更新对应平台的 wheel，原来的模型和音色都可以保留。没有指定模式、任务和新参数的调用仍默认使用声纹。

- ZONOS3 的完整参考只在处理自己的录音时额外下载约 5.20 GiB。旧音色包保留了录音就可以直接传 `mode="reference"`。使用[预设](models/zonos3-mini.md#先听预设免去准备录音)或已有参考码可以省去额外编码器。
- Ming 续读允许在合成时补上转写。用上游 `task` 且音色已有录音和转写时，会自动带上原声。想只用声纹，可显式传 `mode="embedding"`。[任务对照](models/ming-3.0-tts.md#结构化指令)
- Ming 默认处理过长尾静音。如果素材里有长停顿要完整保留，使用 `trim_silence=False`。同一个种子跨设备不保证波形一致。[两台机器的实测](voice-modes.md)

## 从 3.2.1 升级

按[安装说明](../README.md#安装)更新 wheel。已有模型和音色目录可以继续使用。未选用新模型时无需额外下载。

- 在 Apple Silicon 上直接用 `TTSEngine("ZONOS3")` 或 `TTSEngine("Ming-3.0-TTS")`。Windows NVIDIA 用户安装 `[onnx-cuda]`。如果还使用其他模型的 llama.cpp CUDA 后端，保留 `llama-cuda`。
- 已经安装了 `[cpu]` 或 `[directml]` 的环境可以在 CPU 上使用新模型。切换 CUDA 时请另建环境或先卸载其他 ONNX Runtime 包，避免同名模块冲突。
- 新模型默认用声纹控制音色，录音不需要转写。不要跨模型复用同名音色包。Ming 续读时需要准确转写。[同一个音色换情绪](usage.md#用同一个音色换情绪) · [两平台实测](voice-results.md)

## 从 3.2.0 升级

按[安装说明](../README.md#安装)更新对应平台的 wheel。可沿用原有模型、音色目录、精度和分包参数。

- **Qwen 与 CUDA**　3.2.1 修复了 CUDA 图捕获和设备同步冲突。原先使用 `first_chunk_frames=8` 的应用可以保留该设置。默认仍为 12 帧。多个引擎共用一张卡时，建议先初始化各引擎再开始播放。[查看验证范围](windows-results.md#连续合成与并发)
- **Breeze 实时版**　Mac 上的版本选择与音色加载方式不变。使用 `breeze-realtime say --wav` 时，生成失败会先关闭输出文件再清理未完成的 WAV。

## 从 3.0 或 3.1 升级

在原生 CPython 3.12 环境中安装[对应平台的 wheel](https://github.com/RoversCode/StreamVox/releases/tag/v3.4.0)。保留现有模型和音色目录。按基础模型名加载时，原有调用仍然选择原版。

- **Windows** 继续按使用的 CPU、DirectML 或 CUDA 后端安装依赖。Breeze 的 `variant="realtime"` 仅适用于 Apple Silicon。
- **Mac** 直接加载已有完整目录时会保留其中的权重。已装通用包的用户可把 Apple 原生包[装到独立目录](macos.md#按设备选择权重)，再对比音色和性能。Qwen 原生包默认已使用短首包，请先去掉从通用包示例沿用的 `first_chunk_frames=6` 进行对照。
- **Breeze 实时版** 已集成到 3.2.0。用过 3.1.2 独立扩展的用户可在新虚拟环境安装 3.4.0，避免两套同名模块混装。已下载的实时版权重可复用。两版要共用音色时，显式指定相同的 `voice_store_dir`。[切换示例](macos.md#用同一接口选择原版或实时版)

## 从 2.x 升级

3.x 使用统一的音色接口。请先保留原始参考录音、文字转写和音色缓存，在独立环境验证新版本。

| 2.x | 3.x |
| --- | --- |
| `engine.make_prompt(role_name="demo", …)` | `engine.create_voice("demo", …)` |
| `engine.stream(text, role_name="demo")` | `engine.stream(text, voice="demo")` |
| `engine.list_roles()` | `engine.list_voices()` |
| `engine.get_prompt_data("demo")` | `engine.get_voice("demo")` |
| `engine.del_roles("demo")` | `engine.delete_voices("demo")` |
| `engine.runtime.sample_rate` | `engine.sample_rate` |
| `from streamvox.download import download_model` | `from streamvox.assets.download import download_model` |

## 重建参考音色

旧版的 `prompts/` 缓存与 3.x 的 `voices/` 音色包结构不同。请在 3.x 中使用原始音频和准确转写重新创建音色。已有完整模型目录时，直接将目录路径传给 `model`。用 `persist=False` 创建的音色需要把返回的对象传给 `voice`。

```python
from contextlib import closing
from streamvox import TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf") as engine:
    if "demo" not in engine.list_voices():
        engine.create_voice(
            "demo", audio_path="reference.wav", prompt_text="请填写录音原文。",
        )
    engine.preload_voice("demo")
    with closing(engine.stream("你好。", voice="demo", seed=42)) as audio:
        for pcm in audio:
            print(engine.sample_rate, pcm.size)
```

MOSS 的通用包优先读取 `ckpt/gguf/`。仅含 ONNX 的旧目录可以继续使用通用路径。Apple 原生包使用 MLX，首次安装时请选空目录，并保留旧模型直到对照完成。

Apple Silicon 默认启用 `apple_mixed`。在 `engine.actual_backends` 中可检查实际启用的 Metal、MLX 和 ONNX 会话。若使用定制权重或适配器，请先核对[支持范围](macos.md)。更多用法见[合成与音色管理](usage.md)。
