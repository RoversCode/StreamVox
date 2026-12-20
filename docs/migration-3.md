# 从 StreamVox 2.x 升级到 3.0

3.0 公开了统一的音色接口。2.x 应用升级前，请保留原始参考录音、文字转写和音色缓存。可以用独立的虚拟环境先验证 3.0，两个版本的本地音色目录相互独立。

| 2.x | 3.0 |
| --- | --- |
| `engine.make_prompt(role_name="demo", …)` | `engine.create_voice("demo", …)` |
| `engine.stream(text, role_name="demo")` | `engine.stream(text, voice="demo")` |
| `engine.list_roles()` | `engine.list_voices()` |
| `engine.get_prompt_data("demo")` | `engine.get_voice("demo")` |
| `engine.del_roles("demo")` | `engine.delete_voices("demo")` |
| `engine.runtime.sample_rate` | `engine.sample_rate` |
| `from streamvox.download import download_model` | `from streamvox.assets.download import download_model` |

## 重建参考音色

旧版的 `prompts/` 缓存与 3.0 的 `voices/` 音色包结构不同。请在 3.0 中使用原始音频和准确转写重新创建音色。已有完整模型目录时，直接将目录路径传给 `model`。用 `persist=False` 创建的音色需要把返回的对象传给 `voice`。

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

MOSS 在包含 `ckpt/gguf/` 的完整包中优先使用两份 GGUF 权重。旧版仅有 ONNX 的目录需要更新后才能在 Metal 上运行主模型。建议将新版下载到新的目录，核对音色后再切换，保留用户自己的声线和原始录音。

Apple Silicon 默认启用 `apple_mixed`。在 `engine.actual_backends` 中可检查实际启用的 Metal、MLX 和 ONNX 会话。若使用定制权重或适配器，请先核对[支持范围](macos.md)。更多用法见[合成与音色管理](usage.md)。
