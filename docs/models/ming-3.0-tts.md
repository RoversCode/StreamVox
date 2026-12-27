# Ming 3.0 TTS 0.5B

[返回 README](../../README.md) · [音色管理](../usage.md) · [ZONOS3 对照](zonos3-mini.md) · [上游模型](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B)

同一段录音可以有两种用法。要让模型根据新台词和情绪重新表演，先用默认的声纹模式。如果遇到音色漂移，或想让下一句话接上录音的语气，再试续读。

| `mode` | 创建音色时需要 | 合成时送入生成模型 |
| --- | --- | --- |
| `"embedding"`（默认） | 一条单人语音，转写可省略 | 192 维声纹、新台词和可选指令 |
| `"continuation"` | 一条单人语音和准确的 `prompt_text` | 额外使用参考转写和声学特征 |

提供转写会在创建音色时预先编码续读特征。默认合成仍只用声纹，切换到续读不用重新读 WAV。两个模型提取的声纹虽然同为 192 维，不能跨模型复用。完全省略音色也可以用文字生成声音。

## 用同一个音色对照

```python
from contextlib import closing
import soundfile as sf
from streamvox import TTSEngine

line = "原来你还留着那张照片。"
with TTSEngine("Ming-3.0-TTS", fast_verify=True) as engine:
    voice = engine.create_voice(
        "demo", audio_path="reference.wav",
        prompt_text="替换为录音里实际说的话。", persist=False,
    )
    for name, text, options in [
        ("happy", line, {"emotion": "高兴"}),
        ("continued", line, {"emotion": "高兴", "mode": "continuation"}),
        ("sigh", "[Sigh]" + line, {}),
        ("quiet", line, {"instruction": "轻声说，像是怕惊醒身边的人。"}),
    ]:
        with closing(engine.stream(text, voice=voice, seed=42, **options)) as chunks:
            with sf.SoundFile(f"ming-{name}.wav", "w", engine.sample_rate, 1, subtype="FLOAT") as wav:
                for pcm in chunks:
                    wav.write(pcm)
```

仅使用声纹时省略 `prompt_text` 即可。要持久化音色，传 `persist=True`。在同一模型内下次直接传 `voice="demo"`。音色包默认包含参考录音。

## 结构化指令

| 参数 | 取值 |
| --- | --- |
| `emotion` | 高兴 / happy、悲伤 / sad、愤怒 / angry、中性 / neutral、恐惧 / fearful、厌恶 / disgusted、惊讶 / surprised |
| `controls["speed"]` | 慢速、中速、快速 |
| `controls["pitch"]`、`controls["volume"]` | 低、中、高 |
| `controls["dialect"]` | `cantonese`、`chuanyu dialect` |

可以组合 `emotion="悲伤", controls={"speed": "慢速", "pitch": "低"}`。也可将情绪放在 `controls` 里。自由描述用 `instruction`，同一次调用只选择自由描述或结构化指令中的一种。

副语言事件直接写在文本里。试试 `[Laughter]`、`[Sigh]`、`[Breathing]`、`[Cough]`、`[Uhm]`、`[Question-en]`。大小写和方括号都要保留。标签会影响语气和停顿，实际事件强度随音色和种子变化。[上游控制说明](https://github.com/inclusionAI/Ming-3.0-tts)

## 运行参数

- 注册名为 `ming-3.0-tts-0.5b`，也接受 `Ming-3.0-TTS`。默认从 [inclusionAI/Ming-3.0-tts-0.5B](https://modelscope.cn/models/inclusionAI/Ming-3.0-tts-0.5B) 安装约 2.79 GiB 的文件。
- 中英文使用默认 `language="auto"` 即可。日、韩、德、法、西语分别传 `ja`、`ko`、`de`、`fr`、`es`，写入目标语言提示。
- 采样默认值为 `flow_steps=10`、`cfg=2.0`、`sigma=0.25`、`temperature=0.0`。即使温度为零，流匹配仍有初始噪声。固定 `seed` 再比较不同指令。
- 单段默认最多 48 个字符。每个音频帧 80 毫秒，目标文字、指令、续读特征和生成帧共享 512 个位置。上下文不足时缩短参考语音、指令或单段文本。设 `max_frames` 可进一步限制每段时长。
- 输出为 44.1 kHz 单声道 `float32`。默认前四包各处理 2 帧，随后每包 4 帧。插值和重叠相加会延后部分样点，结束时一次刷出尾音。传 `first_chunk_frames` 或 `chunk_frames` 可自行指定分包，`stream=False` 则返回一个完整音频块。
- Apple Silicon 默认走 MLX / Metal，Windows NVIDIA 安装 `[onnx-cuda]` 后可用 CUDA，`device="cpu"` 使用 NumPy。声纹由 CPU ONNX Runtime 执行 CAMPPlus 提取。当前不支持动态 LoRA 或 `llama_backend`。

## 核对加速后端和角色稳定性

用 `TTSEngine("Ming-3.0-TTS", device="gpu")` 查看 `engine.actual_backends`。Windows NVIDIA 上的 `cuda` 字段或 Mac 上的 `mlx` 字段应包含 `backbone`、`flow` 和 `audio_vae`。声纹提取单独列在 `onnx_sessions` 中。无需设置 `onnx_provider="cuda"`，该选项会报错。

两端保留 10 步流匹配和原始权重。CUDA 默认直接读取主干及流匹配大矩阵的 BF16 位模式并用 FP32 累加。显式选 `precision="strict_fp32"` 会展开成 FP32 矩阵。生成端和声码器分别维护自己的缓存，创建音色时提供转写才会额外运行参考编码器。

部分情绪下，音色可能偏离参考人。双平台测试里，男声说“钥匙在门口的第二个抽屉里”就出现过漂移。可固定台词和录音，分别比较种子 42、17、2026，再用准确转写切到 `mode="continuation"`。续读可能把录音里的语气也带回来。请结合目标角色的实际台词试听。[音色对照与复测步骤](../voice-results.md)

## 离线安装

离线安装时，`--local-snapshot` 指向包含 `model.safetensors`、`config.json`、`tokenizer.json`、`campplus.onnx` 和 `LICENSE` 的原始目录。

```bash
python -m streamvox.assets.download --model Ming-3.0-TTS --target "$HOME/.streamvox/ckpts" \
  --local-snapshot /path/to/Ming-3.0-tts-0.5B
```
