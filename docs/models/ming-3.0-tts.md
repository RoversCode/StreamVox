# Ming 3.0 TTS 0.5B

[返回首页](../../README.md) · [两端首包与内存](../../README.md#实测速度与资源占用) · [ZONOS3 对照](zonos3-mini.md) · [上游模型](https://huggingface.co/inclusionAI/Ming-3.0-tts-0.5B)

**要录一段睡前故事，手边没有参考音？** 先用声音设计。想让已经选好的角色换一种情绪，用声纹加情绪控制。想把剪掉的后半句补回来，给模型录音和准确转写，再听续读。

## 没有录音也能开始

下面的例子分别用内置角色、文字设计音色、自由指令读同一句话。三条都不需要准备音频文件。

```python
import soundfile as sf
from streamvox import TTSEngine

line = "窗外的风小了，月亮从云里露了出来。"
with TTSEngine("Ming-3.0-TTS") as engine:
    for name, options in [
        ("preset", {"task": "IP", "preset": "灵楷"}),
        ("design", {"task": "VOICE_DESIGN", "controls": {"style": "偏低的成熟女声，松弛，略带气声。"}}),
        ("story", {"task": "FREEFORM", "instruction": "像在给快睡着的孩子讲故事，最后几个字轻一点。"}),
    ]:
        (pcm,) = engine.stream(line, seed=42, stream=False, **options)
        sf.write(f"ming-{name}.wav", pcm, engine.sample_rate)
```

`preset="灵楷"` 是 `controls={"ip": "灵楷"}` 的简写。其他可选项有灵小柔、灵小安、`US_Emma`、`UK_George` 和 `UK_Charlotte`。想找更多角色，可查[上游内置音色表](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md#built-in-premium-voices)。

分段合成声音设计或自由指令时，第一段生成的声音会作为后续段落的参考，减少中途换人的感觉。这个参考只在当前请求里使用。跨请求想稳定复用，可以从满意的结果选一段清晰的录音，再建成自己的音色。

## 用同一个音色对照

把单人录音保存为 `reference.wav`，将 `prompt_text` 改成录音里说的原话。先比较前两条，听听加上原声后，角色和情绪各有什么变化。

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
        ("happy", line, {"mode": "embedding", "emotion": "高兴"}),
        ("continued", line, {"mode": "continuation", "emotion": "高兴"}),
        ("prompt-only", line, {"mode": "continuation", "use_spk_emb": False}),
        ("sigh", "[Sigh]" + line, {}),
        ("quiet", line, {"instruction": "轻声说，像是怕惊醒身边的人。"}),
    ]:
        with closing(engine.stream(text, voice=voice, seed=42, **options)) as chunks:
            with sf.SoundFile(f"ming-{name}.wav", "w", engine.sample_rate, 1, subtype="FLOAT") as wav:
                for pcm in chunks:
                    wav.write(pcm)
```

| 用法 | 生成时收到什么 | 适合什么场景 |
| --- | --- | --- |
| `mode="embedding"` | 192 维声纹、新台词和可选指令 | 保留身份，重新表演。创建音色时可省略转写 |
| `mode="continuation"` | 声纹、参考录音的声学特征、转写和新台词 | 接续旁白，原来的停顿和情绪可能跟过来 |
| `mode="continuation", use_spk_emb=False` | 保留原声和转写，省去单独的声纹位置 | 对照模型从录音本身学到的说话方式 |
| 不传音色，`use_zero_spk_emb=True` | 一个全零的说话人位置 | 由内置角色、设计描述或指令决定声音，省略音色和相关开关时的默认做法 |
| 不传音色，`use_spk_emb=False` | 完全省去说话人位置 | 无参考的普通合成，或对照零向量条件的效果 |

**已有代码怎么选**　不传 `task` 和 `mode` 时仍按 3.3.0 的方式，只用声纹。显式传入上游 `task` 后，如果有录音和转写，默认会用它们续读。显式指定的 `mode` 始终优先。`use_spk_emb=True` 要求实际声纹，不能同时启用 `use_zero_spk_emb`。

- 创建时带转写会提前编码续读特征。要反复用这个音色，改成 `persist=True`，下次直接传 `voice="demo"`。
- 原来只存了声纹、音色包里还保留着录音时，可在 `stream()` 加 `mode="continuation", prompt_text="录音中的原话"`。这次补算的特征在引擎内复用，不改写磁盘上的音色包。
- 已有向量可用 `speaker_embedding=vec`，支持同模型的数组、`.npy` 文件或含 `emb` 的 `.npz` 文件。两款模型的声纹都是 192 维，不能跨模型使用。多个输入可用 `audio_path=[...]` 配合逐段 `prompt_text=[...]`，或传 `[人数, 192]` 的声纹矩阵。模型按顺序保留多个声纹位置，续读时将录音按顺序连接。
- 这里适配的是 0.5B 稠密模型。另一个 Tiny 检查点的 `PODCAST` 多人播客任务不在此模型中。

## 结构化指令

`mode` 选择参考音怎么用，`task` 选择说话指令怎么写。在同一声纹上试两种情绪时，直接换 `emotion` 即可。

| 任务 | 传给 `stream()` 的参数 | 怎么选 |
| --- | --- | --- |
| 普通朗读 | `task="TTS"` | 也接受 `PLAIN`、`SEED` |
| 调整速度、基频或音量 | `task="BASIC", controls={"speed": "慢速", "pitch": "低"}` | `speed` 可选慢速、中速、快速。`pitch` 和 `volume` 各可选低、中、高 |
| 情绪 | `task="EMOTION", emotion="高兴"` | 高兴 / happy、悲伤 / sad、愤怒 / angry、中性 / neutral、恐惧 / fearful、厌恶 / disgusted、惊讶 / surprised |
| 方言 | `task="DIALECT", controls={"dialect": "cantonese"}` | 还可选 `chuanyu dialect`，用方言本身的措辞更便于试听 |
| 内置角色 | `task="IP", preset="灵小柔"` | 也可以只传 `preset` |
| 声音设计 | `task="VOICE_DESIGN", controls={"style": "年轻、明亮，语速稍快的女声"}` | 也接受 `STYLE` |
| 自由指令 | `task="FREEFORM", instruction="压低声音，像怕被门外的人听见。"` | 适合写表演情境 |
| 多语言 | `task="MULTILINGUAL", language_id="ja"` | 也接受 `MULTILINGUAL_TTS`。中、英、日、韩、德、法、西语依次为 `zh`、`en`、`ja`、`ko`、`de`、`fr`、`es` |

要同时控制多个维度，可省略 `task`，组合 `emotion="悲伤", controls={"speed": "慢速", "pitch": "低"}`。自由指令和结构化参数不能混用。结构化输入按上游规定的顺序生成，方言默认英文键名，其他任务默认中文键名。`instruction_schema="zh"` 或 `"en"` 可显式选择。

## 副语言标签怎么用

把标签放在希望发生的位置，例如 `"[Sigh]雨还没停。[Cough]我们再等一下吧。"`。也可以试 `[Laughter]`、`[Breathing]`、`[Uhm]`、`[Question-en]`。注意大小写和方括号。模型可能只改变语气和停顿，未必每次都产生清晰的笑声或咳嗽声。[完整标签和控制表](https://github.com/inclusionAI/Ming-3.0-tts/blob/main/cookbooks/instructions.md)

## 运行参数

- 注册名为 `ming-3.0-tts-0.5b`，也接受 `Ming-3.0-TTS`。从 [ModelScope](https://modelscope.cn/models/inclusionAI/Ming-3.0-tts-0.5B) 安装约 2.79 GiB 的文件。
- 日常中英文朗读用 `language="auto"` 即可。日、韩、德、法、西语应传相应语言代码。`language_id` 也接受 `"Chinese"`、`"English"`、`"Japanese"` 等全称。
- 保留默认 `flow_steps=10`、`cfg=2.0`、`sigma=0.25`、`temperature=0.0`。即使温度为零，流匹配仍有初始噪声。比较指令时请固定 `seed`。
- 单段默认最多 48 个字符。目标文字、指令、参考转写和声学特征与后续生成共享 512 个位置，每个音频帧 80 毫秒。上下文不足时请缩短录音、指令或单段文本。`raw_text=True` 可关闭清理和自动分段，`max_frames` 可限制每段生成长度。
- 默认保留约 300 毫秒尾静音。模型在开口之后长时间只输出近乎数字零的信号时会提前结束。需要超长停顿时可用 `trim_silence=False` 关闭这项处理。
- 输出为 44.1 kHz 单声道 `float32`。默认前四包各处理 2 帧，随后每包 4 帧。插值和重叠相加会延后部分样点，结束时刷出尾音。传 `first_chunk_frames` 或 `chunk_frames` 可自行指定分包。用 `stream=False` 取得一个完整音频块。

## 核对加速后端和角色稳定性

用 `TTSEngine("Ming-3.0-TTS", device="gpu")` 构造引擎，查看 `engine.actual_backends`。Windows NVIDIA 的 `cuda` 字段或 Mac 的 `mlx` 字段应包含 `backbone`、`flow` 和 `audio_vae`。声纹由 CPU ONNX Runtime 执行，在 `onnx_sessions` 中单列。无需设置 `onnx_provider="cuda"`，该选项会报错。`device="cpu"` 使用 NumPy。当前不支持动态 LoRA 或 `llama_backend`。

CUDA 默认保留主干、流匹配和续读编码器原始 BF16 矩阵，用 FP32 累加。显式选 `precision="strict_fp32"` 会先展开成 FP32 矩阵。在[情绪对照](../voice-results.md)里，男声说“钥匙在门口的第二个抽屉里”时出现过漂移。可以先减弱指令，再对比种子 42、17、2026，最后试带转写的续读。

## 离线安装

`--local-snapshot` 指向包含 `model.safetensors`、`config.json`、`tokenizer.json`、`campplus.onnx` 和 `LICENSE` 的原始目录。

```bash
python -m streamvox.assets.download --model Ming-3.0-TTS --target "$HOME/.streamvox/ckpts" \
  --local-snapshot /path/to/Ming-3.0-tts-0.5B
```
