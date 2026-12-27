# ZONOS3-Mini

[返回 README](../../README.md) · [音色管理](../usage.md) · [Ming 3.0 对照](ming-3.0-tts.md) · [上游模型](https://huggingface.co/Zyphra/ZONOS3-Mini)

用一段干净的单人录音建立声纹后，可以给每句台词换情绪、语速和说话方式。StreamVox 使用 ZONOS3-Mini 的 `embedding` 模式，向生成模型提供 192 维声纹。参考录音的音频码和转写都不进入生成前缀。省略参考音色时，模型自行生成声音，跨句身份没有保证。

## 同一人说三遍

```python
from contextlib import closing
import soundfile as sf
from streamvox import TTSEngine

line = "原来你还留着那张照片。"
with TTSEngine("ZONOS3", fast_verify=True) as engine:
    voice = engine.create_voice("demo", audio_path="reference.wav", persist=False)
    for name, options in [
        ("plain", {}),
        ("happy", {"emotion": "高兴"}),
        ("whisper", {"controls": {"delivery.whisper": 2.0}}),
    ]:
        with closing(engine.stream(line, voice=voice, seed=42, **options)) as chunks:
            with sf.SoundFile(f"zonos3-{name}.wav", "w", engine.sample_rate, 1, subtype="FLOAT") as wav:
                for pcm in chunks:
                    wav.write(pcm)
```

将 `persist=False` 改为 `True` 可保存音色。下次直接传 `voice="demo"` 即可。保存的音色包里也有参考音频，传给生成模型的仍然只有声纹。

## 控制表演和音色

| 想听的效果 | 传给 `stream()` 的参数 | 对声音的影响 |
| --- | --- | --- |
| 日常语气 | 省略 `emotion` 或传 `emotion="中性"` | 不额外施加情绪方向 |
| 高兴、悲伤、愤怒 | `emotion="高兴"`、`"悲伤"`、`"愤怒"` | 分别用 `emotions.happy`、`emotions.sad`、`emotions.angry` |
| 控制强度 | `controls={"emotions.sad": 2.0}` | 相同句子和种子下比较不同强度 |
| 耳语、放慢、口语化 | `controls={"delivery.whisper": 2.0, "delivery.tempo": -1.0}`，也可试 `delivery.conversational` | 改变说话方式，数值不是倍速 |
| 轻柔、沙哑、低沉 | `controls={"texture.husky": 0.8}`，也可试 `texture.soft`、`texture.deep` | 直接移动声纹，强度过大会降低身份相似度 |
| 设置说话速率档位 | `condition_buckets={"speaking_rate": 15}` | 指定模型的条件档位，范围为 0 至 29 |

`emotion` 也接受恐惧、厌恶、惊讶和 [Ming 表中的英文值](ming-3.0-tts.md#结构化指令)。悲伤预设强度为 4.0，其余非中性预设为 2.5。也可用如 `emotion="adoring"` 的上游方向名。不要同时用 `emotion` 与 `controls` 重复指定同一方向。不同方向的数值不能直接比较，建议先用一个方向听差异。

[方向列表](../../streamvox/families/zonos3/__init__.py)覆盖随模型下载的 65 个方向。表演方向作用在生成网络的隐藏层，音色方向作用在参考声纹上。音色方向需要参考音。控制不会改写已保存的音色。上游提供[详细说明](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/guide.md)。Ming 的方括号事件标签不适用于本模型。

## 运行参数

- 注册名为 `zonos3-mini-gguf`，也接受 `ZONOS3`、`ZONOS3-Mini`。默认从 [Zyphra/ZONOS3-Mini](https://modelscope.cn/models/Zyphra/ZONOS3-Mini) 安装约 1.08 GiB 的四个 GGUF 文件。
- `language="auto"` 对含中文的文本采用普通话前处理，其余采用美式英语前处理。可传 `"cmn"`、`"zh"`、`"en_us"` 等。已装 `zyphra-textnorm` 时使用其语言规则，否则处理换行并用 cn2an 转写普通话数字。语言选项不会改变声纹的口音。
- 采样默认值为 `temperature=0.75`、`top_k=80`、`top_p=0.69`、`min_p=0`、`repetition_penalty=2.4`、`repetition_window=96`、`repetition_codebooks=6`。设 `temperature=0` 可用贪心采样。
- 每段默认最多 128 个字符，`max_frames=512` 控制生成帧上限。每秒 15 帧，10 个码本依次错位。声码器保留三帧静音上下文，默认会在开头有较长静音时裁去最多 450 毫秒，并尽量保留开口前 80 毫秒。用 `trim_leading_silence=False` 获取完整输出。
- 输出为 44.1 kHz 单声道 `float32`。默认聚合 9 帧再做第一次解码，覆盖裁剪和保留区间。随后一包 2 帧，稳态 4 帧。关闭裁剪时首包恢复为 2 帧。传 `first_chunk_frames` 或 `chunk_frames` 可以自行分包，仅指定后者时首包沿用 2 帧。设 `stream=False` 取得一个完整音频块。
- Apple Silicon 默认走 MLX / Metal，Windows NVIDIA 安装 `[onnx-cuda]` 后可用 CUDA，`device="cpu"` 使用 NumPy。三条路径共用 GGUF。当前不接受 `llama_backend`、`onnx_provider`、动态 LoRA 或参考音频前缀。

## 核对加速后端

在 Windows 上用 `TTSEngine("ZONOS3", device="gpu")`，查看 `engine.actual_backends`。正常情况下 `cuda` 字段应包含 `speaker_encoder`、`backbone` 和 `codec`。引擎在本地用 NVRTC 编译算子，定长推理复用 CUDA Graph。ZAC 优先使用 cuFFT 做逆变换，缺少该库时由 NumPy 处理这一步。

在 Mac 上同样三个阶段显示在 `mlx` 字段。权重载入时只重排一次量化数据，逐帧复用编译好的计算图。固定种子适合在同一个后端内比较控制效果。跨后端的浮点舍入不同，逐步采样可能走向不同的语速和停顿。[查看首包、音质与复测步骤](../voice-results.md)

## 离线安装

离线安装时，`--local-snapshot` 指向包含 `gguf/` 的上游目录。目录需要有 `backbone-ptq.gguf`、`spk-encoder.gguf`、`steer.gguf` 和 `zac-keep2.gguf` 四个文件，均放在 `gguf/` 下。

```bash
python -m streamvox.assets.download --model ZONOS3 --target "$HOME/.streamvox/ckpts" \
  --local-snapshot /path/to/ZONOS3-Mini
```
