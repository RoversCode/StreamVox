# ZONOS3-Mini

[返回首页](../../README.md) · [两端首包与内存](../../README.md#实测速度与资源占用) · [Ming 的续读和声音设计](ming-3.0-tts.md) · [上游模型](https://huggingface.co/Zyphra/ZONOS3-Mini)

**同一个人说“你回来了”，可以是惊喜，也可以是埋怨。** 想用一条录音做出两种表演，先试声纹模式。要是喜欢原声里的气口、咬字和节奏，再听完整参考。两种模式都不需要转写，输出均为 44.1 kHz 单声道。

| 手上有什么 | 传给 `engine.stream()` | 模型拿到什么 |
| --- | --- | --- |
| 一条录音，想换表演 | `voice=v, mode="embedding"` | 192 维声纹。普通音色的默认用法 |
| 一条录音，想保留原来的说法 | `voice=v, mode="reference"` | 录音编码后的声学前缀，保留更多原声细节，也可能带回原来的情绪 |
| 还没有录音 | `preset="Meilin"` 或 `preset="Haoran"` | 现成的声纹。加 `mode="reference"` 就用对应的参考码 |
| 两种声音 | `speaker_blend=("Meilin", "Haoran"), speaker_blend_t=0.3` | 从第一个声纹向第二个声纹做球面插值，0 和 1 分别是两个端点 |
| 已提取的特征 | `speaker_embedding=vec` 或 `speaker_reference_codes=codes` | 直接使用同模型的特征，跳过录音编码 |
| 只有文字 | 省略音色参数 | 让模型自行选择声音，跨句身份不保证稳定 |

## 先听预设，免去准备录音

以下三条使用同一个中文预设、同一句台词和同一个种子。先比较前两条，再听第三条的语气。把 `mode` 写成 `speaker_mode` 也可以。

```python
from contextlib import closing

import soundfile as sf
from streamvox import TTSEngine

with TTSEngine("ZONOS3") as engine:
    for name, options in [
        ("speaker", {"mode": "embedding"}),
        ("reference", {"mode": "reference"}),
        ("whisper", {"mode": "embedding", "controls": {"delivery.whisper": 2.0}}),
    ]:
        stream = engine.stream("你回来了。我还以为你要明天才到呢。", preset="Meilin", seed=42, **options)
        with closing(stream), sf.SoundFile(f"preset-{name}.wav", "w", engine.sample_rate, 1) as wav:
            for pcm in stream:
                wav.write(pcm)
```

[27 个预设](https://huggingface.co/Zyphra/ZONOS3-Mini/blob/main/gguf/voices/README.md)可用名字或 `default_…` 标识选择。`engine.family.presets` 列出可用名字。预设只按需下载很小的特征文件，使用完整参考也不需要下载录音编码器。`speaker_blend` 还可以传入两个同模型的 `VoiceProfile` 对象或两个声纹向量。

## 用自己的录音

基础模型从 [ModelScope](https://modelscope.cn/models/Zyphra/ZONOS3-Mini) 下载四份 GGUF，约 1.08 GiB。**使用自己的录音做完整参考**时，首次还会下载并校验约 5.20 GiB 的两份编码器权重。只用声纹可以省下这部分下载和建音色时间。

把干净的单人录音命名为 `reference.wav`。下面把声纹和参考码一起存进 `narrator`，以后可以直接用名字调用。第一次创建即可，重复使用同名音色时删去 `create_voice` 这一行。

```python
from contextlib import closing

import soundfile as sf
from streamvox import TTSEngine

with TTSEngine("ZONOS3", fast_verify=True) as engine:
    engine.create_voice("narrator", audio_path="reference.wav", speaker_mode="reference", persist=True)
    for name, options in [
        ("plain", {"mode": "embedding"}),
        ("happy", {"mode": "embedding", "emotion": "高兴"}),
        ("original", {"mode": "reference"}),
    ]:
        stream = engine.stream("原来你还留着那张照片。", voice="narrator", seed=42, **options)
        with closing(stream), sf.SoundFile(f"zonos3-{name}.wav", "w", engine.sample_rate, 1) as wav:
            for pcm in stream:
                wav.write(pcm)
```

- 创建时省略 `speaker_mode`，只提取声纹。用 `speaker_mode="reference"` 创建的音色默认走完整参考。每次合成仍可显式切换。
- 3.3.0 的旧音色包只要还保留录音，也能用 `mode="reference"`。引擎会在第一次使用时补做编码并在内存复用。要跨进程省去编码，按上面的例子另存一个带参考码的音色。
- 临时录音可直接传 `prompt_audio_path="reference.wav"` 和 `mode="reference"`。自录音频在本机处理，最多使用开头 60 秒。长录音占更多上下文，也会增加首次等待。
- 预计算的 `speaker_reference_codes` 是形状为 `[帧数, 10]` 的整数数组，每项为 0 至 4095，最多取 900 帧。`speaker_embedding` 为 192 维非零向量。两者都接受数组或单个 `.npy` 路径。声纹还支持 `.npz` 中名为 `emb` 的数组或唯一数组。多行声纹会按上游规则取均值，适合把同一个人的多次录音合在一起。不要跨模型使用声纹，也不要在一次请求里同时指定多个音色来源。

## 控制表演和音色

| 想听的效果 | 参数 | 使用建议 |
| --- | --- | --- |
| 日常语气 | 省略 `emotion` 或传 `emotion="中性"` | 先留一条对照 |
| 高兴、悲伤、愤怒 | `emotion="高兴"`、`"悲伤"`、`"愤怒"` | 声纹和完整参考都可用。也可传恐惧、厌恶、惊讶或[英文值](ming-3.0-tts.md#结构化指令) |
| 控制强度 | `controls={"emotions.sad": 2.0}` | 悲伤预设强度为 4.0，其余非中性预设为 2.5。不要再用 `emotion` 指定同一方向 |
| 耳语、放慢、口语化 | `controls={"delivery.whisper": 2.0, "delivery.tempo": -1.0}` | 也可试 `delivery.conversational`。这些数值表示方向强度 |
| 轻柔、沙哑、低沉 | `controls={"texture.husky": 0.8}` | 也可试 `texture.soft`、`texture.deep`。需要声纹模式，过强可能改变身份 |
| 语速、响度和高频范围 | `condition_buckets={"speaking_rate": 15}` | 语速 0 至 29，`loudness` 和 `fmax` 各 0 至 9 |
| 加强参考或表演 | `speaker_cfg_scale=1.3` 或 `controls_cfg_scale=1.2` | 默认均为 1。一次只调整一个。后者需要声纹和表演控制，额外分支会增加计算量 |
| 用参考音尾部暖启动解码 | `decode_context=True` | 只适用于完整参考，默认用末尾 30 帧。用 `decode_context_frames` 改长度，会增加首包延迟 |

[方向列表](../../streamvox/families/zonos3/__init__.py)覆盖随权重提供的 65 个方向。`identity`、`pitch`、`texture`、`accents_en`、`accents_l1`、`mandarin`、`room` 都会修改声纹方向，只能在声纹模式下使用。控制只在这次请求生效。Ming 的方括号事件标签不适用于这里。

## 首包和声音细节怎么取舍

**优先听感**时保留默认的 `stream_codebooks=10`。每帧有 10 个错位到达的码本，默认等齐再解码。**对话更看重首包**时，先试 `stream_codebooks=5`。这让声码器用已到达的层提前解出第一块，后续恢复完整解码。已经播放的部分不会再补算。

`stream_codebooks` 可选 1 至 10。`stream_codebooks_scope="first"` 只影响首包，`"all"` 作用于整段。越早出声，越有可能损失起音或细节。`stream=False` 返回一整块 PCM。也可以用 `stream_decode="whole"` 明确要求整段输出和完整码本。[两端实测](../../README.md#实测速度与资源占用)

## 运行参数

- 注册名为 `zonos3-mini-gguf`，也接受 `ZONOS3`、`ZONOS3-Mini`。这页对应 Mini 的 TTS 检查点。语音局部编辑需要另外的模型文件，未接入此引擎。
- `language="auto"` 对含中文的文本采用普通话前处理，其余采用美式英语前处理。也可传 `"cmn"`、`"zh"`、`"en_us"` 等。已装 `zyphra-textnorm` 时使用其语言规则，否则处理换行并用 cn2an 转写普通话数字。可用 `text_normalization=False` 关闭这一步。
- 每段默认最多 128 个字符，`max_frames=512`，每秒 15 帧。完整参考默认优先逐句合成，短句会合并。想保留整段连读可设 `split_sentences=False`。
- 默认预填 3 帧静音，`silence_prefill_frames` 可取 0 至 30。自动裁剪最多略去开头 450 毫秒，尽量保留开口前 80 毫秒。首块聚合 9 帧，下一块 2 帧，稳态每块 4 帧。设 `trim_leading_silence=False` 保留开头并将默认首块缩至 2 帧。也可自己传 `first_chunk_frames` 和 `chunk_frames`。
- 采样默认值为 `temperature=0.75`、`top_k=80`、`top_p=0.69`、`min_p=0`、`repetition_penalty=2.4`、`repetition_window=96`、`repetition_codebooks=6`。设 `temperature=0` 使用贪心采样。固定种子适合同一后端内对比，跨平台的采样结果可能不同。

## 核对加速后端

Apple Silicon 使用 MLX 和 Metal，Windows NVIDIA 安装 `[onnx-cuda]` 后可用 CUDA，`device="cpu"` 使用 NumPy。`TTSEngine("ZONOS3", device="gpu")` 要求使用 GPU。查看 `engine.actual_backends`，在 `mlx` 或 `cuda` 下应有 `speaker_encoder`、`backbone` 和 `codec`。Windows 通过 NVRTC 编译算子，优先使用 cuFFT。自录参考的两份额外编码器由建音色过程临时加载，结束后释放。无需 PyTorch，不接受 `llama_backend`、`onnx_provider` 和动态 LoRA。

## 离线安装

联网时可以提前把预设和参考编码器都备好。Mac 和 Windows 共用以下 Python 命令。只需要预设时省略 `include_reference_encoder=True`。

```python
from streamvox.assets.download import download_model
from streamvox.paths import get_default_model_root

download_model(
    "ZONOS3", target=get_default_model_root(),
    include_presets=True, include_reference_encoder=True,
)
```

有本地快照时，给 `download_model` 增加 `local_snapshot="/path/to/ZONOS3-Mini"`。原始目录下的 `gguf/` 需包含 `backbone-ptq.gguf`、`spk-encoder.gguf`、`steer.gguf`、`zac-keep2.gguf`。选中完整参考时还要有 `zac-encoder.gguf` 和 `ssl-teacher.gguf`，预设在 `gguf/voices/`。命令行支持相同的 `--include-reference-encoder` 和 `--include-presets` 参数。安装时会按固定版本核对大小和 SHA256。

[参考克隆与引导协议](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/guide.md#raw-audio-voice-cloning) · [上游生成接口](https://github.com/Zyphra/ZONOS3-Mini/blob/main/docs/api.md)
