# Qwen3-TTS

[返回 README](../../README.md) · [使用指南](../usage.md) · [离线权重优化](../asset-optimization.md) · [模型许可](../model-licenses.md)

Qwen3-TTS 是轻量、多语言的参考音色克隆模型，输出 24 kHz 单声道 `float32` 音频。StreamVox 内置 `qwen3-tts-clone-0.6b-gguf` 和 `qwen3-tts-clone-1.7b-gguf` 两个规格，接口完全一致，默认转换权重均采用 Apache-2.0 许可。[模型许可与来源](../model-licenses.md)

在符合条件的 Apple Silicon 设备上，首次按模型名安装到空目录时，SDK 会选择 [0.6B](https://www.modelscope.cn/models/ChengHee/StreamVox-Qwen3-TTS-0.6B-Apple) 或 [1.7B](https://www.modelscope.cn/models/ChengHee/StreamVox-Qwen3-TTS-1.7B-Apple) 的原生权重。Metal 直接按索引读取 BF16 投影参数，使用 FP32 累加。两种尺寸分别维护音色和上下文。参考音编码、声纹、生成与流式波形解码均走 GPU。参见 [macOS 指南](../macos.md)。

## 1. 支持语言

支持 10 种主语言，传给 `language` 的值如下（另支持 `sichuan_dialect` 与 `beijing_dialect` 两种方言）：

| 语言 | `language` 值 | 语言 | `language` 值 |
| --- | --- | --- | --- |
| 中文 | `chinese` | 法文 | `french` |
| 英文 | `english` | 俄文 | `russian` |
| 日文 | `japanese` | 葡萄牙文 | `portuguese` |
| 韩文 | `korean` | 西班牙文 | `spanish` |
| 德文 | `german` | 意大利文 | `italian` |

> `language` 默认为 `"auto"`，当前会按中文处理；合成英文、日文等其他语种时请显式指定 `language`（如 `language="english"`）。

## 2. 快速示例

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(model="qwen3-tts-clone-0.6b-gguf", device="auto") as engine:
    voice = engine.create_voice(
        voice_id="order_voice",
        audio_path="reference.wav",
        prompt_text="你好，欢迎使用语音服务。",
        persist=False,
    )
    chunks = list(engine.stream(
        text="您好，您的订单已经发货，预计明天下午送达。",
        voice=voice,
        language="chinese",
    ))
    sf.write("qwen-clone.wav", np.concatenate(chunks), engine.sample_rate)
```

Apple 原生因果解码器默认先连续交付 6 个 160 ms 短包，再改为 320 ms 一包。显式传 `first_chunk_frames=6` 会把首包触发条件从 2 帧提高到 6 帧，并改变后续分包。这里的 160 ms 是包内音频时长。实际等待时间见 [Mac 首包实测](../../README.md#mac-首包与统一内存)。

把 `persist=True` 传给 `create_voice()` 会把音色保存到本地仓库，后续运行直接传 `voice="order_voice"` 即可复用，无需重新编码参考音频。

## 3. 克隆模式与常用参数

- **`icl=False`（默认，xvec 模式）**：合成时使用说话人向量，`prompt_text` 可省略。
- **`icl=True`（ICL 模式）**：同时参考原音频的韵律和完整转写，要求 `prompt_text` 与录音逐字一致，音色和语感通常更贴近原声。

初始化默认上下文长度 `n_ctx=4096`（允许范围 `4096..32768`）。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `language` | `"auto"` | 目标语种（见上表；非中文建议显式传入）。 |
| `icl` | `False` | 是否开启带上下文的 ICL 克隆模式。 |
| `first_chunk_frames` | 按后端选择 | 通用包默认 12 帧，缩短前请对照[首包和供音缺口](#5-实测速度与规格选型)。Apple 原生因果解码器默认 2 帧，建议省略这个参数。 |
| `temperature` / `top_p` / `top_k` / `min_p` | `0.9` / `1.0` / `50` / `0.0` | 主干采样参数。 |
| `repeat_penalty` / `penalty_last_n` | `1.05` / `128` | 重复惩罚系数与惩罚窗口。 |
| `sub_temperature` / `sub_top_p` / `sub_top_k` | `0.9` / `1.0` / `50` | 深度码本采样参数。 |
| `seed` / `sub_seed` | `42` / `42` | 主干与深度码本随机种子（可传 `None` 取消固定）。 |
| `max_new_tokens` | 自动 | 可选限制单段最大生成帧数。 |
| `max_length` / `min_length` | `300` / `30` | 长文本分段上限与短句合并下限。 |
| `remove_meaningless_chars` | `True` | 过滤无意义符号。 |
| `track_performance` | `False` | 开启后打印耗时摘要（`engine.last_telemetry` 始终可用）。 |

## 4. 自定义 LoRA 音色

Qwen3-TTS 支持为 **`talker`** 和 **`predictor`** 挂载 `gguf_lora` 或 `soft_embedding` 音色包：

- 支持纯 LoRA 音色（`kind="lora"`，无需参考音频）、混合音色以及单次请求多 LoRA 叠加；
- 切换音色或调节 `scale` 时前缀缓存会自动隔离。

打包与加载步骤见 [使用指南 — 自定义 LoRA](../usage.md#2-使用自定义-lora-音色包)。

## 5. 实测速度与规格选型

以下为 [StreamVox 3.2.0 正式包在 Windows 11 上的实测](../windows-results.md)。硬件为 RTX 4090 24 GB、i7-13700KF 和 64 GB 内存。每种配置统计两轮完整测量，每轮先测首句，再测 20 条中文短句。表中报告 40 次热请求，缺口列为首包即播时预计累计缺音超过 80 ms 的句数。工作集和显存增量分别取两轮峰值。[Mac 同语料结果](../../README.md#mac-首包与统一内存)

两款模型均使用 CUDA 和 `icl=False`。`first_chunk_frames` 决定首次触发解码时准备多少帧。通用解码器会预留 4 帧，因此设置 6 帧时，实际交给播放器的是 2 帧（160 ms），与 Apple 原生包的首包时长一致。之后 Windows 稳态每包 960 ms，与 Mac 的短包策略不同。

| 规格和首包帧数 | 首包可播 ms | 热首包 P50 / P95 ms | 到第二包 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 0.6B · 12 帧 | 640 | 195.4 / 201.2 | 303.0 | 0.178 | 0 / 40 | 2.58 | 1.55 |
| Qwen 0.6B · 6 帧 | 160 | 102.9 / 124.7 | 283.3 | 0.171 | 38 / 40 | 2.58 | 1.55 |
| Qwen 0.6B · 7 帧 | 240 | 118.3 / 134.9 | 295.5 | 0.174 | 1 / 40 | 2.56 | 1.55 |
| Qwen 0.6B · 8 帧 | 320 | 141.6 / 149.8 | 295.2 | 0.178 | 0 / 40 | 2.58 | 1.55 |
| Qwen 1.7B · 12 帧 | 640 | 177.9 / 192.8 | 293.4 | 0.173 | 0 / 40 | 3.67 | 2.22 |
| Qwen 1.7B · 6 帧 | 160 | 106.5 / 126.2 | 289.4 | 0.175 | 36 / 40 | 3.67 | 2.22 |
| Qwen 1.7B · 7 帧 | 240 | 121.0 / 140.7 | 311.1 | 0.184 | 13 / 40 | 3.67 | 2.22 |
| Qwen 1.7B · 8 帧 † | 320 | 131.4 / 154.8 | 292.3 | 0.179 | 0 / 40 | 3.66 | 2.22 |

† v3.2.0 正式包的 1.7B 在 8 帧测试中有一轮因 CUDA 错误退出。表格采用整轮重跑结果。后续压测发现声码器在 GGML 捕获图时尝试同步整个 CUDA 上下文。3.2.1 已修复这项冲突。详见[中断记录](../windows-results.md#中断与复测)和[修复及回归测试方法](../windows-results.md#qwen-在-cuda-上中断的原因)。

建议先用默认 12 帧。使用 3.2.1 时，两种规格若需要缩短等待，可尝试 `first_chunk_frames=8`。上表 3.2.0 的 0.6B 热首包中位数从 195.4 ms 降至 141.6 ms，两种设置的 40 句均未出现超过 80 ms 的缺口。

“到第二包”列是从收到首包到收到下一包的间隔中位数。若把首包缩得太短，第二包到达前就可能耗尽可播音频。实际部署时请将应用中的并发任务也纳入复测。上述分包设置只针对 Windows 通用包，Apple 原生包建议保留默认值。

### 独立输出头

| 拆头配置 | 首包可播 ms | 热首包 P50 / P95 ms | 总 RTF ↓ | 缺口 | 工作集 GiB | 显存增量 GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen 0.6B · 12 帧拆头 | 640 | 179.0 / 204.8 | 0.176 | 0 / 40 | 2.64 | 1.64 |
| Qwen 1.7B · 12 帧拆头 | 640 | 197.1 / 227.2 | 0.195 | 0 / 40 | 3.65 | 2.31 |

本组只改动[预测器输出头](../asset-optimization.md#3-qwen3-tts低带宽设备拆头按硬件按需选用)。两种规格的显存增量均高于各自未拆头的配置。首包变化因规格而异，建议对照实际模型和设备。后端日志与独立的算子追踪见 [Windows 后端核对](../windows-results.md#后端核对)。

## 6. 参考与致谢

Qwen 团队提供了原始 Qwen3-TTS 模型，上游仓库见 [QwenLM/Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS)。
