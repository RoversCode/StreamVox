# S2-Pro

[返回 README](../../README.md) · [使用指南](../usage.md) · [离线权重优化](../asset-optimization.md) · [模型许可](../model-licenses.md)

S2-Pro 是一款 4B 级别的多说话人语音模型，输出 44.1 kHz 单声道 `float32` 音频，注册名为 `s2-pro-4b-gguf`。它擅长多角色对话、精细的内联情绪与风格控制，适合播客、有声书与多角色配音场景。

> **许可提醒**：权重适用 **Fish Audio Research License（2026-03-07）**，研究与非商业使用按原条款执行，**商业用途需另行获得 Fish Audio 书面许可**。Built with Fish Audio。完整条款见 [模型许可与来源](../model-licenses.md#s2-pro)。

在符合条件的 Apple Silicon 设备上，3.1 首次按名称安装会选择 [StreamVox 44k Dual Apple](https://www.modelscope.cn/models/ChengHee/StreamVox-44k-Dual-Apple)。MLX 在 GPU 上运行两级生成网络和流式声码器，保留全部十个码本。16 GB M5 可以较早收到第一段 PCM，持续生成仍慢于播放。长句建议预合成。已有通用目录的处理与 LoRA 支持范围见 [macOS 指南](../macos.md)。

## 1. 支持语言与内联控制

上游覆盖 80+ 种语言（中、英、日、韩、西、葡、阿、俄、法、德等，完整名单见 [官方模型卡](https://huggingface.co/fishaudio/s2-pro#supported-languages)）。接口无需传 `language` 参数，直接输入目标语言正文。

- **多说话人切换**：在正文中用 `<|speaker:0|>`、`<|speaker:1|>` 等标签指定当前说话人；单人朗读省略标签时默认归属 `<|speaker:0|>`。
- **情绪与风格标签**：在正文中直接插入英文方括号描述，例如 `[whisper]`、`[excited]`、`[professional broadcast tone]`、`[short pause]`，预处理会自动保护这些标签不被拆散。

## 2. 快速示例：双人对白与情绪控制

传给 `create_voice()` 的 `audio_path` 与 `prompt_text` 可以是等长列表，未手写 `<|speaker:i|>` 时会自动按顺序编号：

```python
import numpy as np
import soundfile as sf

from streamvox import TTSEngine

with TTSEngine(model="s2-pro-4b-gguf", device="auto") as engine:
    voice = engine.create_voice(
        voice_id="presenters",
        audio_path=["speaker-a.wav", "speaker-b.wav"],
        prompt_text=[
            "你好，今天由我介绍产品亮点。",
            "接下来我来补充部署方式。",
        ],
        persist=False,
    )
    chunks = list(engine.stream(
        text=(
            "<|speaker:0|>[professional broadcast tone]欢迎来到产品发布会。"
            "<|speaker:1|>大家好，接下来由我介绍部署流程。"
            "<|speaker:0|>[excited]让我们开始演示！"
        ),
        voice=voice,
    ))
    sf.write("s2-dialogue.wav", np.concatenate(chunks), engine.sample_rate)
```

单参考克隆时，把 `audio_path` 和 `prompt_text` 改为单条字符串即可。长文本会自动分批（单批最多 5 个说话人），并在接近上下文上限时安全重置回参考前缀。

## 3. 常用参数

初始化默认上下文长度 `n_ctx=12288`（允许范围 `4096..32768`）。

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `temperature` | `0.9` | 采样温度（`<= 0` 时使用贪心选择）。 |
| `top_p` | `0.8` | 核采样累积概率阈值，范围 `(0, 1]`。 |
| `top_k` | `30` | Top-K 截断数量（`0` 表示关闭）。 |
| `seed` | `42` | 随机种子（整数）。 |
| `ras_win_size` / `ras_tau_r` | `10` / `0.1` | 重复检测窗口与触发阈值，用于抑制复读。 |
| `max_length` / `min_length` | `400` / `40` | 分段长度预算与短句合并下限。 |
| `remove_meaningless_chars` | `True` | 过滤非法字符，同时原样保护 `<|speaker:*|>` 与 `[...]` 标签。 |
| `track_performance` | `False` | 开启后打印耗时摘要（`engine.last_telemetry` 始终可用）。 |

以下 GGUF LoRA 说明适用于通用模型包。Apple 原生 Slow 和 Fast 不加载 GGUF 适配器。

## 4. 自定义 LoRA 音色

S2-Pro 支持为 **`slow`** 和 **`fast`** 两个阶段挂载 `gguf_lora` 音色包：

- 可只挂 `slow` LoRA，或同时挂载 `slow` + `fast`；
- 支持免参考音频的纯 LoRA 音色（`kind="lora"`）以及与参考录音结合的混合音色（`kind="hybrid"`）；
- 切换角色 LoRA 或调整缩放权重时前缀缓存自动隔离，零串音。

打包与加载步骤见 [使用指南 — 自定义 LoRA](../usage.md#2-使用自定义-lora-音色包)。

## 5. 实测速度与显存优化建议

测试环境：Windows 11、RTX 4090 24 GB、Intel Core i7-13700KF，CUDA，默认 `LOSSLESS` 档位，`seed=42`（完整数据见 [performance-phase1.json](../performance-phase1.json)）。

| 配置与用例 | 初始化 | 首包延迟 (TTFB) | RTF | 实时倍率 | 显存增量 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 默认包 · 单参考克隆（142 帧参考） | 8.39 s | 101.8 ms | 0.348 | 2.9× | +9.59 GiB |
| **音频子集头（4,097 行）· 单参考克隆（142 帧参考）** | **8.07 s** | **96.5 ms** | **0.337** | **3.0×** | **+8.99 GiB** |
| 默认包 · 短参考克隆（3.1 秒参考） | 8.39 s | 287.9 ms | 0.353 | 2.8× | +9.59 GiB |
| **音频子集头（4,097 行）· 短参考克隆（3.1 秒参考）** | **8.07 s** | **275.8 ms** | **0.341** | **2.9×** | **+8.99 GiB** |

> **8 GB 显存显卡建议**：默认 `n_ctx=12288` 时显存占用约 9.0–9.6 GiB。如果你使用的是 8 GB 显存显卡，强烈建议按 [离线权重优化 — S2-Pro 子集头](../asset-optimization.md#2-s2-pro无损裁剪-4097-行音频子集头推荐) 一键无损裁剪音频子集头（立省 612 MiB 显存，数值与原版逐位等价），并将 `n_ctx` 调低至 `4096`–`8192`。

## 6. 参考与致谢

Fish Audio 团队提供了原始 S2-Pro 模型，上游语言列表与控制标签参考见 [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro)。
