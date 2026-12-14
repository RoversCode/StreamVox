# S2-Pro 系列能力说明

[返回 README](../../README.md) · [使用文档](../usage.md) · [模型许可与来源](../model-licenses.md)

S2-Pro 支持单参考克隆、多参考多说话人对白、正文内联情绪与风格控制以及双阶段 GGUF LoRA 热切换。StreamVox 接入型号为 `s2-pro-4b-gguf`，输出 44,100 Hz 单声道 `float32` PCM 音频。

权重适用 **Fish Audio Research License（2026-03-07）**。研究与非商业使用遵循原条款，商业用途需 Fish Audio 单独书面许可。Built with Fish Audio。完整条款见 [模型许可与来源](../model-licenses.md)。

## 1. 系列定位与架构优化

S2-Pro 使用 **Slow AR（主干语义）+ Fast AR（帧内 10 码本深度展开）** 两组 Q8_0 GGUF 权重搭配 44.1 kHz 流式 DAC ONNX 声码器运行。在五层架构下，S2-Pro 带来四项核心改进：

1. **同进程双流流水线**：彻底移除跨进程 `spawn` 解码 Worker，CUDA 下声码器在独立流上采用 24 状态 GPU 双槽乒乓执行，无需强制 `if __name__ == "__main__":`。
2. **tail-aware 首包调度**：单参考 `create_voice()` 会预热声码器并保留不足 21 帧的参考尾帧 `decoder_tail_codes`（例如 Condition3 142 帧残留 16 帧）。合成时 `ChunkPolicy(steady_frames=21, initial_buffered_frames=16)` 仅需新生成 **5 帧** 即触发首块解码，**比特等价地将首包延迟由 2.0.0 的 400.7 ms 压至 96.5–101.8 ms**（-75.9%）。多参考模式视作多说话人对话，不偏向单一说话人声码器初态。
3. **Slow 4,097 行音频子集头 + Fast 2-token 合并**：非 `STRICT_FP32` 档自动启用 Fast 2-token 合并 prefill；经 `split-gguf-heads --target s2_pro_slow` 裁剪后，Slow 词表从 155,776 缩至 4,097（`<|im_end|>` + 4,096 语义 token），数学逐位等价（`max_abs_diff = 0.0`）且立省 612 MiB 显存。
4. **L1 / L2 解耦与 LoRA 热切换**：L1 `VoiceProfile` 仅保存与 LoRA 无关的参考码本与单参考声码器状态；Slow KV 前缀由 `PrefixKVCache` 按 `adapter_fingerprint` 动态构建与热复用，支持同角色 VRAM 原地 `seq_rm`。

## 2. 支持语言

上游模型卡声明覆盖 80+ 种语言（第一层级：中文、英文、日文；第二层级：韩文、西班牙文、葡萄牙文、阿拉伯文、俄文、法文、德文等；完整列表见 [官方模型卡](https://huggingface.co/fishaudio/s2-pro#supported-languages)）。公开合成参数无单独 `language` 开关，直接输入目标语言正文即可。

## 3. 核心能力与调用示例

### 3.1 多参考双人对白与内联控制

每条参考录音需配备准确 `prompt_text`。传路径列表和等长文本列表时，若未手写说话人标记，模型会按顺序补齐 `<|speaker:0|>`、`<|speaker:1|>`。正文中用英文方括号写自然语言控制描述（如 `[whisper]`、`[excited]`、`[professional broadcast tone]`、`[short pause]`），预处理会自动保护说话人与方括号标签不被拆散。

```python
from pathlib import Path

import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="s2-pro-4b-gguf",
    device="auto",
    precision=PrecisionPolicy.LOSSLESS,
    verify_model_sha256=True,
) as engine:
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
        track_performance=True,
    ))
    if not chunks:
        raise RuntimeError("本次合成未返回音频。")
    output = Path("s2-dialogue.wav")
    sf.write(output, np.concatenate(chunks), engine.sample_rate)
    print(output.resolve(), engine.last_telemetry.to_dict())
```

单参考克隆时将 `audio_path` 与 `prompt_text` 改为单条字符串并仅使用 `<|speaker:0|>`（单人正文省略标记时默认按 `<|speaker:0|>` 处理）。长文本自动分批（单批最多 5 个说话人），单次 `stream()` 内保留历史上下文并在接近 `n_ctx` 时安全重置回参考前缀。

### 3.2 请求参数与上下文边界

初始化 `n_ctx` 默认 `12288`，显式值夹紧于 `[4096, 32768]`。

| 请求参数 | 默认值 | 作用与边界 |
| --- | --- | --- |
| `max_length` | `400` | 分段长度预算（正整数，预处理结合 UTF-8 字节密度折算并封顶 300 tokens）。 |
| `min_length` | `40` | 合并较短片段的下限（非负整数）。 |
| `temperature` | `0.9` | 采样温度（有限实数；`<= 0` 时走贪心选择）。 |
| `top_p` | `0.8` | Nucleus 累积概率截断阈值，范围 `(0, 1]`。 |
| `top_k` | `30` | Top-K 候选截断数量（非负整数，`0` 表示关闭）。 |
| `seed` | `42` | 随机种子（整数）。 |
| `ras_win_size` | `10` | RAS 重复检测滑窗长度（非负整数）。 |
| `ras_tau_r` | `0.1` | RAS 重复占比触发阈值，范围 `[0, 1]`。 |
| `remove_meaningless_chars` | `True` | 按白名单清理非法字符，同时原样保护 `<|speaker:*|>` 与 `[...]` 控制标签。 |
| `track_performance` | `False` | 开启结构化性能日志（`engine.last_telemetry` 始终记录）。 |

### 3.3 热插拔 LoRA 挂载层

S2-Pro 支持的逻辑适配器阶段为 **`("slow", "fast")`**（`gguf_lora`）：

- 可仅挂载 `slow` LoRA，或同时叠加 `slow` + `fast` 复数 LoRA；
- 支持注册 `kind="lora"` 的纯 LoRA `VoiceBundle v2`（免参考音频直接以系统前缀 + LoRA 合成），也支持与 L1 参考音色组合为 `kind="hybrid"`；
- `Slow` 的 `PrefixKVCache` 强绑定 `adapter_fingerprint`，切换角色 LoRA 或调节 `scale` 零串音。打包与挂载方式见 [自定义音色与 LoRA 热切换](../usage.md#自定义音色与-lora-热切换voicebundle-v2)。

## 4. Phase 1 实测数据与离线优化

下表来自 [Phase 1 全家族实测记录](../performance-phase1.json)（2026-12-14，Windows 11，RTX 4090 24 GB，i7-13700KF，CUDA + `PrecisionPolicy.LOSSLESS`，`seed=42`）：

| 资产配置 | 测试用例 | 初始化 | 首包 (TTFB) | Prefill | RTF | 相对实时速度 | 显存增量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 存量默认 `slow_hf_q8_0.gguf` | Condition3（142f, tail=16） | 8.39 s | 101.8 ms | 14.2 ms | 0.348 | 2.87× | +9,816 MiB |
| **转换 `subset_head`（4,097 行）** | Condition3（142f, tail=16） | **8.07 s** | **96.5 ms** | **11.9 ms** | **0.337** | **2.97×** | **+9,204 MiB** |
| 存量默认 `slow_hf_q8_0.gguf` | Condition1（3.1 s 参考） | 8.39 s | 287.9 ms | 14.3 ms | 0.353 | 2.83× | +9,816 MiB |
| **转换 `subset_head`（4,097 行）** | Condition1（3.1 s 参考） | **8.07 s** | **275.8 ms** | **12.2 ms** | **0.341** | **2.93×** | **+9,204 MiB** |

- **数值等价门禁**：`s2_pro_slow` 子集头裁剪实测 `cos_similarity = 1.0`、`max_abs_diff = 0.0`、`mean_abs_diff = 0.0`，生成波形峰值与 RMS 与存量全词表版本完全一致，同时减少 **612 MiB** 显存（-6.2%）。
- **离线优化命令**（全平台强烈推荐，产物位于同目录后由运行时自动发现）：

```powershell
python -m tools.convert_assets.cli split-gguf-heads `
  --input "%APPDATA%/StreamVox/ckpts/s2-pro-4b-gguf/ckpt/slow_hf_q8_0.gguf" `
  --output-dir "%APPDATA%/StreamVox/ckpts/s2-pro-4b-gguf/ckpt" `
  --target s2_pro_slow --verify
```

**硬件建议**：规格档位标注显存 7 / 8 GB、内存 6 / 8 GB（4.5B 链路）；在默认 `n_ctx=12288` 下 RTX 4090 实测增量约 9.0–9.6 GiB（进程工作集约 6.08 GiB），8 GB 显存显卡强烈建议开启 `s2_pro_slow` 子集头并将 `n_ctx` 调至 `4096`–`8192`。

## 5. 参考与致谢

Fish Audio 团队提供了 S2-Pro 原始模型。上游语言覆盖与内联标签说明见 [官方模型卡](https://huggingface.co/fishaudio/s2-pro)，通用接口见 [使用文档](../usage.md)。
