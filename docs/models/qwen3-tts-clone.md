# Qwen3 TTS Clone 系列能力说明

[返回 README](../../README.md) · [使用文档](../usage.md) · [模型许可与来源](../model-licenses.md)

Qwen3 TTS Clone 根据单条参考录音提取说话人音色特征（或挂载 L2 LoRA 音色包），让目标声音流畅朗读多语言文本。StreamVox 内置 `qwen3-tts-clone-0.6b-gguf` 与 `qwen3-tts-clone-1.7b-gguf` 两个规格，共享同一套五层运行时与公开调用方式。

通过 `create_voice()` 提取的 L1 音色资产包含说话人向量、参考音频码本与声码器预热状态，落盘为标准 `VoiceBundle v2`（热特征零拷贝 Safetensors + 冷参考 WAV 物理隔离），后续多次 `stream()` 直接复用并支持 `PrefixKVCache` 热命中。

默认转换权重采用 Apache-2.0，SDK 与模型分别适用各自许可。原始权利人与来源见 [模型许可与来源](../model-licenses.md)。

## 1. 支持语言

上游 Qwen3-TTS 声明支持 10 种主语言，StreamVox `language` 参数接受下表小写字符串（另支持 `sichuan_dialect` 与 `beijing_dialect` 两种方言标记）。[Qwen3-TTS 官方说明](https://github.com/QwenLM/Qwen3-TTS)

| 目标语言 | `language` 值 | 目标语言 | `language` 值 |
| --- | --- | --- | --- |
| 中文 | `chinese` | 法文 | `french` |
| 英文 | `english` | 俄文 | `russian` |
| 日文 | `japanese` | 葡萄牙文 | `portuguese` |
| 韩文 | `korean` | 西班牙文 | `spanish` |
| 德文 | `german` | 意大利文 | `italian` |

`language` 默认为 `"auto"`，当前运行路径不做自动语种检测并回退中文标记；合成英文或其他语种时请显式指定 `language`（例如 `language="english"`）。

## 2. 快速示例：从参考录音克隆音色

五层架构已移除跨进程解码 Worker，脚本无需强制编写 `if __name__ == "__main__":`，推荐使用 `with TTSEngine(...) as engine:` 管理资源。准备当前目录下的 `reference.wav` 并填写准确转写：

```python
from pathlib import Path

import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="qwen3-tts-clone-0.6b-gguf",
    device="auto",
    precision=PrecisionPolicy.LOSSLESS,
    verify_model_sha256=True,
) as engine:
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
        first_chunk_frames=6,  # 可选：设为 6 帧压低首包延迟；默认 12 帧
    ))
    if not chunks:
        raise RuntimeError("本次合成未返回音频。")
    output = Path("qwen-clone.wav")
    sf.write(output, np.concatenate(chunks), engine.sample_rate)
    print(output.resolve(), engine.last_telemetry.to_dict())
```

输出为 24,000 Hz 单声道 `float32` PCM 数组。将 `persist=True` 传入 `create_voice()` 会把音色持久化到 `VoiceStore`，后续实例可直接传 `voice="order_voice"` 调用。

## 3. 核心能力与合成参数

### 3.1 单参考克隆（xvec 与 ICL）

- `create_voice()` 仅接受单条参考音频（`audio_path` 或 `audio_data` + `sample_rate`，不支持列表）。
- `icl=False`（默认，xvec 模式）：仅消费说话人向量，参考转写 `prompt_text` 可省略，预填充极短。
- `icl=True`（ICL 模式）：同时将参考转写与参考音频编码加入生成上下文，需提供与录音内容一致的 `prompt_text`。

| 合成参数 | 默认值 | 作用与边界 |
| --- | --- | --- |
| `language` | `"auto"` | 目标语言标记（见第 1 节表；`"auto"` 当前回退中文）。 |
| `icl` | `False` | 为 `True` 时将参考转写与参考音频编码注入上下文。 |
| `first_chunk_frames` | `None`（沿用 12） | 首块触发解码帧数（正整数），设为 `6` 可显著压低首包延迟，稳态保持 12 帧/块。 |
| `stream` | `True` | 控制模型内部文本/音频流式组织方式；SDK 对外始终通过生成器产出音频块。 |
| `temperature` / `top_p` / `top_k` / `min_p` | `0.9` / `1.0` / `50` / `0.0` | Talker 主干采样覆盖参数（`temperature >= 0`，`top_p in (0, 1]`，`min_p in [0, 1)`）。 |
| `repeat_penalty` / `penalty_last_n` | `1.05` / `128` | Talker 重复惩罚系数（`> 0`）与惩罚滑窗长度（`>= 0`）。 |
| `seed` / `sub_seed` | `42` / `42` | Talker 与 Code Predictor 随机种子（非负整数或 `None`）。 |
| `sub_temperature` / `sub_top_p` / `sub_top_k` | `0.9` / `1.0` / `50` | Code Predictor 深度码本采样覆盖参数。 |
| `max_new_tokens` | 运行时默认 | 可选限制单段最大生成帧数（正整数）。 |
| `max_length` / `min_length` | `300` / `30` | 文本分段上限与短句合并下限（按 token 计数）。 |
| `remove_meaningless_chars` | `True` | 按 Qwen3 允许字符集过滤无意义符号，保留 `<|im_start|>` / `<|im_end|>` 标记。 |
| `track_performance` | `False` | 开启后输出结构化性能日志，同时结果始终写入 `engine.last_telemetry`。 |

初始化 `n_ctx` 默认为 `4096`，显式传值会被夹紧在 `[4096, 32768]` 范围内。需要文字描述设计新声音时，请参考 [VoxCPM2](voxcpm2.md) 或 [Breeze TTS 2](breeze-tts-2.md)。

### 3.2 热插拔 LoRA 挂载层

Qwen3-TTS 家族声明支持的逻辑适配器阶段为 **`("talker", "predictor")`**，支持以下适配器格式：

- **`gguf_lora`**：挂载至 Talker 主干与/或 Code Predictor 深度预测器（基于 `GgufAdapterPool` 复数 `llama_set_adapters_lora` 零重载热切换）。
- **`soft_embedding`**：零开销说话人锚点向量（Safetensors `speaker_embedding`，维度对齐 Talker `hidden_dim`）。

同一常驻底座支持 L2 纯 LoRA 音色（`kind="lora"`，无需提供参考录音）、L2+L1 Hybrid 混合音色以及请求级多 `AdapterMount` 叠加。Talker 的 `PrefixKVCache` 强制将 `adapter_fingerprint` 纳入主键，切换 LoRA 或调整 `scale` 时自动隔离 KV 前缀。完整打包与叠加示例见 [自定义音色与 LoRA 热切换](../usage.md#自定义音色与-lora-热切换voicebundle-v2)。

## 4. Phase 1 实测数据与离线拆头权衡

下表来自 [Phase 1 全家族实测记录](../performance-phase1.json)（2026-12-14，Windows 11，RTX 4090 24 GB，i7-13700KF，CUDA + `PrecisionPolicy.LOSSLESS`，公开 `TTSEngine` API 预热 1 次测 3 次中位数）：

| 模型规格 | 资产配置 | 模式 | 首包 (TTFB) | Prefill | RTF | 相对实时速度 | 显存增量 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| **0.6B** | 存量默认 `slice_2048` | xvec 12f / 6f | **141.4 ms** / **78.3 ms** | 1.8 ms | **0.151** / **0.148** | **6.64×** / **6.74×** | **+1,594 MiB** |
| **0.6B** | 存量默认 `slice_2048` | ICL 12f / 6f | **175.8 ms** / **109.6 ms** | 7.3 ms | **0.152** / **0.151** | **6.57×** / **6.62×** | **+1,594 MiB** |
| 0.6B | 转换 `split_heads` | xvec 12f / 6f | 173.3 ms / 104.0 ms | 1.8 ms | 0.158 / 0.158 | 6.34× / 6.33× | +1,690 MiB |
| 0.6B | 转换 `split_heads` | ICL 12f / 6f | 181.5 ms / 113.8 ms | 7.2 ms | 0.158 / 0.160 | 6.32× / 6.27× | +1,690 MiB |
| **1.7B** | 存量默认 `slice_2048` | xvec 12f / 6f | **176.5 ms** / **124.2 ms** | 2.5 ms | **0.163** / **0.187** | **6.13×** / **5.35×** | **+2,264 MiB** |
| **1.7B** | 存量默认 `slice_2048` | ICL 12f / 6f | **216.1 ms** / **130.9 ms** | 11.4 ms | **0.180** / **0.178** | **5.55×** / **5.63×** | **+2,264 MiB** |
| 1.7B | 转换 `split_heads` | xvec 12f / 6f | 216.6 ms / 122.9 ms | 2.6 ms | 0.198 / 0.197 | 5.05× / 5.08× | +2,374 MiB |
| 1.7B | 转换 `split_heads` | ICL 12f / 6f | 226.0 ms / 139.0 ms | 8.4 ms | 0.189 / 0.189 | 5.29× / 5.28× | +2,374 MiB |

- **历史基线对照**：相比 SDK 2.0.0（0.6B 首包 186.2 ms / 1.7B 首包 186.7 ms），默认 12f 首包分别降至 141.4 ms / 176.5 ms，开启 `first_chunk_frames=6` 后进一步降至 **78.3 ms / 124.2 ms**。
- **关于 `split_heads` 的真实硬件权衡**：离线拆头可将 Predictor GGUF 体积缩小 44.7%（0.6B 初始化由 4.31 s 降至 2.72 s），且经 cuBLAS 修复后 15 步外置投影已由 3.001 ms/帧压至 0.737 ms/帧。但在 **RTX 4090（1,008 GB/s 高带宽、batch=1）** 上，原始 32 MiB Q8_0 输出头留在 llama.cpp CUDA Graph 内部仅耗时 0.121 ms/帧，15 次独立 Python/ctypes/H2D/cuBLAS/D2H 往返仍净多出 +0.616 ms/帧，且 FP32 外置头多占 ~96–110 MiB 显存。因此 **RTX 4090 单路 CUDA 建议直接保留存量默认包**；在 CPU、DirectML 或低显存带宽设备上可使用下方离线拆头命令：

```powershell
# 0.6B（1.7B 将路径中的 0.6b / clone_0.6B 替换为 1.7b / clone_1.7B）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "%APPDATA%/StreamVox/ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B/qwen3_tts_predictor.q8_0.gguf" `
  --output-dir "%APPDATA%/StreamVox/ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B" `
  --target qwen3_predictor --verify
```

产物 `qwen3_tts_predictor.q8_0_split_heads.{gguf,safetensors,json}` 落盘同目录后由 `discover_predictor_split_heads()` 自动发现；如需回退到存量 `slice_2048`，移除该三个旁路文件即可。

## 5. 规格选型建议

| 型号 | 参数量 | 显存最低 / 推荐 | 内存最低 / 推荐 |
| --- | ---: | ---: | ---: |
| `qwen3-tts-clone-0.6b-gguf` | 0.6B | 2 / 3 GB | 3 / 5 GB |
| `qwen3-tts-clone-1.7b-gguf` | 1.7B | 3 / 4 GB | 4 / 6 GB |

资源优先选择 0.6B；追求更高音色还原与长句自然度可切换至 1.7B 并使用同一组参考录音与目标文本试听对比。

## 6. 参考与致谢

Qwen 团队提供了原始 Qwen3-TTS 模型及相关研究，更多上游信息见 [Qwen3-TTS 官方仓库](https://github.com/QwenLM/Qwen3-TTS)。
