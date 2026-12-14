# StreamVox 使用文档

[返回 README](../README.md) · [模型许可](model-licenses.md) · [构建与开发](development.md) · [接入新模型](model-adapter-guide.md)

StreamVox 使用统一门面 `TTSEngine` 管理底座模型加载、音色提取与 LoRA 热切换、双流异步流式合成及资源释放。顶层包 `streamvox` 公开导出 `TTSEngine`、`VoiceProfile`、`VoiceReference`、`AdapterMount`、`MountedAdapter`、`PrecisionPolicy`、`StreamTelemetry` 与 `__version__`。

本文对应当前五层架构的公开调用方式（CPython 3.12；Windows x64 使用 wheel，Linux x86_64 从源码运行）。安装步骤见 [README](../README.md#安装)，下文的参考音频路径与转写需替换为自有合法素材。

## 初始化与公开接口

下面是一个完整的 Qwen3-TTS CPU 克隆脚本。五层架构使用同进程双流流水线，已移除旧版 `multiprocessing(spawn)` 跨进程解码 Worker，因此脚本**不再强制要求** `if __name__ == "__main__":` 入口守卫；推荐使用 `with TTSEngine(...) as engine:` 确保退出或异常时自动释放原生句柄与显存。

```python
import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="qwen3-tts-clone-0.6b-gguf",
    device="cpu",
    llama_backend="cpu",
    onnx_provider="cpu",
    precision=PrecisionPolicy.LOSSLESS,
    verify_model_sha256=True,
) as engine:
    voice = engine.create_voice(
        voice_id="demo",
        audio_path="your-reference.wav",
        prompt_text="请填写参考录音中实际说出的内容。",
        persist=False,
    )
    chunks = list(engine.stream(
        text="你好，这是一段新的文本。",
        voice=voice,
        language="chinese",
    ))
    if not chunks:
        raise RuntimeError("本次合成没有生成音频。")
    sf.write("result.wav", np.concatenate(chunks, axis=-1), engine.sample_rate)
```

完整命令行示例见 [example/synthesize.py](../example/synthesize.py)。

### `TTSEngine` 初始化参数

除 `model` 允许位置传参外，其余全部为 **keyword-only** 参数：

| 参数 | 默认值 | 作用与取值 |
| --- | --- | --- |
| `model` | 必填 | 已注册模型名或本地 ModelBundle 目录路径（`str` 或 `Path`）。注册名按默认缓存解析并按需从 ModelScope 下载；本地目录从 `manifest.json` 读取 `model` 字段。 |
| `device` | `"auto"` | 通用设备意图：`auto`、`cpu`、`gpu`、`gpu:<N>`。 |
| `llama_backend` | `None` | 显式指定 llama.cpp 后端：`cpu`、`cuda`、`vulkan`、`metal`；省略时按 `device` 与可用后端自动解析。 |
| `onnx_provider` | `None` | 显式指定 ONNX Runtime 执行提供程序：`cpu`、`cuda`、`directml`、`tensorrt`；省略时按 `device` 自动解析。 |
| `precision` | `PrecisionPolicy.LOSSLESS` | 运行期精度门禁等级，接受 `PrecisionPolicy` 枚举或其小写字符串值（见下节）。 |
| `n_ctx` | `None` | 可选覆盖模型默认上下文窗口容量（正整数，排除布尔值）；合法上下界由各模型家族确定。 |
| `verify_model_sha256` | `True` | 加载前是否核对清单中运行期资产的 SHA256 内容摘要。 |
| `fast_verify` | `False` | 为 `True` 时，若本地模型目录存在 `.streamvox_verified.json` 票据且清单摘要与全部运行期文件 `size`/`mtime_ns` 一致，则跳过全盘重复哈希以加快冷启动。 |
| `voice_store_dir` | `None` | 可选自定义音色存储根目录；省略时使用 `<STREAMVOX_HOME>/voices`。 |
| `registry` | `None` | 可选自定义 `FamilyRegistry` 实例；省略时使用内置共享注册表 `default_registry`。 |

### `PrecisionPolicy` 精度门禁三档

`PrecisionPolicy` 严格区分“数学对拍”“默认无损加速”与“门禁 BF16 加速”，避免静默降精度：

| 枚举值 | 字符串值 | 行为与适用场景 |
| --- | --- | --- |
| `PrecisionPolicy.STRICT_FP32` | `"strict_fp32"` | 严格 FP32 精度守卫：Breeze CUDA 保留 `n_ubatch=2`、`F32` KV、关闭 FlashAttention 与 TF32；S2-Pro 关闭 Fast 2-token 合并 prefill；禁用一切 `*.cuda_bf16.onnx` 变体。适合数值对拍与严格回归。 |
| `PrecisionPolicy.LOSSLESS` | `"lossless"` | **默认档位**。启用结构无损/同量化加速（如 `F16` KV、FlashAttention、`n_ubatch=512`、S2-Pro 4,097 比特等价子集头与 Fast 2-token 合并、MOSS `starcoder2` GGUF、拆头与 cuBLAS FP32 投影），但不自动启用 `*.cuda_bf16.onnx` 变体。 |
| `PrecisionPolicy.NATIVE_BF16` | `"native_bf16"` | 门禁 BF16 加速档：在 `LOSSLESS` 基础上，于 CUDA 后端自动发现并启用经 `onnx-cuda-bf16` 验证（余弦相似度 >= 0.999）生成的 `*.cuda_bf16.onnx` 变体（如 VoxCPM2 `locdit_estimator.cuda_bf16.onnx`/`locenc.cuda_bf16.onnx` 与 Breeze `text_encoder_trunk.cuda_bf16.onnx`）。 |

### `TTSEngine` 公开属性与方法一览

- **只读与状态属性**：
  - `engine.model`（注册模型名）、`engine.model_dir`（本地模型目录 `Path`）、`engine.sample_rate`（输出采样率，Hz）。
  - `engine.family`、`engine.runtime`、`engine.runtime_info`（含 `compat_fingerprint` 与元数据字典）、`engine.voices`（`VoiceStore` 实例）。
  - `engine.actual_backends`：O(1) 返回初始化阶段构造的静态 `BackendStatus` 公开字典（包含 `llama`、`onnx` 与进程内全部 `onnx_sessions`），无对象图反射。
  - `engine.last_telemetry`：保存最近一次 `stream()` 调用的 `StreamTelemetry` 实例（字段：`prefill_ms`、`first_chunk_ms`、`total_ms`、`audio_seconds`、`rtf`、`frames_generated`、`chunks_emitted`、`ar_ms`、`vocoder_ms`、`prefix_cache_hit`、`active_adapters`，支持 `.to_dict()` 导出）。
- **核心方法**：
  - `create_voice(voice_id, *, audio_path=None, audio_data=None, sample_rate=None, prompt_text=None, persist=True, overwrite=False) -> VoiceProfile`
  - `register_voice(bundle_dir, *, voice_id=None, verify_sha256=True, copy_to_store=False, overwrite=False, preload_adapters=False) -> VoiceProfile`
  - `preload_voice(voice) -> None` / `evict_voice_adapters(voice_id) -> None`
  - `list_voices() -> list[str]` / `get_voice(voice_id, *, include_references=True) -> VoiceProfile | None` / `delete_voices(voice_ids) -> list[str]`
  - `stream(text, *, voice=None, adapters=None, prompt_audio_path=None, prompt_audio_data=None, prompt_audio_sample_rate=None, prompt_text=None, track_performance=False, max_length=None, min_length=None, remove_meaningless_chars=True, **model_kwargs) -> Iterator[np.ndarray]`
  - `shutdown() -> None`（幂等释放；支持 `with TTSEngine(...) as engine:` 上下文管理）。

## 模型与本地目录

模型目录（ModelBundle）包含 `manifest.json`、许可文件及 `ckpt/` 下的权重、分词器与图文件。ModelBundle v2 支持资产角色标记（`runtime_required`、`runtime_optional`、`optional_cuda`、`offline_only`、`audit`、`license`）与快速校验票据，启动校验自动跳过非运行期大文件。

按模型名初始化时，SDK 查找默认模型根目录 `<STREAMVOX_HOME>/ckpts/<model>`；若缺少本地清单，则自动从 ModelScope 下载并校验后原子发布。已有完整本地目录时，可直接传路径：

```python
with TTSEngine(model="./ckpts/qwen3-tts-clone-0.6b-gguf", device="auto", fast_verify=True) as engine:
    ...
```

默认数据根目录在 Windows 为 `%APPDATA%/StreamVox`，Linux 为 `~/.streamvox`，启动前设置环境变量 `STREAMVOX_HOME` 可统一重定向。模型位于 `ckpts/`，持久化音色仓库位于 `voices/`。

五个模型家族的详细能力、模式与参数请分别参阅模型指南：

- [Qwen3-TTS](models/qwen3-tts-clone.md)（`qwen3-tts-clone-0.6b-gguf`、`qwen3-tts-clone-1.7b-gguf`）
- [S2-Pro](models/s2-pro.md)（`s2-pro-4b-gguf`）
- [VoxCPM2](models/voxcpm2.md)（`voxcpm2-gguf`）
- [MOSS-TTS-Nano](models/moss-tts-nano.md)（`moss-tts-nano-onnx`）
- [Breeze TTS 2](models/breeze-tts-2.md)（`breeze-tts-2-gguf`）

## 自定义音色与 LoRA 热切换（VoiceBundle v2）

StreamVox 将自定义音色统一建模为 `VoiceProfile` 与标准化落盘格式 **VoiceBundle v2**，在同一常驻底座模型上支持四个层级的音色定制：

| 层级 | `kind` / 形态 | 适用场景与特点 |
| --- | --- | --- |
| **L1 Prompt** | `kind="prompt"` | 从参考录音通过 `create_voice()` 提取编码与声码器热态特征（`prompt/features.safetensors`）；冷参考 WAV 独立存放于 `references/`，流式热路径零 WAV 磁盘 I/O。 |
| **L2 动态热切 LoRA** | `kind="lora"` | 仅携带一个或多个阶段适配器（`gguf_lora`、`onnx_adapter`、`onnx_fixed_slot`、`soft_embedding`），无需参考录音即可合成；底座常驻零重载，支持毫秒级热切与多 LoRA 叠加。 |
| **L2+L1 Hybrid** | `kind="hybrid"` | 同时携带 LoRA 适配器与参考 Prompt 特征，兼顾微调音色一致性与参考音频引导。 |
| **L3 离线融合** | 独立 ModelBundle | 将微调权重离线合并至底座权重后，使用 `streamvox-model-manifest --derived-from <base>` 生成独立模型目录，直接作为 `TTSEngine(model=...)` 加载。 |

### L1 参考克隆创建与管理

`create_voice()` 支持文件路径（`audio_path`）或内存波形（`audio_data` + `sample_rate`），两者互斥：

```python
import numpy as np
import soundfile as sf

# 1. 从音频文件创建并持久化至 VoiceStore（persist=True）
voice = engine.create_voice(
    voice_id="saved_voice",
    audio_path="your-reference.wav",
    prompt_text="请填写参考录音中实际说出的内容。",
    persist=True,
    overwrite=True,
)

# 2. 从内存波形创建临时音色（persist=False）
ref_wav, ref_sr = sf.read("your-reference.wav", dtype="float32", always_2d=True)
mono_wav = ref_wav.mean(axis=1, dtype=np.float32)
temp_voice = engine.create_voice(
    voice_id="memory_voice",
    audio_data=mono_wav,
    sample_rate=ref_sr,
    prompt_text="请填写参考录音的实际转写。",
    persist=False,
)

# 3. 音色查询与清理
print(engine.list_voices())
detail = engine.get_voice("saved_voice", include_references=True)
if detail is not None:
    print(detail.voice_id, detail.kind, detail.sample_rate, len(detail.references))
deleted = engine.delete_voices("saved_voice")
```

`stream()` 也允许临时通过 `prompt_audio_path` 或 `prompt_audio_data` + `prompt_audio_sample_rate` + `prompt_text` 即时构造音色，但编码耗时会计入当次请求首包等待；若已传入有效 `voice` 对象或命中仓库中的 `voice` ID，则直接复用已有资产。

### L2 / Hybrid LoRA 注册、预热与多 LoRA 叠加

```python
from streamvox import AdapterMount

# 注册外部 VoiceBundle v2 目录（copy_to_store=False 仅记录原位索引，避免复制大文件）
speaker_voice = engine.register_voice(
    "./voices/alice_lora",
    voice_id="alice",
    verify_sha256=True,
    copy_to_store=False,
    preload_adapters=True,  # 提前载入适配器句柄池，消除首次热切抖动
)

# 可在任意请求中通过 adapters 叠加额外 LoRA（例如叠加风格 LoRA，并指定缩放系数与目标阶段）
chunks = list(engine.stream(
    text="今天我们测试音色与风格双 LoRA 动态叠加。",
    voice="alice",
    adapters=[
        AdapterMount(voice_id="./voices/story_style_lora", scale=0.65, stages=("talker",)),
    ],
    language="chinese",
))

# 释放不再常用的音色适配器显存/句柄，但不删除磁盘音色包
engine.evict_voice_adapters("alice")
```

各模型家族允许挂载的逻辑阶段（`stage` / `stage_id`）如下，引擎会在注册与流式启动前严格校验：

| 模型家族 | 允许的 `stage_id` | 支持的适配器格式 |
| --- | --- | --- |
| Qwen3-TTS (`0.6B` / `1.7B`) | `talker`, `predictor` | `gguf_lora`, `soft_embedding` |
| S2-Pro (`4B`) | `slow`, `fast` | `gguf_lora` |
| Breeze TTS 2 | `backbone`, `depth` | `gguf_lora`, `soft_embedding`（可配 `[S0..S9]` 槽位与 CFG 共存） |
| VoxCPM2 | `base_lm`, `residual_lm`, `locdit` | `gguf_lora`（双 LM）；`onnx_adapter` / `onnx_fixed_slot`（`locdit`） |
| MOSS-TTS-Nano（GGUF 主路径） | `global_lm`, `local_lm` | `gguf_lora` |

### `VoiceBundle v2` 目录规范与 `voice_manifest.json`

标准音色包目录采用热/冷物理分离布局：

```text
my_voice_bundle/
  voice_manifest.json          # 清单与底座兼容性指纹（schema_version: 2）
  adapters/                    # L2/Hybrid LoRA 权重文件（可选）
    talker_lora.gguf
  prompt/                      # L1/Hybrid 热推理资产（可选，零拷贝 safetensors）
    features.safetensors
    prompt_meta.json
  references/                  # 冷参考音频无损归档（仅 include_references=True 时读取）
    ref_0.wav
    references.json
```

`voice_manifest.json` 核心字段示例：

```json
{
  "schema_version": 2,
  "voice_id": "alice",
  "kind": "lora",
  "base_model": "qwen3-tts-clone-0.6b-gguf",
  "base_compat_fingerprint": "<从 engine.runtime_info.compat_fingerprint 获取的 64 位 SHA256>",
  "sample_rate": 24000,
  "default_scale": 1.0,
  "trigger_slot": null,
  "adapters": [
    {
      "adapter_id": "alice:talker",
      "stage": "talker",
      "format": "gguf_lora",
      "path": "adapters/talker_lora.gguf",
      "default_scale": 1.0,
      "sha256": "<64 位文件 SHA256>"
    }
  ],
  "prompt": null,
  "references": [],
  "metadata": {}
}
```

### `streamvox-voice` 打包与校验 CLI

安装包注册了命令行入口 `streamvox-voice`（源码环境也可运行 `python -m streamvox.assets.voice_bundle`）：

```powershell
# 打包 L2 LoRA 音色包（--adapter 格式为 stage:format:path[@scale]，可重复多次）
streamvox-voice pack `
  --output ./voices/alice_lora `
  --voice-id alice `
  --base-model qwen3-tts-clone-0.6b-gguf `
  --sample-rate 24000 `
  --kind lora `
  --compat-fingerprint "<engine.runtime_info.compat_fingerprint>" `
  --adapter talker:gguf_lora:./lora/alice_talker.gguf@1.0 `
  --adapter predictor:gguf_lora:./lora/alice_predictor.gguf@0.8 `
  --overwrite

# 校验目录结构、底座兼容性指纹与全部 SHA256（可用 --no-sha256 仅做快速结构校验）
streamvox-voice verify ./voices/alice_lora --model qwen3-tts-clone-0.6b-gguf --compat-fingerprint "<compat_fp>"
```

Breeze 槽位微调音色包可额外传入 `--trigger-slot "[S1]"`；Hybrid 音色包可设置 `--kind hybrid` 并补充 `--features-file` 与 `--prompt-meta-json`。

### KV Cache `adapter_fingerprint` 防污染机制

LoRA 会直接改变注意力层 Q/K/V 线性投影；若切换音色或调节 `scale` 后继续沿用旧 KV 前缀，会产生严重音色串音。StreamVox 在数据结构层面通过 `PrefixCacheKey` 强制隔离：

- `compute_adapter_fingerprint()` 过滤掉四舍五入后缩放为 `0.0` 的挂载项，将其余有效适配器的 `(stage_id, sha256, scale:.4f)` 确定性排序并计算 SHA256；无有效适配器时固定为 `"base"`。
- `PrefixCacheKey` 由 `(model_id, stage_id, adapter_fingerprint, prompt_fingerprint, n_ctx, kv_dtype)` 共同构成。切换 LoRA 或变更 `scale` 时 `adapter_fingerprint` 自动变化，`PrefixKVCache` 会自动将旧前缀暂存至主机温态 LRU（或独立 VRAM 槽位）并为新组合重新预填充，回切原音色时再零重算恢复。

## 离线最大效果资产优化

`tools.convert_assets.cli` 是零额外第三方依赖的离线资产转换工具集（直接运行在 SDK 现有环境，`onnx-cuda-bf16 --verify` 需 CUDA 环境）。所有转换产物均保留原始底座权重不动，以**旁路可选变体**或独立打包目录形式保存，由 `discover_optional_variants()` 与各模型运行时自动探测启用。

### 1. `moss-to-gguf`：将 MOSS-TTS-Nano 转为 `starcoder2` GGUF

将本机 MOSS ONNX 模型转换为 llama.cpp `b8683` `starcoder2` 架构的 `global.gguf` + `local.gguf` + `moss_embeddings_and_heads.safetensors` + `moss_gguf_meta.json` 四件套：

```powershell
# F16（推荐用于 GPU 推理与高保真 CPU：输出至 ckpt/gguf 自动发现）
python -m tools.convert_assets.cli moss-to-gguf `
  --source "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx" `
  --output "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx/ckpt/gguf" `
  --precision f16 --verify

# Q8_0（推荐用于纯 CPU 最高吞吐：7.34× 实时，1,095 MiB 内存）
python -m tools.convert_assets.cli moss-to-gguf `
  --source "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx" `
  --output "%APPDATA%/StreamVox/ckpts/moss-tts-nano-gguf-q8" `
  --precision q8_0 --verify
```

- **自动发现**：只要四件套位于 `<model_dir>/ckpt/gguf/`（或 `ckpt/MOSS-TTS-Nano-100M-GGUF` 等候选路径），`TTSEngine(model="moss-tts-nano-onnx")` 无需任何额外参数即可自动切入 GGUF 主路径；输出到独立目录时可通过 `MossTTSNanoFamily(gguf_dir=...)` 显式指定。
- **实测收益**：CUDA F16 将显存由 5,066 MiB 降至 1,334 MiB（-73.7%）、首包降至 17.6 ms、速度达 10.01× 实时；CPU Q8_0 达 7.34× 实时。

### 2. `onnx-cuda-bf16`：生成 CUDA 专属 BF16 ONNX 变体

针对 ORT 1.21.1 CUDA 白名单执行 RMSNorm 融合并 BF16 化 MatMul，写出同目录 `*.cuda_bf16.onnx`（大模型自动配 `.data` 外部权重），转换时在 CUDA EP 上自动与原 FP32 图对拍（默认门禁余弦相似度 >= 0.999）：

```powershell
# VoxCPM2：转换 LocDiT 与 LocEnc（AudioVAE 保持原 FP16）
python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locdit_estimator.onnx" `
  --output "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locdit_estimator.cuda_bf16.onnx" --verify

python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locenc.onnx" `
  --output "%APPDATA%/StreamVox/ckpts/voxcpm2-gguf/ckpt/locenc.cuda_bf16.onnx" --verify

# Breeze TTS 2：仅转换文本编码主干（decoder_step.onnx 与 audio_encoder.onnx 保持 FP32）
python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/text_encoder_trunk.onnx" `
  --output "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/text_encoder_trunk.cuda_bf16.onnx" --verify
```

- **自动发现与门禁**：运行时仅在 `onnx_provider="cuda"` 且初始化设置 `precision=PrecisionPolicy.NATIVE_BF16` 时自动加载 `*.cuda_bf16.onnx`；在 `LOSSLESS`、`STRICT_FP32` 或 CPU / DirectML 环境下继续使用原始 FP32 ONNX。

### 3. `split-gguf-heads`：原始块字节零损拆头 / 子集裁剪

消除大词表联合输出头在每步解码时的无效矩阵乘与 D2H 拷贝，默认 `--external-dtype raw` 保留原始 GGML 块字节零损：

```powershell
# S2-Pro Slow：155,776 -> 4,097 音频子集头（比特等价，强烈推荐）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "%APPDATA%/StreamVox/ckpts/s2-pro-4b-gguf/ckpt/slow_hf_q8_0.gguf" `
  --output-dir "%APPDATA%/StreamVox/ckpts/s2-pro-4b-gguf/ckpt" `
  --target s2_pro_slow --verify

# Breeze Depth：32,816 -> vocab=1 + 15×2,051 外置头（推荐配合 pack-breeze）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/depth.gguf" `
  --output-dir "./ckpts/breeze-tts-2-gguf-q8-max/ckpt" `
  --target breeze_depth --verify

# Qwen3 Predictor：30,720 -> vocab=1 + 15×2,048 外置头（适用 CPU / DirectML / 低带宽设备）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "%APPDATA%/StreamVox/ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B/qwen3_tts_predictor.q8_0.gguf" `
  --output-dir "%APPDATA%/StreamVox/ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B" `
  --target qwen3_predictor --verify
```

- **自动发现**：同目录下存在 `*_subset_head.gguf`（S2-Pro）或 `*_split_heads.gguf` + `*_split_heads.safetensors`（Breeze / Qwen3）时，运行时自动启用。
- **各模型适用建议**：
  - **S2-Pro**：全平台强烈推荐（实测 `max_abs_diff=0.0`，RTX 4090 显存 -612 MiB，TTFB -5.2%，RTF -3.3%）。
  - **Breeze**：推荐搭配 `pack-breeze` 与文本 `cuda_bf16` 使用，cuBLAS 托管 15 组外置头，CFG=4 吞吐与显存双受益。
  - **Qwen3**：RTX 4090 单路 CUDA（高带宽 batch=1）保留原版 `slice_2048` 留在 llama.cpp CUDA Graph 内更快且显存更低；仅建议在 CPU、DirectML 或低显存带宽设备上启用 `split_heads`。

### 4. `pack-breeze`：Breeze 290 个零散权重合并打包为 ModelBundle v2

将 Breeze 默认目录中 290 个零散外部文本权重合并为 `ckpt/text_embed_tokens.safetensors` 与 `ckpt/text_encoder_trunk.data` 2 个连续文件（默认 64 字节对齐），跳过非运行期大文件，总文件数由 316 骤降至 23，并生成 ModelBundle v2 `manifest.json`：

```powershell
python -m tools.convert_assets.cli pack-breeze `
  --source "%APPDATA%/StreamVox/ckpts/breeze-tts-2-gguf" `
  --output "./ckpts/breeze-tts-2-gguf-q8-max" `
  --verify
```

配合 `TTSEngine(model="./ckpts/breeze-tts-2-gguf-q8-max", fast_verify=True, ...)`，完整初始化耗时可从 11.60 s 压缩至 4.40 s。如需保留非运行期验证/离线资产并标为 `offline_only`，可追加 `--include-offline-assets`。

## 流式输出与保存

`engine.stream()` 返回惰性迭代器，仅在开始消费时才启动底层推理会话。每个返回块为单声道 `float32` NumPy 数组，采样率从 `engine.sample_rate` 读取。长音频建议边迭代边写盘，提前终止时务必关闭生成器释放请求锁：

```python
from contextlib import closing
import soundfile as sf

with closing(engine.stream(text="这是一段逐块保存的示例。", voice=voice, track_performance=True)) as stream:
    with sf.SoundFile(
        "long-result.wav",
        mode="w",
        samplerate=engine.sample_rate,
        channels=1,
        subtype="PCM_16",
    ) as output:
        for chunk in stream:
            output.write(chunk.reshape(-1))

# 无论是否开启 track_performance，流结束后均可读取结构化埋点
print(engine.last_telemetry.to_dict())
```

设置 `track_performance=True` 会在流结束时额外输出一条结构化遥测日志；如需网络传输原始波形，可发送 `chunk.tobytes()` 并在协议头附带 `engine.sample_rate`、`float32` 与小端序信息。

## 设备与实际后端

`device` 指定默认位置与显卡索引，`llama_backend` 与 `onnx_provider` 分别覆盖 GGUF 生成层与 ONNX 计算图层的执行后端：

| `device` | 默认设备请求 |
| --- | --- |
| `auto` | 按已打包/已安装后端自动优先选择可用 GPU，无 GPU 时使用 CPU。 |
| `cpu` | 请求 CPU。 |
| `gpu` | 请求默认显卡，等价于 `gpu:0`。 |
| `gpu:<index>` | 请求指定编号显卡，例如 `gpu:1`。 |

例如在已安装 `[directml,llama-cuda]` 的 Windows NVIDIA 环境中组合使用 CUDA 生成与 DirectML ONNX：

```python
from streamvox import TTSEngine

with TTSEngine(
    model="voxcpm2-gguf",
    device="gpu:0",
    llama_backend="cuda",
    onnx_provider="directml",
) as engine:
    print(engine.actual_backends)
```

`engine.actual_backends` 返回包含 `llama`、`onnx` 及进程内全部 `onnx_sessions` 的字典。显式请求的后端不可用或初始化/首块校验检测到静默回退时，引擎会安全关闭底层运行时并抛出 `RuntimeError`。注意某些辅助预处理会话按模型设计固定留在 CPU（如 Qwen3 的参考编码器、MOSS 自动模式下 Windows DirectML 的 Codec Decode Step）。多卡环境下 Vulkan 与 CUDA 的设备枚举顺序可能不同，请以初始化日志为准。

## 模型参数

`engine.stream(..., **model_kwargs)` 会经由各模型家族的 `normalize_synthesize_kwargs()` 严格校验类型与数值边界后进入推理：

| 模型 | 常用私有参数与说明 |
| --- | --- |
| Qwen3-TTS | `language`（默认 `"auto"`，当前回退中文）、`icl`（默认 `False`）、`first_chunk_frames`（默认 12，可设 6 压低首包）、`stream`、以及 Talker/Predictor 采样覆盖参数（`temperature`、`top_p`、`top_k`、`min_p`、`repeat_penalty`、`seed`、`sub_*`、`max_new_tokens`）。 |
| S2-Pro | `temperature`、`top_p`、`top_k`、`seed`、`ras_win_size`、`ras_tau_r`；通过 `<|speaker:i|>` 与 `[emotion]` 内联控制说话人与表现。 |
| VoxCPM2 | `mode`（`text`/`ref`/`continuation`/`ref_continuation` 或 `0..3`）、`control_text`（`text`/`ref` 有效）、`seed`、`inference_timesteps`（默认 10）、`cfg_value`（默认 2.0）。 |
| MOSS-TTS-Nano | `mode`（`voice_clone`/`continuation` 或 `0`/`1`）、`seed`、`do_sample`、`max_new_frames`、`first_chunk_frames`、`steady_chunk_frames`。 |
| Breeze TTS 2 | `instruction`、`cfg_scale`、`speaker_slot`（`[S0]..[S9]`）、两级采样参数（`temperature`/`top_k`/`top_p` 与 `depth_*`、`repetition_penalty`、`do_sample`）、`seed`、`max_new_tokens`、`chunk_frames`（默认 2=160ms）、`first_chunk_frames`（可设 1=80ms 压低首包）。 |

通用参数 `max_length`、`min_length`、`remove_meaningless_chars` 用于 Qwen3、S2-Pro、VoxCPM2 与 MOSS 的长文本分段与字符清理；Breeze 保留原始文本与事件标记，其生成长度上限由 `max_new_tokens` 控制。详见各模型指南与 [Breeze 采样与流式边界](models/breeze-tts-2.md#采样与流式边界)。

### 多参考音频（S2-Pro）

S2-Pro 支持传入多条参考音频列表与等长转写列表，并用 `<|speaker:i|>` 在目标正文中切换角色：

```python
voice = engine.create_voice(
    voice_id="two_speakers",
    audio_path=["your-speaker-a.wav", "your-speaker-b.wav"],
    prompt_text=[
        "<|speaker:0|>第一位说话人的实际转写。",
        "<|speaker:1|>第二位说话人的实际转写。",
    ],
    persist=False,
)
chunks = list(engine.stream(
    text="<|speaker:0|>你好。<|speaker:1|>很高兴见到你。",
    voice=voice,
))
```

Qwen3、VoxCPM2、MOSS 与 Breeze 每次 `create_voice()` 接收单条参考音频。S2-Pro 权重使用条款见 [S2-Pro 许可](model-licenses.md#s2-pro)。

## 模型下载与固定版本

需要脱离引擎单独下载或固定模型版本时，可直接调用 `streamvox.assets.download.download_model`：

```python
from streamvox.assets.download import download_model

# 1. 下载默认 ModelScope 仓库最新快照
result = download_model(model="qwen3-tts-clone-0.6b-gguf", target="./ckpts")
print(result.target_dir)

# 2. 同时固定 40 位提交哈希与 64 位原始清单 SHA256（两者必须成对提供）
pinned = download_model(
    model="breeze-tts-2-gguf",
    target="./ckpts",
    revision="58e63c94b99a2f6f2883aa02ebc0c3e54f7a278a",
    expected_manifest_sha256="910d5a4e80d5fd7cf51986822c83c7f8bfc1c38ce88826bbce2457f0a7c2312e",
)
print(pinned.target_dir)
```

下载完成后将 `str(pinned.target_dir)` 传给 `TTSEngine(model=...)` 即可使用该固定版本。API 还支持 `progress_callback`、`cancel_event` 与 `cache_dir`；固定版本下载会同步下载并校验该提交中的法律与归属文件。[下载实现](../streamvox/assets/download.py) · [再分发许可](model-licenses.md#下载与再分发)

## 故障排查

排查前请先记录模型名、SDK 版本、`engine.actual_backends` 与 `engine.runtime_info.metadata`。

| 阶段或现象 | 检查与处理 |
| --- | --- |
| 安装失败 | 核对 CPython 3.12、Windows x64 与 wheel 文件名；Linux 源码环境使用 `--no-install-project`。同一环境仅安装一种 ONNX Runtime（`cpu` / `directml` / `onnx-cuda`）。[安装说明](../README.md#安装) |
| 找不到 DLL 或共享库 | Windows 源码环境执行 `python -m streamvox.native_assets --project-root .`；Linux 下载同版 `b8683` `.so` 并在启动前设置 `LD_LIBRARY_PATH`。[原生库说明](development.md#windows-原生运行库) |
| 模型目录无效或摘要不符 | 检查 `manifest.json` 内的模型名与 `ckpt/` 资产完整性；更换资产后删除旧 `.streamvox_verified.json` 或关闭 `fast_verify` 触发重校验。 |
| 音色不存在或指纹不匹配 | 跨实例调用的音色需以 `persist=True` 保存或通过 `register_voice()` 注册；L2/Hybrid 音色包的 `base_compat_fingerprint` 必须与当前底座 `engine.runtime_info.compat_fingerprint` 一致。 |
| 显式后端报错回退 | 核对依赖组、显卡驱动、原生库以及 `llama_backend`/`onnx_provider` 传参；TensorRT 需本机可加载 `nvinfer_10` 运行库。 |
| 并发重入报错 | 单引擎实例内的流式流水线不支持并发重入；提前停止消费时请先调用 `stream.close()` 再发起下一次请求或关闭引擎。 |
| 吞字、异常音或音色漂移 | 核对参考转写与录音是否一致、检查模型模式与采样参数，先用短句和固定 `seed` 复现定位。 |

性能与验收记录均按模型版本、资产精度与后端独立解释：[Phase 1 实测记录](performance-phase1.json) · [SDK 2.0.0 性能记录](performance-2.0.0.json) · [Breeze 验收记录](models/breeze-tts-2-validation.json)
