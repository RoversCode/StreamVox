# Breeze TTS 2

[返回 README](../../README.md) · [使用文档](../usage.md) · [模型许可](../model-licenses.md) · [开发与验证](../development.md)

Breeze TTS 2 将中文或英文文本合成为 24 kHz 单声道语音，在 StreamVox 中的注册名为 `breeze-tts-2-gguf`。它支持四种组合使用方式：

- **无参考纯文本**：直接传入 `text`，由模型默认说话人槽位生成语音。
- **声音设计**：传入 `text`、`instruction` 与 `cfg_scale`，用自然语言控制音色、语气与语速。
- **参考音色克隆**：通过 `create_voice()` 提取单条参考音频与完整转录的 16 码本资产，再传给 `stream(voice=...)`，克隆时亦可叠加 `instruction` 与 `cfg_scale`。
- **热插拔 LoRA + `[S0]..[S9]` 槽位 + CFG 共存**：通过 `VoiceBundle v2` 挂载 `backbone` / `depth` GGUF LoRA 或轻量 `soft_embedding`，并可指定 `[S0]..[S9]` 触发槽位与条件引导协同工作。

输出为 24,000 Hz 单声道 `float32` PCM 波形。每帧对应 80 ms，默认 `chunk_frames=2`（每块 160 ms），可设 `first_chunk_frames=1`（首块 80 ms）进一步压缩首包延迟。[采样与流式边界](#采样与流式边界)

## 固定来源与许可

| 来源 | 固定版本 |
| --- | --- |
| [Breeze 源码](https://github.com/breezeblue-ai/breeze-tts/tree/daa6cb2efe5471f09369229f322d20bb956cb3c3) | `daa6cb2efe5471f09369229f322d20bb956cb3c3` |
| [BreezeBlue/breeze-tts-2 检查点](https://huggingface.co/BreezeBlue/breeze-tts-2/tree/3e28c5151381a722f1d8661b4118c298caa77aa4) | `3e28c5151381a722f1d8661b4118c298caa77aa4` |
| [llama.cpp b8683](https://github.com/ggml-org/llama.cpp/tree/d0a6dfeb28a09831d904fc4d910ddb740da82834) | `d0a6dfeb28a09831d904fc4d910ddb740da82834` |

源码采用 Apache-2.0。**检查点权重、衍生模型和自托管输出仅供研究及非商业用途**。GGUF 与 ONNX 转换不改变权重许可，再分发须保留完整模型许可及归属文件。

## 组件分工

| 组件 | 资产与后端 | 作用与五层架构优化 |
| --- | --- | --- |
| Qwen3 主干 | `backbone.gguf`，llama.cpp（默认 Q8_0） | 预测每帧首码本与结束符并输出隐藏态；`PrefixKVCache` 显存内 `seq_cp` 扇出共享 CFG 参考前缀。 |
| Llama 深度解码器 | `depth.gguf` 或拆头 `depth_split_heads.gguf` + `.safetensors` | 补齐帧内其余 15 个码本；启用 `breeze_depth` 拆头后经 cuBLAS FP32 `GpuLinearOps` 仅计算对应位置 2,051 头，消除 15/16 无效大头计算。 |
| T5Gemma2 文本编码器 | `text_encoder_trunk.onnx`（CUDA `NATIVE_BF16` 可选 `.cuda_bf16.onnx`）+ 零拷贝 memmap 查表，或回退 `text_encoder.onnx` | 零 ORT 查表壳直接 `np.memmap` 查表；`pack-breeze` 合并 290 个碎片权重为 2 个连续文件，支持 CPU 与 CUDA 双后端。 |
| 音频嵌入 & 深度条件投影 | `audio_embedding.onnx` / `depth_conditioner.onnx` 零拷贝抽取权重 | 直接由 `np.memmap` + `GpuLinearOps` 执行，免除两套常驻 CPU ORT 会话开销（异常布局自动回退 `OrtGraphRunner`）。 |
| 参考音频编码器 | `audio_encoder.onnx`（按需加载，FP32，支持 `auto`/`cpu`/`cuda`） | 将 24 kHz 参考波形编码为 16 码本帧；含 1D 卷积，保持 FP32 不做 BF16 转换。 |
| 流式声码器 | `decoder_step.onnx`（FP32，CUDA / CPU / DirectML） | 由 `UnifiedStreamingPipeline` 独立持久线程与第二条 CUDA Stream 驱动双图 Ping-Pong 异步解码；保持 FP32 不做 BF16 转换。 |

## 默认 Q8 模型与自动下载

默认 ModelScope 仓库 `ChengHee/Breeze-TTS-2-GGUF` 提供完整 Q8_0 GGUF + FP32 ONNX 资产包（315 个资产合计约 7.40 GB）。首次按 `model="breeze-tts-2-gguf"` 初始化时自动下载、逐文件核对 SHA256 并原子发布至 `%APPDATA%/StreamVox/ckpts`（Linux 为 `~/.streamvox/ckpts`，可通过 `STREAMVOX_HOME` 覆盖）。[ModelScope 模型](https://www.modelscope.cn/models/ChengHee/Breeze-TTS-2-GGUF) · [SDK 安装](../../README.md#安装)

Q8_0 会引入权重近似误差。该发布包采用有损任务验收：六条真实任务全部自然结束，Whisper-small 简体归一化字符编辑错误 Q8 为 8/198（BF16 基线 12/198），且取得两段女声与克隆音频的用户“声音正常”试听反馈；同时原严格单图数值门限仍记录超限，`strict_numerical_gates_passed=false`、`numerical_equivalence_claimed=false` 完整保存在 [验收记录](breeze-tts-2-validation.json) 与模型目录 `ckpt/q8-validation.json` 中，不宣称 Q8_0 数学等价。

## 离线最大效果资产优化

对下载好的 Breeze 目录依次执行以下 3 条 `tools.convert_assets.cli` 命令（零额外依赖、不改动原始源目录），可同时获得 **热初始化 11.60 s → 4.40 s、显存峰值 -1,292 MiB（-20.1%）、316 文件 → 23 文件** 的综合收益：

```powershell
# 1. 合并 290 个零散权重为 2 个连续文件并生成 ModelBundle v2 manifest.json
python -m tools.convert_assets.cli pack-breeze `
  --source "%APPDATA%/StreamVox/ckpts/breeze-tts-2-gguf" `
  --output "./ckpts/breeze-tts-2-gguf-q8-max" --verify

# 2. 对 Depth 深度解码器执行原始块字节零损拆头（15×2,051 外置头）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/depth.gguf" `
  --output-dir "./ckpts/breeze-tts-2-gguf-q8-max/ckpt" `
  --target breeze_depth --verify

# 3. 为文本主干生成 CUDA BF16 变体（需在 CUDA 环境中验证；声码器与音频编码器保持 FP32 不转换）
python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/text_encoder_trunk.onnx" `
  --output "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/text_encoder_trunk.cuda_bf16.onnx" --verify
```

加载 `./ckpts/breeze-tts-2-gguf-q8-max` 时，搭配 `precision=PrecisionPolicy.NATIVE_BF16` 与 `fast_verify=True` 即可自动发现全部优化变体。

## 准备运行与导出环境

SDK 运行环境无需 Torch（Windows CUDA 源码环境可执行 `uv sync --locked --managed-python --extra onnx-cuda --extra llama-cuda --group dev` 与 `uv run --no-sync python -m streamvox.native_assets --project-root .`）。[Windows 开发环境](../development.md#windows-开发环境) · [Linux 源码运行](../../README.md#linux-源码运行)

如需从上游官方检查点离线重建 FP32 / BF16 基准模型目录，需使用独立 CPython 3.12 导出环境：

```powershell
git clone https://github.com/breezeblue-ai/breeze-tts.git .artifacts/breeze-source
git -C .artifacts/breeze-source checkout daa6cb2efe5471f09369229f322d20bb956cb3c3

uv venv --managed-python --python 3.12 .artifacts/breeze-export
uv pip install --python .artifacts/breeze-export/Scripts/python.exe -r tools/breeze_reference/requirements.txt

.artifacts/breeze-export/Scripts/python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BreezeBlue/breeze-tts-2', revision='3e28c5151381a722f1d8661b4118c298caa77aa4', local_dir='.artifacts/breeze-checkpoint')"

.artifacts/breeze-export/Scripts/python.exe -m tools.breeze_reference.export `
  --source-dir .artifacts/breeze-source `
  --checkpoint .artifacts/breeze-checkpoint `
  --output ckpts/breeze-tts-2-gguf `
  --precision float32 `
  --runtime-python .venv/Scripts/python.exe `
  --llama-backend cpu
```

需要保留 BF16 存储时改为 `--precision bfloat16`。旧版未拆分快速文本资产的目录可用 `python -m tools.breeze_reference.prepare_text_bundle --source <old> --output <new>` 派生。

## 使用

### 声音设计与 `PrecisionPolicy`

```python
import numpy as np
import soundfile as sf

from streamvox import PrecisionPolicy, TTSEngine

with TTSEngine(
    model="breeze-tts-2-gguf",  # 或本地优化目录 "./ckpts/breeze-tts-2-gguf-q8-max"
    device="gpu:0",
    llama_backend="cuda",
    onnx_provider="cuda",
    precision=PrecisionPolicy.NATIVE_BF16,
    fast_verify=True,
) as engine:
    chunks = list(engine.stream(
        text="[笑] 欢迎来到今晚的故事时间。",
        instruction="一位温柔、清晰的年轻女性，语气亲切。",
        cfg_scale=4.0,
        seed=42,
        first_chunk_frames=1,  # 首块 80 ms；稳态默认 2 帧 = 160 ms
    ))
    if chunks:
        sf.write("output.wav", np.concatenate(chunks), engine.sample_rate)
    print(engine.runtime_info.metadata)
```

`PrecisionPolicy` 对 Breeze 底层守卫的精确控制：

| 精度档位 | 主干 `n_ubatch` | KV 精度 | FlashAttention | CUDA BF16 文本主干 | 适用场景 |
| --- | ---: | --- | --- | --- | --- |
| `STRICT_FP32` | `2`（CUDA 避开 4–16 列内联 TF32 核） | `F32` | 关闭 | 关闭 | 严格逐元素 FP32 数值对拍 |
| `LOSSLESS`（默认） | Q8_0/BF16 用 `512`（FP32 包保持 `2`） | `F16`（FP32 包 `F32`） | 开启（FP32 包关闭） | 关闭 | 存量默认包高速无损推理 |
| `NATIVE_BF16` | `512` | `F16` | 开启 | CUDA 下自动启用 `.cuda_bf16.onnx` | 最大效果与最低显存部署 |

### 独立定制文本与参考编码器后端

如需将文本编码器或参考音频编码器定向放到 CPU（例如降低显存占用），通过 `BreezeTTS2GGUFFamily` 与 `FamilyRegistry` 注册覆盖：

```python
from streamvox import TTSEngine
from streamvox.families.breeze import BreezeTTS2GGUFFamily
from streamvox.families.registry import FamilyRegistry

registry = FamilyRegistry()
registry.register(
    BreezeTTS2GGUFFamily(text_encoder_backend="cpu", audio_encoder_backend="cpu")
)

with TTSEngine(
    model="breeze-tts-2-gguf",
    device="gpu:0",
    llama_backend="cuda",
    onnx_provider="cuda",
    registry=registry,
) as engine:
    print(engine.runtime_info.metadata["text_encoder_backend"])
```

### 参考音色克隆与前缀预热

Breeze 参考克隆要求单条参考音频与完整非空 `prompt_text`。`create_voice()` 会编码参考音频并自动调用 `runtime.prepare_reference()` 预热主干参考前缀；若从持久化仓库重新读取已保存音色，可在发起请求前手动调用 `engine.runtime.prepare_reference(voice)` 把前缀构建移出首包等待：

```python
voice = engine.create_voice(
    voice_id="breeze_voice",
    audio_path="reference.wav",
    prompt_text="这里必须是整段参考音频的准确转录。",
    persist=True,
    overwrite=True,
)
chunks = list(engine.stream(
    text="很高兴再次听到你的声音。",
    voice=voice,
    instruction="语速放慢，语气克制而认真。",
    cfg_scale=4.0,
))
```

### 热插拔 LoRA、`[S0]..[S9]` 槽位与 CFG 共存

- **支持挂载阶段**：`("backbone", "depth")`，支持 `gguf_lora` 与 `soft_embedding`（可作用于主干软前缀或冻结文本主干查表覆写）。
- **说话人槽位**：支持 `[S0]` 至 `[S9]` 共 10 个内置槽位。可通过 `VoiceBundle v2` 的 `trigger_slot` 绑定（`streamvox-voice pack --trigger-slot "[S1]"`），或在单次 `stream(..., speaker_slot="[S1]")` 中显式覆盖；省略时默认 `[S0]`。
- **与 CFG 安全共存**：当同时启用 LoRA、自定义 `[S0..S9]` 槽位与 `cfg_scale != 1.0` 时，运行时先持锁挂载 LoRA，再以 `(adapter_fingerprint, conditioning_fingerprint, speaker_slot)` 为隔离键在 `PrefixKVCache` 中缓存参考前缀，并通过显存内 `seq_cp` 将前缀扇出给正/负 CFG 分支，彻底杜绝跨音色串音。

## 采样与流式边界

| 参数 | 默认值与边界 |
| --- | --- |
| `instruction` | `""`。声音设计或表现指令；`cfg_scale != 1.0` 时必填。 |
| `cfg_scale` | `1.0`，有限非负数。无指令时必须为 `1.0`；有指令时 `0.0` 仅无条件分支、`1.0` 仅带指令分支、其余值并行双分支引导。 |
| `temperature` / `top_k` / `top_p` | `0.9` / `50` / `1.0`。主干首码本采样控制（`temperature > 0`，`top_k >= 0`，`top_p in (0, 1]`）。 |
| `depth_temperature` / `depth_top_k` / `depth_top_p` | `0.9` / `50` / `1.0`。深度解码器其余 15 码本独立采样控制。 |
| `repetition_penalty` | `1.1`（`> 0`），仅作用于首码本已生成历史。 |
| `do_sample` | `True`；为 `False` 时贪心选择（仍执行重复惩罚与保留符号屏蔽）。 |
| `seed` | `None` 或非负整数，为当次请求创建独立 NumPy 随机数流。 |
| `max_new_tokens` | `750`（`1..750`，对应最长 60 秒音频）。 |
| `chunk_frames` / `first_chunk_frames` | `2`（`1..25`）/ `None`（沿用 `chunk_frames`）。默认每块 2 帧 = 160 ms；设 `first_chunk_frames=1` 时首块 80 ms。 |
| `speaker_slot` | `None`（沿用 `voice.trigger_slot`，默认 `[S0]`），允许 `[S0]..[S9]`。 |
| `stream` | `True`；为 `False` 时合并为单块完整波形返回。 |

`n_ctx` 限制单分支上下文位置上限（允许 `1..40960`，默认 `40960`）。Breeze 原样保留 `[笑]`、`[叹气]`、`(laugh)` 等事件标记，通用 `max_length`/`min_length`/`remove_meaningless_chars` 不做切段或清洗。适配器拒绝未知合成参数。

## 验证与性能范围

可用随机小模型快速校验导出与声码器链路（加载器会拒绝将 Tiny 产物作为正式 TTS 模型运行）：

```powershell
.artifacts/breeze-export/Scripts/python.exe -m tools.breeze_reference.export --tiny --source-dir .artifacts/breeze-source --output .artifacts/breeze-tiny --runtime-python .venv/Scripts/python.exe --llama-backend cpu
.artifacts/breeze-export/Scripts/python.exe -m tools.breeze_reference.verify_codec --output .artifacts/breeze-codec-tiny
```

校验实现见 [tools/breeze_reference/numerics.py](../../tools/breeze_reference/numerics.py)。

### 当前 Q8 性能

下表对比 **Phase 1 最新实测**（2026-12-14，Windows 11，RTX 4090 24 GB，i7-13700KF，CUDA + `NATIVE_BF16`，固定 `seed=42, max_new_tokens=300`，数据见 [performance-phase1.json](../performance-phase1.json)）与 **2.1.1/2.1.2 历史 Q8 基线**（[breeze-tts-2-validation.json](breeze-tts-2-validation.json)）：

| 资产配置与模式 | 初始化 | 首包 (TTFB) | Prefill | RTF | 相对实时速度 | 显存增量 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 历史 2.1.1 Q8 基线 · 设计 CFG=4（2f） | 11.60 s | 156.3 ms | — | 0.380 | 2.63× | +6,130 MiB |
| 历史 2.1.1 Q8 基线 · 克隆 CFG=1（2f） | 11.60 s | 105.1 ms | — | 0.345 | 2.90× | +6,130 MiB |
| 存量 `q8-final` · 设计 CFG=4（2f / 1f） | 6.44 s | 78.2 ms / 47.9 ms | 21.7 ms | 0.362 / 0.369 | 2.76× / 2.71× | +6,426 MiB |
| 存量 `q8-final` · 克隆 CFG=1（2f / 1f） | 6.44 s | 69.5 ms / 41.7 ms | 18.1 ms | 0.326 / 0.328 | 3.07× / 3.05× | +6,426 MiB |
| **优化 `q8-max` · 设计 CFG=4（2f / 1f）** | **4.40 s**（热）/ 6.79 s（冷） | **76.8 ms** / **46.8 ms** | 21.5 ms | **0.357** / **0.355** | **2.80×** / **2.82×** | **+5,134 MiB** |
| **优化 `q8-max` · 克隆 CFG=1（2f / 1f）** | **4.40 s**（热）/ 6.79 s（冷） | **69.3 ms** / **42.4 ms** | 19.3 ms | **0.324** / **0.313** | **3.09×** / **3.19×** | **+5,134 MiB** |

注：表中 `q8-max` 设计 1f（46.8 ms / RTF 0.355）取自冷启动组实测（热启动组 1f 为 55.2 ms / RTF 0.359），克隆参考准备 `create_voice()` 耗时 0.484 s，进程工作集峰值约 3,677 MiB。相比 2.1.1 历史基线，`q8-max` 配合 `fast_verify=True` 将初始化压缩 62%，设计 2f 首包降 50.9%，克隆 2f 首包降 34.1%，显存相对同架构未打包 `q8-final` 下降 **1,292 MiB（-20.1%）**。

历史 BF16（2026-11-04 至 2026-11-06）接入与首包优化对照记录（CUDA 文本设计 206.5 ms / RTF 0.489、克隆 130.0 ms / RTF 0.436、显存 +7,834 MiB；CPU 文本设计 311.6 ms / 克隆 188.7 ms / 显存 +4,898 MiB）及五段试听重放摘要均完整归档于 [breeze-tts-2-validation.json](breeze-tts-2-validation.json)。

### 测量范围与复现

当前记录覆盖固定中文短句在 RTX 4090 + CUDA 下的表现；全 CPU、Vulkan、DirectML、Linux CUDA 及更长上下文需在目标环境单独测量。规格建议预留 12 GB 显存与 16 GB 内存（启用 `q8-max` + `NATIVE_BF16` 后短句实测显存增量约 5.01 GiB）。可通过基准工具复现：

```powershell
uv run --no-sync python tools/benchmark_streamvox_models.py --model ckpts/breeze-tts-2-gguf --model-key breeze-tts-2 --physical-gpu-index 0 --skip-make-prompt --stream-kwargs-json '{"instruction":"平静清晰的成年女性。","cfg_scale":4,"seed":42}'
```
