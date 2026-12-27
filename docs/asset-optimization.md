# 离线权重优化指南（进阶）

[返回 README](../README.md) · [使用指南](usage.md) · [构建与测试](development.md)

## 什么时候需要转换

先试已发布的权重。MOSS 通用包带 F16 GGUF，VoxCPM2 通用包带可选的 CUDA BF16 图，Breeze 的 CUDA 优化包可[按固定提交下载](usage.md#模型下载与固定版本)。下面的转换只适用于通用包。Apple Silicon 使用预转换的原生权重，做 Breeze 对话可以直接[选实时版](models/breeze-tts-2.md#apple-silicon)。

| 目标 | 方案 | 需要注意 |
| --- | --- | --- |
| 减少 CPU 内存、提高 MOSS 吞吐 | 转为 `Q8_0` | 热首包中位数比 F16 多 0.8 ms |
| 减少 S2-Pro 显存 | 提取音频子集头 | 默认上下文实测仍接近 9 GiB 显存增量 |
| 对比 Qwen 的预测器开销 | 拆分输出头 | 12 帧热首包中位数在 0.6B 上下降，在 1.7B 上上升 |
| 复用本地 Breeze 或 VoxCPM2 目录 | 合并权重或转换 BF16 图 | CUDA 图需要在目标后端验证 |

速度与资源数字来自 [Windows 11 上的 3.2.0 正式包实测](windows-results.md)。每项配置合并两轮共 40 次热请求，显存增量和工作集取两轮峰值。Apple 原生包使用独立的权重。[Mac 和 Windows 的测试条件](../README.md#实测速度与资源占用)

### 准备源码和目录

在 [Windows 源码环境](development.md#windows-开发环境)的仓库根目录执行，确保已激活虚拟环境。下面的 PowerShell 示例共用 `$ckpts`，请先运行此段。`tools` 不随 wheel 安装。

```powershell
$homeDir = if ($env:STREAMVOX_HOME) { $env:STREAMVOX_HOME } else { Join-Path $env:APPDATA "StreamVox" }
$ckpts = Join-Path $homeDir "ckpts"
python -m tools.convert_assets.cli --help
```

`--verify` 会验证转换结果。部分命令在模型目录旁写入新文件，重跑前请检查输出路径，避免覆盖已有的转换结果。

## 1. MOSS-TTS-Nano：纯 CPU 转 `Q8_0`

在 i7-13700KF 上，F16 转为 Q8_0 后，工作集峰值从 1.24 GiB 降至 1.15 GiB，总 RTF 从 0.171 降至 0.140，热首包中位数从 36.5 ms 变为 37.3 ms。[MOSS 的 CPU 和 CUDA 对照](models/moss-tts-nano.md#5-实测速度与资源占用)

```powershell
python -m tools.convert_assets.cli moss-to-gguf `
  --source "$ckpts/moss-tts-nano-onnx" `
  --output "$ckpts/moss-tts-nano-gguf-q8" `
  --precision q8_0 --verify
```

转换完成后通过 `MossTTSNanoFamily(gguf_dir=...)` 指定该目录加载：

```python
from streamvox import TTSEngine
from streamvox.paths import get_default_model_root
from streamvox.families.moss_tts_nano import MossTTSNanoFamily
from streamvox.families.registry import FamilyRegistry

registry = FamilyRegistry()
registry.register(MossTTSNanoFamily(gguf_dir=get_default_model_root() / "moss-tts-nano-gguf-q8"))

with TTSEngine(model="moss-tts-nano-onnx", device="cpu", registry=registry) as engine:
    ...
```

> 如需自行从纯 ONNX 源目录重建 F16 版本，把 `--precision` 改为 `f16` 并输出到 `<model_dir>/ckpt/gguf/`，引擎会自动发现，无需额外注册。

---

## 2. S2-Pro：无损裁剪 4,097 行音频子集头（推荐）

S2-Pro 的 Slow 词表有 155,776 行，其中音频生成使用 4,097 个语义与结束 token。按 GGML 块字节提取子集头后，验证样本的最大绝对差为 0。实测显存增量由 约 9,812 降至 9,208 MiB，节省 604 MiB。详见 [S2-Pro 的上下文与显存](models/s2-pro.md#5-实测速度与显存优化建议)。

```powershell
python -m tools.convert_assets.cli split-gguf-heads `
  --input "$ckpts/s2-pro-4b-gguf/ckpt/slow_hf_q8_0.gguf" `
  --output-dir "$ckpts/s2-pro-4b-gguf/ckpt" `
  --target s2_pro_slow --verify
```

同目录会新增 `slow_hf_q8_0_subset_head.gguf`、`slow_hf_q8_0_subset_head_map.json` 和 `slow_hf_q8_0_subset_head_token_embd.safetensors`。通用后端会自动发现它们。要回退，先关闭引擎，再将本次新增的三个文件一起移出该目录。

---

## 3. Qwen3-TTS：低带宽设备拆头（按硬件按需选用）

将 15 组输出头拆开可减小预测器 GGUF 主文件，但还会写入外置权重。RTX 4090 上使用 12 帧首包，拆头后 0.6B 的热首包中位数从 195.4 ms 降至 179.0 ms，1.7B 从 177.9 ms 升至 197.1 ms。两款的 P95 和显存增量都比默认包高。若在其他设备上尝试，请保持参考音、首包帧数和精度一致，比较初始化、热首包和总 RTF。见 [Qwen3-TTS 实测](models/qwen3-tts-clone.md#5-实测速度与规格选型)。

```powershell
# 0.6B（1.7B 将路径中的 0.6b / clone_0.6B 改为 1.7b / clone_1.7B）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "$ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B/qwen3_tts_predictor.q8_0.gguf" `
  --output-dir "$ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B" `
  --target qwen3_predictor --verify
```

如需恢复默认，关闭引擎，将此次生成的 `*_split_heads.gguf`、`*_split_heads.safetensors` 和 `*_split_heads.json` 一起移出模型目录。

---

## 4. Breeze TTS 2：本地生成 `v2-q8-max` 优化目录

已有 Breeze 默认目录时，可在本地合并 290 个文本权重文件、拆出深度解码头并生成 CUDA BF16 文本主干。

```powershell
# 1. 打包 290 个零散文本权重并生成新目录
python -m tools.convert_assets.cli pack-breeze `
  --source "$ckpts/breeze-tts-2-gguf" `
  --output "./ckpts/breeze-tts-2-gguf-q8-max" --verify

# 2. 对深度解码器执行原始块字节拆头
python -m tools.convert_assets.cli split-gguf-heads `
  --input "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/depth.gguf" `
  --output-dir "./ckpts/breeze-tts-2-gguf-q8-max/ckpt" `
  --target breeze_depth --verify

# 3. 为文本主干生成 CUDA BF16 变体（需在 CUDA 环境验证；声码器与音频编码器保持 FP32）
python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/text_encoder_trunk.onnx" `
  --output "./ckpts/breeze-tts-2-gguf-q8-max/ckpt/text_encoder_trunk.cuda_bf16.onnx" --verify
```

完成后可用 `TTSEngine(model="./ckpts/breeze-tts-2-gguf-q8-max", precision="native_bf16")` 加载。3.2.0 正式包使用 `v2-q8-max` 和默认分包，两轮全量校验下初始化分别用时 6.95 s 和 6.26 s。显存增量从通用 Q8 的 6.31 GiB 降至 5.05 GiB。[两次初始化与首包](models/breeze-tts-2.md#5-windows-q8-基准)

---

## 5. VoxCPM2：自建目录生成 CUDA BF16 变体

ModelScope 默认包已自带以下两个文件。若你使用的是自行导出的纯 FP32 目录，可在 CUDA 环境中手动生成（`AudioVAE` 保持原 FP16 不转换）：

```powershell
python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "./my-voxcpm2/ckpt/locdit_estimator.onnx" `
  --output "./my-voxcpm2/ckpt/locdit_estimator.cuda_bf16.onnx" --verify

python -m tools.convert_assets.cli onnx-cuda-bf16 `
  --input "./my-voxcpm2/ckpt/locenc.onnx" `
  --output "./my-voxcpm2/ckpt/locenc.cuda_bf16.onnx" --verify
```

---

## 验证门禁参考

下表保留[早期离线转换验证记录](performance-phase1.json)中的数值校验结果。跨平台基准见 [3.2.0 Windows 逐句数据](performance-windows-3.2.0.json)。

| 子命令 | `--verify` 校验内容 | 实测结果 |
| --- | --- | --- |
| `moss-to-gguf` | ONNX 与 GGUF 全局隐状态余弦相似度（F16 `>= 0.9999`，Q8_0 `>= 0.999`） | F16 `0.99999996` / Q8_0 `0.999975` |
| `onnx-cuda-bf16` | CUDA 下 FP32 与 BF16 图输出余弦相似度 `>= 0.999` 且无 NaN/Inf | LocDiT `0.999980` / LocEnc `0.999945` / Breeze 文本 `0.999901` |
| `split-gguf-heads` | 瘦身 GGUF + 外置头与原模型对拍，余弦相似度 `>= 0.9999` | S2-Pro `1.000000`（`max_abs=0.0`）/ Qwen3 `>= 0.99993` / Breeze `0.999994` |
| `pack-breeze` | 全部 290 个分片张量逐一核对字节级 SHA256 等价性 | 290/290 字节完全一致 |
