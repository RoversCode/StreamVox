# 离线权重优化指南（进阶）

[返回 README](../README.md) · [使用指南](usage.md) · [构建与测试](development.md)

大多数用户不需要手动转换权重：
- `moss-tts-nano-onnx` 默认 ModelScope 仓库已内置 `starcoder2` F16 GGUF，下载即享 10× 实时（CUDA）与 6× 实时（CPU）。
- `voxcpm2-gguf` 默认 ModelScope 仓库已内置 CUDA BF16 加速图，在 NVIDIA 显卡上开启 `PrecisionPolicy.NATIVE_BF16` 即自动生效。
- 在 Apple Silicon 上用 Breeze 做对话，选择 `TTSEngine(model="breeze-tts-2-gguf", variant="realtime")` 即可下载已校准的权重。SDK 会启用相应的 Metal 投影。参见[版本选择](models/breeze-tts-2.md#apple-silicon)和[量化与算子融合](models/breeze-tts-2-realtime.md#为什么同时做量化和算子融合)。
- Breeze 通用包的 CUDA 优化版本位于 ModelScope 的 `v2-q8-max` 分支，可通过[固定版本下载](usage.md#模型下载与固定版本)获取。下文的 `pack-breeze` 只处理通用包。

只有在下面这些进阶场景，你才需要用到仓库内置的零额外依赖工具 `tools.convert_assets.cli`：
1. **纯 CPU 部署 MOSS-TTS-Nano**，想进一步压小内存并冲击 7.3× 实时速度（`Q8_0`）；
2. **8 GB 显存显卡跑 S2-Pro**，想无损省出 612 MiB 显存并小幅提速；
3. **在 CPU / DirectML / 低带宽显卡上跑 Qwen3-TTS**，希望减少 Predictor 计算与加载时间；
4. **手里已有旧版 Breeze 本地目录**，想原地生成单文件打包 + BF16 文本主干目录。

所有转换命令默认不修改原权重文件，产物以旁路可选变体或新目录形式输出，并自带 `--verify` 数值验证门禁（未达标直接报错退出）。

---

## 1. MOSS-TTS-Nano：纯 CPU 转 `Q8_0`

将本地 MOSS 模型转换为更紧凑的 `Q8_0` GGUF（体积比原 ONNX 缩小 55%，纯 CPU i7-13700KF 实测 7.34× 实时，进程内存约 1.07 GiB）：

```powershell
python -m tools.convert_assets.cli moss-to-gguf `
  --source "%APPDATA%/StreamVox/ckpts/moss-tts-nano-onnx" `
  --output "%APPDATA%/StreamVox/ckpts/moss-tts-nano-gguf-q8" `
  --precision q8_0 --verify
```

转换完成后通过 `MossTTSNanoFamily(gguf_dir=...)` 指定该目录加载：

```python
from pathlib import Path
from streamvox import TTSEngine
from streamvox.families.moss_tts_nano import MossTTSNanoFamily
from streamvox.families.registry import FamilyRegistry

registry = FamilyRegistry()
registry.register(MossTTSNanoFamily(gguf_dir=Path("./ckpts/moss-tts-nano-gguf-q8")))

with TTSEngine(model="moss-tts-nano-onnx", device="cpu", registry=registry) as engine:
    ...
```

> 如需自行从纯 ONNX 源目录重建 F16 版本，把 `--precision` 改为 `f16` 并输出到 `<model_dir>/ckpt/gguf/`，引擎会自动发现，无需额外注册。

---

## 2. S2-Pro：无损裁剪 4,097 行音频子集头（推荐）

S2-Pro 原始 Slow 词表有 155,776 行，但音频生成阶段只会采样其中 4,097 个语义与结束 token。按 GGML 块字节原样切出子集头后，数值与原版**逐位等价**（`max_abs_diff = 0.0`），可立省 **612 MiB 显存**并小幅降低首包与 RTF（8 GB 显存显卡强烈推荐）：

```powershell
python -m tools.convert_assets.cli split-gguf-heads `
  --input "%APPDATA%/StreamVox/ckpts/s2-pro-4b-gguf/ckpt/slow_hf_q8_0.gguf" `
  --output-dir "%APPDATA%/StreamVox/ckpts/s2-pro-4b-gguf/ckpt" `
  --target s2_pro_slow --verify
```

产物 `slow_hf_q8_0_subset_head.gguf` 与映射文件写入同目录后，引擎会自动发现启用；删除这两个新增文件即可随时回退。

---

## 3. Qwen3-TTS：低带宽设备拆头（按硬件按需选用）

- **高端 NVIDIA CUDA 显卡（如 RTX 4090）**：**不需要转换**，保持默认包速度更快、显存更低。
- **纯 CPU、DirectML 或低显存带宽显卡**：拆出 15 组独立输出头可缩小 Predictor 体积 44.7%、加快模型初始化并减少每步无效矩阵乘：

```powershell
# 0.6B（1.7B 将路径中的 0.6b / clone_0.6B 改为 1.7b / clone_1.7B）
python -m tools.convert_assets.cli split-gguf-heads `
  --input "%APPDATA%/StreamVox/ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B/qwen3_tts_predictor.q8_0.gguf" `
  --output-dir "%APPDATA%/StreamVox/ckpts/qwen3-tts-clone-0.6b-gguf/ckpt/clone_0.6B" `
  --target qwen3_predictor --verify
```

产物落在同目录后自动生效，删掉新增的 `*_split_heads.*` 文件即可恢复默认。

---

## 4. Breeze TTS 2：本地生成 `v2-q8-max` 优化目录

如果你不想重新下载 ModelScope 的 `v2-q8-max` 分支，而是想直接基于本地已有的 Breeze 默认目录生成优化版，可依次执行以下三条命令（合并 290 个零散权重为 2 个连续文件、拆出深度解码头、为文本主干生成 CUDA BF16 变体）：

```powershell
# 1. 打包 290 个零散文本权重并生成新目录
python -m tools.convert_assets.cli pack-breeze `
  --source "%APPDATA%/StreamVox/ckpts/breeze-tts-2-gguf" `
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

完成后直接用 `TTSEngine(model="./ckpts/breeze-tts-2-gguf-q8-max", precision=PrecisionPolicy.NATIVE_BF16, fast_verify=True)` 加载，热启动初始化可从 11.6 s 降至 4.4 s，显存峰值减少约 1.26 GiB。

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

全部转换命令的实测验证指标与完整基准数据归档于 [performance-phase1.json](performance-phase1.json)，对应自动化门禁如下：

| 子命令 | `--verify` 校验内容 | 实测结果 |
| --- | --- | --- |
| `moss-to-gguf` | ONNX 与 GGUF 全局隐状态余弦相似度（F16 `>= 0.9999`，Q8_0 `>= 0.999`） | F16 `0.99999996` / Q8_0 `0.999975` |
| `onnx-cuda-bf16` | CUDA 下 FP32 与 BF16 图输出余弦相似度 `>= 0.999` 且无 NaN/Inf | LocDiT `0.999980` / LocEnc `0.999945` / Breeze 文本 `0.999901` |
| `split-gguf-heads` | 瘦身 GGUF + 外置头与原模型对拍，余弦相似度 `>= 0.9999` | S2-Pro `1.000000`（`max_abs=0.0`）/ Qwen3 `>= 0.99993` / Breeze `0.999994` |
| `pack-breeze` | 全部 290 个分片张量逐一核对字节级 SHA256 等价性 | 290/290 字节完全一致 |
