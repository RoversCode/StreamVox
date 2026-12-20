# Apple Silicon 检查点与对照实验

[运行与升级](macos.md) · [许可](model-licenses.md) · [来源和提交](../tools/apple_checkpoints/sources.json) · [构建摘要](../tools/apple_checkpoints/recipes.json)

**Built with Fish Audio**。S2-Pro 适用 [Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/1de9996b6be38b745688de084d87a5633f714e4e/LICENSE.md)。

**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.** 见[原始许可](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/3e28c5151381a722f1d8661b4118c298caa77aa4/LICENSE)。模型、实现和第三方评估资源各自遵守上游条件。

## 分开安装运行环境与评测环境

使用预生成的权重只需安装 StreamVox。下面的实验命令在仓库根目录运行，需要独立的开发环境。运行时不会调用导出工具或联网获取评测器。

```sh
uv venv --python 3.12 .evaluation
source .evaluation/bin/activate
uv pip install . numpy==2.4.6 scipy==1.17.1 gguf==0.18.0 mlx==0.33.0 \
    torch==2.7.0 transformers==4.57.2 safetensors==0.7.0 onnx==1.19.1 \
    praat-parselmouth==0.4.7 soxr==1.1.0 soundfile==0.13.1
```

声纹提取需要支持 CAM++ 的 sherpa-onnx 1.12.20。本文所有模型路径指本机已授权的副本。数据应放在独立工作目录。私人的声音、转写、特征和评分都不应进入源码或公开权重仓库。

## 重新生成检查点

按照 `sources.json` 逐项准备固定上游文件和通用资产。通用包作为分词器、模板、常数或可直接复用的子网络来源。重建已有的 Apple 输出时，请使用原来的通用目录作为输入，保留原始的清单。模型名仍沿用 SDK 注册名。

```sh
python -m tools.apple_checkpoints.reproduce moss-tts-nano-onnx \
    --bundle "$UNIVERSAL/moss-tts-nano-onnx" --upstream "$ORIGINAL/moss" \
    --audio-tokenizer "$ORIGINAL/moss-tokenizer" --output "$OUT/moss"

python -m tools.apple_checkpoints.reproduce qwen3-tts-clone-0.6b-gguf \
    --bundle "$UNIVERSAL/qwen3-tts-clone-0.6b-gguf" --upstream "$ORIGINAL/qwen06" \
    --output "$OUT/qwen06"

python -m tools.apple_checkpoints.reproduce s2-pro-4b-gguf \
    --bundle "$UNIVERSAL/s2-pro-4b-gguf" --upstream "$ORIGINAL/s2" \
    --conversion "$S2_REPOSITORY/conversion" --output "$OUT/s2"
```

- Qwen3-TTS 1.7B 与 0.6B 使用相同的参数结构。Qwen3-ASR 使用 `qwen3-asr-0.6b` 和原三件套所在的 `qwen_asr/` 目录。
- VoxCPM2 的正式路径复用两份已经可以用 Metal 打开的 Q8_0 GGUF。局部网络以原 FP32 值可还原的条件进行存储压缩。`tools.apple_checkpoints.export --mode bf16-reference` 可从原始权重生成两个语言模型的独立 BF16 工程对照。
- S2-Pro 和双层 24 kHz 模型需要相应版本仓库中的 `conversion/plan.json` 与 `conversion/moments.npz`。运行用户不会下载这些开发材料。前者按每层 QKV、输出、门控与上投影、下投影排列。后者是两个校准说话人的通道二阶矩。所有校准只作用于开发阶段。
- `reproduce` 要求原始摘要完全一致。若转换环境改变了布局、数值或文件格式，命令会停止并保留原有目录。使用 `export` 可以在另一个空目录生成实验版本，不要覆盖正式资产。
- `manifest.json` 记录来源、结构、版本、精度和运行文件摘要。导出时每个 MLX 分片必须回读并按位验证。加载时检查索引、文件、数据类型、张量形状和范围。SDK 固定下载还会核验许可及署名文件。

## 语料与采样

公开对照采用 [AISHELL-3](https://openslr.org/93/)（Apache-2.0），固定到[镜像版本](https://huggingface.co/datasets/shenyunhang/AISHELL-3/tree/e1af0fa23933585f1844b3c07b71006f86589bab)。[索引](../tools/apple_eval/aishell-3.tsv)只记录录音标识、分组和摘要。英语来自 Panayotov 等人的 [LibriSpeech test-clean](https://openslr.org/12/)（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。每位说话人取六段，将 FLAC 相同采样点封装为单声道 PCM16 WAV。

```sh
python -m tools.apple_eval.datasets --out "$DATA" \
    --aishell "$DATA/AISHELL-3" --download --test-clean "$DATA/test-clean.tar.gz"
```

可用 `--extra` 加入自有的两个授权角色。格式同生成的 `voices.json`。无附加角色时，四个真人参考的索引为 0 到 3。校准专用的 SSB0784 和 SSB1055 单独列于 `probe-voices.json`，不参与生成质量对照。旧的 ASR 录音控制组含这两位的录音，仅用于未采用上述校准的识别器。校准和声学验证均应明确各自说话人范围。

[日常语料](../tools/apple_eval/corpus.tsv)包含 40 条短句、多轮对话、数字、时间、专名、混读、情绪和长句。[独立长句集](../tools/apple_eval/dialogue.tsv)另有 32 条。先固定相同的参考、文本、分段参数和种子，在独立进程中生成。示例使用四位真人，若加入两个角色，选择 `0,1,2,3,4,5`。

```sh
python -m tools.apple_eval.generate --model "$REFERENCE" --output "$RUN/reference" \
    --voices "$DATA/voices.json" --speakers 0,1,2,3 --seeds 42,1387,2026 --strict
python -m tools.apple_eval.generate --model "$CANDIDATE" --output "$RUN/candidate" \
    --voices "$DATA/voices.json" --speakers 0,1,2,3 --seeds 42,1387,2026 --strict
```

Qwen3 的副采样器有独立种子，须在对照中一致。可用 `--options` 传 JSON 指定额外参数。`--repeat` 可在同一进程多次遍历。新版本、变更的语料、模型或参考使用新目录，已完成文件通过摘要验收后可以断点继续。`tools.apple_eval.stability` 额外测试切换角色、提前关闭流、返回原角色、重复输出、显存及常驻内存变化。

## 概率和声码器

- `tools.apple_eval.capture` 记录真实克隆对话的激活输入、位置和声码。`tools.apple_eval.sensitivity` 在共同历史上以原始权重 FP32 计算为对照。按层测量相对 L2、最大绝对误差、余弦和输出层的 KL、总变差、第一候选变化比例。统计单位为真实预测位置，不把重复的同一句话当成独立的说话人。
- 隐层实验包含 BF16、FP16、原 GGUF、原权重直接量化、校准 8/6/4 位、MXFP8、旧版 3/4 位组合。`--modes fp16,adaptive --adaptive-bits 8` 依据校准子集误差选择 8 位或 FP16。将参数改为 6 或 4 可测试逐级回退。`0` 在精度表内表示保留稠密权重。筛选阈值只是生成候选的工程参数，听感必须另行验证。
- `tools.apple_eval.speculative` 计算校准草稿与目标分布的重叠率，在共同历史上实测单步、草稿和成对验证的 GPU 耗时，并单独核对批量形状变化引入的数值差异。其速度估计只用于决定是否继续实验。
- `tools.apple_eval.moss_probe` 对比全局隐藏态、控制信号和 16 个局部输出头。`tools.apple_eval.qwen_probe capture` 和 `compare` 按相同提示、历史向量和声码重放 Talker 与预测器。两者都使用经摘要核验的原始权重。
- `tools.apple_eval.moss_codec`、`s2_codec`、`qwen_codec` 分别检查参考和增量解码结果。Qwen 与双层 24 kHz 模型共用同源声码器权重。对相同声码测波形误差、相关性、信噪比及分包边界，跨越注意力窗口后再单独比较。具体参数可运行对应模块的 `--help`。
- `tools.apple_eval.anchors prepare` 生成同一说话人的替换录音、短参考、双片段、20 dB 加噪和降低 20 dB 电平等条件。`anchors score` 使用未入模的同人录音作声纹对照。

## 音质、资源与盲听

使用匹配版本的 NearMate `tools/apple_eval/transcribe.py` 将识别输出写入 `$CACHE/asr`。每组使用同一识别器、同一断句和语言策略。UTMOS22 使用 [prj-beatrice 的固定实现](https://huggingface.co/prj-beatrice/utmos22-torch-native/tree/eecd3e6e7ad9dd794308a4338c3ac7cb34691af9) 的独立本地副本，仅在源码和参数的 SHA-256 均匹配时执行。

```sh
python -m tools.apple_eval.metrics --speaker-model "$CAMPLUS" --voices "$DATA/voices.json" \
  --out "$CACHE/features" "$RUN/reference" "$RUN/candidate"
python -m tools.apple_eval.utmos --model "$UTMOS" --out "$CACHE/utmos" "$RUN/reference" "$RUN/candidate"
python -m tools.apple_eval.report --cache "$CACHE" --out "$CACHE/reports" "$RUN/reference" "$RUN/candidate"
python -m tools.apple_eval.resources --out "$CACHE/perf" "$RUN/reference" "$RUN/candidate"
```

对比报告只使用成对样本重算跨句一致性和时长异常，按文本整组重采样计算 95% 区间。保留最差样本和多种子波动。CER 同时给出原转写和语义明确的中文口读归一结果。英文另看 WER。声纹用 CAM++ 余弦相似度，长句分窗检查最低值和首尾变化。Praat 估计 F0，时间归一后对照音高轨迹。UTMOS、HNR、频谱平坦度和高频能量均为代理指标，受语言、响度、参考和内容影响。漏读、重复等识别报警需听者核验。

计时从合成调用到首个非空 PCM。模型加载、准备音色和首次调用分别记录。热请求排除每个进程的首次合成。汇总 RTF 为总耗时除以总音频时长。依照各包累计到达时间计算连续播放所需的最小等待，真实起播还包含播放设备和应用缓冲。MLX 分配、物理占用和进程 RSS 不能相加。可选 `--macmon` 指向单独安装的 [macmon](https://github.com/vladkens/macmon)，其 GPU 活跃率和功耗属于整机读数，只对实际合成时间覆盖的采样区间加权。

将下列配对写入 `pairs.json`。只有明确测试采样或分句策略时才可在组内添加 `"strategy": true`。

```json
[{"id":"quality","title":"原始精度与候选版本","left":"reference","right":"candidate","names":["原始精度","候选版本"]}]
```

```sh
python -m tools.apple_eval.blind --root "$RUN" --voices "$DATA/voices.json" \
    --spec pairs.json --out "$RUN/listen" --reports "$CACHE/reports"
open "$RUN/listen/index.html"
```

页面完全离线运行。先听参考，再对随机顺序的 A、B 和未知 X 做判断，保存主观评分后再揭晓版本。切换试验时使用新目录保存结果。自动测试产生的试验记录不得用于推断人类辨别率。
