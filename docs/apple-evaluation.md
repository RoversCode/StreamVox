# Apple Silicon 检查点与对照实验

[实测和精度选择](apple-results.md) · [运行与升级](macos.md) · [许可](model-licenses.md) · [来源和提交](../tools/apple_checkpoints/sources.json) · [构建摘要](../tools/apple_checkpoints/recipes.json)

**Built with Fish Audio**。S2-Pro 适用 [Fish Audio Research License](https://huggingface.co/fishaudio/s2-pro/blob/1de9996b6be38b745688de084d87a5633f714e4e/LICENSE.md)。

**Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.** 见[原始许可](https://huggingface.co/BreezeBlue/Breeze-TTS-2/blob/3e28c5151381a722f1d8661b4118c298caa77aa4/LICENSE)。模型、实现和第三方评估资源各自遵守上游条件。

## 复测 3.2.0 的首包与资源

[正式包结果与测试边界](apple-results.md#320-正式包) · [按请求记录](performance-macos-3.2.0.json) · [快速测单句](macos.md#检查延迟和连续性)

此项测量只需要已安装的 3.2.0 Mac wheel、相应的 Apple 原生模型目录和仓库中的 [generate.py](../tools/apple_eval/generate.py)。在仓库根目录用独立环境的 Python 和 `-I` 运行，避免误用工作区的 SDK。先检查 `streamvox.__file__` 和各模型 `manifest.json` 的摘要。模型文件均已提前安装，下载时间不参与测量。

### 固定输入与运行顺序

- 用 VoxCPM2 Apple 的 `mode="text"` 生成一条 7.52 秒的虚构普通话参考音，所有测试共用同一份 PCM16 WAV 和转写。生成参数与 SHA-256 见记录的 `reference`。不需要真人录音。若改用其他已获授权的输入，标明新的摘要和时长。
- 第一次按 MOSS、Qwen 0.6B、Qwen 1.7B、VoxCPM2、Breeze 实时版、Breeze 原版、S2-Pro 的顺序，使用种子 42。第二次倒序，使用种子 2026。每次每款单独启动进程，创建、保存并预加载音色。保留 GPU 内核与文件系统缓存，无并行合成任务。
- [语料](../tools/apple_eval/corpus.tsv)从 0 开始编号。第 0 条是每个进程的首次请求，其余 20 条为热请求。使用默认分包。MOSS 传 `{"mode":"voice_clone"}`，两款 Qwen 传 `{"language":"chinese","icl":false}`，VoxCPM2 传 `{"mode":"ref"}`，Breeze 和 S2-Pro 不额外传参。
- 首包以第一块非空 PCM 到达计，RTF 计到流耗尽。每句按首包即播计算累计缺口。脚本在结束计时后才拼接音频和写 WAV，所有完成的慢样本都参与统计。

### 采集一次运行

在 `voices.json` 中准备一个对象组成的数组。对象包含 `id`（例如 `demo`）、`gender`、`reference`（WAV 绝对路径）、`sha256` 和 `prompt`（逐字转写）。音频、缓存和本地路径不纳入公开记录。以下命令测 MOSS 第一轮，其他轮次替换模型目录、输出目录、种子与参数。每次使用新的输出目录。

```sh
PY=.venv/bin/python
CKPTS="${STREAMVOX_HOME:-$HOME/.streamvox}/ckpts"
"$PY" -I -c 'import streamvox; print(streamvox.__version__, streamvox.__file__)'
"$PY" -I tools/apple_eval/generate.py \
  --model "$CKPTS/moss-tts-nano-onnx" --output .artifacts/bench/42-moss \
  --voices "$PWD/voices.json" --speakers 0 --seeds 42 --strict \
  --sentences 0,1,2,5,6,7,8,9,13,14,15,16,17,21,22,23,24,25,26,29,30 \
  --options '{"mode":"voice_clone"}' --macmon "$(command -v macmon)"
"$PY" -m tools.apple_eval.resources .artifacts/bench/42-moss --out .artifacts/stats
```

测试使用 macmon 0.12.2 采集整机 GPU 指标。未安装时删去 `--macmon` 及其参数，仍可测首包和 MLX 分配。`resources` 单个目录的 `rtf_total` 包含首次请求。复算首页的热请求指标时，先从两个进程各去掉 `ordinal=0`，再将 40 个首包合并取线性插值 P50、P95，并将 40 个耗时之和除以 40 个音频时长之和。峰值按两个进程取较大值。

下文的权重转换、精度评估和音质对照属于独立实验，可能使用不同的测试集、SDK 版本和依赖。

## 比较 Breeze 原版、实时版和投影算子

只测合成速度时，在已安装权重的 Mac 上执行[三组对照命令](models/breeze-tts-2-realtime.md#复测)即可，无需下方的 Torch 环境。原版与实时版的差异包含权重、计算精度、声码器和专用内核。要单独比较投影实现，在同一实时版目录上分别启用和省略 `--mlx-projections`。分别测单路朗读和双路引导，轮换执行顺序，核对清单、种子、音频摘要、RTF 与缺口。

下方的 Breeze 导出、精度筛选及双分支重放实验针对原版或标明的实验检查点。实时版由固定的 Apple BF16 原版[离线转换](models/breeze-tts-2-realtime.md#离线转换)。两条路径的实验数据分别见[原版报告](apple-results.md)和[实时版对照](models/breeze-tts-2-realtime-results.md)。

## 分开安装运行环境与评测环境

使用预生成的权重只需安装 StreamVox。下面的实验命令在仓库根目录运行，需要独立的开发环境。运行时不会调用导出工具或联网获取评测器。

```sh
uv venv --python 3.12 .evaluation
source .evaluation/bin/activate
uv pip install . numpy==2.4.6 scipy==1.17.1 gguf==0.18.0 mlx==0.33.0 \
    torch==2.7.0 torchaudio==2.7.0 transformers==4.57.2 safetensors==0.7.0 onnx==1.19.1 \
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

python -m tools.apple_checkpoints.reproduce breeze-tts-2-gguf \
    --bundle "$UNIVERSAL/breeze-tts-2-gguf" --upstream "$ORIGINAL/breeze" \
    --output "$OUT/breeze"
```

- Qwen3-TTS 1.7B 与 0.6B 使用相同的参数结构。Qwen3-ASR 使用 `qwen3-asr-0.6b` 和原三件套所在的 `qwen_asr/` 目录。
- VoxCPM2 的正式路径复用两份已经可以用 Metal 打开的 Q8_0 GGUF。局部网络以原 FP32 值可还原的条件进行存储压缩。`tools.apple_checkpoints.export --mode bf16-reference` 可从原始权重生成两个语言模型的独立 BF16 工程对照。
- S2-Pro 的校准版需要相应版本仓库中的 `conversion/plan.json` 与 `conversion/moments.npz`。运行用户不会下载这些开发材料。前者按每层 QKV、输出、门控与上投影、下投影排列。后者是两个校准说话人的通道二阶矩。所有校准只作用于开发阶段。
- `reproduce` 要求原始摘要完全一致。若转换环境改变了布局、数值或文件格式，命令会停止并保留原有目录。使用 `export` 可以在另一个空目录生成实验版本，不要覆盖正式资产。
- `manifest.json` 记录来源、结构、版本、精度和运行文件摘要。导出时每个 MLX 分片必须回读并按位验证。加载时检查索引、文件、数据类型、张量形状和范围。SDK 固定下载还会核验许可及署名文件。

## 语料与采样

只可在具有相应授权且满足模型许可的条件下使用下列数据。涉及真人参考音时，还须单独确认适用的声音与身份使用授权。双层 24 kHz 模型可改用下文的虚构参考声音。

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
- `tools.apple_eval.s2_reconstruction` 对照 S2-Pro 原始 FP32 参数和 MLX。编码部分同时报告每个码本的差异以及每帧第一个偏离的码本。解码对照固定使用原始码字，分别统计整段、后半段和每处分包边界前后 256 个样本。
- `tools.apple_eval.vox_codec` 由 [上游 AudioVAE](https://github.com/OpenBMB/VoxCPM/blob/300e4260b509066151d623dc9c0aa922cf82232b/src/voxcpm/modules/audiovae/audio_vae_v2.py) 提取原始潜变量。对比编码器后，固定使用同一组潜变量解码。每四帧产生 7,680 个采样点。`tools.apple_eval.vox_probe` 测两个语言模型和扩散输出。测完每步误差后回填 BF16 对照的声学片段和停止判断，防止已生成的差异污染下一个位置。连续潜变量使用相对 L2 和余弦，二分类停止头使用 KL 和首选变化比例。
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

计时从合成调用到首个非空 PCM。模型加载、准备音色和首次调用分别记录。热请求排除每个进程的首次合成。汇总 RTF 为总耗时除以总音频时长。依照各包累计到达时间计算连续播放所需的最小等待，真实起播还包含播放设备和应用缓冲。MLX 分配、物理占用和进程 RSS 不能相加。可选 `--macmon` 指向单独安装的 [macmon](https://github.com/vladkens/macmon)，其 GPU 活跃率和功耗属于整机读数，只对实际合成时间覆盖的采样区间加权。 另列 [macmon 0.12.2 的 GPU 在用内存读数](https://github.com/vladkens/macmon/blob/v0.12.2/src/metrics.rs#L249-L252)，把合成区间内的样本按字节换算为 MiB，报告中位数和观测最高值。它包含其他进程，也可能漏掉两个采样点之间的峰值。

将下列配对写入 `pairs.json`。只有明确测试采样或分句策略时才可在组内添加 `"strategy": true`。

```json
[{"id":"quality","title":"原始精度与候选版本","left":"reference","right":"candidate","names":["原始精度","候选版本"]}]
```

```sh
python -m tools.apple_eval.blind --root "$RUN" --voices "$DATA/voices.json" \
    --spec pairs.json --out "$RUN/listen" --reports "$CACHE/reports"
open "$RUN/listen/index.html"
```

查看拖尾或漏字时，选择“最后 3 秒”或“最后 7 秒”。A、B、X 分别从各自终点倒数。短音频和参考音仍从头开始播放。Shift 切换优先保留相同时间点。需要直达收尾试听时，在页面地址后加上 `#tail=3` 或 `#status=marked&tail=7`。此选项不会裁剪音频或更换盲听顺序。

页面完全离线运行。先听参考，再对随机顺序的 A、B 和未知 X 做判断，保存主观评分后再揭晓版本。按住 Shift 切换 A、B、X 时保留上一段的播放秒数，适合反复检查句尾或接缝。两段音频的语速可能不同。汇总只纳入实际播放了相关音轨的盲评，排除完全相同波形的 ABX 判断和查看答案或汇总后的改票。播放记录表示音轨已开始播放，不能证明听完。独立保存导出的评分文件，可在同一版实验中恢复。本地界面自动化的评分不能用来推断人类辨别率。

ABX 测试只判断听者能否区分这两段具体音频。自回归采样会放大很小的数值差异，即使相同参数和种子，也可能生成可以区分的两次朗读。请将能否分辨、音质偏好、参考还原度与多种子波动分别解释。

## 区分前处理、采样和网络误差

对照可以使用研究路径或原始模型。请明确每组具体控制了什么。直接从上游权重构建的优化图与上游仓库自己的推理程序属于不同对照。复用声码器的 BF16 试验用于隔离生成网络，声码器仍须用固定码字对原始解码器单独验证。

### MOSS 的上游推理

使用 [OpenMOSS 固定快照](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M/tree/06763950eac213fec40672af7aed85b025716a59) 中的源码、分词器和原始参数，另备同版本的音频分词器。评测工具会检查本地文件摘要。需要 torchaudio 2.7.0。上游离线生成使用 PyTorch MPS、FP32 和 eager attention，不参与流式首包统计。默认贪心控制组只用一个种子。第二组使用 SDK 的采样参数和上游的多项式采样。即使传入同一个种子，PyTorch 和 NumPy 生成的随机数也不同。

```sh
export TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
python -m tools.apple_eval.moss_reference --original "$ORIGINAL/moss" \
    --codec "$ORIGINAL/moss-tokenizer" --voices "$DATA/voices.json" \
    --output "$RUN/hf-greedy"
python -m tools.apple_eval.moss_reference --original "$ORIGINAL/moss" \
    --codec "$ORIGINAL/moss-tokenizer" --voices "$DATA/voices.json" \
    --output "$RUN/hf-sampled" --sample --seeds 42,1387
```

对照默认贪心模式时，给 `generate` 设置 `--seeds 42 --options '{"do_sample":false,"audio_repetition_penalty":1.0,"max_length":50,"max_new_frames":300}'`。`moss_probe` 从音频码序列检查中间层和条件概率，排除第一处采样差异对后续历史的影响。

#### 记录输入差异和第一处分歧

保留上面的单样本控制组。批量控制组调用同一上游模型的分句、左填充、生成和解码函数，使用上游的概率过滤与重复惩罚。带有采样的批量版本将最后一步多项式抽样换成按概率降序和逐句 PCG64 均匀数选取，以对齐 SDK 的随机数。逐次记录完整提示矩阵的摘要、参考码和生成码。左填充、不同精度的运算与随机数映射仍可能产生数值差异。单次推理与批量结果分开报告。

~~~sh
python -m tools.apple_eval.moss_frontend --model "$MOSS" --voices "$DATA/voices.json" \
    --speech "$SPEECH" --out "$CACHE/moss-filters.json"
python -m tools.apple_eval.moss_reference --original "$ORIGINAL/moss" \
    --codec "$ORIGINAL/moss-tokenizer" --voices "$DATA/voices.json" \
    --output "$RUN/moss-original" --sample --batch 12 --seeds 42,1387
python -m tools.apple_eval.moss_alignment record --model "$MOSS" \
    --voices "$DATA/voices.json" --moss-filter torchaudio \
    --output "$RUN/moss-native" --seeds 42,1387 --strict
python -m tools.apple_eval.moss_alignment --reference "$RUN/moss-original" \
    --candidate "$RUN/moss-native" --out "$CACHE/first-divergence.json"
python -m tools.apple_eval.moss_endings observe --model "$MOSS" --voices "$DATA/voices.json" \
    --output "$RUN/stop-observe" --strict
~~~

输入有差异的样本单列。对输入完全相同的样本，首处分歧之后两边的条件历史已经不同，后续逐码不一致率不能当作转换误差。检查上游贪心结果时，删去采样开关，保留批量开关并使用单一种子。SDK 侧同步设置前述贪心参数。

结束诊断工具对每帧单独记录两种控制符的分差、初始随机数与是否结束。实验组可将 observe 换成 offset、survival、survival-mixed 或 guard，并指定另一个输出目录。前三个干预改变种子对应的生成轨迹，guard 还直接改变停止概率。诊断会额外等待 GPU 返回，不用于计时或正式合成。

### Qwen3 系列的参考音与声纹

`QWEN_CODE` 为 [Qwen3-TTS 的 tokenizer_12hz 源码目录](https://github.com/QwenLM/Qwen3-TTS/tree/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/core/tokenizer_12hz)，`QWEN_MODEL` 为同一提交的 `qwen_tts/core/models/modeling_qwen3_tts.py`。`SPEECH` 目录中每条录音有同名 JSON，内容至少包括 `role` 与 `sha256`。相同角色的片段按序连接。固定长度和不规则长度的结果需分别报告，后者包含为覆盖边界而重复的波形。两种 Qwen3-TTS 与 24 kHz 双层模型都使用上游同一组语音分词器参数。

```sh
python -m tools.apple_eval.qwen_codec --cache "$CACHE/reconstruction" \
    --code "$QWEN_CODE" --weights "$ORIGINAL/qwen06/speech_tokenizer" --speech "$SPEECH" --limit 240
python -m tools.apple_eval.reference_encoder mimi --cache "$CACHE/reconstruction" \
    --speech "$SPEECH" --model "$OUT/qwen06" --old-qwen "$UNIVERSAL/qwen3-tts-clone-0.6b-gguf" \
    --old-breeze "$UNIVERSAL/breeze-tts-2-gguf" --out "$CACHE/mimi.json"
python -m tools.apple_eval.reference_encoder speaker --cache "$CACHE/reconstruction" \
    --speech "$SPEECH" --code "$QWEN_MODEL" --original "$ORIGINAL/qwen06" --size 0.6 \
    --model "$OUT/qwen06" --old-qwen "$UNIVERSAL/qwen3-tts-clone-0.6b-gguf" \
    --out "$CACHE/ecapa.json"
```

不规则长度测试在 `mimi` 命令中另加 `--code "$QWEN_CODE" --original "$ORIGINAL/qwen06" --voices "$DATA/voices.json"`，换一个输出文件。声纹对照保持输入 Mel 特征相同，比较 1024 或 2048 维向量。CAM++ 则用于测量实际合成波形，两者用途不同。

### 跨句与情绪对照

```sh
python -m tools.apple_eval.evidence --out "$CACHE/paired.json" \
    "$CACHE/reports/reference-records.json" "$CACHE/reports/candidate-records.json"
python -m tools.apple_eval.effects --cache "$CACHE" --out "$CACHE/variation.json" \
    "$RUN/reference" "$RUN/candidate"
python -m tools.apple_eval.prosody --cache "$CACHE" --out "$CACHE/aligned.json" \
    "$RUN/reference" "$RUN/candidate"
```

- `evidence` 要求完整的配对网格，按说话人和文本两个维度独立进行 4,000 次整组重采样，保留每一格的种子和重复。区间反映这组样本的敏感性。角色数量有限，置信区间包含零不足以证明听感等价。
- 旧版与新版的计划样本量不同时，可在 `evidence` 命令中增加 `--subset-cache "$CACHE"`。仅当两组都没有缺失单元，且较小一组完整包含在另一组时才运行。按较小一组重算同角色跨句声纹和每句时长异常，再做配对重采样，输出两组原始行数。每侧全部录音的总体均值仍在各自的报告中。
- `effects` 在每个角色内部，将方差分为条件、文本、种子和所有交互项，同时计算只换随机种子、只换文本、只换实现时的 CAM++ 相似度。条件可能同时改变精度、后端和编码器。主效应小也可能有较大的逐句交互差异。使用单次循环、多个种子的完整交集。
- `prosody` 每 20 毫秒提取一次对数 Mel 倒谱的第 1 到 20 阶系数，去掉总能量系数。用带宽为归一化长度 15% 的动态时间规整匹配声学内容。F0 和能量均不参与路径代价。统计清浊音不一致、浊音基频相差超过 20% 的比例、半音误差、音高走势和响度相关，同时保留对齐位移及未对齐的时长和停顿。声学走势不能单独判定词汇声调和情绪正确。
- `generate --expression` 对有指令接口的 S2-Pro、24k Dual 和 VoxCPM2，固定两句台词，分别生成平静、兴奋、难过及耳语四种表达。指令保存在每条记录中，识别对照只使用台词。执行 `python -m tools.apple_eval.expression --out "$CACHE/directions.json" "$CACHE/reports/reference-records.json" "$CACHE/reports/candidate-records.json"`，比较各自相对平静版本的变化。
- 在盲听配置的组内添加 `"sequences":[[15,23,16],[6,13,22,29]]`，将同一角色和种子的多条已生成录音按指定顺序合并。每个选项中固定使用同一条件，保留每条 PCM，仅在句间插入 350 毫秒的静音。这种拼接仅用于评价跨句音色。请用 `stability` 检查引擎在真实连续请求和取消上的行为。

### 多码本推测解码实验

参考 [Leviathan 等的推测解码方法](https://proceedings.mlr.press/v202/leviathan23a.html)、[MLX LM 生成循环](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py) 和 [llama.cpp 的草稿验证策略](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md)。试验在同一声学帧内提出若干码字，使用完整目标网络核验。拒绝时按正残差分布重抽，并回滚后续 KV。验证内核保留 [MLX 0.33.0 的单行规约次序](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/quantized.h)，共享多行的读取。其他 MLX 版本、设备及编译器需重新实测。

```sh
python -m tools.apple_eval.draft build --model "$CANDIDATE" --original "$ORIGINAL/s2" \
    --draft "$CACHE/s2_fast_draft.mlx.json" --moments "$S2_REPOSITORY/conversion/moments.npz"
python -m tools.apple_eval.draft check --model "$CANDIDATE" --traces "$TRACES" \
    --draft "$CACHE/s2_fast_draft.mlx.json" --out "$CACHE/verified-blocks.json"
python -m tools.apple_eval.draft render --model "$CANDIDATE" \
    --draft "$CACHE/s2_fast_draft.mlx.json" --output "$RUN/proposals" \
    --voices "$DATA/voices.json" --seeds 42,1387 --strict
```

草稿单独离线构建，仅用于实验。`check` 分别测串行、相同随机数逐位置验证及拒绝采样。`render` 使用独立进程测完整音频，限制为默认采样参数。阶段耗时不能替代实际端到端结果。

### 独立转写复核

固定使用 [Whisper large-v3-turbo 的 MLX 检查点](https://huggingface.co/mlx-community/whisper-large-v3-turbo/tree/a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb)。在单独的评测环境安装 mlx-whisper 0.4.3、mlx 0.33.0、soxr 1.2.0、soundfile 0.14.0 和 opencc-python-reimplemented 0.1.7。事先下载 config.json、weights.safetensors 到同一目录。以下第一步只依赖该评测环境，第二步使用主评测环境。

~~~sh
"$WHISPER_PYTHON" -m tools.apple_eval.cross_asr --model "$WHISPER" --cache "$CACHE/whisper" \
    "$RUN/reference" "$RUN/candidate"
python -m tools.apple_eval.cross_asr --cache "$CACHE/whisper" --out "$CACHE/alternative" \
    "$CACHE/reports/reference-records.json" "$CACHE/reports/candidate-records.json"
~~~

识别只提供语种，纯英文指定英文，含汉字或只有数字的样本指定中文。每条独立贪心解码，不提供文稿提示。保留 Whisper 原文和繁转简文本。两个转写器各算一份指标，不能挑选更低的错误率作为最终结果。仪表盘按音频 SHA-256 校验第二份结果，可按两次转写的分歧程度排序。完成盲听后，再展开查看转写。带逐条结果的仪表盘、试听包、缓存和参考音只用于本地复核。

### Qwen3-TTS 的无损索引验证

离线转换用相同上游参数与同一套声码器，分别导出 fp16-stream 和 fp16-indexed-stream 两份开发检查点。比较时以同一套真实生成历史驱动两个预测器，再单独与原始 PyTorch MPS 对照。每块 262,144 个半精度权重按位模式建立字典。若出现超过 4,096 种位模式，转换器直接报错，保留未压缩路径。导出、读回和 Metal 投影都要分别检查。

~~~sh
python -m tools.apple_eval.indexed_predictor --dense "$DENSE" --indexed "$INDEXED" \
    --traces "$CACHE/qwen-capture" --out "$CACHE/qwen-bits.json"
~~~

上面的工具需要 qwen_probe 的 capture 结果。它从每段实际输入抽取多个位置，逐字节比较所有中间层、15 个码本的完整输出以及真实输入。工具还会在临时目录生成一个只用于验证挂载的 LoRA，执行预加载、挂载、卸载、重新挂载和驱逐，检查恢复结果。合成测试用适配器只验证隔离行为，不能代替个人 LoRA 的听感验证。

### 从原始 BF16 验证两个 Qwen 生成网络

工程对照使用 `bf16-indexed-stream`，正式候选使用 `bf16-indexed-stream32`。两者都传入 `--mimi --speaker`。后者在离线阶段保留 FP32 文本投影结果和 FP32 波形解码器。分开验证下列问题。

1. 把磁盘上每个 12 位地址还原为原始 BF16 位模式，核对 Talker 和预测器的全部投影、归一化参数及输出头。遇到无法表示的块，转换失败。不能把 12 位地址当作 12 位近似数值。
2. 让两个计算后端读取同一批真实隐藏向量和历史，检查分层相对误差、KL 散度、总变差及最大概率码的变化。比较固定历史时不让离散采样偏差传到下一帧。
3. 完整合成时允许轨迹分叉，评估语音结果及多个种子。上一项不能证明这一项。额外做短句打断、更换参考前缀、越过缓存分配边界、切回原音色和 LoRA 卸载回放。

~~~sh
python -m tools.apple_eval.qwen_original --model "$OUT/qwen06" \
    --original "$ORIGINAL/qwen06" --out "$CACHE/qwen06-bf16.json"
for part in capture compare; do
    python -m tools.apple_eval.qwen_probe "$part" --model "$OUT/qwen06" \
        --original "$ORIGINAL/qwen06" --voices "$DATA/voices.json" \
        --out "$CACHE/qwen06-probe" --frames 24 --depth-frames 6
done
~~~

1.7B 使用单独的检查点、原始权重与缓存目录。`qwen_original` 的字节统计只包含两阶段投影和输出头，整个检查点还包含参考音网络、文本表、解码器等。Metal 的多行矩阵实现参考了 [MLX 对 Apple GPU 片段的布局](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/steel/gemm/mma.h)。

### MOSS 分句及结束采样

提示模板对照固定采样配置，分别使用缺失和补全首个回合标记的检查点。比较分句或结束保护时，固定检查点和所有其他条件。两类结果分开记录。以下命令只允许对应参数发生变化，且要求完整的配对试验。

~~~sh
python -m tools.apple_eval.evidence --moss-control end_guard \
    --out "$CACHE/moss-stop.json" "$CONTROL" "$GUARDED"
python -m tools.apple_eval.evidence --moss-control max_length \
    --out "$CACHE/moss-split.json" "$LIMIT80" "$LIMIT50"
~~~

以上四个输入是各自的 `*-records.json`。结束保护会改变结束码的分布，应分别核查完全相同的波形占比、提前结束和额外生成，并完整听完所有受影响的样本。不能以删掉句尾的方式降低时延。

### 固定历史、计算精度与可逆权重

在 M5 上仅将张量声明为 FP32 还不足以得到严格的 FP32 对照。[MLX 0.33 的矩阵乘法分派](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/matmul.cpp)在部分形状上会采用另一种乘法精度。`sensitivity` 作为独立进程运行时会在导入 MLX 之前禁用 TF32，先用小规模双精度对照核验，然后复用同一套激活。SDK 不修改宿主进程的全局变量。

```sh
MLX_ENABLE_TF32=0 python -m tools.apple_eval.sensitivity \
    --bundle "$UNIVERSAL/s2-pro-4b-gguf" --original "$ORIGINAL/s2" \
    --traces "$TRACES" --candidate "$CANDIDATE" --out "$CACHE/precision.json"
python -m tools.apple_eval.indexed_voice --original "$ORIGINAL/s2" \
    --model "$INDEXED" --traces "$TRACES" --out "$CACHE/bf16-storage.json"
python -m tools.apple_eval.s2_reconstruction --model "$CANDIDATE" \
    --original "$ORIGINAL/s2" --out "$CACHE/dac" --speech "$SPEECH" --save-wav
```

- `--candidate` 重新打开已导出的分片，校验摘要、来源、投影表和输出头。可用 `--modes candidate` 只检查待发布文件。观察固定历史上的误差，另行比较自由采样后生成的波形。
- `bf16-indexed` 和 `bf16-indexed-fp32` 为双层网络的开发对照。前者使用 BF16 隐状态，后者保留 FP32 运算路径，后者在 24 kHz 模型上还会压缩文本投影。字典从 262,144 个元素的块开始，遇到不同位模式超过 4,096 的矩阵，逐次将块长减半，最小 32,768。无法按位复原则拒绝导出。原始权重可逆仍可能出现运算顺序或激活精度引起的误差。
- `--save-wav` 使用新目录。按相同的原始声码比较官方解码与流式解码，记录前后半段、分包边界和整段信噪比。另计编码器各码本不同的位置，避免把最近邻选择差异混入波形对照。
- `draft build` 支持用 `--draft-bits 2`、`3`、`4` 或 `6` 生成离线提案网络，也可单独指定 `--share-bytes`。后者将 8 位权重按高低四位分开。草稿只读高位并取区间中点，验证网络恢复原值。首个双位置前缀与后续逐位置解码分别对齐浮点求和顺序。`draft check` 独立维护两路 KV，按真实顺序比较整帧分数与同随机数的最终声码。正残差采样可因额外的随机抽样而产生不同波形。开发验证同时持有对照和待测文件，不能据此宣称节省了运行内存。
- `python -m tools.apple_eval.vox_tiles --model "$VOX" --out "$CACHE/vox-tiles.json"` 用同一套完整 VoxCPM2 LocEnc 重放不同长度的参考块，比较展开权重、直接读取以及通过位模式读取的结果。每轮核验全部输出值。额外活跃内存只计该阶段的 MLX 分配，未包含其他网络或系统占用。

### 24 kHz 双层模型的英文复核

只使用有权用于该项测试的输入。以下方法在同一模型内创建六个虚构参考声音，三个中文、三个英文，不需要外部录音或身份信息。保存首次运行产生的 WAV、提示词和摘要，后续所有候选共用这份目录。不得将生成的音频用于改进其他模型。

```sh
python -m tools.apple_eval.breeze_panel --model "$REFERENCE" --out "$DATA/design"
python -m tools.apple_eval.generate --model "$REFERENCE" --output "$RUN/language-ref" \
    --voices "$DATA/design/voices.json" --seeds 17,2026 --strict \
    --corpus tools/apple_eval/breeze_language.tsv
python -m tools.apple_eval.generate --model "$CANDIDATE" --output "$RUN/language-test" \
    --voices "$DATA/design/voices.json" --seeds 17,2026 --strict \
    --corpus tools/apple_eval/breeze_language.tsv
```

执行上文的特征、转写、独立识别器复核和汇总流程。对照 24 句中的 16 句纯英文时，按再次出现的 4 个句子、新增的 12 个句子、提示音语言分别统计。混读及中文继续计入全组语音质量对照。两个识别器都可能误判。应复听差异较大的片段，保留每组的变好、变差和相同样本数，同时查看改变种子本身引起的波动。

```sh
python -m tools.apple_eval.language --cache "$CACHE" --out "$CACHE/language.json" \
    language-ref language-test
```

### 本地汇总页

在 NearMate 仓库根目录先运行 `PYTHONPATH=backend/src python tools/apple_eval/playout.py --out "$CACHE/playout" "$RUN/candidate"`。它根据原始分包时刻重放播放器，记录缓冲后的起播时间和仍然存在的缺口。加入 --with-gate 后，按独立轮次重放开头的静音检测。预计首响取第一个达到门限的 10 毫秒窗口，并从播放余量中扣除未送出的静音。仪表页另列未检测到声音的样本。这里使用保存的 PCM16，量化时的取整与应用实时输出可能相差一个单位。没有计入声卡和网络时间。

在 StreamVox 仓库执行 `python -m tools.apple_eval.overview --cache "$CACHE" --spec "$SPEC" --out "$SITE"`。配置文件以 UTF-8 JSON 保存，`device` 描述测试机器，`experiments` 是记录数组，每条需要 `model`、`name`、`run`，可加 `variant`、`note`、`bytes`、`listen`、`report`。后两项填写本地页面的子目录名。程序校验质量、资源、播放三份结果所用的配置、启动记录和逐条分包记录摘要。用浏览器打开生成的 `index.html`，或读取 `measurements.csv`。当输入记录改变时重新运行三项汇总，避免把旧数据与新模型混在一起。

### 核对实际执行顺序

双层 24 kHz 模型的 `bf16-indexed-depth` 只压缩每一帧内部的解码投影。主干继续用稠密 BF16，避免改变可变长参考音和文本前缀的计算顺序。拆分检查包括原始权重逐位恢复、长矩阵计算误差、实际逐步状态以及最终语音。对同时送入 16 个位置的矩阵误差要单独解读。实际生成在帧首输入两个位置，之后每次只输入一个位置。

```sh
python -m tools.apple_eval.depth_replay --reference "$REFERENCE" --candidate "$CANDIDATE" \
    --traces "$TRACES" --out "$CACHE/depth-serial.json"
python -m tools.apple_eval.gguf_projection --bundle "$UNIVERSAL/breeze-tts-2-gguf" \
    --traces "$TRACES" --out "$CACHE/gguf-projection.json"
python -m tools.apple_eval.endpoints --out "$CACHE/endpoints" "$RUN/reference" "$RUN/candidate"
```

- `depth_replay` 分别对照单分支和双分支的每一级隐藏状态与 2,048 个输出分数。双分支使用两组真实条件和同一个声码历史，只检查这一形状的计算。另以实际语气指令跑完整引导流程。
- `gguf_projection` 从文件映射直接读取通用 Q8_0 块，单独比较首层的投影耗时和计算差异。矩阵只需匹配输入宽度，测试不预测整段语音的音质。实验内核未用于原生检查点。
- `endpoints` 从原始 PCM16 和分包记录筛选需要复听的句尾和接点。最后 5 毫秒高于 −40 dBFS、首尾单点幅度超过 0.02 分开统计。分包处的相邻差分若同时超过 0.02 和附近差分第 99 百分位的四倍，记录样本位置。以上阈值只用于筛选。无法凭此认定发生截音、漏字或可听杂音。

当说话人的口音导致识别器错判语种时，在 NearMate 的 `tools/apple_eval/transcribe.py` 加上 `--english-only --out "$CACHE/asr-en"`，使用相同的权重和音频，只指定纯英文条目的语种。随后给 `tools.apple_eval.language` 增加 `--english-only "$CACHE/asr-en"` 并改用新的输出文件。保留自动语种、指定语种与独立识别器三套结果，不使用目标词提示。

### S2-Pro 原始 Transformer 的独立核对

`sensitivity` 在 MLX 内回放。要检查不同推理框架是否给出相近的分布，还可以直接执行[固定提交的上游模块](https://github.com/fishaudio/fish-speech/blob/0f8a12e8a651062fdee9c33a894bdccd3a8513f1/fish_speech/models/text2semantic/llama.py)。`FISH_SOURCE` 指向该提交的源码根目录。工具核对文件的 SHA-256，按层将原始权重读入 PyTorch MPS，运行官方的注意力、RoPE、前馈层和归一化。保留上游旋转频率表的 BF16 舍入。快慢模型各用独立的固定输入。这样在 16 GB 的机器上也能比较完整的 36 层和 4 层。

~~~sh
uv pip install einops==0.8.1 loguru==0.7.3
for dtype in float32 bfloat16; do
    PYTORCH_ENABLE_MPS_FALLBACK=0 python -m tools.apple_eval.s2_reference teacher \
        --original "$ORIGINAL/s2" --code "$FISH_SOURCE" --traces "$TRACES" \
        --dtype "$dtype" --output "$CACHE/official-$dtype"
    python -m tools.apple_eval.s2_reference replay --teacher "$CACHE/official-$dtype" \
        --model "$OUT/s2" --output "$CACHE/s2-comparison-$dtype.json"
done
~~~

如需区别批量张量尺寸造成的误差，可在两次 teacher 命令中都加 `--align 128`。只在序列右侧补零，让批次总词元数是 128 的倍数，因果掩码使计分位置无法看到额外的输入。报告保留实际形状与计分形状。

使用自建语料时把校准说话人 ID 以逗号分隔传给 `teacher --exclude`。慢模型最后一层只保留 4,096 个语音候选和结束符。快模型第一位置提供条件，后九个位置分别核对 4,096 个分数。右侧补齐的输入不计分。激活、KV 和条件向量可能包含声音信息，只在本机保存。该组固定历史得到的 KL 不反映后续采样分叉，须另做整句测试。

#### 同精度的批次顺序检查

当上游对照出现异常峰值，先把同一批完整序列循环移动 11 行。工具会还原计分位置，核对输入、模型和运行环境，保留每一层的相对误差、完全一致的位置数和相对误差超过 10% 的位置数。两次运行只改变批次位置。相同精度和后端的误差需先单独查明，不能直接归因于模型转换。在本次 M5 的特定输入尺寸下，PyTorch 2.7.0 与 2.12.1 的 MPS BF16 批量执行都出现了顺序敏感的情况。保留这两组诊断结果，精度排序使用另行复测的 FP32 上游对照。单条生成和其他设备需要另行验证。

~~~sh
for dtype in float32 bfloat16; do
    PYTORCH_ENABLE_MPS_FALLBACK=0 python -m tools.apple_eval.s2_reference teacher \
        --original "$ORIGINAL/s2" --code "$FISH_SOURCE" --traces "$TRACES" --shift 11 \
        --dtype "$dtype" --output "$CACHE/rotated-$dtype"
    python -m tools.apple_eval.s2_reference order --original "$CACHE/official-$dtype" \
        --rotated "$CACHE/rotated-$dtype" --output "$CACHE/order-$dtype.json"
done
~~~

在同一版本的 PyTorch 环境里，继续做两次单因素检查。先固定行序，只改变右侧补齐。再固定补齐方式，只改变行序。两种检查都验证缓存摘要和实际执行形状。

~~~sh
for dtype in float32 bfloat16; do
    for shift in 0 11; do
        PYTORCH_ENABLE_MPS_FALLBACK=0 python -m tools.apple_eval.s2_reference teacher \
            --original "$ORIGINAL/s2" --code "$FISH_SOURCE" --traces "$TRACES" \
            --dtype "$dtype" --align 128 --shift "$shift" --output "$CACHE/aligned-$dtype-$shift"
    done
    python -m tools.apple_eval.s2_reference padding --original "$CACHE/official-$dtype" \
        --padded "$CACHE/aligned-$dtype-0" --output "$CACHE/padding-$dtype.json"
    python -m tools.apple_eval.s2_reference order --original "$CACHE/aligned-$dtype-0" \
        --rotated "$CACHE/aligned-$dtype-11" --output "$CACHE/order-aligned-$dtype.json"
done
~~~

在 M5 上用 PyTorch 2.12.1 执行 24 条历史，慢模型宽度 275 补到 288，快模型宽度 10 补到 16。补齐后 BF16 两种行序在慢模型 576 个和快模型 1,296 个计分位置的全部记录层及输出分数完全相同。FP32 固定行序时，两种宽度在这批输入的最高分词元一致。仅在参考实验中补齐，不改变用户侧的实际解码。

### 双层 24 kHz 模型的上游整句对照

单独建立 PyTorch 2.12.1 环境，避免改变其他模型的评测依赖。`BREEZE_CODE` 指向[固定的未修改源码](https://github.com/breezeblue-ai/breeze-tts/tree/daa6cb2efe5471f09369229f322d20bb956cb3c3)，`QWEN_CODE` 指向上文的 12 Hz 语音分词器。要求原始分片、分词器、配置和解码器都在本地。MPS 上按段独立执行文本编码，避免拼成不同长度的填充批次时目标文本向量发生异常。生成部分使用上游 BF16 模型和原生采样，整句音频使用同一来源的 FP32 解码器。

~~~sh
uv venv --python 3.12 .breeze-evaluation
BPY=.breeze-evaluation/bin/python
uv pip install --python "$BPY" torch==2.12.1 transformers==4.57.3 \
    numpy==2.4.6 soundfile==0.14.0 safetensors==0.8.0 accelerate==1.12.0 \
    einops==0.8.2 librosa==1.0.1
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$BPY" -m tools.apple_eval.breeze_reference --code "$BREEZE_CODE" \
    --tokenizer "$QWEN_CODE" --original "$ORIGINAL/breeze" --design "$DATA/design" \
    --output "$RUN/upstream" --speakers 0,1,2,3,4,5 --sentences 3,7,16,23 --seeds 17,2026
~~~

两端都用上述六个虚构音色、同一份语言复核语料、相同种子和默认采样。原生 MLX 的 `language-test` 覆盖全部 24 句。为两组生成 `report`、`cross_asr` 和英语限定的转写缓存后执行下列命令。

~~~sh
python -m tools.apple_eval.breeze_comparison --cache "$CACHE" \
    --reference "$RUN/upstream" --candidate "$RUN/language-test" \
    --out "$CACHE/breeze-upstream.json"
~~~

工具检查预先选定的四条语句与完整的音色、种子组合，并在这 48 条上重新计算跨句声纹。参考音的 16 个码本逐项核对。PyTorch 和 NumPy 的随机数流不同，这组实验包含分词、文本编码、采样和声码器等多项差异。整句输出没有流式首包时间。

#### 核对文本编码与混读

如果专名或中英切换出现分歧，先核对文本词元本身，再比较编码后的向量。在固定的 6 份合成参考文本、24 句语言复核集和 4 段长文上，对上游 PyTorch MPS 的原始 BF16 和 FP32 计算分别计分。第一步使用与整句对照相同的独立环境，第二步使用 MLX。词元编号和边界有任一处不匹配就停止比较。原始向量只供本地核验。

~~~sh
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$BPY" -m tools.apple_eval.breeze_text teacher --code "$BREEZE_CODE" \
    --original "$ORIGINAL/breeze" --design "$DATA/design" --output "$CACHE/text"
python -m tools.apple_eval.breeze_text check --teacher "$CACHE/text" \
    --model "$OUT/breeze" --design "$DATA/design" --output "$CACHE/text-result.json"
~~~

原试验中的混读项是第 16 句，编号从 0 开始。扩展测试将 `breeze_reference`、`breeze_draws render` 和 `breeze_comparison` 的 `--sentences` 统一设为 `16,17,18,19`，另选输出目录。若已准备两种转写器的结果，使用下文的 `mandarin` 分析，先看整个集合，再用 `--sentences 17,18,19` 单独检查后续三句。参考文本含中文或只有英文的子集各自统计。不同受控版本使用同一批语音时，不能把这些复核项相加作为独立样本量。

### 两路引导的主干推理

Breeze 的语气引导可以同时使用两条分支。两路指令可能长短不同。MLX 稠密 BF16 主干每步只读取一次相同的投影权重，分别累加两个输入向量。RoPE、注意力掩码和 KV 仍按各自位置处理。单路推理、GGUF 及压缩主干保持原路径。

~~~sh
python -m tools.apple_eval.capture --model "$OUT/breeze" --voices "$DATA/design/voices.json" \
    --output "$CACHE/pair-traces" --speakers 0,1,2,3,4,5 --sentences 0,3 --frames 13 --seed 17
python -m tools.apple_eval.breeze_pair --model "$OUT/breeze" --traces "$CACHE/pair-traces" \
    --out "$CACHE/pair.json"
~~~

上述命令使用两个实际前缀，逐步比较相同的后续输入，轮换执行顺序，最后核对所有 KV。另用 `tools.apple_eval.breeze_pair serial` 代替 `tools.apple_eval.generate` 执行同一份 `--expression` 任务，保留独立输出目录。两端使用相同检查点，按试验标识配对比较 WAV 文件的 SHA-256。单步耗时只涵盖主干，整句 RTF 包含预填充、深度网络、声码器和调度。

### 用固定历史比较不同精度的逐帧计算

上节保存的输入可以直接用于独立的稠密 FP32 对照。先从原始参数生成参照输出，再在全新的进程中，用应用默认的 Metal 设置检测候选实现。预填充和随后每一步均维护各自的 KV，输入沿用相同的真实激活。两次执行采用同一模型版本、MLX 版本和设备，程序逐个验证轨迹摘要。

~~~sh
MLX_ENABLE_TF32=0 python -m tools.apple_eval.breeze_trajectory \
    --traces "$CACHE/pair-traces" --control "$CACHE/dense.npz" --original "$ORIGINAL/breeze"
python -m tools.apple_eval.breeze_trajectory --traces "$CACHE/pair-traces" \
    --control "$CACHE/dense.npz" --candidate "$OUT/breeze" --out "$CACHE/steps.json"
~~~

研究用 FP32 运算版可以单独导出。生成过程使用上游 BF16 参数，矩阵以可逆索引保存，头部、激活和流式解码使用 FP32。请勿混用正式目录。用同一套录音、语料和随机种子再做整句合成。

~~~sh
python -m tools.apple_checkpoints.export --bundle "$UNIVERSAL/breeze-tts-2-gguf" \
    --upstream "$ORIGINAL/breeze" --output "$OUT/research32" --mode bf16-indexed-fp32 --mimi --fp32-dac
python -m tools.apple_eval.breeze_trajectory --traces "$CACHE/pair-traces" \
    --control "$CACHE/dense.npz" --candidate "$OUT/research32" --out "$CACHE/steps32.json"
~~~

报告分别给出主干、单路深度和双路深度的隐藏向量、KL、总变差距离和最高概率词元的变化。每个深度头都保留全部 2,048 个有效候选。双路使用两段不同的真实条件，以相同的历史声码重放，并在引导合并前分别检查两路。固定历史限制了误差传播，数值误差小仍可能在完整生成中出现发音改变。

### 只听 24 kHz 声码器的差异

先按上文生成上游声码，再用同一套缓存运行解码器。以下示例中的四个目录分别对应 Qwen 的原生 FP32 解码器、早期混合精度版本，及双层 24 kHz 模型的原生 FP32 解码器和早期混合版本。整个过程不调用语言模型。

~~~sh
python -m tools.apple_eval.qwen_codec --cache "$CACHE/reconstruction" \
    --models "$OUT/qwen06" "$QWEN_MIXED" "$OUT/breeze" "$BREEZE_MIXED"
python -m tools.apple_eval.codec_listen --cache "$CACHE/reconstruction" \
    --speech "$SPEECH" --out "$LOCAL/codec"
~~~

页面中的参考音由原始录音的摘要顺序重建，复用编码器的实际输入长度。两端共用完整的 16 路声码。每种方案中整段或分包边界信噪比最低的 5% 都纳入「优先复核」，标签只帮助定位误差较大的片段。参考音可能由同一说话人的多句录音拼接而成。

本地盲听页在每项打分时记录是否播放过相应音轨。先评分后播放的记录只作笔记，重新盲评后方可计入汇总。网页无法确认听者是否听完每条音轨。导出的评分包含答案，请与未完成的听者分开保存。

### VoxCPM2 的 48 kHz 重建对照

准备 [VoxCPM2 的 AudioVAE 代码](https://github.com/OpenBMB/VoxCPM/blob/300e4260b509066151d623dc9c0aa922cf82232b/src/voxcpm/modules/audiovae/audio_vae_v2.py) 和已有授权的测试录音。VOX_VAE 指向该源文件，VOX 指向导出的原生包。测试按两个目录中的文件名排序，中英交替，默认各取 120 条。只在自己的设备中保留音频。

~~~sh
python -m tools.apple_eval.vox_codec --model "$VOX" --code "$VOX_VAE" --original "$ORIGINAL/vox" \
    --speech "$RUN/asr-balanced" "$RUN/asr-librispeech" --limit 240 --listen --output "$CACHE/vox-audio"
python -m tools.apple_eval.vox_listen --cache "$CACHE/vox-audio" \
    --speech "$RUN/asr-balanced" "$RUN/asr-librispeech" --out "$LOCAL/vox-audio"
~~~

参考按钮播放输入原件。计算时将其重采样至 16 kHz，末尾补到完整的 160 毫秒声学块。上游 FP32 编码一次，分别执行上游整段解码及 MLX 流式解码。指标直接比较浮点波形，接缝窗口取边界前后各 256 个采样点。试听页校验原始录音和每段输出的 SHA-256、48 kHz 采样率与长度，两侧统一另存为 PCM16。浮点差异可能小于播放器中一个量化单位。此组不反映语言模型量化、参考音建模或扩散解码的变化。

### 隔离抽样随机数的影响

PyTorch MPS 和 SDK 接受同一个种子时，抽到的数字仍然可能不同。为诊断跨框架差异，可复现 [PyTorch 2.12.1 单次多项式抽样的实现](https://github.com/pytorch/pytorch/blob/v2.12.1/aten/src/ATen/native/mps/operations/Distributions.mm)。沿完整词表依次生成独立指数随机数，将每个候选的概率除以相应随机数后取最大值。先用上游模型运行固定的两个种子，记录实际概率和选择，逐项验证随机数流，再把验证后的随机数交给开发版 MLX 对照。MLX 独立计算分数和语音，重放时无须访问上游生成结果。

~~~sh
PYTORCH_ENABLE_MPS_FALLBACK=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$BPY" -m tools.apple_eval.breeze_draws --code "$BREEZE_CODE" \
    --tokenizer "$QWEN_CODE" --original "$ORIGINAL/breeze" --design "$DATA/design" \
    --draws "$CACHE/draws" --reference "$RUN/upstream"

python -m tools.apple_eval.breeze_draws render "$CACHE/draws" --model "$OUT/breeze" \
    --output "$RUN/matched" --voices "$DATA/design/voices.json" --strict \
    --corpus tools/apple_eval/breeze_language.tsv --sentences 3,7,16,23 --seeds 17,2026
~~~

完成两套转写、音质测量及英语限定的复核后，调用上面的 `breeze_comparison`，将候选目录改为 `"$RUN/matched"`。原始模型与开发版的语音不必相同，早期的一个离散声码差异就可能改变后续所有采样。统计公共前缀与完全相同的序列数，保留默认采样器独立种子的结果。此实验不会将 PyTorch 或随机数文件引入正式 SDK。

### 中文与混读识别诊断

保留 Qwen3-ASR 的自动识别结果，另在 NearMate 执行以下命令。只向识别器传入语言信息，不传目标词。包含汉字和拉丁字母的混读句也参与第二遍识别。

~~~sh
python tools/apple_eval/transcribe.py --chinese --out "$CACHE/asr-zh" "$RUN_A" "$RUN_B"
~~~

回到 StreamVox，使用前文已生成逐条报告的试验名。可用 `--sentences 3,7,16,23` 限制为预先选好的共同子集。

~~~sh
python -m tools.apple_eval.mandarin --cache "$CACHE" --out "$CACHE/mandarin.json" \
    "$(basename "$RUN_A")" "$(basename "$RUN_B")"
~~~

已经生成 Whisper 缓存时加上 `--with-whisper`，同时比较独立识别结果。工具核对版本、音频摘要和语言标签。

工具分别汇总所有含汉字的句子、混读句、不含拉丁字母的中文句。混读中逐个取出汉字和拉丁字母的错误率只用于查找异常。字母拼写、音译和口音都可能增加识别错误，最终仍要试听两侧的同一句话。

### 查看各层累积误差和概率分布

每个模型用一次完整的 `sensitivity` 结果，需启用下方所有对照模式。为检测混合位宽方案，可用同一批历史增加多次 `--extra-s2` 或 `--extra-breeze`，分别提供不同 `--adaptive-bits` 的结果。以下示例把主试验中的自适应方案也画在图中。

~~~sh
MODES=bf16,fp16,gguf,q8,fit8,q6,fit6,q4,fit4,mxfp8,mxfp4,mix34,legacy,adaptive
# 复用前文 sensitivity 的输入配置，分别运行并传入 --modes "$MODES"。
python -m tools.apple_eval.precision_report \
    --s2 "$CACHE/s2.json" --breeze "$CACHE/breeze.json" \
    --extra-s2 "$CACHE/s2.json" --extra-breeze "$CACHE/breeze.json" \
    --out "$OUT/numerics"
~~~

本地打开 `numerics/index.html`。图中各投影单独与同一参照输入比较，整层误差则包含此前各层的偏差。选择某一层查看详细读数，在概率表中切换平均 KL、尾部 KL 和首选改变率。页面和 CSV 中只含汇总数据，不包含激活、说话人 ID 或文本。模型原始文件和代码版本应与试验记录一起保存。若有多份输入，仅合并相同来源、校准集和生成历史的结果。


### 短语音与连续识别

在 StreamVox 源码目录调用下列命令。短句清单选自固定版本 [AISHELL-3](https://www.openslr.org/93/) 测试集，筛出年龄组 C、D 且完整转写为一至三个字的 344 段录音。它们与原有测试清单按录音摘要互斥。第二条命令只下载这部分缺失的材料，已有完整本地文件时可省略 `--download`。

~~~sh
python -m tools.apple_eval.datasets --aishell "$AISHELL" --out "$RUN" --download
python -m tools.apple_eval.datasets --aishell "$AISHELL" --out "$RUN" --brief --download
~~~

采集参见 NearMate 的 `tools/apple_eval`。SDK 的 `recognition` 读取离线报告，按录音 SHA-256、说话人、时长和数量重新校验。字符级、英文单词级指标由总编辑数除以总目标长度得到。区间用说话人整组重抽样，保留每位说话人的全部录音。

~~~sh
python -m tools.apple_eval.recognition --official "$CACHE/asr-upstream" --out "$CACHE/asr-upstream.json"
python -m tools.apple_eval.recognition --paired "$CACHE/asr-timed.json" \
    --speech "$RUN/asr-balanced" "$RUN/asr-librispeech" --out "$CACHE/asr-timed-summary.json"
~~~

原始录音和逐条文本只用于本地复核。以下页面把每条识别结果同原始音频的 SHA-256 和时长一起检查，保留两个版本的文字、错误分解、端到端耗时和原声。普通话、英语分别使用指定中文和自动识别。短应答面板固定原生权重，比较两种分块与提示策略。筛选只影响列表，顶部仍显示整组统计。

~~~sh
python -m tools.apple_eval.asr_review \
    --panel "$CACHE/paired-asr-runtime-zh.json" "$RUN/asr-balanced" \
    --panel "$CACHE/paired-asr-runtime-en.json" "$RUN/asr-librispeech" \
    --panel "$CACHE/stress-asr-runtime-brief.json" "$RUN/asr-short-zh" \
    --out "$PRIVATE/asr"
~~~

用浏览器打开本机的 `$PRIVATE/asr/index.html`。此目录含受语料使用条件约束的录音和转写，不能随 SDK 或聚合报告分发。短应答采集命令另附的无声测试行没有对应的语料原声，因此单独在分块测试报告里核验。

### VoxCPM2 局部注意力融合

该试验只需要已有的 BF16 语音历史和一个原生包。检查语言模型隐藏向量、扩散前缀与噪声种子相同的单步求解。每个历史取第一、中间及最后一个位置，取值重复时仅测一次。交替运行两种注意力，保持 10 步 CFM、引导 2.0 与全精度计算。比较每个声学块、停止分数及反馈嵌入的全部元素，遇到数值差异就中止。计时包含扩散、停止头、局部编码及投影。临时内存是该步 MLX 峰值减去启动时的活跃分配。

~~~sh
python -m tools.apple_eval.vox_probe capture --model "$VOX_BF16" --voices "$DATA/voices.json" --out "$CACHE/vox-lm"
python -m tools.apple_eval.vox_attention --model "$VOX" --traces "$CACHE/vox-lm" --out "$CACHE/vox-attention.json"
~~~

局部网络的注意力长度只有 5 和 11。固定形状下一个 SIMD 组计算一行查询，直接从 QKV 投影读出旋转位置编码所需的两个半向量。每个线程只保存当前行，不再物化全头的五维乘积。累加顺序与固定版本 MLX 的 [FP32 softmax](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/softmax.h) 和[短列求和](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/reduction/reduce_col.h) 对齐。更新 MLX 和编译工具链后应重新运行单元测试和这个短对照。
