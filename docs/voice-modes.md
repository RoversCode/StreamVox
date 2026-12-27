# 换一种参考方式，要多等多久

[README 总表](../README.md#实测速度与资源占用) · [逐句记录](performance-voice-modes-3.4.0.json) · [计时脚本](../tools/benchmark_voice_modes.py) · [情绪与人声对照](voice-results.md)

**ZONOS3 的完整参考，主要成本在创建音色。** 7.52 秒的录音，在 M5 上约 6 秒，在 4090 上约 5 秒。保存参考码并保持引擎常驻后，热首包和声纹模式相近。用原录音跑一次、用存下来的特征再跑一次，比只看第一句更容易判断是否适合自己的应用。

**Ming 的续读，每次合成都要带上前文。** 4090 上从约 19 ms 首包、61 ms 开口，变成约 28 ms 首包、179 ms 开口。做旁白补录时可以听听停顿能否接上。做语音助手时，先试只取声纹。

## 第一次用和反复用

以下是 3.4.0 候选源码在 Apple M5 16 GB、Windows 11 Pro 和 RTX 4090 24 GB 上的本地实测。两台机器的权重都已下载。每格的两个数分别来自种子 42 和 2026 的独立进程。加载计时从构造 `TTSEngine` 开始，含权重检查和预热。建音色使用 `persist=False`，含参考音频读取和编码。

| 平台 | 模型与参考 | 加载引擎 s | 建音色 s | 建好后第一句的首包 ms |
| --- | --- | ---: | ---: | ---: |
| Mac | ZONOS3 声纹 | 1.29 / 1.23 | 0.245 / 0.213 | 102 / 90 |
| Mac | ZONOS3 完整参考 | 1.56 / 1.25 | 5.971 / 5.967 | 298 / 267 |
| Mac | Ming 声纹 | 2.13 / 2.21 | 0.174 / 0.187 | 130 / 137 |
| Mac | Ming 续读 | 2.28 / 2.23 | 0.341 / 0.324 | 261 / 187 |
| Windows | ZONOS3 声纹 | 2.44 / 2.44 | 0.052 / 0.052 | 30 / 30 |
| Windows | ZONOS3 完整参考 | 2.48 / 2.44 | 4.927 / 4.976 | 44 / 42 |
| Windows | Ming 声纹 | 4.26 / 4.25 | 0.073 / 0.073 | 25 / 25 |
| Windows | Ming 续读 | 4.25 / 4.22 | 0.489 / 0.494 | 35 / 36 |

ZONOS3 使用完整参考时，临时加载原声编码器，得到参考码后释放。引擎会复用最近一次相同前缀的计算结果。换成另一个角色，第一次会重新处理那段前缀。Ming 续读在创建带转写的音色时提前编码，后续合成可直接使用。带转写的音色还可以切回声纹模式。

## 两款模型听起来有什么不同

同一份合成参考音、同一批句子，各用一种方式读出来。表里的音色指标是 CAMPPlus 提取的两段语音声纹之间的余弦相似度中位数，越高表示这个提取器认为越接近。测试包含每组两条首句和 40 条热请求。

| 参考方式 | Mac 音色相似度 | Windows 音色相似度 | 自动转写的中文字符差异 |
| --- | ---: | ---: | ---: |
| ZONOS3 声纹 | 0.794 | 0.788 | 两端各 0 / 732 |
| ZONOS3 完整参考 | 0.792 | 0.758 | 两端各 0 / 732 |
| Ming 声纹 | 0.778 | 0.776 | 两端各 0 / 732 |
| Ming 续读 | 0.812 | 0.802 | 两端各 0 / 732 |

从这条录音看，Ming 续读的声纹更接近原声，ZONOS3 用完整参考没有提高该分数。**这组结果只覆盖一个音色。** Ming 的声纹提取也使用 CAMPPlus，跨模型排名会受评估方法影响。转写检查用本地 Paraformer，去掉非汉字后计算编辑距离。它能发现漏句、错字和重复，听感、咬字、感情和角色稳定性仍需用自己的素材试听。另见[不同性别、情绪和种子的试验](voice-results.md)。

## 追求更快首包时怎么调

ZONOS3 的 10 层声学码错开到达。`stream_codebooks` 控制至少等到几层才开始解码。下面是另一轮固定声纹的对照，保持默认首块帧数，仅改变第一包，后续全部等齐。每种设置在同一个常驻引擎里取 40 条热请求。

| 首包至少等几层 | Mac 首包 P50 / P95 | Windows 首包 P50 / P95 |
| ---: | ---: | ---: |
| 10（默认） | 83 / 92 ms | 28 / 30 ms |
| 7 | 76 / 79 ms | 23 / 26 ms |
| 5 | 69 / 77 ms | 22 / 23 ms |
| 1 | 52 / 57 ms | 16 / 18 ms |

只等 1 层会让部分句子的开头发生较大变化。对照完整解码，末尾对齐后，前 26,000 个采样点的波形相关系数在两台设备上最低都约 0.40。等 5 层时，两端的中位数都约 0.99。这个指标只用于定位波形变化。正式配音保留 10 层，交互应用可从 5 或 7 层开始试。`stream_codebooks_scope="all"` 会改变整段解码，未用于上表。

## 复测自己的录音

在仓库根目录运行。每次使用新的输出目录，分别用 `--seed 42` 和 `--seed 2026` 测一轮。把 `reference.wav` 和转写换成自己的素材。用 `device="gpu"` 强制检查加速路径。Windows 上只接一张 NVIDIA 显卡，Mac 使用 Apple Silicon。

```bash
python -m tools.benchmark_voice_modes --model ZONOS3 --mode embedding --audio reference.wav --seed 42 --out runs/z-speaker-42
python -m tools.benchmark_voice_modes --model ZONOS3 --mode reference --audio reference.wav --seed 42 --out runs/z-reference-42
python -m tools.benchmark_voice_modes --model Ming-3.0-TTS --mode embedding --audio reference.wav --seed 42 --out runs/m-speaker-42
python -m tools.benchmark_voice_modes --model Ming-3.0-TTS --mode continuation --audio reference.wav --transcript "替换为录音里实际说的话。" --seed 42 --out runs/m-continue-42
```

验证安装包时可用 `python -I tools/benchmark_voice_modes.py` 代替 `python -m tools.benchmark_voice_modes`，避免优先导入当前目录下的源码。加 `--save-audio` 保存 WAV，Mac 上可用 `--macmon /path/to/macmon` 追加整机 GPU 采样。脚本产生逐包信息，自动转写与声纹对照另做，不会自动下载评估模型。

- **语料**取自[同一份中文语料](../tools/apple_eval/corpus.tsv)，具体行号和输入摘要在[数据文件](performance-voice-modes-3.4.0.json)中。每轮先合成“早上好，今天感觉怎么样？”，再跑 20 条中文。首句单列。热首包统计合并两轮，RTF 按总合成耗时除以总音频时长。第一块非空 PCM 即首包。开口估计加上振幅首次超过满幅 1% 前的音频时长。
- **内存**用两轮中较高的峰值。Mac 用 MLX 分配器记录推理内存，进程 RSS 以及每 800 ms 采集的整机 GPU 用量另列。短暂峰值可能落在两个采样点之间。Windows 工作集取进程峰值，显存用 NVML 约每 100 ms 采样，减去加载前整卡基线，可能包含其他进程变化。表中的合成期间峰值从音色准备好后开始统计。
- **可比性**使用 CPython 3.12.13。Mac 为 macOS 26.4、MLX 0.33.0，Windows 机器为 i7-13700KF、64 GB 内存、CUDA 12 运行库，测试进程限制 OpenBLAS 为 4 个线程。单引擎、单请求、无网络传输。不同设备、后台负载、播放缓冲和种子都会影响结果。
