# StreamVox 新模型接入指南

[返回 README](../README.md) · [使用指南](usage.md) · [构建与测试](development.md) · [模型许可](model-licenses.md)

将新的 TTS 模型接入 StreamVox，只需在 `streamvox/families/` 下实现薄模型家族声明与运行时，并复用统一的原生后端、推理 Stage、前缀缓存、LoRA 池与同进程流式流水线。本文从 `TTSEngine` 的实际调用链路出发，说明各层职责与接入步骤。

下文以假设的 `my-tts-1b-gguf` 为例展示接口契约与文件组织，文件名、采样率与具体张量维度需按目标模型替换。

## 五层单向依赖架构

StreamVox 严格遵守自底向上的单向依赖，避免模型私有代码重复造轮子或产生循环导入：

```text
Layer 0 (门面)    streamvox/engine.py          TTSEngine 统一入口、静态后端核验、遥测与生命周期
Layer 5 (资产)    streamvox/assets/            ModelBundle v2 / VoiceBundle v2 / VoiceStore / 下载
Layer 4 (家族)    streamvox/families/          BaseModelFamily / ModelRuntime / FamilyRegistry / 6 个薄家族
Layer 3 (流水线)  streamvox/pipeline/          UnifiedStreamingPipeline / ChunkPolicy / StreamTelemetry
Layer 2 (阶段)    streamvox/stages/            AutoregressiveStage / DepthPredictorStage / FlowDiTStage /
                                              PrefixKVCache / UnifiedSampler / GpuLinearOps / StreamingVocoderStage
Layer 1 (后端)    streamvox/backends/          device(ExecutionPlan/PrecisionPolicy/BackendStatus) /
                                              cuda(CudaStream/CublasRuntime) / llama(LlamaModel/GgufAdapterPool) /
                                              ort(OrtSessionFactory/OrtGraphRunner/StatefulCudaGraphRunner/OrtLoraManager)
```

建议为一个新模型建立如下目录与改动清单：

```text
streamvox/families/<model_key>/
  __init__.py            # 导出 Family 类，保持轻量导入（不在顶层加载重型原生库）
  spec.py                # 不可变模型规格、YAML 配置加载与文本预处理规则
  assets.py              # 可选：mmap 嵌入表、离线拆头/BF16 变体自动发现
  vocoder.py             # 实现 StreamingVocoderStage 协议的有状态声码器
  runtime.py             # 组装 Layer 1-3 组件，实现 ModelRuntime 协议
  family.py              # 实现 BaseModelFamily 协议：参数归一化、音色提取与编排

streamvox/families/config/<model_key>.yaml  # 默认超参、上下文与资产文件名
streamvox/families/builtin.py               # 将新 Family 注册进 builtin_families
streamvox/assets/manifests.py               # 可选：登记 ModelScope 自动下载仓库
tests/test_family_<model_key>.py            # 契约、LoRA、缓存隔离与流式取消测试
```

> 新模型统一接入 `streamvox/families/` 并通过 `UnifiedStreamingPipeline` 在单进程内运行，无需维护额外的跨进程解码 Worker。

## `TTSEngine` 真实调用链路

初始化链路：

```text
TTSEngine(model, *, variant, device, llama_backend, onnx_provider, precision, n_ctx, verify_model_sha256, fast_verify, voice_store_dir, registry)
  -> 根据模型名或目录清单与 variant 解析安装 ID（model_id），缺少文件时按名称下载
  -> 由安装 ID 取得兼容音色的基础模型名（model），选择对应 FamilyRegistry 和 VoiceStore
  -> 实时版默认使用独立音色目录，共用参考音色时可指定相同的 voice_store_dir
  -> 调用 family.get_hardware_profile() 执行硬件体检
  -> 按 family.required_backends 构建 ExecutionPlan（含 PrecisionPolicy）
  -> 调用 family.load_runtime(RuntimeRequest(...))
  -> 若 runtime.warmup_for_init() 可调用则执行预热
  -> O(1) 检查 runtime.backend_status，若显式后端发生回退则立即 shutdown() 并抛 RuntimeError
```

流式合成链路：

```text
TTSEngine.stream(text, *, voice, adapters, prompt_audio_*, track_performance, max_length, min_length, remove_meaningless_chars, **model_kwargs)
  -> 解析请求级 adapters (Sequence[AdapterMount]) 为 tuple[MountedAdapter, ...] 并按 supported_adapter_stages 预检
  -> 解析 voice：内存 VoiceProfile -> VoiceStore 热缓存（零 WAV 读取）-> 临时参考 create_voice -> create_default_voice / 纯 LoRA
  -> 调用 family.normalize_synthesize_kwargs(...) 校验通用分段参数与私有参数
  -> 创建 StreamTelemetry 挂载到 engine.last_telemetry
  -> 调用 family.synthesize(runtime, text=..., voice=..., adapters=..., telemetry=..., **normalized_kwargs)
  -> 首个音频块产出前执行一次 O(1) 静态后端核验，逐块以 float32 yield，退出/取消/异常时可靠关闭底层生成器
```

参考源码：[engine.py](../streamvox/engine.py) · [families/base.py](../streamvox/families/base.py) · [pipeline/scheduler.py](../streamvox/pipeline/scheduler.py)

## 1. 定义模型规格与 YAML 配置

在 `spec.py` 中集中维护模型名、参数量档位与默认配置，避免硬编码散落。YAML 文件放在 `streamvox/families/config/` 下，`pyproject.toml` 已自动收集 `families/config/*.yaml`。

```python
# filepath: streamvox/families/my_tts/spec.py
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MyTTSModelSpec:
    """保存新模型家族共享的静态规格与资源建议。"""

    model_name: str = "my-tts-1b-gguf"
    family_name: str = "MyTTS1BGGUFFamily"
    sample_rate: int = 24000
    parameter_billion: float = 1.0
    min_vram_gb: float = 2.0
    recommended_vram_gb: float = 3.0
    min_ram_gb: float = 3.0
    recommended_ram_gb: float = 5.0


MY_TTS_1B_SPEC = MyTTSModelSpec()
```

示例配置文件：

```yaml
# filepath: streamvox/families/config/my_tts_1b_gguf.yaml
runtime:
  sample_rate: 24000
  default_n_ctx: 4096
  min_n_ctx: 2048
  max_n_ctx: 32768
  chunk_size: 4
  max_length: 300
  min_length: 30
  n_gpu_layers: -1
  prefix_cache_host_mb: 256
  adapter_pool_mb: 512

sample_config:
  temperature: 0.8
  top_p: 0.9
  top_k: 30
  seed: 42

paths:
  backbone_filename: my_tts.q8_0.gguf
  decoder_filename: my_tts_decoder.fp16.onnx
  tokenizer_filename: tokenizer.json
```

## 2. 准备 ModelBundle v2 与 `manifest.json`

标准模型目录通过 `streamvox-model-manifest`（即 `python -m streamvox.assets.model_bundle`）生成 ModelBundle v2 清单：

```powershell
streamvox-model-manifest `
  --model my-tts-1b-gguf `
  --root-dir ckpts/my-tts-1b-gguf `
  --asset ckpts/my-tts-1b-gguf/ckpt/my_tts.q8_0.gguf `
  --asset ckpts/my-tts-1b-gguf/ckpt/my_tts_decoder.fp16.onnx `
  --asset ckpts/my-tts-1b-gguf/ckpt/tokenizer.json `
  --source local `
  --adapter MyTTS1BGGUFFamily
```

运行时加载前调用 `validate_local_bundle(request.model_dir, self.model_name, verify_model_sha256=request.verify_model_sha256, fast_verify=request.fast_verify)`：

- 自动跳过 `offline_only`/`audit`/`license` 角色资产，不浪费大文件哈希开销；
- 启用 `fast_verify=True` 时命中同清单票据 `.streamvox_verified.json` 可毫秒级放行；
- 返回的 `validation.variants` 会自动收集目录中符合约定的旁路优化变体（如 `*.cuda_bf16.onnx`、`*_split_heads*`、`*_subset_head*`）。[model_bundle.py](../streamvox/assets/model_bundle.py)

### 同一模型何时需要独立版本

若只是调整线程组、融合算子或改进缓存，且权重和使用方式不变，可在原运行时按设备与张量形状选择实现，保留通用路径。若需要另一套权重，且速度、内存和音质之间确有取舍，可提供显式 `variant`，保留基础名称的默认行为。位宽与分组记录在检查点中，用户按使用场景选择。

以 [Breeze 实时版](models/breeze-tts-2-realtime.md) 为例，`engine.model` 保留音色兼容的基础名，`engine.model_id` 区分安装目录。需要同时核对[版本映射和清单标识](../streamvox/variants.py)、[下载与修复](../streamvox/assets/download.py)、[独立运行时](../streamvox/breeze_realtime/runtime.py)以及[默认调用与显式切换测试](../tests/test_apple_realtime_selection.py)。这里的 `variant` 选择整套权重，前文的 `validation.variants` 记录同一目录内的附加文件。

评估新版本时，固定参考音、文本、种子和播放规则，分别报告首包、持续 RTF、缺口、资源占用和质量变化。再固定权重比较计算路径，检查音频是否一致。[对照方法](apple-evaluation.md#比较-breeze-原版实时版和投影算子)

## 3. 复用 Layer 2 Stage、`PrefixKVCache` 与 Layer 3 流水线

新模型应优先组合现有 Layer 2 Stage，而非重新封装 `llama.cpp` 或 `onnxruntime`：

| 组件 | 模块 | 核心能力 |
| --- | --- | --- |
| `AutoregressiveStage` | [stages/autoregressive.py](../streamvox/stages/autoregressive.py) | 封装主干 AR LM（支持单分支 / CFG 双分支、1D / 4D M-RoPE、外部 `SubsetHeadProjector`、GGUF 复数 LoRA 挂载与内置 `PrefixKVCache`）。 |
| `DepthPredictorStage` | [stages/depth_predictor.py](../streamvox/stages/depth_predictor.py) | 封装多码本帧内深度解码（通过 `DepthLoopSpec` 声明差异，支持 `SplitHeadProjector` 与 GGUF LoRA）。 |
| `FlowDiTStage` | [stages/flow_dit.py](../streamvox/stages/flow_dit.py) | 封装连续隐空间流匹配扩散，支持无 LoRA 纯底座图与 `onnx_adapter`/`onnx_fixed_slot` 零空算切换。 |
| `PrefixKVCache` | [stages/prefix_cache.py](../streamvox/stages/prefix_cache.py) | 三级前缀缓存（主序列原地 `seq_rm` → 专用 VRAM 多槽 `seq_cp` → 主机温态 LRU `state_seq`），通过 `PrefixCacheKey` 强制按 `adapter_fingerprint` 隔离。 |
| `UnifiedSampler` | [stages/sampler.py](../streamvox/stages/sampler.py) | 统一采样器，支持子词表零拷贝切片、`history_set` 增量重复惩罚、CFG 引导与 S2-Pro RAS 候选复用。 |
| `GpuLinearOps` | [stages/gpu_ops.py](../streamvox/stages/gpu_ops.py) | 轻量嵌入查表与线性投影，CUDA 下对大矩阵自动使用 `cublasSgemm_v2` 常驻显存执行。 |
| `UnifiedStreamingPipeline` | [pipeline/scheduler.py](../streamvox/pipeline/scheduler.py) | 同进程双流异步调度器：主线程跑生产者，唯一持久单线程 `ThreadPoolExecutor(1)` 独占声码器（保障 CUDA Graph 线程亲和性），支持 `ChunkPolicy`（含首包/稳态/tail-aware）、`max_inflight_chunks` 有界背压与 `CancellationToken` 零死锁取消。 |

### 实现 `AdapterAwareStage` 与 `PrefixKVCache` 隔离

如果新模型需要自定义推理阶段并支持热插拔 LoRA，需实现 [stages/base.py](../streamvox/stages/base.py) 中的 `AdapterAwareStage` 协议：

- `stage_id: str`：唯一逻辑阶段名，与家族声明的 `supported_adapter_stages` 一致。
- `adapter_fingerprint -> str`：使用 `compute_adapter_fingerprint(active_mounts)` 返回当前激活适配器组合指纹（纯底座固定为 `"base"`）。
- `mount_adapters(mounts)` / `unmount_adapters()` / `close()`：热切换适配器权重不重载底座模型。

每次请求准备前缀 KV 时，必须通过 `AutoregressiveStage.make_prefix_cache_key(prompt_fingerprint)` 构造包含当前 `adapter_fingerprint` 的 `PrefixCacheKey` 再调用 `prefix_cache.prepare_for_request(...)`，请求结束后在 `finally` 中调用 `prefix_cache.finish_request(succeeded=..., target_seq_ids=...)`。

### 实现 `StreamingVocoderStage` 并接入 `UnifiedStreamingPipeline`

声码器实现 [stages/vocoder.py](../streamvox/stages/vocoder.py) 的 `StreamingVocoderStage` 协议（`sample_rate`、`warmup()`、`reset(initial_state=None)`、`decode_chunk(codes_or_latent, *, frame_offset, is_final=False)`、`snapshot_state()`、`close()`），交由 `UnifiedStreamingPipeline` 托管：

```python
from streamvox.pipeline.chunking import ChunkPolicy
from streamvox.pipeline.scheduler import CancellationToken, UnifiedStreamingPipeline

# 在 runtime 初始化阶段创建唯一流水线实例，并在主加载完成后调用一次 warmup_vocoder()
pipeline = UnifiedStreamingPipeline(vocoder, max_inflight_chunks=2, thread_name_prefix="my-tts-vocoder")
pipeline.warmup_vocoder()

# 在合成阶段将生产者与分块策略交给流水线
policy = ChunkPolicy(steady_frames=4, first_chunk_frames=2)
yield from pipeline.run_stream(
    frame_producer=produce_frames,  # (CancellationToken) -> Iterator[np.ndarray]
    chunk_policy=policy,
    initial_vocoder_state=vocoder_state,
    telemetry=telemetry,
    stream_started_at=request_started,
)
```

在 GPU 环境下，声码器应使用独立的 `CudaStream` 与主干 `llama.cpp` 并发；提前关闭生成器或抛出异常时，`UnifiedStreamingPipeline` 会自动置位 `CancellationToken`、取消排队解码并等待在途任务完全排空后才释放请求锁。

## 4. 实现 `ModelRuntime`

`ModelRuntime` 协议定义于 [families/base.py](../streamvox/families/base.py)，核心成员如下：

| 成员 | 职责与契约 |
| --- | --- |
| `model_name: str` / `sample_rate: int` | 模型标识与输出采样率。 |
| `runtime_info: RuntimeInfo` | 包含 `model`、`family`、`bundle_loaded`、`asset_count`、`compat_fingerprint`（用于校验 LoRA 底座匹配）与诊断 `metadata`（`dict[str, str]`）。 |
| `backend_status: BackendStatus` | 初始化阶段构造的静态后端事实快照，供 `engine.actual_backends` 在 O(1) 时间内返回，**禁止热路径反射**。 |
| `warmup_for_init() -> None` | 最小合法预热；失败时必须自行调用 `shutdown()` 释放已分配资源后再上抛异常。 |
| `mount_adapters(mounts)` | 线程安全热切换跨 Stage 适配器组合。 |
| `preload_adapters(mounts)` | 将适配器预载入各 Stage 的 `GgufAdapterPool` / `OrtLoraManager` LRU 池。 |
| `evict_adapter(voice_id)` | 若目标音色正处于激活态则先卸载，再从适配器池驱逐其关联句柄。 |
| `shutdown() -> None` | **幂等且严格逆序释放**：停止活动流 → `pipeline.close()`（含声码器）→ 清理 `PrefixKVCache` → 释放 `Stage`/Context → 释放 `GgufAdapterPool`/`OrtLoraManager` → 释放 `LlamaModel` → 释放 `GpuLinearOps` 与 `CudaStream`。 |

设备解析统一通过 `select_llama_backend(target=..., strict_explicit=True)` 和 `select_onnx_backend(target=...)` 完成，并在 CPU 模式下复用 `resolve_cpu_thread_plan()` 避免超线程与能效核争抢。[backends/device.py](../streamvox/backends/device.py)

## 5. 实现 `BaseModelFamily`

`BaseModelFamily` 保持极薄：只负责规格、硬件建议、参数归一化、L1 音色提取（返回标准 `VoiceProfile`）与合成编排。无需再编写私有 Prompt 序列化器——热特征存入 `VoiceProfile.prompt_arrays`（`dict[str, np.ndarray]`，自动以 Safetensors 零拷贝落盘）与 `prompt_meta`（JSON），冷参考波形通过 `build_voice_reference()` 存入 `references`。

```python
# filepath: streamvox/families/my_tts/family.py
from __future__ import annotations

from pathlib import Path
from typing import Iterator, Literal, Sequence

import numpy as np

from ...assets.prompt_audio import build_voice_reference, load_and_resample_audio
from ...assets.voice_bundle import VoiceProfile, validate_voice_id
from ...hardware import ModelFootprintProfile
from ...pipeline.telemetry import StreamTelemetry
from ...stages.base import MountedAdapter
from ..base import ModelRuntime, RuntimeRequest
from ..text_processing import TextPreprocessConfig
from .runtime import MyTTSRuntime
from .spec import MY_TTS_1B_SPEC


class MyTTS1BGGUFFamily:
    """示例薄模型家族声明（满足 BaseModelFamily 协议）。"""

    model_name: str = MY_TTS_1B_SPEC.model_name
    required_backends: tuple[Literal["llama", "onnx"], ...] = ("llama", "onnx")
    supported_adapter_stages: tuple[str, ...] = ("backbone",)

    def get_hardware_profile(self) -> ModelFootprintProfile:
        return ModelFootprintProfile(
            profile_id="my-tts-1b-q8-fp16",
            parameter_billion=MY_TTS_1B_SPEC.parameter_billion,
            quantization="gguf(q8_0)+onnx(fp16)",
            min_vram_gb=MY_TTS_1B_SPEC.min_vram_gb,
            recommended_vram_gb=MY_TTS_1B_SPEC.recommended_vram_gb,
            min_ram_gb=MY_TTS_1B_SPEC.min_ram_gb,
            recommended_ram_gb=MY_TTS_1B_SPEC.recommended_ram_gb,
            notes="示例 1B 模型资源档位。",
        )

    def get_text_preprocess_config(self) -> TextPreprocessConfig | None:
        return None

    def load_runtime(self, request: RuntimeRequest) -> MyTTSRuntime:
        return MyTTSRuntime(
            model_dir=Path(request.model_dir),
            execution_plan=request.execution_plan,
            n_ctx=request.n_ctx,
            verify_model_sha256=request.verify_model_sha256,
            fast_verify=request.fast_verify,
        )

    def create_voice(
        self,
        runtime: ModelRuntime,
        *,
        voice_id: str,
        sample_rate: int | list[int],
        audio_path: str | list[str] | None = None,
        audio_data: np.ndarray | list[np.ndarray] | None = None,
        prompt_text: str | list[str] | None = None,
    ) -> VoiceProfile:
        if not isinstance(runtime, MyTTSRuntime):
            raise TypeError("需要 MyTTSRuntime 实例。")
        cleaned_id = validate_voice_id(voice_id)
        if any(isinstance(v, list) for v in (sample_rate, audio_path, audio_data, prompt_text)):
            raise ValueError("my-tts 仅支持单条参考音频。")
        wav = load_and_resample_audio(
            audio_path=audio_path,
            audio_data=audio_data,
            sample_rate=None if audio_path is not None else int(sample_rate),  # type: ignore[arg-type]
            target_sample_rate=runtime.sample_rate,
        )
        speaker_emb = runtime.encode_reference(wav)
        return VoiceProfile(
            voice_id=cleaned_id,
            model=self.model_name,
            kind="prompt",
            sample_rate=runtime.sample_rate,
            prompt_arrays={"speaker_embedding": np.ascontiguousarray(speaker_emb, dtype=np.float32)},
            prompt_meta={"prompt_text": prompt_text},
            references=(build_voice_reference(audio=wav, sample_rate=runtime.sample_rate, index=0, prompt_text=prompt_text),),
            base_compat_fingerprint=runtime.runtime_info.compat_fingerprint,
        )

    def create_default_voice(self, runtime: ModelRuntime) -> VoiceProfile | None:
        # 若支持无参考文本生成或声音设计，返回默认 VoiceProfile；否则返回 None
        _ = runtime
        return None

    def normalize_synthesize_kwargs(self, **model_kwargs: object) -> dict[str, object]:
        # 严格校验白名单、布尔排除、有限浮点及范围约束
        allowed = {"max_length", "min_length", "remove_meaningless_chars", "temperature", "seed"}
        return {k: v for k, v in model_kwargs.items() if k in allowed and v is not None}

    def synthesize(
        self,
        runtime: ModelRuntime,
        *,
        text: str,
        voice: VoiceProfile,
        adapters: Sequence[MountedAdapter] = (),
        telemetry: StreamTelemetry | None = None,
        **normalized_kwargs: object,
    ) -> Iterator[np.ndarray]:
        if not isinstance(runtime, MyTTSRuntime):
            raise TypeError("需要 MyTTSRuntime 实例。")
        yield from runtime.synthesize_stream(
            text=text,
            voice=voice,
            adapters=adapters,
            telemetry=telemetry,
            **normalized_kwargs,
        )
```

参考内置家族实现：[Qwen3](../streamvox/families/qwen3/family.py) · [S2-Pro](../streamvox/families/s2_pro/family.py) · [Breeze](../streamvox/families/breeze/family.py) · [VoxCPM2](../streamvox/families/voxcpm2/family.py) · [MOSS](../streamvox/families/moss_tts_nano/family.py)

## 6. 独立冒烟与注册到 `builtin.py`

开发阶段先通过独立 `FamilyRegistry` 从完整 `TTSEngine` 入口做本地验证：

```python
from streamvox import TTSEngine
from streamvox.families.my_tts import MyTTS1BGGUFFamily
from streamvox.families.registry import FamilyRegistry

registry = FamilyRegistry()
registry.register(MyTTS1BGGUFFamily())

with TTSEngine(model="ckpts/my-tts-1b-gguf", device="cpu", registry=registry) as engine:
    voice = engine.create_voice(
        voice_id="smoke",
        audio_path="reference.wav",
        prompt_text="参考音频的实际内容。",
        persist=False,
    )
    for chunk in engine.stream("这是一段五层架构接入检查。", voice=voice):
        print(chunk.shape, chunk.dtype)
```

验证通过后，在 [streamvox/families/builtin.py](../streamvox/families/builtin.py) 中导入并加入 `builtin_families` 元组：

```python
# filepath: streamvox/families/builtin.py
builtin_families = (
    Qwen3TTSClone06BFamily(),
    Qwen3TTSClone17BFamily(),
    S2Pro4BGGUFFamily(),
    BreezeTTS2GGUFFamily(),
    VoxCPM2Family(),
    MossTTSNanoFamily(),
    MyTTS1BGGUFFamily(),
)
```

随后通过 `default_registry` 核对注册结果：

```python
from streamvox.families import default_registry

assert "my-tts-1b-gguf" in default_registry.list_models()
```

## 7. 自动下载与打包接入

- **自动下载映射**：准备好含 `manifest.json` 与完整许可材料的远端仓库后，在 [streamvox/assets/manifests.py](../streamvox/assets/manifests.py) 的 `DEFAULT_MODELSCOPE_REPOS` 添加映射即可接入自动快照下载与固定版本下载。[download.py](../streamvox/assets/download.py) · [pinned_download.py](../streamvox/assets/pinned_download.py)
- **打包边界**：`pyproject.toml` 会自动收集 `streamvox.*` 模块与 `streamvox/families/config/*.yaml`。运行依赖保持**无 PyTorch 边界**，离线导出与参考对拍脚本置于 `tools/` 下的独立环境。新增第三方衍生代码或权重需同步更新 [模型许可](model-licenses.md) 与 [第三方声明](../THIRD_PARTY_NOTICES.md)。发行流程见 [发行构建](development.md#发行构建)。

## 8. 接入测试清单

新模型合入 `dev` 前，建议至少覆盖以下自动化测试与实机验证：

1. **注册与初始化**：`FamilyRegistry` 检索、`RuntimeRequest` 字段透传（含 `precision`、`fast_verify`、`n_ctx`）、初始化中途失败资源回收、`warmup_for_init()` 异常清理、`shutdown()` 幂等性。
2. **显式后端与精度门禁**：`actual_backends` 静态快照准确、显式请求后端不可用时拒绝静默回退、`STRICT_FP32` / `LOSSLESS` / `NATIVE_BF16` 行为符合声明。[显式后端测试](../tests/test_explicit_backend.py)
3. **音色与 LoRA 契约**：`create_voice` / `register_voice` / `preload_voice` / `evict_voice_adapters`、非法 `stage_id` 拒绝、多 `AdapterMount` 叠加与 `scale` 控制、切换 LoRA 或调整 `scale` 后 `PrefixKVCache` 严格防污染隔离。[资产层测试](../tests/test_assets_layer.py) · [集成测试](../tests/test_engine_integration.py)
4. **流式输出与取消**：`float32` 连续块顺序与采样率一致、提前 `stream.close()` 或生产/声码器任一侧异常时可靠排空在途任务并释放锁、`last_telemetry` 指标完整。[开放运行契约测试](../tests/test_open_source_runtime.py) · [阶段与流水线测试](../tests/test_stages_pipeline.py)
5. **真机数值与性能验收**：在目标硬件执行真实合成、数值门禁对拍、听感核查及首包/RTF/显存记录，注明[测试条件与验收范围](development.md#历史数据与验收范围)。
