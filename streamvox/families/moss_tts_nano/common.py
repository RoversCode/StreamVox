"""提供 MOSS-TTS-Nano 资产解析、GGUF 自动探测、CPU 物理核分区与音频规整工具。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from ...assets.prompt_audio import resample_channel
from ...backends.device import CpuTopology, default_llama_bin_root, detect_cpu_topology
from ...stages.base import MountedAdapter
from .spec import MossTTSNanoConfig

SAMPLE_MODE_GREEDY = "greedy"
SAMPLE_MODE_FIXED = "fixed"
SAMPLE_MODE_FULL = "full"

MANIFEST_CANDIDATE_RELATIVE_PATHS: tuple[str, ...] = (
    "browser_poc_manifest.json",
    "MOSS-TTS-Nano-100M-ONNX/browser_poc_manifest.json",
)


@dataclass(frozen=True, slots=True)
class MossOnnxBundle:
    """MOSS ONNX 资产包只读路径与元数据快照。

    Args:
        asset_root: 模型 bundle 下的 ``ckpt`` 根目录。
        manifest_path: ``browser_poc_manifest.json`` 绝对路径。
        manifest_dir: 清单所在目录，用于解析相对资源路径。
        manifest: 解析后的浏览器清单字典。
        tts_meta_path: TTS 元数据文件路径。
        codec_meta_path: 声码器元数据文件路径。
        tts_meta: TTS 元数据字典。
        codec_meta: 声码器元数据字典。
        tokenizer_path: SentencePiece ``tokenizer.model`` 绝对路径。
    """

    asset_root: Path
    manifest_path: Path
    manifest_dir: Path
    manifest: dict[str, Any]
    tts_meta_path: Path
    codec_meta_path: Path
    tts_meta: dict[str, Any]
    codec_meta: dict[str, Any]
    tokenizer_path: Path


@dataclass(frozen=True, slots=True)
class MossGgufAssets:
    """离线转换产出的 MOSS ``starcoder2`` GGUF 与外置嵌入/头资产集合。

    Args:
        gguf_dir: 存放 GGUF 产物的目录。
        global_gguf: 12 层 Global Transformer ``starcoder2`` GGUF 路径。
        local_gguf: 1 层 Local Transformer ``starcoder2`` GGUF 路径。
        embeddings_path: 外置嵌入表与 17 个输出头 Safetensors 路径。
        meta_path: 转换元数据 JSON 路径。
        meta: 解析后的元数据字典。
    """

    gguf_dir: Path
    global_gguf: Path
    local_gguf: Path
    embeddings_path: Path
    meta_path: Path
    meta: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MossCpuThreadPartition:
    """MOSS 生产者（LLM）与消费者（Codec）在 CPU 端的性能核分区方案。

    业务意图：
    旧实现在 CPU 推理时同时放任 LLM 线程和 Codec 线程各自抢占全部逻辑核，并关闭
    ``allow_spinning``，导致双线程核争抢与微算子休眠唤醒抖动。按性能核（P 核）分区
    可确保流水线双线程各占独立物理核，避免跨能效核屏障拖慢每个 token。
    """

    llm_threads: int
    llm_batch_threads: int
    codec_threads: int
    performance_cores: int


def resolve_manifest_path(asset_root: Path) -> Path:
    """在 ``ckpt`` 根目录下定位 ``browser_poc_manifest.json``。

    Args:
        asset_root: 模型 ``ckpt`` 目录或直接包含清单的目录。

    Returns:
        找到的清单绝对路径。

    Raises:
        FileNotFoundError: 所有候选路径均不存在时抛出。
    """
    root = Path(asset_root).expanduser().resolve()
    tried: list[str] = []
    for rel in MANIFEST_CANDIDATE_RELATIVE_PATHS:
        candidate = (root / rel).resolve()
        tried.append(str(candidate))
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"未找到 MOSS browser_poc_manifest.json，已尝试：{', '.join(tried)}")


def load_moss_onnx_bundle(asset_root: Path) -> MossOnnxBundle:
    """读取 MOSS 清单、TTS/Codec 元数据与 SentencePiece 分词器路径。

    Args:
        asset_root: 模型 ``ckpt`` 根目录。

    Returns:
        已完成路径解析的 ``MossOnnxBundle`` 实例。

    Raises:
        FileNotFoundError: 清单、元数据文件或分词器文件缺失时抛出。
    """
    manifest_path = resolve_manifest_path(asset_root)
    manifest_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    model_files = manifest["model_files"]
    tts_meta_path = (manifest_dir / Path(model_files["tts_meta"])).resolve()
    codec_meta_path = (manifest_dir / Path(model_files["codec_meta"])).resolve()
    tokenizer_path = (manifest_dir / Path(str(model_files.get("tokenizer_model", "tokenizer.model")))).resolve()

    if not tts_meta_path.is_file():
        raise FileNotFoundError(f"缺少 MOSS TTS 元数据文件：{tts_meta_path}")
    if not codec_meta_path.is_file():
        raise FileNotFoundError(f"缺少 MOSS Codec 元数据文件：{codec_meta_path}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"缺少 MOSS SentencePiece 分词器：{tokenizer_path}")

    return MossOnnxBundle(
        asset_root=Path(asset_root).expanduser().resolve(),
        manifest_path=manifest_path,
        manifest_dir=manifest_dir,
        manifest=manifest,
        tts_meta_path=tts_meta_path,
        codec_meta_path=codec_meta_path,
        tts_meta=json.loads(tts_meta_path.read_text(encoding="utf-8")),
        codec_meta=json.loads(codec_meta_path.read_text(encoding="utf-8")),
        tokenizer_path=tokenizer_path,
    )


def _try_load_gguf_assets_from_dir(candidate_dir: Path, config: MossTTSNanoConfig) -> MossGgufAssets | None:
    """检查单个目录是否齐备 MOSS GGUF 四件套，齐备时返回结构化资产对象。"""
    if not candidate_dir.is_dir():
        return None
    global_path = (candidate_dir / config.gguf_global_filename).resolve()
    local_path = (candidate_dir / config.gguf_local_filename).resolve()
    emb_path = (candidate_dir / config.gguf_embeddings_filename).resolve()
    meta_path = (candidate_dir / config.gguf_meta_filename).resolve()
    if not (global_path.is_file() and local_path.is_file() and emb_path.is_file() and meta_path.is_file()):
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return MossGgufAssets(
        gguf_dir=candidate_dir.resolve(),
        global_gguf=global_path,
        local_gguf=local_path,
        embeddings_path=emb_path,
        meta_path=meta_path,
        meta=meta if isinstance(meta, dict) else {},
    )


def discover_moss_gguf_assets(
    asset_root: Path,
    *,
    config: MossTTSNanoConfig | None = None,
    explicit_dir: Path | None = None,
    variants: Mapping[str, Path] | None = None,
) -> MossGgufAssets | None:
    """自动探测或按显式路径加载 MOSS ``starcoder2`` GGUF 四件套。

    Args:
        asset_root: 模型 ``ckpt`` 根目录。
        config: 可选配置对象，用于定制四件套文件名。
        explicit_dir: 调用方显式指定的 GGUF 资产目录；指定但缺件时直接抛错，防止静默降级。
        variants: ``validate_local_bundle`` 返回的可选变体映射表。

    Returns:
        检测到完整 GGUF 四件套时返回 ``MossGgufAssets``，否则返回 ``None``（走存量 ONNX 路径）。

    Raises:
        FileNotFoundError: 显式指定了 ``explicit_dir`` 但缺少任意必需文件时抛出。
    """
    cfg = config or MossTTSNanoConfig()
    if explicit_dir is not None:
        resolved = Path(explicit_dir).expanduser().resolve()
        assets = _try_load_gguf_assets_from_dir(resolved, cfg)
        if assets is None:
            raise FileNotFoundError(
                f"显式指定的 MOSS GGUF 目录缺少必需四件套"
                f"（{cfg.gguf_global_filename}, {cfg.gguf_local_filename}, "
                f"{cfg.gguf_embeddings_filename}, {cfg.gguf_meta_filename}）：{resolved}"
            )
        return assets

    root = Path(asset_root).expanduser().resolve()
    candidates: list[Path] = [
        root / "gguf",
        root / "MOSS-TTS-Nano-100M-GGUF",
        root / cfg.tts_dirname / "gguf",
        root / cfg.tts_dirname,
        root,
    ]
    if variants:
        for path in variants.values():
            if path.name == cfg.gguf_global_filename:
                candidates.insert(0, path.parent)

    seen: set[Path] = set()
    for candidate in candidates:
        resolved_cand = candidate.resolve()
        if resolved_cand in seen:
            continue
        seen.add(resolved_cand)
        assets = _try_load_gguf_assets_from_dir(resolved_cand, cfg)
        if assets is not None:
            return assets
    return None


def compute_moss_compat_fingerprint(
    bundle: MossOnnxBundle, gguf_assets: MossGgufAssets | None = None, *, native: bool = False
) -> str:
    """生成 MOSS 底座架构兼容性指纹，用于校验 L2 LoRA 音色包是否匹配当前底模。

    Args:
        bundle: 已加载的 MOSS ONNX 元数据集合。
        gguf_assets: 可选 GGUF 资产对象，用于区分 ``starcoder2`` 与存量 ONNX 底座格式。

    Returns:
        64 位十六进制 SHA256 兼容性指纹。
    """
    model_cfg = bundle.tts_meta.get("model_config", {})
    payload = {
        "family": "moss-tts-nano",
        "backend_arch": "moss_mlx" if native else "starcoder2" if gguf_assets is not None else "moss_onnx",
        "hidden_size": int(model_cfg.get("hidden_size", 768)),
        "global_layers": int(model_cfg.get("global_layers", 12)),
        "global_heads": int(model_cfg.get("global_heads", 12)),
        "local_layers": int(model_cfg.get("local_layers", 1)),
        "local_heads": int(model_cfg.get("local_heads", 12)),
        "n_vq": int(model_cfg.get("n_vq", 16)),
        "vocab_size": int(model_cfg.get("vocab_size", 16384)),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def resolve_moss_cpu_thread_partition(
    *,
    is_llm_gpu: bool,
    is_codec_gpu: bool,
    topology: CpuTopology | None = None,
) -> MossCpuThreadPartition:
    """按宿主机性能核（P 核）数量为 MOSS 的 LLM 与 Codec 分配互不争抢的线程数。

    Args:
        is_llm_gpu: LLM 阶段是否运行在 GPU 后端。
        is_codec_gpu: Codec 解码阶段是否运行在 GPU 后端。
        topology: 可选注入的 CPU 拓扑快照，缺省自动探测并缓存。

    Returns:
        包含 LLM 解码/批处理线程数与 Codec 线程数的 ``MossCpuThreadPartition``。
    """
    topo = detect_cpu_topology() if topology is None else topology
    perf_cores = max(1, int(topo.performance_cores))

    if is_llm_gpu and is_codec_gpu:
        return MossCpuThreadPartition(
            llm_threads=max(1, min(4, perf_cores)),
            llm_batch_threads=max(1, min(4, perf_cores)),
            codec_threads=1,
            performance_cores=perf_cores,
        )

    if is_llm_gpu and not is_codec_gpu:
        codec_threads = max(1, min(perf_cores, 6))
        return MossCpuThreadPartition(
            llm_threads=max(1, min(4, perf_cores)),
            llm_batch_threads=max(1, min(4, perf_cores)),
            codec_threads=codec_threads,
            performance_cores=perf_cores,
        )

    if not is_llm_gpu and is_codec_gpu:
        return MossCpuThreadPartition(
            llm_threads=perf_cores,
            llm_batch_threads=perf_cores,
            codec_threads=1,
            performance_cores=perf_cores,
        )

    # LLM 与 Codec 同在 CPU 异步重叠时，按 P 核分区避免两线程各自占满全部核造成上下文切换颠簸。
    if perf_cores == 1:
        llm_threads, codec_threads = 1, 1
    elif perf_cores <= 3:
        codec_threads = 1
        llm_threads = perf_cores - 1
    else:
        codec_threads = max(2, perf_cores // 4)
        llm_threads = max(2, perf_cores - codec_threads)

    return MossCpuThreadPartition(
        llm_threads=llm_threads,
        llm_batch_threads=llm_threads,
        codec_threads=codec_threads,
        performance_cores=perf_cores,
    )


def _resolve_worktree_bin_dir(repo_root: Path) -> Path | None:
    """若当前目录为 git worktree，解析主仓库下的 ``streamvox/bin`` 目录。"""
    dot_git = repo_root / ".git"
    if not dot_git.is_file():
        return None
    text = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
    if not text.lower().startswith("gitdir:"):
        return None
    gitdir = Path(text.split(":", 1)[1].strip())
    if not gitdir.is_absolute():
        gitdir = (repo_root / gitdir).resolve()
    if gitdir.parent.name != "worktrees" or gitdir.parent.parent.name != ".git":
        return None
    return gitdir.parent.parent.parent / "streamvox" / "bin"


def resolve_llama_bin_dir(explicit_dir: Path | None = None) -> Path | None:
    """定位包含 ``llama.dll`` / ``libllama.so`` 的目录，兼容独立 git worktree 缺少未跟踪 ``bin/`` 的场景。

    Args:
        explicit_dir: 可选显式动态库目录。

    Returns:
        存在原生库时返回目录路径；未找到时返回 ``None`` 交由底层默认报错。
    """
    candidates: list[Path] = []
    if explicit_dir is not None:
        candidates.append(Path(explicit_dir))
    env_bin = os.environ.get("STREAMVOX_LLAMA_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.append(default_llama_bin_root())

    worktree_bin = _resolve_worktree_bin_dir(Path(__file__).resolve().parents[3])
    if worktree_bin is not None:
        candidates.append(worktree_bin)

    exe_path = Path(sys.executable).resolve()
    for parent in exe_path.parents[:5]:
        candidates.append(parent / "streamvox" / "bin")

    lib_names = ("llama.dll", "libllama.so", "libllama.dylib")
    for cand in candidates:
        if cand.is_dir() and any((cand / name).is_file() for name in lib_names):
            return cand.resolve()
    return None


def normalize_sample_mode(raw_sample_mode: str | None, raw_do_sample: bool = True) -> str:
    """归一化 MOSS 本地帧采样模式名称。

    Args:
        raw_sample_mode: 配置或外部传入的采样模式字符串。
        raw_do_sample: 是否允许随机采样。

    Returns:
        归一化后的标准模式字符串（``greedy`` / ``fixed`` / ``full``）。
    """
    normalized = str(raw_sample_mode or "").strip().lower()
    if normalized in {SAMPLE_MODE_GREEDY, SAMPLE_MODE_FIXED, SAMPLE_MODE_FULL}:
        return normalized
    if normalized == "mixed3":
        return SAMPLE_MODE_FIXED if raw_do_sample else SAMPLE_MODE_GREEDY
    return SAMPLE_MODE_FIXED if raw_do_sample else SAMPLE_MODE_GREEDY


def merge_audio_channels_to_mono(audio: np.ndarray) -> np.ndarray:
    """将声码器输出的多声道或一维波形规整为连续 1D ``float32`` 单声道 PCM。

    Args:
        audio: 声码器输出的原始波形数组（1D 或 2D）。

    Returns:
        一维连续 ``float32`` 单声道波形。

    Raises:
        ValueError: 输入维度大于 2 时抛出。
    """
    array = np.asarray(audio, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if array.ndim == 1:
        return np.ascontiguousarray(array.reshape(-1), dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"非预期的音频张量维度：{array.shape}")
    if array.shape[0] <= 8 and array.shape[0] < array.shape[1]:
        return np.ascontiguousarray(np.mean(array, axis=0, dtype=np.float32).reshape(-1), dtype=np.float32)
    return np.ascontiguousarray(np.mean(array, axis=1, dtype=np.float32).reshape(-1), dtype=np.float32)


def resample_and_match_channels(
    audio: np.ndarray,
    input_sample_rate: int,
    target_sample_rate: int,
    target_channels: int,
) -> np.ndarray:
    """将参考音频规整为 MOSS Codec Encoder 要求的 ``[1, channels, time]`` ``float32`` 张量。

    Args:
        audio: 输入波形数组（1D 或 2D）。
        input_sample_rate: 输入采样率（Hz）。
        target_sample_rate: Codec 目标采样率（Hz，MOSS 为 48000）。
        target_channels: Codec 目标声道数（MOSS 为 2）。

    Returns:
        形状为 ``(1, target_channels, time)`` 的连续 ``float32`` 数组。

    Raises:
        ValueError: 采样率非正、音频为空、维度超过 2 或声道数无法转换时抛出。
    """
    if input_sample_rate <= 0 or target_sample_rate <= 0:
        raise ValueError("采样率必须大于 0。")

    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim == 1:
        waveform = waveform.reshape(1, -1)
    elif waveform.ndim == 2:
        if waveform.shape[0] > waveform.shape[1] and waveform.shape[1] <= 8:
            waveform = waveform.T
    else:
        raise ValueError(f"不支持的参考音频维度：{waveform.shape}")

    if waveform.shape[-1] <= 0:
        raise ValueError("参考音频不能为空。")

    if int(input_sample_rate) != int(target_sample_rate):
        resampled = [
            resample_channel(channel, orig_sr=int(input_sample_rate), target_sr=int(target_sample_rate))
            for channel in waveform
        ]
        waveform = np.stack(resampled, axis=0).astype(np.float32, copy=False)

    current_channels = int(waveform.shape[0])
    if current_channels == target_channels:
        resolved = waveform
    elif current_channels == 1 and target_channels > 1:
        resolved = np.repeat(waveform, target_channels, axis=0)
    elif current_channels > 1 and target_channels == 1:
        resolved = np.mean(waveform, axis=0, keepdims=True, dtype=np.float32)
    else:
        raise ValueError(f"不支持的参考音频声道转换：{current_channels} -> {target_channels}")
    return np.ascontiguousarray(resolved.reshape(1, target_channels, -1), dtype=np.float32)


def select_stage_adapters(
    mounts: Sequence[MountedAdapter],
    *,
    supported_stages: set[str],
    supported_formats: set[str],
    runner_label: str,
) -> tuple[MountedAdapter, ...]:
    """按阶段筛选当前执行器支持的非零 LoRA 挂载，若某阶段全部格式不匹配则显式抛错。

    Args:
        mounts: 传入的完整适配器挂载序列。
        supported_stages: 当前执行器负责的阶段集合（如 ``{"global_lm", "local_lm"}``）。
        supported_formats: 当前执行器支持的格式集合（如 ``{"gguf_lora"}``）。
        runner_label: 报错信息中展示的执行器标识。

    Returns:
        过滤后匹配当前执行器支持阶段与格式的非零挂载元组。

    Raises:
        ValueError: 某负责阶段传入了非零缩放适配器，但无一匹配当前执行器支持格式时抛出。
    """
    active_by_stage: dict[str, list[MountedAdapter]] = {}
    for mount in mounts:
        if mount.stage_id not in supported_stages or round(float(mount.scale), 4) == 0.0:
            continue
        active_by_stage.setdefault(mount.stage_id, []).append(mount)

    selected: list[MountedAdapter] = []
    for stage_id, stage_mounts in active_by_stage.items():
        matched = [m for m in stage_mounts if m.format in supported_formats]
        if not matched:
            actual_formats = sorted({m.format for m in stage_mounts})
            expected_formats = sorted(supported_formats)
            raise ValueError(
                f"{runner_label} 阶段 {stage_id!r} 收到不兼容的 LoRA 格式 {actual_formats}，"
                f"当前执行模式仅支持 {expected_formats}。"
            )
        selected.extend(matched)
    return tuple(selected)


__all__ = [
    "MANIFEST_CANDIDATE_RELATIVE_PATHS",
    "MossCpuThreadPartition",
    "MossGgufAssets",
    "MossOnnxBundle",
    "SAMPLE_MODE_FIXED",
    "SAMPLE_MODE_FULL",
    "SAMPLE_MODE_GREEDY",
    "compute_moss_compat_fingerprint",
    "discover_moss_gguf_assets",
    "load_moss_onnx_bundle",
    "merge_audio_channels_to_mono",
    "normalize_sample_mode",
    "resample_and_match_channels",
    "resolve_llama_bin_dir",
    "resolve_manifest_path",
    "resolve_moss_cpu_thread_partition",
    "select_stage_adapters",
]
