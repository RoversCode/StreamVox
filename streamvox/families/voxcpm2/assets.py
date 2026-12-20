"""解析 VoxCPM2-GGUF 本地运行资产、可选 CUDA BF16 变体、只读词嵌入表与轻量投影算子。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np

from ...assets.bfloat import BFloatTable, open_table

from ...stages.gpu_ops import GpuLinearOps


# 注册到 GpuLinearOps 时的标准线性层名称常量，确保运行期与单元测试引用一致。
LINEAR_ENC_TO_LM = "enc_to_lm_proj"
LINEAR_LM_TO_DIT = "lm_to_dit_proj"
LINEAR_RES_TO_DIT = "res_to_dit_proj"
LINEAR_FUSION_CONCAT = "fusion_concat_proj"
LINEAR_FSQ_IN = "fsq_layer_in_proj"
LINEAR_FSQ_OUT = "fsq_layer_out_proj"
LINEAR_STOP_PROJ = "stop_proj"
LINEAR_STOP_HEAD = "stop_head"


@dataclass(frozen=True, slots=True)
class EmbeddingResourceMetadata:
    """描述独立外置词嵌入表文件的元信息与 muP 缩放策略。

    Args:
        name: 嵌入权重名称（通常为 ``base_lm.embed_tokens``）。
        weight_path: 本地 ``.npy`` 权重文件绝对路径。
        dtype: 落盘权重数据类型名称。
        vocab_size: 词表行数。
        hidden_size: 隐藏维度列数。
        use_mup: 是否在查表后乘以 ``scale_emb``。
        scale_emb: muP 缩放系数。
    """

    name: str
    weight_path: str
    dtype: str
    vocab_size: int
    hidden_size: int
    use_mup: bool
    scale_emb: float

    def to_dict(self) -> dict[str, object]:
        """导出为可 JSON 序列化的字典。"""
        return asdict(self)


class MMapEmbeddingTable:
    """基于 ``np.load(..., mmap_mode="r")`` 的只读零复制词嵌入查表器。

    Args:
        metadata: 词嵌入表的维度、路径与缩放元数据。
    """

    def __init__(self, metadata: EmbeddingResourceMetadata) -> None:
        self.metadata = metadata
        self.weight: np.ndarray | BFloatTable | None = open_table(Path(metadata.weight_path))
        if isinstance(self.weight, BFloatTable) != (metadata.dtype == "bfloat16"):
            raise ValueError("VoxCPM2 嵌入表与存储标记不符")
        expected_shape = (int(metadata.vocab_size), int(metadata.hidden_size))
        if self.weight.shape != expected_shape:
            actual_shape = self.weight.shape
            self.close()
            raise ValueError(f"embedding shape mismatch: expected {expected_shape}, got {actual_shape}")

    def lookup(self, token_ids: np.ndarray) -> np.ndarray:
        """按 token ID 数组查表返回连续 ``float32`` 词嵌入并应用官方 muP 缩放。

        Args:
            token_ids: 一维或二维整数 token ID 数组。

        Returns:
            末维为 ``hidden_size`` 的连续 ``float32`` 数组。

        Raises:
            RuntimeError: 嵌入表已关闭时抛出。
        """
        if self.weight is None:
            raise RuntimeError("MMapEmbeddingTable 已经关闭。")
        indices = np.asarray(token_ids, dtype=np.int64)
        embed = np.asarray(self.weight[indices], dtype=np.float32)
        if self.metadata.use_mup:
            embed = embed * np.float32(self.metadata.scale_emb)
        return np.ascontiguousarray(embed, dtype=np.float32)

    def close(self) -> None:
        """释放只读内存映射视图引用，允许幂等调用。"""
        self.weight = None


@dataclass(frozen=True, slots=True)
class LinearAssetSpec:
    """描述单个轻量线性层的权重与可选偏置文件路径。"""

    weight_path: Path
    bias_path: Path | None


@dataclass(frozen=True, slots=True)
class FsqAssetSpec:
    """描述 FSQ 标量量化层的输入/输出投影权重路径与量化缩放系数。"""

    in_proj: LinearAssetSpec
    out_proj: LinearAssetSpec
    scale: float


@dataclass(frozen=True, slots=True)
class StopPredictorAssetSpec:
    """描述停止预测头的隐层投影与二分类输出头路径。"""

    stop_proj: LinearAssetSpec
    stop_head: LinearAssetSpec


@dataclass(frozen=True, slots=True)
class VoxCPM2AssetManifest:
    """聚合 VoxCPM2-GGUF 运行期所需的全部资产路径、可选优化变体与模型超参。"""

    ckpt_root: Path
    tokenizer_path: Path
    embedding_metadata: EmbeddingResourceMetadata
    base_lm_gguf_path: Path
    residual_lm_gguf_path: Path
    locenc_onnx_path: Path
    locdit_onnx_path: Path
    audio_encoder_onnx_path: Path
    audio_decoder_stateful_onnx_path: Path
    audio_vae_export_metadata_path: Path
    patch_size: int
    latent_dim: int
    chunk_size: int
    decode_chunk_size: int
    audio_encode_sample_rate: int
    audio_output_sample_rate: int
    audio_start_token: int
    ref_audio_start_token: int
    ref_audio_end_token: int
    enc_to_lm_proj: LinearAssetSpec
    lm_to_dit_proj: LinearAssetSpec
    res_to_dit_proj: LinearAssetSpec
    fusion_concat_proj: LinearAssetSpec
    fsq_layer: FsqAssetSpec
    stop_predictor: StopPredictorAssetSpec
    locenc_variants: dict[str, Path]
    locdit_variants: dict[str, Path]
    locdit_fixed_slot_onnx_path: Path | None = None


def _linear_spec(root: Path, name: str, *, has_bias: bool = True) -> LinearAssetSpec:
    """按 ``ckpt/asset/<name>.{weight,bias}.npy`` 约定构造线性层资产规格。"""
    asset_root = root / "asset"
    return LinearAssetSpec(
        weight_path=asset_root / f"{name}.weight.npy",
        bias_path=(asset_root / f"{name}.bias.npy") if has_bias else None,
    )


def _discover_onnx_variant_map(
    base_path: Path,
    *,
    bundle_variants: Mapping[str, Path] | None = None,
) -> dict[str, Path]:
    """收集默认 ONNX 路径及同目录或清单声明的可选 ``*.cuda_bf16.onnx`` 变体。"""
    variants: dict[str, Path] = {"default": base_path}
    bf16_name = f"{base_path.stem}.cuda_bf16{base_path.suffix}"
    sibling_bf16 = base_path.with_name(bf16_name)
    if sibling_bf16.is_file():
        variants["cuda_bf16"] = sibling_bf16
        return variants
    if not bundle_variants:
        return variants
    for candidate in bundle_variants.values():
        path = Path(candidate)
        if path.name == bf16_name and path.is_file():
            variants["cuda_bf16"] = path
            return variants
    return variants


def _discover_fixed_slot_locdit(
    root: Path,
    *,
    bundle_variants: Mapping[str, Path] | None = None,
) -> Path | None:
    """探测可选的 Fixed-Slot LocDiT ONNX 图，供 CUDA Graph 零重捕 LoRA 模式使用。"""
    candidates = (
        root / "locdit_estimator.fixed_slot.onnx",
        root / "locdit_estimator_fixed_slot.onnx",
    )
    for path in candidates:
        if path.is_file():
            return path
    if not bundle_variants:
        return None
    for candidate in bundle_variants.values():
        path = Path(candidate)
        if "locdit" in path.name and "fixed_slot" in path.name and path.suffix == ".onnx" and path.is_file():
            return path
    return None


def _validate_manifest_files(manifest: VoxCPM2AssetManifest) -> None:
    """在初始化最早期集中验证必需运行资产，避免半初始化状态。"""
    required = [
        manifest.base_lm_gguf_path,
        manifest.residual_lm_gguf_path,
        manifest.locenc_onnx_path,
        manifest.locdit_onnx_path,
        manifest.audio_encoder_onnx_path,
        manifest.audio_decoder_stateful_onnx_path,
        manifest.audio_vae_export_metadata_path,
        Path(manifest.embedding_metadata.weight_path),
        manifest.tokenizer_path / "tokenizer.json",
    ]
    linears = (
        manifest.enc_to_lm_proj,
        manifest.lm_to_dit_proj,
        manifest.res_to_dit_proj,
        manifest.fusion_concat_proj,
        manifest.fsq_layer.in_proj,
        manifest.fsq_layer.out_proj,
        manifest.stop_predictor.stop_proj,
        manifest.stop_predictor.stop_head,
    )
    for spec in linears:
        required.append(spec.weight_path)
        if spec.bias_path is not None:
            required.append(spec.bias_path)

    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"missing voxcpm2-gguf assets: {missing}")


def language_model_files(root: Path, declared) -> tuple[Path, Path]:
    """允许开发者用完整 BF16 对照。只有清单中声明了两份文件时才切换。"""
    files = set(declared)
    standard = root / "base_lm_q8_0.gguf", root / "residual_lm_q8_0.gguf"
    reference = root / "base_lm.bf16.gguf", root / "residual_lm.bf16.gguf"
    if not files.intersection(reference):
        return standard
    if files.intersection(standard) or not files.issuperset(reference):
        raise ValueError("VoxCPM2 需要同精度的两份语言模型")
    return reference


def load_voxcpm2_asset_manifest(
    ckpt_root: str | Path,
    *,
    native: Mapping[str, Path] | None = None,
    declared_files: tuple[Path, ...] = (),
    bundle_variants: Mapping[str, Path] | None = None,
) -> VoxCPM2AssetManifest:
    """从标准 ``ckpt/`` 目录加载并校验 VoxCPM2-GGUF 运行资产清单。

    Args:
        ckpt_root: 模型包内的 ``ckpt`` 目录路径。
        bundle_variants: 可选来自 ``validate_local_bundle`` 的旁路加速变体索引。

    Returns:
        校验通过的 ``VoxCPM2AssetManifest`` 实例。

    Raises:
        FileNotFoundError: 任意必需权重、词表或元数据文件缺失时抛出。
    """
    root = Path(ckpt_root).resolve()
    tokenizer_dir = root / "tokenizer"
    config = json.loads((tokenizer_dir / "config.json").read_text(encoding="utf-8"))
    tokenizer_json = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
    audio_metadata_path = root / "audio_vae_metadata.json"
    audio_metadata = json.loads(audio_metadata_path.read_text(encoding="utf-8"))

    # 词嵌入元数据强制重写为当前目录内的绝对路径，避免残留导出机路径。
    embedding_json = root / "embedding" / "base_lm_embed_tokens.json"
    embedding_payload = json.loads(embedding_json.read_text(encoding="utf-8"))
    embedding_payload["weight_path"] = str((root / "embedding" / "base_lm_embed_tokens.npy").resolve())

    native = native or {}
    locenc_path = native.get("vox_locenc", root / "locenc.onnx")
    locdit_path = native.get("vox_locdit", root / "locdit_estimator.onnx")
    vocab = tokenizer_json["model"]["vocab"]

    base_path, residual_path = language_model_files(root, declared_files)
    manifest = VoxCPM2AssetManifest(
        ckpt_root=root,
        tokenizer_path=tokenizer_dir,
        embedding_metadata=EmbeddingResourceMetadata(**embedding_payload),
        base_lm_gguf_path=base_path,
        residual_lm_gguf_path=residual_path,
        locenc_onnx_path=locenc_path,
        locdit_onnx_path=locdit_path,
        audio_encoder_onnx_path=native.get("vox_encoder", root / "audio_vae_encoder_fp16.onnx"),
        audio_decoder_stateful_onnx_path=native.get("vox_decoder", root / "audio_vae_decoder_stateful_fp16.onnx"),
        audio_vae_export_metadata_path=audio_metadata_path,
        patch_size=int(config["patch_size"]),
        latent_dim=int(config["audio_vae_config"]["latent_dim"]),
        chunk_size=int(audio_metadata["chunk_size"]),
        decode_chunk_size=int(audio_metadata["decode_chunk_size"]),
        audio_encode_sample_rate=int(config["audio_vae_config"]["sample_rate"]),
        audio_output_sample_rate=int(config["audio_vae_config"]["out_sample_rate"]),
        audio_start_token=int(vocab["<|audio_start|>"]),
        ref_audio_start_token=int(vocab["<|ref_audio_start|>"]),
        ref_audio_end_token=int(vocab["<|ref_audio_end|>"]),
        enc_to_lm_proj=_linear_spec(root, LINEAR_ENC_TO_LM),
        lm_to_dit_proj=_linear_spec(root, LINEAR_LM_TO_DIT),
        res_to_dit_proj=_linear_spec(root, LINEAR_RES_TO_DIT),
        fusion_concat_proj=_linear_spec(root, LINEAR_FUSION_CONCAT),
        fsq_layer=FsqAssetSpec(
            in_proj=_linear_spec(root, LINEAR_FSQ_IN),
            out_proj=_linear_spec(root, LINEAR_FSQ_OUT),
            scale=float(config["scalar_quantization_scale"]),
        ),
        stop_predictor=StopPredictorAssetSpec(
            stop_proj=_linear_spec(root, LINEAR_STOP_PROJ),
            stop_head=_linear_spec(root, LINEAR_STOP_HEAD, has_bias=False),
        ),
        locenc_variants=_discover_onnx_variant_map(locenc_path, bundle_variants=bundle_variants),
        locdit_variants=_discover_onnx_variant_map(locdit_path, bundle_variants=bundle_variants),
        locdit_fixed_slot_onnx_path=_discover_fixed_slot_locdit(root, bundle_variants=bundle_variants),
    )
    _validate_manifest_files(manifest)
    return manifest


@dataclass(frozen=True, slots=True)
class VoxCPM2LinearDims:
    """记录已注册轻量线性层的静态输入输出维度，避免运行时反射读取私有字段。"""

    enc_to_lm_in: int
    enc_to_lm_out: int
    lm_to_dit_in: int
    lm_to_dit_out: int
    res_to_dit_in: int
    res_to_dit_out: int


def register_voxcpm2_linear_ops(manifest: VoxCPM2AssetManifest, gpu_ops: GpuLinearOps) -> VoxCPM2LinearDims:
    """将全部 8 个轻量线性投影层预转置并注册至共享 ``GpuLinearOps``。

    Args:
        manifest: 已校验的 VoxCPM2 资产清单。
        gpu_ops: 目标 ``GpuLinearOps`` 实例。

    Returns:
        各关键投影层的静态维度摘要 ``VoxCPM2LinearDims``。
    """
    specs: tuple[tuple[str, LinearAssetSpec], ...] = (
        (LINEAR_ENC_TO_LM, manifest.enc_to_lm_proj),
        (LINEAR_LM_TO_DIT, manifest.lm_to_dit_proj),
        (LINEAR_RES_TO_DIT, manifest.res_to_dit_proj),
        (LINEAR_FUSION_CONCAT, manifest.fusion_concat_proj),
        (LINEAR_FSQ_IN, manifest.fsq_layer.in_proj),
        (LINEAR_FSQ_OUT, manifest.fsq_layer.out_proj),
        (LINEAR_STOP_PROJ, manifest.stop_predictor.stop_proj),
        (LINEAR_STOP_HEAD, manifest.stop_predictor.stop_head),
    )
    shapes: dict[str, tuple[int, int]] = {}
    for name, spec in specs:
        weight = np.asarray(np.load(spec.weight_path, mmap_mode="r"), dtype=np.float32)
        bias = None if spec.bias_path is None else np.asarray(np.load(spec.bias_path, mmap_mode="r"), dtype=np.float32)
        gpu_ops.register_linear(name, weight, bias=bias)
        shapes[name] = (int(weight.shape[0]), int(weight.shape[1]))

    return VoxCPM2LinearDims(
        enc_to_lm_in=shapes[LINEAR_ENC_TO_LM][1],
        enc_to_lm_out=shapes[LINEAR_ENC_TO_LM][0],
        lm_to_dit_in=shapes[LINEAR_LM_TO_DIT][1],
        lm_to_dit_out=shapes[LINEAR_LM_TO_DIT][0],
        res_to_dit_in=shapes[LINEAR_RES_TO_DIT][1],
        res_to_dit_out=shapes[LINEAR_RES_TO_DIT][0],
    )


def apply_fsq(gpu_ops: GpuLinearOps, scale: float, hidden: np.ndarray) -> np.ndarray:
    """执行 VoxCPM2 推理期 FSQ 标量量化：``Linear -> tanh -> round(x*scale)/scale -> Linear``。

    Args:
        gpu_ops: 已注册 ``fsq_layer_in_proj`` 与 ``fsq_layer_out_proj`` 的线性算子管理器。
        scale: FSQ 量化标尺。
        hidden: 待量化隐藏态张量。

    Returns:
        量化投影后的连续 ``float32`` 张量。
    """
    projected = gpu_ops.linear(LINEAR_FSQ_IN, hidden)
    squashed = np.tanh(projected).astype(np.float32, copy=False)
    quantized = (np.round(squashed * np.float32(scale)) / np.float32(scale)).astype(np.float32, copy=False)
    return gpu_ops.linear(LINEAR_FSQ_OUT, quantized)


def predict_stop_logits(gpu_ops: GpuLinearOps, lm_hidden: np.ndarray) -> np.ndarray:
    """执行停止预测头前向：``stop_head(silu(stop_proj(lm_hidden)))``。

    Args:
        gpu_ops: 已注册 ``stop_proj`` 与 ``stop_head`` 的线性算子管理器。
        lm_hidden: 形状为 ``[D]`` 或 ``[1, D]`` 的主干隐藏态。

    Returns:
        长度为 2 的一维 ``float32`` 停止分类 logits。
    """
    hidden = gpu_ops.linear(LINEAR_STOP_PROJ, np.asarray(lm_hidden, dtype=np.float32).reshape(1, -1))
    activated = (hidden / (1.0 + np.exp(-hidden))).astype(np.float32, copy=False)
    return gpu_ops.linear(LINEAR_STOP_HEAD, activated).reshape(-1)


def compute_voxcpm2_compat_fingerprint(
    manifest: VoxCPM2AssetManifest,
    *,
    base_n_layer: int,
    base_n_embd: int,
    residual_n_layer: int,
    residual_n_embd: int,
    manifest_compat_fingerprint: str = "",
) -> str:
    """计算 VoxCPM2 底座兼容性指纹，供 VoiceBundle v2 LoRA 校验使用。

    Args:
        manifest: VoxCPM2 本地资产清单。
        base_n_layer: ``base_lm`` 层数。
        base_n_embd: ``base_lm`` 隐藏维度。
        residual_n_layer: ``residual_lm`` 层数。
        residual_n_embd: ``residual_lm`` 隐藏维度。
        manifest_compat_fingerprint: 若 ``manifest.json`` 已声明指纹则优先复用。

    Returns:
        稳定的底座架构兼容性指纹字符串。
    """
    if manifest_compat_fingerprint.strip():
        return manifest_compat_fingerprint.strip()
    descriptor = (
        f"voxcpm2-gguf|base:{int(base_n_layer)}x{int(base_n_embd)}"
        f"|residual:{int(residual_n_layer)}x{int(residual_n_embd)}"
        f"|patch:{manifest.patch_size}|latent:{manifest.latent_dim}"
        f"|vocab:{manifest.embedding_metadata.vocab_size}"
    )
    return hashlib.sha256(descriptor.encode("ascii")).hexdigest()


__all__ = [
    "EmbeddingResourceMetadata",
    "FsqAssetSpec",
    "LINEAR_ENC_TO_LM",
    "LINEAR_FSQ_IN",
    "LINEAR_FSQ_OUT",
    "LINEAR_FUSION_CONCAT",
    "LINEAR_LM_TO_DIT",
    "LINEAR_RES_TO_DIT",
    "LINEAR_STOP_HEAD",
    "LINEAR_STOP_PROJ",
    "LinearAssetSpec",
    "MMapEmbeddingTable",
    "StopPredictorAssetSpec",
    "VoxCPM2AssetManifest",
    "VoxCPM2LinearDims",
    "apply_fsq",
    "compute_voxcpm2_compat_fingerprint",
    "load_voxcpm2_asset_manifest",
    "predict_stop_logits",
    "register_voxcpm2_linear_ops",
]
