"""面向 ORT 1.21.1 CUDA EP 的安全 BF16 ONNX 离线转换工具。

业务背景与硬件约束（经本机 RTX 4090 + ORT 1.21.1 实测验证）：
- ORT 1.21.1 CUDA EP 原生支持 `MatMul(BF16)` 与默认域 `""` 的
  `SimplifiedLayerNormalization(BF16)`，但 `Conv` / `ConvTranspose` / `ReduceMean`
  在 BF16 下报 `NOT_IMPLEMENTED`，`com.microsoft::MultiHeadAttention` 与
  `SkipSimplifiedLayerNormalization` 在 BF16 下报 `INVALID_GRAPH`。
- CPU EP 与 DirectML EP 均不支持 `MatMul(BF16)`，因此产出的 `*.cuda_bf16.onnx` 属于
  CUDA 专属变体，严禁覆盖原 FP32 模型。
- 支持 VoxCPM2 `locdit_estimator.onnx` / `locenc.onnx`（opset 18，内联权重）与
  Breeze `text_encoder_trunk.onnx`（opset 17，外部权重）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from . import sha256_file
from .moss_onnx_to_gguf import _cosine_similarity
from .onnx_proto import (
    DATA_LOCATION_EXTERNAL,
    TensorProtoData,
    convert_matmul_weights_to_bf16,
    eliminate_redundant_casts,
    load_onnx_model,
    replace_rmsnorm_with_simplified_layernorm,
    save_onnx_model,
    write_external_data_blob,
)

# 低于 Protobuf 2 GiB 硬限制的安全内联上限，超过该值自动切外部 `.data` 文件。
_AUTO_EXTERNAL_THRESHOLD_BYTES = 1_500_000_000


def _is_external_tensor(tensor: TensorProtoData) -> bool:
    """判断 ONNX initializer 是否使用外部数据存储。"""
    return tensor.data_location == DATA_LOCATION_EXTERNAL or bool(tensor.external_data)


def _estimate_initializer_bytes(tensor: TensorProtoData, base_dir: Path) -> int:
    """估算单个 initializer 占用的原始字节数（不加载大文件内容）。"""
    if not _is_external_tensor(tensor):
        if tensor.raw_data:
            return len(tensor.raw_data)
        return len(tensor.float_data) * 4 + len(tensor.int32_data) * 4 + len(tensor.int64_data) * 8

    length_text = tensor.external_data.get("length")
    if length_text is not None:
        return int(length_text)
    loc = tensor.external_data.get("location", "")
    if not loc:
        return 0
    ext_path = (base_dir / loc).resolve()
    if not ext_path.is_file():
        return 0
    offset = int(tensor.external_data.get("offset", "0"))
    return max(0, ext_path.stat().st_size - offset)


def _synthesize_ort_inputs(session: Any) -> dict[str, np.ndarray]:
    """根据 ORT 会话输入元数据生成确定性、数值合理的测试输入张量。"""
    rng = np.random.default_rng(202604)
    feeds: dict[str, np.ndarray] = {}
    for meta in session.get_inputs():
        shape: list[int] = []
        for idx, dim in enumerate(meta.shape):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif idx == 0:
                shape.append(1)
            else:
                shape.append(4)

        name_lower = meta.name.lower()
        type_str = str(meta.type)
        if type_str == "tensor(float)":
            if name_lower in {"t", "dt", "timestep", "sigma"}:
                arr = np.full(shape, 0.25 if name_lower == "dt" else 0.5, dtype=np.float32)
            else:
                arr = (rng.standard_normal(shape) * 0.25).astype(np.float32)
        elif type_str == "tensor(float16)":
            arr = (rng.standard_normal(shape) * 0.25).astype(np.float16)
        elif type_str in {"tensor(int64)", "tensor(int32)"}:
            np_dtype = np.int64 if type_str == "tensor(int64)" else np.int32
            if "mask" in name_lower:
                arr = np.ones(shape, dtype=np_dtype)
            elif "pos" in name_lower:
                seq = shape[-1] if shape else 1
                arr = np.broadcast_to(np.arange(seq, dtype=np_dtype), shape).copy()
            else:
                arr = np.zeros(shape, dtype=np_dtype)
        elif type_str == "tensor(bool)":
            arr = np.ones(shape, dtype=np.bool_)
        else:
            raise ValueError(f"暂不支持自动构造的 ONNX 输入类型：{meta.name} ({type_str})")
        feeds[meta.name] = arr
    return feeds


def verify_cuda_bf16_onnx(
    original_onnx: Path,
    bf16_onnx: Path,
    *,
    min_cos_sim: float = 0.999,
) -> dict[str, Any]:
    """在 ORT CUDA EP 上对拍原始 FP32 ONNX 与 `*.cuda_bf16.onnx` 建图及数值一致性。

    Args:
        original_onnx: 源 FP32 ONNX 路径。
        bf16_onnx: 生成的 CUDA BF16 ONNX 路径。
        min_cos_sim: 全部输出张量余弦相似度的最低门禁阈值。

    Returns:
        校验结果字典（含逐输出余弦相似度、最大/平均绝对误差与 `passed`）。

    Raises:
        RuntimeError: 缺少 `CUDAExecutionProvider`、建图失败或数值不达标时抛出。
    """
    try:
        from streamvox_runtime import initialize_nvidia_runtime

        initialize_nvidia_runtime(consumer="onnx_cuda", required=True)
    except ImportError:
        pass

    import onnxruntime as ort

    available = set(ort.get_available_providers())
    if "CUDAExecutionProvider" not in available:
        raise RuntimeError(
            f"当前环境未启用 CUDAExecutionProvider（可用={sorted(available)}），"
            "请在 venv-cuda 中运行 onnx-cuda-bf16 --verify。"
        )

    # 显式关闭 TF32，确保参考会话跑在严格 FP32 基线上而非 ~1.3e-3 误差的 TF32。
    providers: list[Any] = [("CUDAExecutionProvider", {"use_tf32": "0"})]
    orig_sess = ort.InferenceSession(str(Path(original_onnx)), providers=providers)
    bf16_sess = ort.InferenceSession(str(Path(bf16_onnx)), providers=providers)
    orig_providers = orig_sess.get_providers()
    bf16_providers = bf16_sess.get_providers()
    if not orig_providers or orig_providers[0] != "CUDAExecutionProvider" or not bf16_providers or bf16_providers[0] != "CUDAExecutionProvider":
        raise RuntimeError(
            f"ORT 首选执行后端非 CUDAExecutionProvider（orig={orig_providers}, bf16={bf16_providers}）。"
        )
    orig_sess.disable_fallback()
    bf16_sess.disable_fallback()
    feeds = _synthesize_ort_inputs(orig_sess)

    orig_outs = orig_sess.run(None, feeds)
    bf16_outs = bf16_sess.run(None, feeds)
    if len(orig_outs) != len(bf16_outs):
        raise RuntimeError(f"输出数量不一致：{len(orig_outs)} != {len(bf16_outs)}")

    per_output: list[dict[str, Any]] = []
    worst_cos = 1.0
    worst_max_abs = 0.0
    all_finite = True
    for meta, ref, cand in zip(orig_sess.get_outputs(), orig_outs, bf16_outs):
        ref_arr = np.asarray(ref, dtype=np.float32)
        cand_arr = np.asarray(cand, dtype=np.float32)
        finite = bool(np.all(np.isfinite(cand_arr)))
        all_finite = all_finite and finite
        diff = np.abs(ref_arr - cand_arr)
        cos = _cosine_similarity(ref_arr, cand_arr)
        max_abs = float(np.max(diff)) if diff.size else 0.0
        mean_abs = float(np.mean(diff)) if diff.size else 0.0
        worst_cos = min(worst_cos, cos)
        worst_max_abs = max(worst_max_abs, max_abs)
        per_output.append(
            {
                "name": meta.name,
                "shape": list(cand_arr.shape),
                "cos_similarity": cos,
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "finite": finite,
            }
        )

    passed = all_finite and worst_cos >= float(min_cos_sim)
    report = {
        "provider": "CUDAExecutionProvider",
        "min_cos_similarity": worst_cos,
        "max_abs_diff": worst_max_abs,
        "threshold": float(min_cos_sim),
        "outputs": per_output,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"CUDA BF16 ONNX 数值校验未通过：min_cos_sim={worst_cos:.6f} < {min_cos_sim}, "
            f"max_abs={worst_max_abs:.6f}, all_finite={all_finite}"
        )
    return report


def convert_onnx_to_cuda_bf16(
    input_onnx: Path,
    output_onnx: Path,
    *,
    fuse_rmsnorm: bool = True,
    external_data: bool | None = None,
    min_matmul_elements: int = 1024,
    verify: bool = False,
    min_cos_sim: float = 0.999,
) -> dict[str, Any]:
    """将 FP32 ONNX 模型转换为 ORT 1.21.1 CUDA 专属 BF16 变体。

    Args:
        input_onnx: 源 FP32 ONNX 文件路径。
        output_onnx: 目标 `*.cuda_bf16.onnx` 输出路径（禁止与源文件相同）。
        fuse_rmsnorm: 为 True 时将手写 5 算子 RMSNorm 替换为默认域 `""` 的
            `SimplifiedLayerNormalization(BF16)`。
        external_data: 是否使用外部 `.data` 文件；`None` 时在源模型含外部权重或总权重超 1.5 GB 时自动启用。
        min_matmul_elements: 参与 BF16 化的 `MatMul` 权重最小元素数阈值。
        verify: 为 True 时在 ORT CUDA EP 上执行建图与数值对拍门禁。
        min_cos_sim: `--verify` 门禁的最小余弦相似度阈值。

    Returns:
        包含替换计数、输出体积、外部数据路径与可选 `verification` 报告的字典。

    Raises:
        FileNotFoundError: 源 ONNX 不存在时抛出。
        ValueError: 目标路径与源路径重合时抛出。
    """
    src_path = Path(input_onnx).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"源 ONNX 文件不存在：{src_path}")
    dst_path = Path(output_onnx).resolve()
    if dst_path == src_path:
        raise ValueError("输出路径不得与源 ONNX 路径相同，禁止覆盖原模型。")

    src_dir = src_path.parent
    model = load_onnx_model(src_path)
    has_external = any(_is_external_tensor(init) for init in model.graph.initializers)
    est_bytes = sum(_estimate_initializer_bytes(init, src_dir) for init in model.graph.initializers)
    # 转换为 BF16 后大权重约减半，但仍留足安全裕量以避免接近 Protobuf 2 GiB 序列化上限。
    use_external = bool(external_data) if external_data is not None else (
        has_external or (est_bytes // 2) > _AUTO_EXTERNAL_THRESHOLD_BYTES
    )

    ext_sink: list[tuple[TensorProtoData, bytes]] | None = [] if use_external else None
    fused_rmsnorm = 0
    if fuse_rmsnorm:
        fused_rmsnorm = replace_rmsnorm_with_simplified_layernorm(
            model.graph,
            base_dir=src_dir,
            target_bf16=True,
            external_sink=ext_sink,
        )

    converted_matmuls = convert_matmul_weights_to_bf16(
        model.graph,
        base_dir=src_dir,
        min_elements=int(min_matmul_elements),
        external_sink=ext_sink,
    )
    removed_casts = eliminate_redundant_casts(model.graph)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    external_data_path: Path | None = None
    external_data_bytes = 0
    if use_external:
        assert ext_sink is not None
        live_ids = {id(init) for init in model.graph.initializers}
        # 保留仍在图中的已转换权重，并把其余外部/较大未改动权重一并打包进同一 `.data` 实现 100% 自包含。
        final_entries: list[tuple[TensorProtoData, bytes]] = [
            (tensor, raw) for tensor, raw in ext_sink if id(tensor) in live_ids
        ]
        packed_ids = {id(tensor) for tensor, _ in final_entries}
        for init in model.graph.initializers:
            if id(init) in packed_ids:
                continue
            raw = init.read_raw_bytes(base_dir=src_dir)
            if _is_external_tensor(init) or len(raw) >= 1024:
                final_entries.append((init, raw))
                packed_ids.add(id(init))
        external_data_path = dst_path.with_suffix(".data")
        external_data_bytes = write_external_data_blob(
            final_entries,
            external_data_path,
            relative_location=external_data_path.name,
            alignment=64,
        )
    else:
        # 内联模式下确保不遗留指向源目录的外部权重引用，使输出 `.onnx` 可独立迁移。
        for init in model.graph.initializers:
            if _is_external_tensor(init):
                raw = init.read_raw_bytes(base_dir=src_dir)
                init.set_inline_bytes(raw, data_type=init.data_type, dims=list(init.dims))

    save_onnx_model(model, dst_path)

    summary: dict[str, Any] = {
        "input_onnx": str(src_path),
        "output_onnx": str(dst_path),
        "output_onnx_size": dst_path.stat().st_size,
        "output_onnx_sha256": sha256_file(dst_path),
        "external_data_path": str(external_data_path) if external_data_path is not None else None,
        "external_data_size": external_data_bytes,
        "fused_rmsnorm_count": fused_rmsnorm,
        "converted_matmul_count": converted_matmuls,
        "removed_redundant_cast_count": removed_casts,
        "node_count": len(model.graph.nodes),
        "initializer_count": len(model.graph.initializers),
    }

    if verify:
        summary["verification"] = verify_cuda_bf16_onnx(src_path, dst_path, min_cos_sim=min_cos_sim)

    return summary
