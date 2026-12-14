"""GGUF 大词表头零精度损按行字节切分工具。

业务背景：
- llama.cpp b8683 在 `cparams.embeddings=True` 时仍会执行大 `output.weight` 投影；
  必须离线改写 GGUF 才能真正省掉冗余词表 MatMul 耗时与显存占用：
  1. `s2_pro_slow`: 155,776 词表 → 4,097 行专属音频 `output.weight`（`im_end` + 4,096
     语义 token，raw Q8_0 块字节零损切分）+ 外置 `token_embd`；
  2. `qwen3_predictor`: 30,720 词表 → `vocab_size=1` 瘦身 GGUF + 15×2,048 外置头与外置
     `token_embd`；
  3. `breeze_depth`: 32,816 词表 → `vocab_size=1` 瘦身 GGUF + 15×2,051 外置头（裁掉末尾
     全零第 16 头）与完整 32,816 行外置 `token_embd`。
- 所有切片均基于 GGML 量化块字节对齐直接切片，绝不做反量化再重新量化，保证 0 精度损失。
"""

from __future__ import annotations

import ctypes as ct
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Sequence

import gguf
import gguf.quants
import numpy as np

from . import load_safetensors, save_safetensors, sha256_file
from .moss_onnx_to_gguf import _cosine_similarity, _load_llama_native, run_llama_embeddings_cpu

_UNQUANTIZED_TYPES: set[gguf.GGMLQuantizationType] = {
    gguf.GGMLQuantizationType.F32,
    gguf.GGMLQuantizationType.F16,
    gguf.GGMLQuantizationType.F64,
    gguf.GGMLQuantizationType.I8,
    gguf.GGMLQuantizationType.I16,
    gguf.GGMLQuantizationType.I32,
    gguf.GGMLQuantizationType.I64,
}

_TARGET_DEFAULTS: dict[str, dict[str, int]] = {
    "qwen3_predictor": {"head_count": 15, "head_size": 2048},
    "breeze_depth": {"head_count": 15, "head_size": 2051},
}


def bytes_per_row_for_ggml_type(n_embd: int, tensor_type: gguf.GGMLQuantizationType) -> int:
    """计算指定 GGML 数据类型下每行权重占用的精确字节数。

    Args:
        n_embd: 单行逻辑元素数（GGML 第 0 维 `ne[0]`）。
        tensor_type: GGML 量化/存储类型枚举。

    Returns:
        每行对应的字节宽度。

    Raises:
        ValueError: `n_embd` 非正、类型未知或无法按块大小整除时抛出。
    """
    if n_embd <= 0:
        raise ValueError(f"n_embd 必须为正整数：{n_embd}")
    quant_info = gguf.constants.GGML_QUANT_SIZES.get(tensor_type)
    if quant_info is None:
        raise ValueError(f"不支持的 GGML 张量类型：{tensor_type}")
    block_size, type_size = quant_info
    if n_embd % block_size != 0:
        raise ValueError(
            f"行元素数 n_embd={n_embd} 不是 {tensor_type.name} 块大小 {block_size} 的整数倍，无法按行零损切分。"
        )
    return (n_embd // block_size) * type_size


def slice_gguf_rows_raw(
    tensor: gguf.ReaderTensor,
    row_indices: slice | Sequence[int] | np.ndarray,
) -> np.ndarray:
    """按 GGML 原始块字节零损切片 2D GGUF 张量的指定行。

    Args:
        tensor: `gguf.GGUFReader` 读取的 2D 张量对象。
        row_indices: 行切片对象或整数行索引序列（对应 GGML 第 1 维 `ne[1]`）。

    Returns:
        连续 NumPy 数组；量化类型（如 `Q8_0`）返回 `(k, bytes_per_row)` 的 `uint8` 原始块，
        非量化类型（如 `F32`/`F16`）返回 `(k, n_embd)` 的原 dtype 数组。

    Raises:
        ValueError: 张量非 2D、字节宽度不对齐或行索引越界时抛出。
    """
    if len(tensor.shape) != 2:
        raise ValueError(f"仅支持按行切分 2D 张量：{tensor.name} shape={tuple(tensor.shape)}")
    n_embd = int(tensor.shape[0])
    n_rows = int(tensor.shape[1])
    row_bytes = bytes_per_row_for_ggml_type(n_embd, tensor.tensor_type)
    expected_bytes = n_rows * row_bytes
    if int(tensor.n_bytes) != expected_bytes:
        raise ValueError(
            f"张量字节长度与块布局不一致：{tensor.name} ({tensor.n_bytes} != {n_rows} * {row_bytes})"
        )

    if isinstance(row_indices, slice):
        start, stop, step = row_indices.indices(n_rows)
        if step <= 0 or start < 0 or stop > n_rows or start >= stop:
            raise ValueError(f"非法行切片：{row_indices} (n_rows={n_rows})")
        selector: slice | np.ndarray = slice(start, stop, step)
    else:
        idx_arr = np.asarray(row_indices, dtype=np.int64)
        if idx_arr.ndim != 1 or idx_arr.size == 0:
            raise ValueError("row_indices 必须为非空一维索引序列。")
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= n_rows:
            raise ValueError(f"行索引越界：范围 [{idx_arr.min()}, {idx_arr.max()}]，有效 [0, {n_rows})")
        selector = idx_arr

    if tensor.tensor_type in _UNQUANTIZED_TYPES:
        rows_view = tensor.data.reshape(n_rows, n_embd)
        return np.ascontiguousarray(rows_view[selector]).copy()

    raw_rows = tensor.data.view(np.uint8).reshape(n_rows, row_bytes)
    return np.ascontiguousarray(raw_rows[selector]).copy()


def dequantize_gguf_rows(raw_rows: np.ndarray, tensor_type: gguf.GGMLQuantizationType) -> np.ndarray:
    """将按行切出的原始 GGUF 张量块解码为 FP32 矩阵。

    Args:
        raw_rows: `slice_gguf_rows_raw` 返回的原始行数组。
        tensor_type: 原始 GGML 数据类型。

    Returns:
        形状为 `(n_selected_rows, n_embd)` 的连续 FP32 数组。
    """
    if tensor_type == gguf.GGMLQuantizationType.F32:
        return np.ascontiguousarray(raw_rows, dtype=np.float32)
    if tensor_type == gguf.GGMLQuantizationType.F16:
        return np.ascontiguousarray(raw_rows.astype(np.float32))
    return np.ascontiguousarray(gguf.quants.dequantize(raw_rows, tensor_type), dtype=np.float32)


def resolve_s2_pro_audio_row_indices(
    input_gguf: Path,
    tokenizer_path: Path | None = None,
) -> tuple[list[int], dict[str, int]]:
    """从 S2-Pro tokenizer.json 解析 4,097 行专属音频词表索引（`<|im_end|>` + 4,096 语义 token）。

    Args:
        input_gguf: 源 `slow_hf_q8_0.gguf` 路径。
        tokenizer_path: 可选显式指定的 `tokenizer.json` 路径或目录。

    Returns:
        `(row_indices, token_ids_meta)` 二元组。

    Raises:
        FileNotFoundError: 未找到 `tokenizer.json` 时抛出。
        ValueError: 缺少 `<|im_end|>` 或语义 token 区间不连续时抛出。
    """
    candidates: list[Path] = []
    if tokenizer_path is not None:
        tok_p = Path(tokenizer_path)
        candidates.append(tok_p / "tokenizer.json" if tok_p.is_dir() else tok_p)
    parent = Path(input_gguf).resolve().parent
    candidates.extend([parent / "tokenizer" / "tokenizer.json", parent / "tokenizer.json"])

    tok_file = next((cand for cand in candidates if cand.is_file()), None)
    if tok_file is None:
        raise FileNotFoundError(f"未找到 S2-Pro tokenizer.json，已检查：{[str(c) for c in candidates]}")

    payload = json.loads(tok_file.read_text(encoding="utf-8"))
    token_to_id: dict[str, int] = {}
    vocab = payload.get("model", {}).get("vocab")
    if isinstance(vocab, dict):
        token_to_id.update({str(k): int(v) for k, v in vocab.items()})
    for item in payload.get("added_tokens", []):
        if isinstance(item, dict) and "content" in item and "id" in item:
            token_to_id[str(item["content"])] = int(item["id"])

    im_end_id = token_to_id.get("<|im_end|>")
    sem_begin = token_to_id.get("<|semantic:0|>")
    sem_end = token_to_id.get("<|semantic:4095|>")
    if im_end_id is None or sem_begin is None or sem_end is None:
        raise ValueError(
            f"tokenizer.json 缺少 S2-Pro 语义特殊 token：im_end={im_end_id}, "
            f"semantic:0={sem_begin}, semantic:4095={sem_end}"
        )
    if sem_end - sem_begin + 1 != 4096:
        raise ValueError(f"语义 token 数量异常：{sem_begin}..{sem_end} (共 {sem_end - sem_begin + 1} 个)")

    row_indices = [im_end_id, *range(sem_begin, sem_end + 1)]
    return row_indices, {
        "im_end_id": im_end_id,
        "semantic_begin_id": sem_begin,
        "semantic_end_id": sem_end,
    }


def _read_arch(reader: gguf.GGUFReader) -> str:
    """从 `GGUFReader` 读取模型架构名称。"""
    field = reader.fields.get("general.architecture")
    if field is None:
        raise ValueError("GGUF 缺少 general.architecture 元数据。")
    return str(field.contents())


def _copy_non_vocab_kv(reader: gguf.GGUFReader, writer: gguf.GGUFWriter, *, arch: str, new_vocab_size: int) -> None:
    """复制除词表数组外的全部 GGUF 元数据，并更新目标 `vocab_size` 与无词表模式。"""
    skip_keys = {"general.architecture", "general.alignment", f"{arch}.vocab_size"}
    for key, field in reader.fields.items():
        if key.startswith("GGUF.") or key.startswith("tokenizer.ggml.") or key in skip_keys:
            continue
        if not field.types:
            continue
        val = field.contents()
        if field.types[0] == gguf.GGUFValueType.ARRAY:
            sub_type = field.types[1] if len(field.types) > 1 else None
            writer.add_key_value(key, val, gguf.GGUFValueType.ARRAY, sub_type=sub_type)
        else:
            writer.add_key_value(key, val, field.types[0])

    # 清空超大词表 tokenizer 数组，让 llama.cpp 直接按 <arch>.vocab_size 创建最小词表。
    writer.add_vocab_size(int(new_vocab_size))
    writer.add_tokenizer_model("none")


def _add_reader_tensor_verbatim(writer: gguf.GGUFWriter, tensor: gguf.ReaderTensor) -> None:
    """将源 GGUF 张量按原样字节零拷贝注册到 `GGUFWriter`。"""
    if tensor.tensor_type in _UNQUANTIZED_TYPES:
        writer.add_tensor(tensor.name, tensor.data)
    else:
        writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)


def _format_external_tensor(
    raw_rows: np.ndarray,
    tensor_type: gguf.GGMLQuantizationType,
    external_dtype: str,
) -> np.ndarray:
    """按目标外置格式转换切出的张量行（`raw` 保持原块字节，`fp16`/`fp32` 反量化）。"""
    if external_dtype == "raw":
        return np.ascontiguousarray(raw_rows)
    f32 = dequantize_gguf_rows(raw_rows, tensor_type)
    if external_dtype == "fp16":
        return np.ascontiguousarray(f32.astype(np.float16))
    if external_dtype == "fp32":
        return f32
    raise ValueError(f"不支持的 external_dtype：{external_dtype!r}，可选 raw / fp16 / fp32。")


def _run_llama_logits_cpu(gguf_path: Path, embeddings: np.ndarray, *, n_ctx: int = 128) -> np.ndarray:
    """使用 llama.cpp b8683 CPU 后端运行 GGUF 并返回最后一步的词表 logits。"""
    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    seq_len, hidden = emb.shape
    lib = _load_llama_native()

    mparams = lib.llama_model_default_params()
    mparams.n_gpu_layers = 0
    model = lib.llama_model_load_from_file(str(Path(gguf_path)).encode("utf-8"), mparams)
    if not model:
        raise RuntimeError(f"llama.cpp 无法加载 GGUF：{gguf_path}")

    ctx = None
    batch = None
    try:
        vocab = lib.llama_model_get_vocab(model)
        n_vocab = int(lib.llama_vocab_n_tokens(vocab))
        cparams = lib.llama_context_default_params()
        cparams.n_ctx = max(int(n_ctx), seq_len + 16)
        cparams.n_batch = max(seq_len, 16)
        cparams.n_ubatch = max(seq_len, 16)
        cparams.embeddings = False
        cparams.n_threads = min(os.cpu_count() or 4, 8)
        cparams.n_threads_batch = cparams.n_threads
        ctx = lib.llama_init_from_model(model, cparams)
        if not ctx:
            raise RuntimeError(f"llama.cpp 无法创建上下文：{gguf_path}")

        batch = lib.llama_batch_init(seq_len, hidden, 1)
        batch.n_tokens = seq_len
        ct.memmove(batch.embd, emb.ctypes.data, emb.nbytes)
        for pos in range(seq_len):
            batch.pos[pos] = pos
            batch.n_seq_id[pos] = 1
            batch.seq_id[pos][0] = 0
            batch.logits[pos] = 1 if pos == seq_len - 1 else 0

        status = int(lib.llama_decode(ctx, batch))
        if status != 0:
            raise RuntimeError(f"llama_decode 失败（status={status}）：{gguf_path}")
        ptr = lib.llama_get_logits_ith(ctx, seq_len - 1)
        if not ptr:
            raise RuntimeError(f"llama_get_logits_ith 返回空指针：{gguf_path}")
        return np.ctypeslib.as_array(ptr, shape=(n_vocab,)).copy()
    finally:
        if batch is not None:
            lib.llama_batch_free(batch)
        if ctx:
            lib.llama_free(ctx)
        lib.llama_model_free(model)


def verify_split_gguf_heads(
    original_gguf: Path,
    summary: dict[str, Any],
    *,
    min_cos_sim: float = 0.9999,
) -> dict[str, Any]:
    """用 llama.cpp b8683 实测加载瘦身 GGUF 并与原始 GGUF 对拍输出数值。

    Args:
        original_gguf: 源 GGUF 路径。
        summary: `split_gguf_heads` 返回的产物摘要字典。
        min_cos_sim: 最小余弦相似度门禁阈值。

    Returns:
        校验报告字典（含 `cos_similarity`、`max_abs_diff`、`mean_abs_diff`、`passed`）。

    Raises:
        RuntimeError: 加载失败或数值对拍未达门禁时抛出。
    """
    target = str(summary["target"])
    slim_gguf = Path(summary["slim_gguf"])
    hidden = int(summary["n_embd"])
    rng = np.random.default_rng(2026)
    test_emb = (rng.standard_normal((3, hidden)) * 0.25).astype(np.float32)

    orig_logits = _run_llama_logits_cpu(original_gguf, test_emb)
    if target == "s2_pro_slow":
        row_indices = [int(i) for i in summary["row_indices"]]
        expected = orig_logits[row_indices]
        actual = _run_llama_logits_cpu(slim_gguf, test_emb)
    else:
        slim_hidden = run_llama_embeddings_cpu(slim_gguf, test_emb)[-1]
        tensors, st_meta = load_safetensors(Path(summary["external_safetensors"]))
        head_count = int(summary["head_count"])
        head_size = int(summary["head_size"])
        external_dtype = str(summary["external_dtype"])
        qtype = gguf.GGMLQuantizationType[st_meta["output_ggml_type"]]

        projected_parts: list[np.ndarray] = []
        for idx in range(head_count):
            head_raw = tensors[f"head_{idx}"]
            head_f32 = dequantize_gguf_rows(head_raw, qtype) if external_dtype == "raw" else head_raw.astype(np.float32)
            projected_parts.append(slim_hidden @ head_f32.T)
        actual = np.concatenate(projected_parts, axis=0)
        expected = orig_logits[: head_count * head_size]

    diff = np.abs(expected - actual)
    cos_sim = _cosine_similarity(expected, actual)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))
    passed = bool(np.all(np.isfinite(actual)) and cos_sim >= float(min_cos_sim))
    report = {
        "cos_similarity": cos_sim,
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "min_cos_sim": float(min_cos_sim),
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"GGUF 拆头数值校验未通过 ({target})：cos_sim={cos_sim:.6f} < {min_cos_sim}, max_abs={max_abs:.6f}"
        )
    return report


def split_gguf_heads(
    input_gguf: Path,
    output_dir: Path,
    *,
    target: str,
    tokenizer_path: Path | None = None,
    external_dtype: str = "raw",
    row_indices: Sequence[int] | None = None,
    head_count: int | None = None,
    head_size: int | None = None,
    verify: bool = False,
) -> dict[str, Any]:
    """按目标模型策略无损切分 GGUF 词表头并生成瘦身 GGUF 与外置权重。

    Args:
        input_gguf: 源 GGUF 文件路径。
        output_dir: 输出目录（严禁覆盖原文件）。
        target: 切分目标，支持 `s2_pro_slow`、`qwen3_predictor`、`breeze_depth`。
        tokenizer_path: 仅 `s2_pro_slow` 使用，可选指定 `tokenizer.json` 路径。
        external_dtype: 外置 safetensors 格式，`raw` 保留原始 GGML 块字节（零精度损），
            也可指定 `fp16` 或 `fp32`。
        row_indices: 仅 `s2_pro_slow` 可选显式传入保留行号（测试或自定义词表使用）。
        head_count: 仅 `qwen3_predictor`/`breeze_depth` 可选覆盖头数（默认 15）。
        head_size: 仅 `qwen3_predictor`/`breeze_depth` 可选覆盖单头行数（默认 2048/2051）。
        verify: 为 True 时使用 `llama.dll` b8683 执行真机加载与 logits 数值对拍门禁。

    Returns:
        包含产物路径、体积、块字节元数据与可选 `verification` 报告的字典。

    Raises:
        ValueError: 目标不支持、缺少必需张量或试图覆盖源文件时抛出。
    """
    if target not in {"s2_pro_slow", "qwen3_predictor", "breeze_depth"}:
        raise ValueError(f"不支持的切分目标：{target!r}，可选 s2_pro_slow / qwen3_predictor / breeze_depth。")
    if external_dtype not in {"raw", "fp16", "fp32"}:
        raise ValueError(f"不支持的 external_dtype：{external_dtype!r}，可选 raw / fp16 / fp32。")

    src_path = Path(input_gguf).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"源 GGUF 不存在：{src_path}")
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = gguf.GGUFReader(str(src_path))
    arch = _read_arch(reader)
    tensor_map = {t.name: t for t in reader.tensors}
    token_embd = tensor_map.get("token_embd.weight")
    if token_embd is None:
        raise ValueError(f"源 GGUF 缺少 token_embd.weight：{src_path}")
    output_weight = tensor_map.get("output.weight") or token_embd

    n_embd = int(output_weight.shape[0])
    orig_vocab = int(output_weight.shape[1])
    stem = src_path.stem

    if target == "s2_pro_slow":
        if row_indices is not None:
            selected_rows = [int(i) for i in row_indices]
            tok_meta = {"custom_rows": len(selected_rows)}
        else:
            selected_rows, tok_meta = resolve_s2_pro_audio_row_indices(src_path, tokenizer_path=tokenizer_path)

        sliced_output_raw = slice_gguf_rows_raw(output_weight, selected_rows)
        full_embd_raw = slice_gguf_rows_raw(token_embd, slice(0, int(token_embd.shape[1])))
        slim_path = out_dir / f"{stem}_subset_head.gguf"
        ext_path = out_dir / f"{stem}_subset_head_token_embd.safetensors"
        map_path = out_dir / f"{stem}_subset_head_map.json"
        if slim_path.resolve() == src_path:
            raise ValueError("输出 GGUF 不得覆盖源文件。")

        temp_path: Path | None = None
        try:
            with NamedTemporaryFile(dir=out_dir, prefix=".split-", suffix=".gguf.tmp", delete=False) as handle:
                temp_path = Path(handle.name)
            writer = gguf.GGUFWriter(str(temp_path), arch)
            _copy_non_vocab_kv(reader, writer, arch=arch, new_vocab_size=len(selected_rows))
            for tensor in reader.tensors:
                if tensor.name in {"token_embd.weight", "output.weight"}:
                    continue
                _add_reader_tensor_verbatim(writer, tensor)

            # 写入原始量化块切片后的 4,097 行专属音频 output.weight 与匹配 vocab_size 的 token_embd.weight。
            if output_weight.tensor_type in _UNQUANTIZED_TYPES:
                writer.add_tensor("token_embd.weight", sliced_output_raw)
                writer.add_tensor("output.weight", sliced_output_raw)
            else:
                writer.add_tensor("token_embd.weight", sliced_output_raw, raw_dtype=output_weight.tensor_type)
                writer.add_tensor("output.weight", sliced_output_raw, raw_dtype=output_weight.tensor_type)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            os.replace(temp_path, slim_path)
            temp_path = None
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        save_safetensors(
            ext_path,
            {"token_embd": _format_external_tensor(full_embd_raw, token_embd.tensor_type, external_dtype)},
            metadata={
                "format": "streamvox-split-gguf-v1",
                "target": target,
                "external_dtype": external_dtype,
                "n_embd": str(n_embd),
                "orig_vocab_size": str(int(token_embd.shape[1])),
                "token_embd_ggml_type": token_embd.tensor_type.name,
                "output_ggml_type": output_weight.tensor_type.name,
            },
        )
        subset_map = {
            "schema_version": 1,
            "target": target,
            "source_gguf": src_path.name,
            "orig_vocab_size": orig_vocab,
            "subset_vocab_size": len(selected_rows),
            "n_embd": n_embd,
            "output_ggml_type": output_weight.tensor_type.name,
            "token_ids_meta": tok_meta,
            "row_indices": selected_rows,
            "slim_gguf": slim_path.name,
            "external_safetensors": ext_path.name,
            "subset_head_map": map_path.name,
        }
        map_path.write_text(json.dumps(subset_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        summary: dict[str, Any] = {
            "target": target,
            "architecture": arch,
            "n_embd": n_embd,
            "orig_vocab_size": orig_vocab,
            "new_vocab_size": len(selected_rows),
            "output_ggml_type": output_weight.tensor_type.name,
            "external_dtype": external_dtype,
            "row_indices": selected_rows,
            "slim_gguf": str(slim_path),
            "slim_gguf_size": slim_path.stat().st_size,
            "slim_gguf_sha256": sha256_file(slim_path),
            "external_safetensors": str(ext_path),
            "external_safetensors_size": ext_path.stat().st_size,
            "subset_head_map": str(map_path),
        }
    else:
        defaults = _TARGET_DEFAULTS[target]
        n_heads = int(head_count if head_count is not None else defaults["head_count"])
        per_head = int(head_size if head_size is not None else defaults["head_size"])
        if n_heads * per_head > orig_vocab:
            raise ValueError(f"请求的头切片行数 {n_heads} * {per_head} 超过源词表行数 {orig_vocab}。")

        external_tensors: dict[str, np.ndarray] = {
            "token_embd": _format_external_tensor(
                slice_gguf_rows_raw(token_embd, slice(0, int(token_embd.shape[1]))),
                token_embd.tensor_type,
                external_dtype,
            )
        }
        for idx in range(n_heads):
            start = idx * per_head
            head_raw = slice_gguf_rows_raw(output_weight, slice(start, start + per_head))
            external_tensors[f"head_{idx}"] = _format_external_tensor(head_raw, output_weight.tensor_type, external_dtype)

        slim_path = out_dir / f"{stem}_split_heads.gguf"
        ext_path = out_dir / f"{stem}_split_heads.safetensors"
        meta_path = out_dir / f"{stem}_split_heads.json"
        if slim_path.resolve() == src_path:
            raise ValueError("输出 GGUF 不得覆盖源文件。")

        temp_path = None
        try:
            with NamedTemporaryFile(dir=out_dir, prefix=".split-", suffix=".gguf.tmp", delete=False) as handle:
                temp_path = Path(handle.name)
            writer = gguf.GGUFWriter(str(temp_path), arch)
            _copy_non_vocab_kv(reader, writer, arch=arch, new_vocab_size=1)
            for tensor in reader.tensors:
                if tensor.name in {"token_embd.weight", "output.weight"}:
                    continue
                _add_reader_tensor_verbatim(writer, tensor)

            dummy_row = np.zeros((1, n_embd), dtype=np.float32)
            writer.add_tensor("token_embd.weight", dummy_row)
            writer.add_tensor("output.weight", dummy_row)
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            os.replace(temp_path, slim_path)
            temp_path = None
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        save_safetensors(
            ext_path,
            external_tensors,
            metadata={
                "format": "streamvox-split-gguf-v1",
                "target": target,
                "external_dtype": external_dtype,
                "n_embd": str(n_embd),
                "head_count": str(n_heads),
                "head_size": str(per_head),
                "orig_vocab_size": str(orig_vocab),
                "token_embd_ggml_type": token_embd.tensor_type.name,
                "output_ggml_type": output_weight.tensor_type.name,
            },
        )
        summary = {
            "target": target,
            "architecture": arch,
            "n_embd": n_embd,
            "orig_vocab_size": orig_vocab,
            "new_vocab_size": 1,
            "head_count": n_heads,
            "head_size": per_head,
            "output_ggml_type": output_weight.tensor_type.name,
            "external_dtype": external_dtype,
            "slim_gguf": str(slim_path),
            "slim_gguf_size": slim_path.stat().st_size,
            "slim_gguf_sha256": sha256_file(slim_path),
            "external_safetensors": str(ext_path),
            "external_safetensors_size": ext_path.stat().st_size,
            "external_safetensors_sha256": sha256_file(ext_path),
            "meta_path": str(meta_path),
        }
        # 落盘元数据仅保存相对文件名，彻底杜绝将本机绝对路径写入可分发的 JSON 文件。
        disk_meta = {
            **summary,
            "source_gguf": src_path.name,
            "slim_gguf": slim_path.name,
            "external_safetensors": ext_path.name,
            "meta_path": meta_path.name,
        }
        meta_path.write_text(json.dumps(disk_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if verify:
        summary["verification"] = verify_split_gguf_heads(src_path, summary)
        meta_target = Path(summary.get("meta_path") or summary.get("subset_head_map"))
        existing = json.loads(meta_target.read_text(encoding="utf-8"))
        existing["verification"] = summary["verification"]
        meta_target.write_text(json.dumps(existing, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary
