"""将本机 MOSS-TTS-Nano ONNX 资产直接离线转换为 llama.cpp b8683 `starcoder2` GGUF。

设计要点：
- 零额外第三方依赖：直接解析本机 `moss_tts_decode_step.onnx` /
  `moss_tts_local_fixed_sampled_frame.onnx` 及其共享外部数据文件
  `moss_tts_global_shared.data` / `moss_tts_local_shared.data`。
- 正确展开 `Identity` 节点共享的 `LayerNormalization` 权重别名，避免读取 `ln_f.weight` 等报错。
- 对 `attn_q.{weight,bias}` 与 `attn_k.{weight,bias}` 执行 `interleaved -> neox` 正交置换，
  对齐 llama.cpp `starcoder2` 原生 NeoX RoPE 布局，实现与原版 ONNX 数值零损一致。
- 输出 `global.gguf`（12L `starcoder2`, `vocab_size=1`）、`local.gguf`（1L `starcoder2`,
  `vocab_size=1`）、外置 `moss_embeddings_and_heads.safetensors`（`wte + 16×audio_emb` 与
  `text_lm_head + 16×audio_lm_heads`）以及 `moss_gguf_meta.json`。
"""

from __future__ import annotations

import ctypes as ct
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import gguf
import gguf.quants
import numpy as np

from . import load_safetensors, save_safetensors, sha256_file
from .onnx_proto import GraphProtoData, NodeProtoData, TensorProtoData, load_onnx_model, resolve_identity_aliases

_PRECISION_TO_FILE_TYPE: dict[str, gguf.LlamaFileType] = {
    "f32": gguf.LlamaFileType.ALL_F32,
    "f16": gguf.LlamaFileType.MOSTLY_F16,
    "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
}

_AUDIO_EMB_RE = re.compile(r"audio_embeddings\.(\d+)\.weight$")
_AUDIO_HEAD_RE = re.compile(r"audio_lm_heads\.(\d+)(?:/|$)")


@dataclass(frozen=True)
class TransformerLayerWeights:
    """单层 MOSS Transformer（Pre-LN + 融合 QKV + 2 层 GELU MLP）权重集合。"""

    ln1_weight: np.ndarray
    ln1_bias: np.ndarray
    c_attn_weight: np.ndarray
    c_attn_bias: np.ndarray
    c_proj_weight: np.ndarray
    c_proj_bias: np.ndarray
    ln2_weight: np.ndarray
    ln2_bias: np.ndarray
    fc_in_weight: np.ndarray
    fc_in_bias: np.ndarray
    fc_out_weight: np.ndarray
    fc_out_bias: np.ndarray


@dataclass(frozen=True)
class ExtractedTransformer:
    """从 ONNX 图中抽取的完整 Transformer 权重与超参。"""

    layers: list[TransformerLayerWeights]
    ln_f_weight: np.ndarray
    ln_f_bias: np.ndarray
    hidden_size: int
    ffn_size: int
    layer_norm_eps: float


def permute_interleaved_to_neox(array: np.ndarray, n_heads: int) -> np.ndarray:
    """将交错式（GPT-J/MOSS）RoPE 的 Q/K 权重或偏置正交置换为 NeoX 半分式布局。

    数学依据：
    - 交错式 RoPE 对相邻偶奇维度 `(2k, 2k+1)` 施加二维旋转；
    - llama.cpp `starcoder2` 架构使用 NeoX RoPE，对前半与后半 `(k, k + d/2)` 施加旋转；
    - 对 `W_q / b_q / W_k / b_k` 施加相同行置换矩阵 `P` 后，注意力内积
      `(R_neox P q)^T (R_neox P k) = q^T R_interleaved^T R_interleaved k` 严格相等。

    Args:
        array: 形状为 `(n_heads * head_dim, in_dim)` 的二维权重或 `(n_heads * head_dim,)` 的一维偏置。
        n_heads: 注意力头数。

    Returns:
        置换后的连续 NumPy 数组，形状与数据类型与输入一致。

    Raises:
        ValueError: 维度不为 1/2、头数非法或 `head_dim` 非偶数时抛出。
    """
    if n_heads <= 0:
        raise ValueError(f"n_heads 必须为正整数：{n_heads}")
    if array.ndim not in (1, 2):
        raise ValueError(f"仅支持 1D 偏置或 2D 权重置换，当前 ndim={array.ndim}")
    out_dim = int(array.shape[0])
    if out_dim % n_heads != 0:
        raise ValueError(f"输出维度 {out_dim} 无法被头数 {n_heads} 整除。")
    head_dim = out_dim // n_heads
    if head_dim % 2 != 0:
        raise ValueError(f"每头维度 {head_dim} 必须为偶数以执行 RoPE 置换。")

    half = head_dim // 2
    if array.ndim == 2:
        in_dim = int(array.shape[1])
        permuted = array.reshape(n_heads, half, 2, in_dim).transpose(0, 2, 1, 3).reshape(out_dim, in_dim)
    else:
        permuted = array.reshape(n_heads, half, 2).transpose(0, 2, 1).reshape(out_dim)
    return np.ascontiguousarray(permuted)


def resolve_moss_onnx_dir(source_dir: Path) -> Path:
    """定位包含 `moss_tts_decode_step.onnx` 的 MOSS ONNX 目录。

    Args:
        source_dir: 用户传入的模型根目录、`ckpt/` 目录或 `MOSS-TTS-Nano-100M-ONNX/` 目录。

    Returns:
        实际存放 MOSS ONNX 文件的目录路径。

    Raises:
        FileNotFoundError: 找不到 `moss_tts_decode_step.onnx` 时抛出。
    """
    root = Path(source_dir).resolve()
    candidates = [
        root,
        root / "MOSS-TTS-Nano-100M-ONNX",
        root / "ckpt",
        root / "ckpt" / "MOSS-TTS-Nano-100M-ONNX",
    ]
    for candidate in candidates:
        if (candidate / "moss_tts_decode_step.onnx").is_file():
            return candidate
    raise FileNotFoundError(f"在 {root} 下未找到 moss_tts_decode_step.onnx。")


def _resolve_alias(name: str, aliases: dict[str, str]) -> str:
    """沿 `Identity` 别名链追踪到真实 initializer 名称（防环）。"""
    seen: set[str] = set()
    cur = name
    while cur in aliases and cur not in seen:
        seen.add(cur)
        cur = aliases[cur]
    return cur


def _read_init_f32(
    name: str,
    init_map: dict[str, TensorProtoData],
    aliases: dict[str, str],
    base_dir: Path,
) -> np.ndarray:
    """经别名解析后读取 initializer 并转为连续 FP32 数组。"""
    real_name = _resolve_alias(name, aliases)
    tensor = init_map.get(real_name)
    if tensor is None:
        raise KeyError(f"ONNX 图中缺少 initializer：{name} (解析后={real_name})")
    return np.ascontiguousarray(tensor.to_numpy(base_dir=base_dir), dtype=np.float32)


def _find_matmul_and_bias_in_span(
    nodes: list[NodeProtoData],
    start: int,
    end: int,
    init_map: dict[str, TensorProtoData],
    aliases: dict[str, str],
    base_dir: Path,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """提取节点区间 `[start, end)` 内按拓扑顺序出现的所有权重 `MatMul` 及紧邻 `Add` 偏置。"""
    results: list[tuple[np.ndarray, np.ndarray]] = []
    for idx in range(start, end):
        node = nodes[idx]
        if node.op_type != "MatMul" or len(node.inputs) != 2 or not node.outputs:
            continue
        weight_name = next(
            (inp for inp in node.inputs if _resolve_alias(inp, aliases) in init_map),
            None,
        )
        if weight_name is None:
            continue
        weight = _read_init_f32(weight_name, init_map, aliases, base_dir)
        out_dim = int(weight.shape[-1])
        bias = np.zeros((out_dim,), dtype=np.float32)

        # 查找直接消费该 MatMul 输出的 1D 偏置 Add 节点。
        mm_out = node.outputs[0]
        for next_idx in range(idx + 1, min(end, idx + 8)):
            cand = nodes[next_idx]
            if cand.op_type != "Add" or mm_out not in cand.inputs:
                continue
            other = cand.inputs[1] if cand.inputs[0] == mm_out else cand.inputs[0]
            real_other = _resolve_alias(other, aliases)
            if real_other in init_map and init_map[real_other].dims == [out_dim]:
                bias = _read_init_f32(other, init_map, aliases, base_dir)
                break
        results.append((weight, bias))
    return results


def _extract_transformer_from_graph(
    graph: GraphProtoData,
    base_dir: Path,
    *,
    expected_layers: int | None = None,
) -> ExtractedTransformer:
    """按 `LayerNormalization` 边界结构化抽取 MOSS Transformer 全部层权重。"""
    aliases = resolve_identity_aliases(graph)
    init_map = graph.initializer_map()
    ln_indices = [idx for idx, node in enumerate(graph.nodes) if node.op_type == "LayerNormalization"]

    if expected_layers is not None:
        needed_lns = 2 * expected_layers + 1
        if len(ln_indices) < needed_lns:
            raise ValueError(f"ONNX 图中 LayerNormalization 数量不足：{len(ln_indices)} < {needed_lns}")
        ln_indices = ln_indices[:needed_lns]
    else:
        if len(ln_indices) < 3 or (len(ln_indices) - 1) % 2 != 0:
            raise ValueError(f"无法从 {len(ln_indices)} 个 LayerNormalization 推断层数。")
        expected_layers = (len(ln_indices) - 1) // 2

    first_ln = graph.nodes[ln_indices[0]]
    eps_attr = first_ln.get_attr("epsilon")
    eps = float(eps_attr.f) if eps_attr is not None else 1e-5

    layers: list[TransformerLayerWeights] = []
    hidden_size = 0
    ffn_size = 0
    for layer_idx in range(expected_layers):
        ln1_pos = ln_indices[2 * layer_idx]
        ln2_pos = ln_indices[2 * layer_idx + 1]
        next_pos = ln_indices[2 * layer_idx + 2]

        ln1_node = graph.nodes[ln1_pos]
        ln2_node = graph.nodes[ln2_pos]
        ln1_w = _read_init_f32(ln1_node.inputs[1], init_map, aliases, base_dir)
        ln1_b = _read_init_f32(ln1_node.inputs[2], init_map, aliases, base_dir)
        ln2_w = _read_init_f32(ln2_node.inputs[1], init_map, aliases, base_dir)
        ln2_b = _read_init_f32(ln2_node.inputs[2], init_map, aliases, base_dir)

        attn_projs = _find_matmul_and_bias_in_span(graph.nodes, ln1_pos + 1, ln2_pos, init_map, aliases, base_dir)
        if len(attn_projs) != 2:
            raise ValueError(f"第 {layer_idx} 层 Attention 区间应包含 2 个权重 MatMul，实际 {len(attn_projs)}")
        mlp_projs = _find_matmul_and_bias_in_span(graph.nodes, ln2_pos + 1, next_pos, init_map, aliases, base_dir)
        if len(mlp_projs) != 2:
            raise ValueError(f"第 {layer_idx} 层 MLP 区间应包含 2 个权重 MatMul，实际 {len(mlp_projs)}")

        c_attn_w, c_attn_b = attn_projs[0]
        c_proj_w, c_proj_b = attn_projs[1]
        fc_in_w, fc_in_b = mlp_projs[0]
        fc_out_w, fc_out_b = mlp_projs[1]

        hidden_size = int(ln1_w.shape[0])
        ffn_size = int(fc_in_w.shape[1])
        if c_attn_w.shape != (hidden_size, 3 * hidden_size):
            raise ValueError(f"第 {layer_idx} 层 c_attn 形状异常：{c_attn_w.shape}")
        if c_proj_w.shape != (hidden_size, hidden_size):
            raise ValueError(f"第 {layer_idx} 层 c_proj 形状异常：{c_proj_w.shape}")
        if fc_out_w.shape != (ffn_size, hidden_size):
            raise ValueError(f"第 {layer_idx} 层 fc_out 形状异常：{fc_out_w.shape}")

        layers.append(
            TransformerLayerWeights(
                ln1_weight=ln1_w,
                ln1_bias=ln1_b,
                c_attn_weight=c_attn_w,
                c_attn_bias=c_attn_b,
                c_proj_weight=c_proj_w,
                c_proj_bias=c_proj_b,
                ln2_weight=ln2_w,
                ln2_bias=ln2_b,
                fc_in_weight=fc_in_w,
                fc_in_bias=fc_in_b,
                fc_out_weight=fc_out_w,
                fc_out_bias=fc_out_b,
            )
        )

    ln_f_node = graph.nodes[ln_indices[-1]]
    ln_f_w = _read_init_f32(ln_f_node.inputs[1], init_map, aliases, base_dir)
    ln_f_b = _read_init_f32(ln_f_node.inputs[2], init_map, aliases, base_dir)
    return ExtractedTransformer(
        layers=layers,
        ln_f_weight=ln_f_w,
        ln_f_bias=ln_f_b,
        hidden_size=hidden_size,
        ffn_size=ffn_size,
        layer_norm_eps=eps,
    )


def _extract_embeddings_from_global(graph: GraphProtoData, base_dir: Path) -> dict[str, np.ndarray]:
    """从 Global ONNX 提取 `text_embedding` 与所有 `audio_embeddings.{k}`。"""
    aliases = resolve_identity_aliases(graph)
    init_map = graph.initializer_map()
    result: dict[str, np.ndarray] = {}

    for init in graph.initializers:
        if init.name.endswith("wte.weight"):
            result["text_embedding"] = _read_init_f32(init.name, init_map, aliases, base_dir)
            continue
        match = _AUDIO_EMB_RE.search(init.name)
        if match:
            result[f"audio_embeddings.{int(match.group(1))}"] = _read_init_f32(init.name, init_map, aliases, base_dir)

    if "text_embedding" not in result:
        raise ValueError("Global ONNX 中未找到 wte.weight。")
    return result


def _extract_heads_from_local(graph: GraphProtoData, base_dir: Path) -> dict[str, np.ndarray]:
    """从 Local ONNX 提取 `text_lm_head` 与 `audio_lm_heads.{k}` 并转置为 `[vocab, hidden]`。"""
    aliases = resolve_identity_aliases(graph)
    init_map = graph.initializer_map()
    result: dict[str, np.ndarray] = {}

    for node in graph.nodes:
        if node.op_type != "MatMul" or len(node.inputs) != 2:
            continue
        weight_name = next((inp for inp in node.inputs if _resolve_alias(inp, aliases) in init_map), None)
        if weight_name is None:
            continue

        if "text_lm_head" in node.name and "text_lm_head" not in result:
            w = _read_init_f32(weight_name, init_map, aliases, base_dir)
            result["text_lm_head"] = np.ascontiguousarray(w.T)
            continue
        match = _AUDIO_HEAD_RE.search(node.name)
        if match:
            key = f"audio_lm_heads.{int(match.group(1))}"
            if key not in result:
                w = _read_init_f32(weight_name, init_map, aliases, base_dir)
                result[key] = np.ascontiguousarray(w.T)

    if "text_lm_head" not in result:
        raise ValueError("Local ONNX 中未找到 text_lm_head MatMul 节点。")
    return result


def _add_2d_weight(writer: gguf.GGUFWriter, name: str, array: np.ndarray, precision: str) -> None:
    """按目标精度将 2D 权重写入 `GGUFWriter`（支持 `f32`/`f16`/`q8_0`）。"""
    f32 = np.ascontiguousarray(array, dtype=np.float32)
    if precision == "f32":
        writer.add_tensor(name, f32)
    elif precision == "f16":
        writer.add_tensor(name, f32.astype(np.float16))
    elif precision == "q8_0":
        if f32.shape[-1] % 32 != 0:
            raise ValueError(f"Q8_0 要求列维度为 32 的倍数：{name} shape={f32.shape}")
        quantized = gguf.quants.quantize(f32, gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, quantized, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    else:
        raise ValueError(f"不支持的 GGUF 精度：{precision}")


def _write_starcoder2_gguf(
    extracted: ExtractedTransformer,
    output_path: Path,
    *,
    model_name: str,
    n_heads: int,
    context_length: int,
    precision: str,
    rope_theta: float = 10000.0,
) -> None:
    """将抽取的 MOSS Transformer 原子写出为 `vocab_size=1` 的 `starcoder2` GGUF。"""
    if precision not in _PRECISION_TO_FILE_TYPE:
        raise ValueError(f"不支持的精度 {precision!r}，可选：f16 / q8_0 / f32。")
    hidden = extracted.hidden_size
    if hidden % n_heads != 0:
        raise ValueError(f"hidden_size={hidden} 无法被 n_heads={n_heads} 整除。")
    head_dim = hidden // n_heads

    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=target.parent, prefix=".moss-", suffix=".gguf.tmp", delete=False) as handle:
            temp_path = Path(handle.name)

        writer = gguf.GGUFWriter(str(temp_path), "starcoder2")
        writer.add_name(model_name)
        writer.add_file_type(_PRECISION_TO_FILE_TYPE[precision])
        writer.add_context_length(int(context_length))
        writer.add_embedding_length(hidden)
        writer.add_block_count(len(extracted.layers))
        writer.add_feed_forward_length(extracted.ffn_size)
        writer.add_head_count(int(n_heads))
        writer.add_head_count_kv(int(n_heads))
        writer.add_layer_norm_eps(float(extracted.layer_norm_eps))
        writer.add_rope_freq_base(float(rope_theta))
        writer.add_rope_dimension_count(head_dim)
        writer.add_vocab_size(1)
        writer.add_tokenizer_model("none")
        writer.add_token_list(["<dummy>"])

        # vocab_size=1 占位权重，使 llama.cpp 跳过大词表 LM Head 投影而走外置 embedding/head。
        dummy_row = np.zeros((1, hidden), dtype=np.float32)
        writer.add_tensor("token_embd.weight", dummy_row)
        writer.add_tensor("output.weight", dummy_row)
        writer.add_tensor("output_norm.weight", extracted.ln_f_weight.astype(np.float32, copy=False))
        writer.add_tensor("output_norm.bias", extracted.ln_f_bias.astype(np.float32, copy=False))

        for idx, layer in enumerate(extracted.layers):
            prefix = f"blk.{idx}"
            writer.add_tensor(f"{prefix}.attn_norm.weight", layer.ln1_weight.astype(np.float32, copy=False))
            writer.add_tensor(f"{prefix}.attn_norm.bias", layer.ln1_bias.astype(np.float32, copy=False))

            # ONNX MatMul 为 [in, out]，GGUF Linear 为 [out, in]；拆分 Q/K/V 后对 Q/K 做 NeoX 置换。
            qkv_w = np.ascontiguousarray(layer.c_attn_weight.T)
            wq, wk, wv = np.split(qkv_w, 3, axis=0)
            bq, bk, bv = np.split(layer.c_attn_bias, 3, axis=0)

            _add_2d_weight(writer, f"{prefix}.attn_q.weight", permute_interleaved_to_neox(wq, n_heads), precision)
            _add_2d_weight(writer, f"{prefix}.attn_k.weight", permute_interleaved_to_neox(wk, n_heads), precision)
            _add_2d_weight(writer, f"{prefix}.attn_v.weight", wv, precision)
            _add_2d_weight(writer, f"{prefix}.attn_output.weight", np.ascontiguousarray(layer.c_proj_weight.T), precision)

            writer.add_tensor(f"{prefix}.attn_q.bias", permute_interleaved_to_neox(bq, n_heads).astype(np.float32, copy=False))
            writer.add_tensor(f"{prefix}.attn_k.bias", permute_interleaved_to_neox(bk, n_heads).astype(np.float32, copy=False))
            writer.add_tensor(f"{prefix}.attn_v.bias", np.ascontiguousarray(bv, dtype=np.float32))
            writer.add_tensor(f"{prefix}.attn_output.bias", np.ascontiguousarray(layer.c_proj_bias, dtype=np.float32))

            writer.add_tensor(f"{prefix}.ffn_norm.weight", layer.ln2_weight.astype(np.float32, copy=False))
            writer.add_tensor(f"{prefix}.ffn_norm.bias", layer.ln2_bias.astype(np.float32, copy=False))
            _add_2d_weight(writer, f"{prefix}.ffn_up.weight", np.ascontiguousarray(layer.fc_in_weight.T), precision)
            writer.add_tensor(f"{prefix}.ffn_up.bias", np.ascontiguousarray(layer.fc_in_bias, dtype=np.float32))
            _add_2d_weight(writer, f"{prefix}.ffn_down.weight", np.ascontiguousarray(layer.fc_out_weight.T), precision)
            writer.add_tensor(f"{prefix}.ffn_down.bias", np.ascontiguousarray(layer.fc_out_bias, dtype=np.float32))

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        os.replace(temp_path, target)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


_LLAMA_LIB_CACHE: Any = None


def _resolve_worktree_main_bin(repo_root: Path) -> Path | None:
    """若当前目录为 git worktree，解析主仓库下的 `streamvox/bin` 路径。"""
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


def _discover_llama_bin_dir() -> Path | None:
    """查找包含 llama.cpp b8683 动态库的目录（兼容独立 git worktree 缺少未跟踪 bin/ 的场景）。"""
    candidates: list[Path] = []
    env_bin = os.environ.get("STREAMVOX_LLAMA_BIN")
    if env_bin:
        candidates.append(Path(env_bin))

    repo_root = Path(__file__).resolve().parents[2]
    candidates.append(repo_root / "streamvox" / "bin")
    main_bin = _resolve_worktree_main_bin(repo_root)
    if main_bin is not None:
        candidates.append(main_bin)

    # 兼容直接用主仓库 .venv 或发布目录 venv-cuda 调用离线工具。
    exe_path = Path(sys.executable).resolve()
    for parent in exe_path.parents[:5]:
        candidates.append(parent / "streamvox" / "bin")

    for cand in candidates:
        if cand.is_dir() and any((cand / lib).is_file() for lib in ("llama.dll", "libllama.so", "libllama.dylib")):
            return cand
    return None


def _load_llama_native() -> Any:
    """加载本机 llama.cpp b8683 原生封装（兼容 Wave 1A 重构前后路径与 git worktree）。"""
    global _LLAMA_LIB_CACHE
    if _LLAMA_LIB_CACHE is not None:
        return _LLAMA_LIB_CACHE
    try:
        from streamvox.backends.llama.native import NativeLibrary, native_library
    except ImportError:
        from streamvox.models.llama_native import NativeLibrary, native_library

    try:
        _LLAMA_LIB_CACHE = native_library()
        return _LLAMA_LIB_CACHE
    except FileNotFoundError:
        bin_dir = _discover_llama_bin_dir()
        if bin_dir is None:
            raise
        _LLAMA_LIB_CACHE = NativeLibrary(bin_dir)
        return _LLAMA_LIB_CACHE


def run_llama_embeddings_cpu(gguf_path: Path, embeddings: np.ndarray, *, n_ctx: int = 256) -> np.ndarray:
    """使用 llama.cpp b8683 CPU 后端对给定输入嵌入序列执行一次前向并返回全部位置隐态。

    Args:
        gguf_path: 待测 GGUF 文件路径。
        embeddings: 形状为 `(seq_len, hidden_size)` 的 FP32 嵌入矩阵。
        n_ctx: 测试上下文长度。

    Returns:
        形状为 `(seq_len, hidden_size)` 的 FP32 输出隐态矩阵。

    Raises:
        RuntimeError: 模型加载、上下文创建或 `llama_decode` 失败时抛出。
    """
    emb = np.ascontiguousarray(embeddings, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"embeddings 必须为二维数组，当前 shape={emb.shape}")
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
        model_embd = int(lib.llama_model_n_embd(model))
        if model_embd != hidden:
            raise RuntimeError(f"GGUF 隐态维度不匹配：{model_embd} != {hidden}")

        cparams = lib.llama_context_default_params()
        cparams.n_ctx = max(int(n_ctx), seq_len + 16)
        cparams.n_batch = max(seq_len, 16)
        cparams.n_ubatch = max(seq_len, 16)
        cparams.embeddings = True
        cparams.pooling_type = 0  # LLAMA_POOLING_TYPE_NONE：按 token 返回末层隐态。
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
            batch.logits[pos] = 1

        status = int(lib.llama_decode(ctx, batch))
        if status != 0:
            raise RuntimeError(f"llama_decode 返回错误码 {status}：{gguf_path}")

        outputs = np.empty((seq_len, hidden), dtype=np.float32)
        for pos in range(seq_len):
            ptr = lib.llama_get_embeddings_ith(ctx, pos)
            if not ptr:
                raise RuntimeError(f"llama_get_embeddings_ith({pos}) 返回空指针：{gguf_path}")
            outputs[pos] = np.ctypeslib.as_array(ptr, shape=(hidden,)).copy()
        return outputs
    finally:
        if batch is not None:
            lib.llama_batch_free(batch)
        if ctx:
            lib.llama_free(ctx)
        lib.llama_model_free(model)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个数组展平后的余弦相似度。"""
    va = a.astype(np.float64).reshape(-1)
    vb = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 1.0 if np.allclose(va, vb) else 0.0
    return float(np.dot(va, vb) / denom)


def verify_moss_gguf_conversion(
    source_dir: Path,
    output_dir: Path,
    *,
    min_cos_sim: float = 0.9999,
) -> dict[str, Any]:
    """使用原版 ONNX prefill 与 llama.cpp b8683 对拍校验 MOSS GGUF 数值等价性。

    Args:
        source_dir: 源 MOSS ONNX 目录（含 `moss_tts_prefill.onnx`）。
        output_dir: 转换产物目录（含 `global.gguf`、`local.gguf`、`moss_embeddings_and_heads.safetensors`）。
        min_cos_sim: Global 隐态余弦相似度最低门禁阈值。

    Returns:
        包含 `global_cos_similarity`、`global_max_abs_diff`、`global_mean_abs_diff`、
        `local_decode_ok`、`passed` 的校验报告字典。

    Raises:
        RuntimeError: 数值对拍未达门禁或 `local.gguf` 加载解码失败时抛出。
    """
    import onnxruntime as ort

    onnx_dir = resolve_moss_onnx_dir(source_dir)
    out_dir = Path(output_dir).resolve()
    prefill_path = onnx_dir / "moss_tts_prefill.onnx"
    if not prefill_path.is_file():
        raise FileNotFoundError(f"校验需要原版 prefill ONNX：{prefill_path}")

    tensors, _ = load_safetensors(out_dir / "moss_embeddings_and_heads.safetensors")
    meta_path = out_dir / "moss_gguf_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    n_vq = int(meta.get("n_vq", 16))
    audio_pad = int(meta.get("audio_pad_token_id", 1024))
    text_vocab = int(tensors["text_embedding"].shape[0])
    audio_vocab = int(tensors["audio_embeddings.0"].shape[0])

    # 构造包含纯文本步与多码本音频步的确定性测试序列，同时覆盖 RoPE 多位置旋转。
    seq_len = 5
    input_ids = np.full((1, seq_len, n_vq + 1), audio_pad, dtype=np.int64)
    for t in range(seq_len):
        input_ids[0, t, 0] = (4 + t * 17) % text_vocab
        if t >= 2:
            for q in range(n_vq):
                input_ids[0, t, q + 1] = (t * 31 + q * 7) % audio_vocab
    attention_mask = np.ones((1, seq_len), dtype=np.int64)

    session = ort.InferenceSession(str(prefill_path), providers=["CPUExecutionProvider"])
    # 按 prefill 图实际声明的整数位宽自动适配 int32/int64 输入。
    input_types = {meta.name: str(meta.type) for meta in session.get_inputs()}
    ids_dtype = np.int32 if input_types.get("input_ids") == "tensor(int32)" else np.int64
    mask_dtype = np.int32 if input_types.get("attention_mask") == "tensor(int32)" else np.int64
    onnx_hidden = np.asarray(
        session.run(
            ["global_hidden"],
            {
                "input_ids": input_ids.astype(ids_dtype, copy=False),
                "attention_mask": attention_mask.astype(mask_dtype, copy=False),
            },
        )[0][0],
        dtype=np.float32,
    )

    # 使用导出的 safetensors 嵌入表合成输入嵌入，与 prefill 图内逻辑保持严格一致。
    summed = tensors["text_embedding"][input_ids[0, :, 0]].astype(np.float32, copy=True)
    for q in range(n_vq):
        ids_q = input_ids[0, :, q + 1]
        valid = ids_q != audio_pad
        if np.any(valid):
            summed[valid] += tensors[f"audio_embeddings.{q}"][ids_q[valid]]

    gguf_hidden = run_llama_embeddings_cpu(out_dir / "global.gguf", summed, n_ctx=64)
    diff = np.abs(onnx_hidden - gguf_hidden)
    cos_sim = _cosine_similarity(onnx_hidden, gguf_hidden)
    max_abs = float(np.max(diff))
    mean_abs = float(np.mean(diff))

    # 验证 local.gguf 能正常在 b8683 上解码，且所有外置 head 投影输出有限值。
    local_in = np.stack([gguf_hidden[-1], tensors["text_embedding"][input_ids[0, -1, 0]]], axis=0)
    local_hidden = run_llama_embeddings_cpu(out_dir / "local.gguf", local_in, n_ctx=32)
    text_logits = local_hidden[0] @ tensors["text_lm_head"].T
    audio0_logits = local_hidden[1] @ tensors["audio_lm_heads.0"].T
    local_ok = bool(np.all(np.isfinite(local_hidden)) and np.all(np.isfinite(text_logits)) and np.all(np.isfinite(audio0_logits)))

    passed = cos_sim >= float(min_cos_sim) and local_ok
    report = {
        "global_cos_similarity": cos_sim,
        "global_max_abs_diff": max_abs,
        "global_mean_abs_diff": mean_abs,
        "min_cos_sim": float(min_cos_sim),
        "local_decode_ok": local_ok,
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(
            f"MOSS GGUF 数值校验未通过：cos_sim={cos_sim:.6f} (门禁 {min_cos_sim}), "
            f"max_abs={max_abs:.6f}, local_ok={local_ok}"
        )
    return report


def convert_moss_onnx_to_gguf(
    source_dir: Path,
    output_dir: Path,
    *,
    precision: str = "f16",
    head_dtype: str = "fp32",
    global_context_length: int = 4096,
    local_context_length: int = 64,
    n_heads: int | None = None,
    verify: bool = False,
    min_cos_sim: float | None = None,
) -> dict[str, Any]:
    """将 MOSS-TTS-Nano 本地 ONNX 模型离线转换为 GGUF + 外置 safetensors。

    Args:
        source_dir: 本地 MOSS ONNX 模型目录（可传包根目录或 `MOSS-TTS-Nano-100M-ONNX`）。
        output_dir: 转换产物输出目录（绝不覆盖源目录）。
        precision: Transformer 2D 权重 GGUF 精度，可选 `f16`、`q8_0`、`f32`。
        head_dtype: 外置嵌入与 LM Head 存储精度，可选 `fp32` 或 `fp16`。
        global_context_length: `global.gguf` 上下文长度元数据。
        local_context_length: `local.gguf` 上下文长度元数据。
        n_heads: 可选显式指定注意力头数；默认从 `tts_browser_onnx_meta.json` 读取或回退为 `12`。
        verify: 为 True 时自动执行 ONNX vs llama.cpp b8683 数值对拍门禁。
        min_cos_sim: 自定义余弦相似度门禁；默认 `q8_0` 为 `0.999`，`f16`/`f32` 为 `0.9999`。

    Returns:
        转换产物摘要字典（包含路径、体积、超参与可选 `verification` 报告）。

    Raises:
        ValueError: 参数非法或源目录与输出目录重合时抛出。
    """
    onnx_dir = resolve_moss_onnx_dir(source_dir)
    out_dir = Path(output_dir).resolve()
    if out_dir == onnx_dir:
        raise ValueError("输出目录不得与源 ONNX 目录相同，禁止就地覆盖原权重。")
    if head_dtype not in {"fp32", "fp16"}:
        raise ValueError(f"head_dtype 仅支持 fp32 或 fp16：{head_dtype!r}")

    meta_file = onnx_dir / "tts_browser_onnx_meta.json"
    model_cfg: dict[str, Any] = {}
    if meta_file.is_file():
        model_cfg = json.loads(meta_file.read_text(encoding="utf-8")).get("model_config", {})

    global_heads = int(n_heads or model_cfg.get("global_heads", 12))
    local_heads = int(n_heads or model_cfg.get("local_heads", global_heads))
    expected_global_layers = int(model_cfg["global_layers"]) if "global_layers" in model_cfg else None
    expected_local_layers = int(model_cfg.get("local_layers", 1))

    global_model = load_onnx_model(onnx_dir / "moss_tts_decode_step.onnx")
    local_model = load_onnx_model(onnx_dir / "moss_tts_local_fixed_sampled_frame.onnx")

    global_tf = _extract_transformer_from_graph(global_model.graph, onnx_dir, expected_layers=expected_global_layers)
    local_tf = _extract_transformer_from_graph(local_model.graph, onnx_dir, expected_layers=expected_local_layers)
    embeddings = _extract_embeddings_from_global(global_model.graph, onnx_dir)
    heads = _extract_heads_from_local(local_model.graph, onnx_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    global_gguf = out_dir / "global.gguf"
    local_gguf = out_dir / "local.gguf"
    st_path = out_dir / "moss_embeddings_and_heads.safetensors"
    meta_out = out_dir / "moss_gguf_meta.json"

    _write_starcoder2_gguf(
        global_tf,
        global_gguf,
        model_name=f"moss-tts-nano-global-{precision}",
        n_heads=global_heads,
        context_length=global_context_length,
        precision=precision,
    )
    _write_starcoder2_gguf(
        local_tf,
        local_gguf,
        model_name=f"moss-tts-nano-local-{precision}",
        n_heads=local_heads,
        context_length=local_context_length,
        precision=precision,
    )

    np_head_dtype = np.float16 if head_dtype == "fp16" else np.float32
    external_tensors = {
        key: np.ascontiguousarray(val, dtype=np_head_dtype)
        for key, val in {**embeddings, **heads}.items()
    }
    save_safetensors(
        st_path,
        external_tensors,
        metadata={
            "format": "streamvox-moss-gguf-v1",
            "precision": precision,
            "head_dtype": head_dtype,
        },
    )

    n_vq = sum(1 for key in embeddings if key.startswith("audio_embeddings."))
    summary: dict[str, Any] = {
        "schema_version": 1,
        "architecture": "starcoder2",
        "precision": precision,
        "head_dtype": head_dtype,
        "hidden_size": global_tf.hidden_size,
        "ffn_size": global_tf.ffn_size,
        "global_layers": len(global_tf.layers),
        "global_heads": global_heads,
        "local_layers": len(local_tf.layers),
        "local_heads": local_heads,
        "n_vq": n_vq,
        "audio_pad_token_id": int(model_cfg.get("audio_pad_token_id", 1024)),
        "files": {
            "global.gguf": {"size": global_gguf.stat().st_size, "sha256": sha256_file(global_gguf)},
            "local.gguf": {"size": local_gguf.stat().st_size, "sha256": sha256_file(local_gguf)},
            "moss_embeddings_and_heads.safetensors": {
                "size": st_path.stat().st_size,
                "sha256": sha256_file(st_path),
            },
        },
    }
    meta_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if verify:
        threshold = min_cos_sim if min_cos_sim is not None else (0.999 if precision == "q8_0" else 0.9999)
        summary["verification"] = verify_moss_gguf_conversion(onnx_dir, out_dir, min_cos_sim=threshold)
        meta_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    return summary
