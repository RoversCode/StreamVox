"""离线最大效果资产转换工具集单元测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import gguf
import gguf.quants
import numpy as np
import pytest

from tools.convert_assets import load_safetensors, save_safetensors, sha256_file
from tools.convert_assets.moss_onnx_to_gguf import (
    convert_moss_onnx_to_gguf,
    permute_interleaved_to_neox,
    run_llama_embeddings_cpu,
)
from tools.convert_assets.onnx_cuda_bf16 import convert_onnx_to_cuda_bf16
from tools.convert_assets.onnx_proto import (
    DATA_LOCATION_EXTERNAL,
    TENSOR_BFLOAT16,
    TENSOR_FLOAT,
    TENSOR_INT64,
    AttributeProtoData,
    GraphProtoData,
    ModelProtoData,
    NodeProtoData,
    TensorProtoData,
    bf16_uint16_to_float32,
    eliminate_redundant_casts,
    float32_to_bf16_uint16,
    load_onnx_model,
    make_value_info_bytes,
    save_onnx_model,
    write_external_data_blob,
)
from tools.convert_assets.pack_breeze_weights import pack_breeze_bundle
from tools.convert_assets.split_gguf_heads import (
    bytes_per_row_for_ggml_type,
    dequantize_gguf_rows,
    slice_gguf_rows_raw,
    split_gguf_heads,
)


def _make_f32_tensor(name: str, array: np.ndarray) -> TensorProtoData:
    """构造内联 FP32 `TensorProtoData`。"""
    arr = np.ascontiguousarray(array, dtype="<f4")
    t = TensorProtoData(name=name)
    t.set_inline_bytes(arr.tobytes(), data_type=TENSOR_FLOAT, dims=list(arr.shape))
    return t


def _make_i64_tensor(name: str, values: list[int]) -> TensorProtoData:
    """构造内联 INT64 `TensorProtoData`。"""
    arr = np.asarray(values, dtype="<i8")
    t = TensorProtoData(name=name)
    t.set_inline_bytes(arr.tobytes(), data_type=TENSOR_INT64, dims=list(arr.shape))
    return t


def _build_synthetic_rmsnorm_model(opset: int) -> ModelProtoData:
    """构造包含手写 5 算子 RMSNorm + MatMul + Conv + Softmax 的合成 FP32 ONNX 图。"""
    rng = np.random.default_rng(7)
    dim = 64
    scale = _make_f32_tensor("norm.weight", np.ones((dim,), dtype=np.float32) * 1.1)
    two = _make_f32_tensor("const_two", np.asarray(2.0, dtype=np.float32))
    eps = _make_f32_tensor("const_eps", np.asarray(1e-6, dtype=np.float32))
    one = _make_f32_tensor("const_one", np.asarray(1.0, dtype=np.float32))
    mm_w = _make_f32_tensor("proj.weight", (rng.standard_normal((dim, dim)) * 0.1).astype(np.float32))
    conv_w = _make_f32_tensor("conv.weight", (rng.standard_normal((dim, dim, 1)) * 0.1).astype(np.float32))

    inits = [scale, two, eps, one, mm_w, conv_w]
    nodes: list[NodeProtoData] = [
        NodeProtoData(op_type="Pow", name="rms_pow", inputs=["x", "const_two"], outputs=["x_sq"]),
    ]
    if opset >= 18:
        axes_t = _make_i64_tensor("const_axes", [-1])
        inits.append(axes_t)
        nodes.append(
            NodeProtoData(
                op_type="ReduceMean",
                name="rms_mean",
                inputs=["x_sq", "const_axes"],
                outputs=["x_mean"],
                attributes=[AttributeProtoData.make_int("keepdims", 1)],
            )
        )
    else:
        nodes.append(
            NodeProtoData(
                op_type="ReduceMean",
                name="rms_mean",
                inputs=["x_sq"],
                outputs=["x_mean"],
                attributes=[
                    AttributeProtoData.make_int("keepdims", 1),
                    AttributeProtoData.make_ints("axes", [-1]),
                ],
            )
        )

    nodes.extend(
        [
            NodeProtoData(op_type="Add", name="rms_add", inputs=["x_mean", "const_eps"], outputs=["x_var"]),
            NodeProtoData(op_type="Sqrt", name="rms_sqrt", inputs=["x_var"], outputs=["x_std"]),
            NodeProtoData(op_type="Div", name="rms_div", inputs=["const_one", "x_std"], outputs=["x_inv"]),
            NodeProtoData(op_type="Mul", name="rms_mul_x", inputs=["x", "x_inv"], outputs=["x_hat"]),
            NodeProtoData(op_type="Mul", name="rms_mul_w", inputs=["x_hat", "norm.weight"], outputs=["x_norm"]),
            NodeProtoData(op_type="MatMul", name="linear_proj", inputs=["x_norm", "proj.weight"], outputs=["mm_out"]),
            NodeProtoData(
                op_type="Transpose",
                name="to_ncl",
                inputs=["mm_out"],
                outputs=["ncl_in"],
                attributes=[AttributeProtoData.make_ints("perm", [0, 2, 1])],
            ),
            NodeProtoData(op_type="Conv", name="safe_conv", inputs=["ncl_in", "conv.weight"], outputs=["conv_out"]),
            NodeProtoData(
                op_type="Softmax",
                name="safe_softmax",
                inputs=["conv_out"],
                outputs=["y"],
                attributes=[AttributeProtoData.make_int("axis", -1)],
            ),
        ]
    )

    graph = GraphProtoData(
        name=f"synthetic_rms_opset{opset}",
        nodes=nodes,
        initializers=inits,
        raw_inputs=[make_value_info_bytes("x", TENSOR_FLOAT, [1, 4, dim], field_num=11)],
        raw_outputs=[make_value_info_bytes("y", TENSOR_FLOAT, [1, dim, 4], field_num=12)],
    )
    return ModelProtoData(ir_version=9, opset_imports=[("", opset)], graph=graph)


def _build_synthetic_moss_dir(root: Path, *, hidden: int = 64, ffn: int = 128, n_heads: int = 4) -> Path:
    """构造含 Identity LN 别名与外部数据文件的轻量 2 层 Global + 1 层 Local MOSS 目录。"""
    rng = np.random.default_rng(42)
    root.mkdir(parents=True, exist_ok=True)

    # 构造 2 层 Global decode_step ONNX，所有 5 个 LayerNorm 权重通过 Identity 共享 h.0.ln_1.weight。
    g_entries: list[tuple[TensorProtoData, bytes]] = []
    g_inits: list[TensorProtoData] = []
    g_nodes: list[NodeProtoData] = []

    def _add_ext(name: str, arr: np.ndarray, sink: list[tuple[TensorProtoData, bytes]], inits: list[TensorProtoData]) -> None:
        raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        t = TensorProtoData(name=name, dims=list(arr.shape), data_type=TENSOR_FLOAT)
        sink.append((t, raw))
        inits.append(t)

    _add_ext("core.model.transformer.wte.weight", rng.standard_normal((16, hidden)).astype(np.float32), g_entries, g_inits)
    _add_ext("core.model.audio_embeddings.0.weight", rng.standard_normal((8, hidden)).astype(np.float32), g_entries, g_inits)
    _add_ext("core.model.audio_embeddings.1.weight", rng.standard_normal((8, hidden)).astype(np.float32), g_entries, g_inits)

    shared_ln_w = np.linspace(0.8, 1.2, hidden, dtype=np.float32)
    _add_ext("core.model.transformer.h.0.ln_1.weight", shared_ln_w, g_entries, g_inits)
    for alias in (
        "core.model.transformer.h.0.ln_2.weight",
        "core.model.transformer.h.1.ln_1.weight",
        "core.model.transformer.h.1.ln_2.weight",
        "core.model.transformer.ln_f.weight",
    ):
        g_nodes.append(
            NodeProtoData(
                op_type="Identity",
                name=f"id_{alias}",
                inputs=["core.model.transformer.h.0.ln_1.weight"],
                outputs=[alias],
            )
        )

    cur = "x_in"
    for layer_idx in range(2):
        _add_ext(f"core.model.transformer.h.{layer_idx}.ln_1.bias", rng.standard_normal((hidden,)).astype(np.float32) * 0.1, g_entries, g_inits)
        _add_ext(f"core.model.transformer.h.{layer_idx}.ln_2.bias", rng.standard_normal((hidden,)).astype(np.float32) * 0.1, g_entries, g_inits)
        _add_ext(f"g_l{layer_idx}_c_attn_w", rng.standard_normal((hidden, 3 * hidden)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"core.model.transformer.h.{layer_idx}.attn.c_attn.bias", rng.standard_normal((3 * hidden,)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"g_l{layer_idx}_c_proj_w", rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"core.model.transformer.h.{layer_idx}.attn.c_proj.bias", rng.standard_normal((hidden,)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"g_l{layer_idx}_fc_in_w", rng.standard_normal((hidden, ffn)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"core.model.transformer.h.{layer_idx}.mlp.fc_in.bias", rng.standard_normal((ffn,)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"g_l{layer_idx}_fc_out_w", rng.standard_normal((ffn, hidden)).astype(np.float32) * 0.05, g_entries, g_inits)
        _add_ext(f"core.model.transformer.h.{layer_idx}.mlp.fc_out.bias", rng.standard_normal((hidden,)).astype(np.float32) * 0.05, g_entries, g_inits)

        g_nodes.extend(
            [
                NodeProtoData(
                    op_type="LayerNormalization",
                    name=f"/ln_1_{layer_idx}",
                    inputs=[cur, f"core.model.transformer.h.{layer_idx}.ln_1.weight", f"core.model.transformer.h.{layer_idx}.ln_1.bias"],
                    outputs=[f"h{layer_idx}_ln1"],
                    attributes=[AttributeProtoData.make_float("epsilon", 1e-5)],
                ),
                NodeProtoData(op_type="MatMul", name=f"/c_attn_{layer_idx}/MatMul", inputs=[f"h{layer_idx}_ln1", f"g_l{layer_idx}_c_attn_w"], outputs=[f"h{layer_idx}_qkv_mm"]),
                NodeProtoData(op_type="Add", name=f"/c_attn_{layer_idx}/Add", inputs=[f"h{layer_idx}_qkv_mm", f"core.model.transformer.h.{layer_idx}.attn.c_attn.bias"], outputs=[f"h{layer_idx}_qkv"]),
                NodeProtoData(op_type="MatMul", name=f"/c_proj_{layer_idx}/MatMul", inputs=[f"h{layer_idx}_qkv", f"g_l{layer_idx}_c_proj_w"], outputs=[f"h{layer_idx}_proj_mm"]),
                NodeProtoData(op_type="Add", name=f"/c_proj_{layer_idx}/Add", inputs=[f"h{layer_idx}_proj_mm", f"core.model.transformer.h.{layer_idx}.attn.c_proj.bias"], outputs=[f"h{layer_idx}_attn"]),
                NodeProtoData(
                    op_type="LayerNormalization",
                    name=f"/ln_2_{layer_idx}",
                    inputs=[f"h{layer_idx}_attn", f"core.model.transformer.h.{layer_idx}.ln_2.weight", f"core.model.transformer.h.{layer_idx}.ln_2.bias"],
                    outputs=[f"h{layer_idx}_ln2"],
                    attributes=[AttributeProtoData.make_float("epsilon", 1e-5)],
                ),
                NodeProtoData(op_type="MatMul", name=f"/mlp/fc_in_{layer_idx}/MatMul", inputs=[f"h{layer_idx}_ln2", f"g_l{layer_idx}_fc_in_w"], outputs=[f"h{layer_idx}_up_mm"]),
                NodeProtoData(op_type="Add", name=f"/mlp/fc_in_{layer_idx}/Add", inputs=[f"h{layer_idx}_up_mm", f"core.model.transformer.h.{layer_idx}.mlp.fc_in.bias"], outputs=[f"h{layer_idx}_up"]),
                NodeProtoData(op_type="MatMul", name=f"/mlp/fc_out_{layer_idx}/MatMul", inputs=[f"h{layer_idx}_up", f"g_l{layer_idx}_fc_out_w"], outputs=[f"h{layer_idx}_dn_mm"]),
                NodeProtoData(op_type="Add", name=f"/mlp/fc_out_{layer_idx}/Add", inputs=[f"h{layer_idx}_dn_mm", f"core.model.transformer.h.{layer_idx}.mlp.fc_out.bias"], outputs=[f"h{layer_idx}_out"]),
            ]
        )
        cur = f"h{layer_idx}_out"

    _add_ext("core.model.transformer.ln_f.bias", rng.standard_normal((hidden,)).astype(np.float32) * 0.1, g_entries, g_inits)
    g_nodes.append(
        NodeProtoData(
            op_type="LayerNormalization",
            name="/ln_f",
            inputs=[cur, "core.model.transformer.ln_f.weight", "core.model.transformer.ln_f.bias"],
            outputs=["global_hidden"],
            attributes=[AttributeProtoData.make_float("epsilon", 1e-5)],
        )
    )
    write_external_data_blob(g_entries, root / "moss_tts_global_shared.data", relative_location="moss_tts_global_shared.data")
    global_model = ModelProtoData(
        ir_version=9,
        opset_imports=[("", 17)],
        graph=GraphProtoData(
            name="synthetic_moss_global",
            nodes=g_nodes,
            initializers=g_inits,
            raw_inputs=[make_value_info_bytes("x_in", TENSOR_FLOAT, [1, 1, hidden], field_num=11)],
            raw_outputs=[make_value_info_bytes("global_hidden", TENSOR_FLOAT, [1, 1, hidden], field_num=12)],
        ),
    )
    save_onnx_model(global_model, root / "moss_tts_decode_step.onnx")

    # 构造 1 层 Local ONNX（展开 2 次以验证只抽取首轮且正确提取全部 LM Head）。
    l_entries: list[tuple[TensorProtoData, bytes]] = []
    l_inits: list[TensorProtoData] = []
    l_nodes: list[NodeProtoData] = []
    _add_ext("model.local_transformer.h.0.ln_1.weight", np.ones((hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("model.local_transformer.h.0.ln_1.bias", np.zeros((hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("model.local_transformer.h.0.ln_2.bias", np.zeros((hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("model.local_transformer.ln_f.bias", np.zeros((hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("loc_c_attn_w", rng.standard_normal((hidden, 3 * hidden)).astype(np.float32) * 0.05, l_entries, l_inits)
    _add_ext("model.local_transformer.h.0.attn.c_attn.bias", np.zeros((3 * hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("loc_c_proj_w", rng.standard_normal((hidden, hidden)).astype(np.float32) * 0.05, l_entries, l_inits)
    _add_ext("model.local_transformer.h.0.attn.c_proj.bias", np.zeros((hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("loc_fc_in_w", rng.standard_normal((hidden, ffn)).astype(np.float32) * 0.05, l_entries, l_inits)
    _add_ext("model.local_transformer.h.0.mlp.fc_in.bias", np.zeros((ffn,), dtype=np.float32), l_entries, l_inits)
    _add_ext("loc_fc_out_w", rng.standard_normal((ffn, hidden)).astype(np.float32) * 0.05, l_entries, l_inits)
    _add_ext("model.local_transformer.h.0.mlp.fc_out.bias", np.zeros((hidden,), dtype=np.float32), l_entries, l_inits)
    _add_ext("text_head_w", rng.standard_normal((hidden, 16)).astype(np.float32) * 0.1, l_entries, l_inits)
    _add_ext("audio_head_0_w", rng.standard_normal((hidden, 8)).astype(np.float32) * 0.1, l_entries, l_inits)
    _add_ext("audio_head_1_w", rng.standard_normal((hidden, 8)).astype(np.float32) * 0.1, l_entries, l_inits)

    for alias in ("model.local_transformer.h.0.ln_2.weight", "model.local_transformer.ln_f.weight"):
        l_nodes.append(
            NodeProtoData(
                op_type="Identity",
                name=f"loc_id_{alias}",
                inputs=["model.local_transformer.h.0.ln_1.weight"],
                outputs=[alias],
            )
        )
    l_nodes.extend(
        [
            NodeProtoData(op_type="LayerNormalization", name="/ln_1", inputs=["g_h", "model.local_transformer.h.0.ln_1.weight", "model.local_transformer.h.0.ln_1.bias"], outputs=["l_ln1"], attributes=[AttributeProtoData.make_float("epsilon", 1e-5)]),
            NodeProtoData(op_type="MatMul", name="/c_attn/MatMul", inputs=["l_ln1", "loc_c_attn_w"], outputs=["l_qkv_mm"]),
            NodeProtoData(op_type="Add", name="/c_attn/Add", inputs=["l_qkv_mm", "model.local_transformer.h.0.attn.c_attn.bias"], outputs=["l_qkv"]),
            NodeProtoData(op_type="MatMul", name="/c_proj/MatMul", inputs=["l_qkv", "loc_c_proj_w"], outputs=["l_proj_mm"]),
            NodeProtoData(op_type="Add", name="/c_proj/Add", inputs=["l_proj_mm", "model.local_transformer.h.0.attn.c_proj.bias"], outputs=["l_attn"]),
            NodeProtoData(op_type="LayerNormalization", name="/ln_2", inputs=["l_attn", "model.local_transformer.h.0.ln_2.weight", "model.local_transformer.h.0.ln_2.bias"], outputs=["l_ln2"], attributes=[AttributeProtoData.make_float("epsilon", 1e-5)]),
            NodeProtoData(op_type="MatMul", name="/mlp/fc_in/MatMul", inputs=["l_ln2", "loc_fc_in_w"], outputs=["l_up_mm"]),
            NodeProtoData(op_type="Add", name="/mlp/fc_in/Add", inputs=["l_up_mm", "model.local_transformer.h.0.mlp.fc_in.bias"], outputs=["l_up"]),
            NodeProtoData(op_type="MatMul", name="/mlp/fc_out/MatMul", inputs=["l_up", "loc_fc_out_w"], outputs=["l_dn_mm"]),
            NodeProtoData(op_type="Add", name="/mlp/fc_out/Add", inputs=["l_dn_mm", "model.local_transformer.h.0.mlp.fc_out.bias"], outputs=["l_out"]),
            NodeProtoData(op_type="LayerNormalization", name="/ln_f", inputs=["l_out", "model.local_transformer.ln_f.weight", "model.local_transformer.ln_f.bias"], outputs=["l_fin"], attributes=[AttributeProtoData.make_float("epsilon", 1e-5)]),
            NodeProtoData(op_type="MatMul", name="/text_lm_head/MatMul", inputs=["l_fin", "text_head_w"], outputs=["t_logits"]),
            NodeProtoData(op_type="MatMul", name="/audio_lm_heads.0/MatMul", inputs=["l_fin", "audio_head_0_w"], outputs=["a0_logits"]),
            NodeProtoData(op_type="MatMul", name="/audio_lm_heads.1/MatMul", inputs=["l_fin", "audio_head_1_w"], outputs=["a1_logits"]),
        ]
    )
    write_external_data_blob(l_entries, root / "moss_tts_local_shared.data", relative_location="moss_tts_local_shared.data")
    local_model = ModelProtoData(
        ir_version=9,
        opset_imports=[("", 17)],
        graph=GraphProtoData(
            name="synthetic_moss_local",
            nodes=l_nodes,
            initializers=l_inits,
            raw_inputs=[make_value_info_bytes("g_h", TENSOR_FLOAT, [1, 1, hidden], field_num=11)],
            raw_outputs=[make_value_info_bytes("t_logits", TENSOR_FLOAT, [1, 1, 16], field_num=12)],
        ),
    )
    save_onnx_model(local_model, root / "moss_tts_local_fixed_sampled_frame.onnx")

    (root / "tts_browser_onnx_meta.json").write_text(
        json.dumps(
            {
                "model_config": {
                    "n_vq": 2,
                    "hidden_size": hidden,
                    "global_layers": 2,
                    "global_heads": n_heads,
                    "local_layers": 1,
                    "local_heads": n_heads,
                    "audio_pad_token_id": 8,
                }
            }
        ),
        encoding="utf-8",
    )
    return root


def _build_synthetic_q8_gguf(
    path: Path,
    *,
    arch: str = "llama",
    n_embd: int = 64,
    n_vocab: int = 40,
    tied: bool = False,
    with_tokenizer_arrays: bool = False,
    zero_tail_rows: int = 0,
) -> None:
    """构造可供 llama.cpp b8683 实际加载的 1 层 Q8_0 合成 GGUF。"""
    rng = np.random.default_rng(123)
    writer = gguf.GGUFWriter(str(path), arch)
    writer.add_name(f"synthetic-{arch}")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    writer.add_context_length(64)
    writer.add_embedding_length(n_embd)
    writer.add_block_count(1)
    writer.add_feed_forward_length(n_embd * 2)
    writer.add_head_count(4)
    writer.add_head_count_kv(4)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_freq_base(10000.0)
    writer.add_rope_dimension_count(n_embd // 4)
    writer.add_vocab_size(n_vocab)
    if with_tokenizer_arrays:
        writer.add_tokenizer_model("gpt2")
        writer.add_token_list([f"tok_{i}" for i in range(n_vocab)])
        writer.add_token_merges(["a b"])
    else:
        writer.add_tokenizer_model("none")

    def _add_q8(name: str, mat: np.ndarray) -> None:
        q = gguf.quants.quantize(np.ascontiguousarray(mat, dtype=np.float32), gguf.GGMLQuantizationType.Q8_0)
        writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    embd = (rng.standard_normal((n_vocab, n_embd)) * 0.2).astype(np.float32)
    _add_q8("token_embd.weight", embd)
    if not tied:
        out_w = (rng.standard_normal((n_vocab, n_embd)) * 0.2).astype(np.float32)
        if zero_tail_rows > 0:
            out_w[-zero_tail_rows:] = 0.0
        _add_q8("output.weight", out_w)

    writer.add_tensor("output_norm.weight", np.ones((n_embd,), dtype=np.float32))
    writer.add_tensor("blk.0.attn_norm.weight", np.ones((n_embd,), dtype=np.float32))
    writer.add_tensor("blk.0.ffn_norm.weight", np.ones((n_embd,), dtype=np.float32))
    _add_q8("blk.0.attn_q.weight", rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05)
    _add_q8("blk.0.attn_k.weight", rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05)
    _add_q8("blk.0.attn_v.weight", rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05)
    _add_q8("blk.0.attn_output.weight", rng.standard_normal((n_embd, n_embd)).astype(np.float32) * 0.05)
    if arch == "qwen3":
        writer.add_tensor("blk.0.attn_q_norm.weight", np.ones((n_embd // 4,), dtype=np.float32))
        writer.add_tensor("blk.0.attn_k_norm.weight", np.ones((n_embd // 4,), dtype=np.float32))
    _add_q8("blk.0.ffn_gate.weight", rng.standard_normal((n_embd * 2, n_embd)).astype(np.float32) * 0.05)
    _add_q8("blk.0.ffn_up.weight", rng.standard_normal((n_embd * 2, n_embd)).astype(np.float32) * 0.05)
    _add_q8("blk.0.ffn_down.weight", rng.standard_normal((n_embd, n_embd * 2)).astype(np.float32) * 0.05)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_safetensors_roundtrip_and_validation(tmp_path: Path) -> None:
    """验证零依赖 Safetensors 读写全 dtype、BF16 原始位、mmap 与非法输入拦截。"""
    f32 = np.asarray([[1.5, -2.25], [0.0, 3.75]], dtype=np.float32)
    bf16_u16 = float32_to_bf16_uint16(f32)
    tensors = {
        "f32": f32,
        "f16": f32.astype(np.float16),
        "i64": np.asarray([10, -20, 30], dtype=np.int64),
        "u8": np.asarray([0, 128, 255], dtype=np.uint8),
        "flag": np.asarray([True, False], dtype=np.bool_),
        "empty": np.empty((0, 4), dtype=np.float32),
        "bf16_w": bf16_u16,
    }
    st_path = tmp_path / "weights.safetensors"
    save_safetensors(st_path, tensors, metadata={"source": "unit-test"}, bf16_keys={"bf16_w"})

    loaded, meta = load_safetensors(st_path, mmap=False)
    assert meta == {"source": "unit-test"}
    for key, expected in tensors.items():
        np.testing.assert_array_equal(loaded[key], expected)
    assert len(sha256_file(st_path)) == 64

    mm_loaded, _ = load_safetensors(st_path, mmap=True)
    np.testing.assert_array_equal(mm_loaded["f32"], f32)
    del mm_loaded

    with pytest.raises(ValueError):
        save_safetensors(tmp_path / "bad_bf16.safetensors", {"x": f32}, bf16_keys={"x"})

    corrupt = tmp_path / "corrupt.safetensors"
    corrupt.write_bytes(b"\xff\xff\xff\xff\xff\xff\xff\xff{}")
    with pytest.raises(ValueError):
        load_safetensors(corrupt)


def test_onnx_proto_roundtrip_bf16_rne_and_external_blob(tmp_path: Path) -> None:
    """验证纯标准库 ONNX Protobuf 往返、BF16 RNE 舍入与 64B 对齐外部数据写出。"""
    vals = np.asarray([0.0, -0.0, 1.0, -1.5, 3.1415927, np.inf, -np.inf, np.nan], dtype=np.float32)
    bf16_bits = float32_to_bf16_uint16(vals)
    back = bf16_uint16_to_float32(bf16_bits)
    assert np.isinf(back[5]) and back[5] > 0
    assert np.isinf(back[6]) and back[6] < 0
    assert np.isnan(back[7])
    assert np.allclose(back[:5], vals[:5], atol=1e-2)

    model = _build_synthetic_rmsnorm_model(opset=18)
    onnx_path = tmp_path / "sample.onnx"
    save_onnx_model(model, onnx_path)

    reloaded = load_onnx_model(onnx_path)
    assert reloaded.opset_imports == [("", 18)]
    assert len(reloaded.graph.nodes) == len(model.graph.nodes)
    assert reloaded.graph.input_names() == {"x"}
    assert reloaded.graph.output_names() == {"y"}

    # 测试 64 字节对齐外部权重写出与 offset/length 回填。
    t1 = TensorProtoData(name="w1", dims=[3], data_type=TENSOR_FLOAT)
    t2 = TensorProtoData(name="w2", dims=[5], data_type=TENSOR_FLOAT)
    b1 = np.asarray([1.0, 2.0, 3.0], dtype="<f4").tobytes()
    b2 = np.asarray([4.0, 5.0, 6.0, 7.0, 8.0], dtype="<f4").tobytes()
    total = write_external_data_blob([(t1, b1), (t2, b2)], tmp_path / "blob.data", relative_location="blob.data", alignment=64)
    assert int(t1.external_data["offset"]) == 0
    assert int(t2.external_data["offset"]) == 64
    assert total == 64 + len(b2)
    np.testing.assert_allclose(t1.to_numpy(base_dir=tmp_path), [1.0, 2.0, 3.0])
    np.testing.assert_allclose(t2.to_numpy(base_dir=tmp_path), [4.0, 5.0, 6.0, 7.0, 8.0])


def test_interleaved_to_neox_orthogonality_and_rope_invariance() -> None:
    """验证 interleaved -> neox 置换矩阵严格正交，且保持 RoPE 注意力内积不变。"""
    rng = np.random.default_rng(99)
    n_heads, head_dim, hidden = 4, 16, 64
    wq = rng.standard_normal((hidden, hidden)).astype(np.float32)
    wk = rng.standard_normal((hidden, hidden)).astype(np.float32)
    bq = rng.standard_normal((hidden,)).astype(np.float32)
    bk = rng.standard_normal((hidden,)).astype(np.float32)

    # 验证置换矩阵正交性：P @ P^T = I。
    eye = np.eye(hidden, dtype=np.float32)
    perm_mat = permute_interleaved_to_neox(eye, n_heads)
    np.testing.assert_allclose(perm_mat @ perm_mat.T, eye, atol=1e-6)

    # 验证交错 RoPE 内积与置换后 NeoX RoPE 内积逐头逐位置严格一致。
    x = rng.standard_normal((hidden,)).astype(np.float32)
    y = rng.standard_normal((hidden,)).astype(np.float32)
    q_inter = (wq @ x + bq).reshape(n_heads, head_dim)
    k_inter = (wk @ y + bk).reshape(n_heads, head_dim)
    q_neox = (permute_interleaved_to_neox(wq, n_heads) @ x + permute_interleaved_to_neox(bq, n_heads)).reshape(n_heads, head_dim)
    k_neox = (permute_interleaved_to_neox(wk, n_heads) @ y + permute_interleaved_to_neox(bk, n_heads)).reshape(n_heads, head_dim)

    inv_freq = 1.0 / (10000.0 ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    for pos in (0, 1, 5, 19):
        theta = pos * inv_freq
        c, s = np.cos(theta), np.sin(theta)
        # 交错式旋转：(2j, 2j+1)
        q_e, q_o = q_inter[:, 0::2], q_inter[:, 1::2]
        k_e, k_o = k_inter[:, 0::2], k_inter[:, 1::2]
        rq_i = np.stack([q_e * c - q_o * s, q_e * s + q_o * c], axis=-1).reshape(n_heads, head_dim)
        rk_i = np.stack([k_e * c - k_o * s, k_e * s + k_o * c], axis=-1).reshape(n_heads, head_dim)
        # NeoX 半分式旋转：(j, j + d/2)
        half = head_dim // 2
        q_1, q_2 = q_neox[:, :half], q_neox[:, half:]
        k_1, k_2 = k_neox[:, :half], k_neox[:, half:]
        rq_n = np.concatenate([q_1 * c - q_2 * s, q_1 * s + q_2 * c], axis=-1)
        rk_n = np.concatenate([k_1 * c - k_2 * s, k_1 * s + k_2 * c], axis=-1)
        np.testing.assert_allclose(np.sum(rq_i * rk_i, axis=-1), np.sum(rq_n * rk_n, axis=-1), atol=1e-5)

    with pytest.raises(ValueError):
        permute_interleaved_to_neox(np.zeros((15, 15), dtype=np.float32), n_heads=5)


def test_moss_onnx_to_gguf_converter_synthetic(tmp_path: Path) -> None:
    """验证 MOSS ONNX -> starcoder2 GGUF（含 Identity LN 展开与多精度输出）。"""
    src_dir = _build_synthetic_moss_dir(tmp_path / "moss_src")
    for precision in ("f16", "q8_0"):
        out_dir = tmp_path / f"moss_out_{precision}"
        summary = convert_moss_onnx_to_gguf(src_dir, out_dir, precision=precision, verify=False)
        assert summary["architecture"] == "starcoder2"
        assert summary["global_layers"] == 2
        assert summary["local_layers"] == 1
        assert summary["n_vq"] == 2

        g_reader = gguf.GGUFReader(str(out_dir / "global.gguf"))
        assert str(g_reader.fields["general.architecture"].contents()) == "starcoder2"
        assert int(g_reader.fields["starcoder2.vocab_size"].contents()) == 1
        assert int(g_reader.fields["starcoder2.block_count"].contents()) == 2
        tensor_names = {t.name for t in g_reader.tensors}
        assert {"output_norm.weight", "blk.0.attn_q.weight", "blk.1.ffn_down.weight"}.issubset(tensor_names)
        # 验证 Identity 共享的 ln_f.weight 被正确展开为具体数值。
        ln_f = next(t for t in g_reader.tensors if t.name == "output_norm.weight")
        np.testing.assert_allclose(ln_f.data, np.linspace(0.8, 1.2, 64, dtype=np.float32), atol=1e-6)
        del g_reader

        ext, _ = load_safetensors(out_dir / "moss_embeddings_and_heads.safetensors")
        assert ext["text_embedding"].shape == (16, 64)
        assert ext["audio_embeddings.0"].shape == (8, 64)
        assert ext["audio_embeddings.1"].shape == (8, 64)
        assert ext["text_lm_head"].shape == (16, 64)
        assert ext["audio_lm_heads.0"].shape == (8, 64)
        assert ext["audio_lm_heads.1"].shape == (8, 64)

        # 验证生成的 starcoder2 global.gguf 与 local.gguf 可直接被 llama.dll b8683 加载并解码。
        probe = np.ones((2, 64), dtype=np.float32) * 0.1
        g_out = run_llama_embeddings_cpu(out_dir / "global.gguf", probe, n_ctx=32)
        l_out = run_llama_embeddings_cpu(out_dir / "local.gguf", probe, n_ctx=32)
        assert g_out.shape == (2, 64) and np.all(np.isfinite(g_out))
        assert l_out.shape == (2, 64) and np.all(np.isfinite(l_out))


def test_split_gguf_heads_q8_raw_block_alignment_and_all_targets(tmp_path: Path) -> None:
    """验证 Q8_0 原始块字节对齐切分零精度损，覆盖全部 3 类目标模型。"""
    assert bytes_per_row_for_ggml_type(64, gguf.GGMLQuantizationType.Q8_0) == 68
    assert bytes_per_row_for_ggml_type(2560, gguf.GGMLQuantizationType.Q8_0) == 2720
    assert bytes_per_row_for_ggml_type(256, gguf.GGMLQuantizationType.Q4_K) == 144
    with pytest.raises(ValueError):
        bytes_per_row_for_ggml_type(30, gguf.GGMLQuantizationType.Q8_0)

    # 1. Breeze Depth (40 行 = 3*10 有效头 + 1*10 全零尾头)
    breeze_src = tmp_path / "depth.gguf"
    _build_synthetic_q8_gguf(breeze_src, arch="llama", n_embd=64, n_vocab=40, tied=False, zero_tail_rows=10)
    breeze_out = tmp_path / "breeze_split"
    breeze_res = split_gguf_heads(
        breeze_src,
        breeze_out,
        target="breeze_depth",
        head_count=3,
        head_size=10,
        external_dtype="raw",
        verify=True,
    )
    assert breeze_res["new_vocab_size"] == 1
    assert Path(breeze_res["slim_gguf"]).name == "depth_split_heads.gguf"
    assert Path(breeze_res["external_safetensors"]).name == "depth_split_heads.safetensors"
    assert Path(breeze_res["meta_path"]).name == "depth_split_heads.json"
    assert breeze_res["verification"]["passed"] is True
    assert breeze_res["verification"]["cos_similarity"] > 0.9999
    # 落盘 *_split_heads.json 中的源/产物路径必须仅为相对文件名，杜绝写入本机绝对路径。
    breeze_disk_meta = json.loads(Path(breeze_res["meta_path"]).read_text(encoding="utf-8"))
    assert breeze_disk_meta["source_gguf"] == "depth.gguf"
    assert breeze_disk_meta["slim_gguf"] == "depth_split_heads.gguf"
    assert breeze_disk_meta["external_safetensors"] == "depth_split_heads.safetensors"
    assert breeze_disk_meta["meta_path"] == "depth_split_heads.json"
    assert str(tmp_path) not in Path(breeze_res["meta_path"]).read_text(encoding="utf-8")

    # 校验原始 Q8_0 字节逐位等价。
    orig_r = gguf.GGUFReader(str(breeze_src))
    orig_out_t = next(t for t in orig_r.tensors if t.name == "output.weight")
    orig_head1_raw = slice_gguf_rows_raw(orig_out_t, slice(10, 20))
    ext_t, ext_meta = load_safetensors(Path(breeze_res["external_safetensors"]))
    np.testing.assert_array_equal(ext_t["head_1"], orig_head1_raw)
    assert ext_t["token_embd"].shape == (40, 68)
    assert ext_meta["output_ggml_type"] == "Q8_0"
    assert dequantize_gguf_rows(ext_t["head_1"], gguf.GGMLQuantizationType.Q8_0).shape == (10, 64)
    del orig_r

    # 2. Qwen3 Predictor (带 30 行 tokenizer 数组，切分后应清除超大词表数组)
    qwen_src = tmp_path / "qwen3_predictor.gguf"
    _build_synthetic_q8_gguf(qwen_src, arch="qwen3", n_embd=64, n_vocab=30, tied=False, with_tokenizer_arrays=True)
    qwen_out = tmp_path / "qwen_split"
    qwen_res = split_gguf_heads(
        qwen_src,
        qwen_out,
        target="qwen3_predictor",
        head_count=3,
        head_size=10,
        external_dtype="fp32",
        verify=True,
    )
    assert qwen_res["verification"]["passed"] is True
    assert Path(qwen_res["slim_gguf"]).name == "qwen3_predictor_split_heads.gguf"
    assert Path(qwen_res["external_safetensors"]).name == "qwen3_predictor_split_heads.safetensors"
    assert Path(qwen_res["meta_path"]).name == "qwen3_predictor_split_heads.json"
    qwen_disk_meta = json.loads(Path(qwen_res["meta_path"]).read_text(encoding="utf-8"))
    assert qwen_disk_meta["source_gguf"] == "qwen3_predictor.gguf"
    assert qwen_disk_meta["slim_gguf"] == "qwen3_predictor_split_heads.gguf"
    assert qwen_disk_meta["external_safetensors"] == "qwen3_predictor_split_heads.safetensors"
    assert qwen_disk_meta["meta_path"] == "qwen3_predictor_split_heads.json"
    assert str(tmp_path) not in Path(qwen_res["meta_path"]).read_text(encoding="utf-8")
    slim_r = gguf.GGUFReader(qwen_res["slim_gguf"])
    assert "tokenizer.ggml.tokens" not in slim_r.fields
    assert int(slim_r.fields["qwen3.vocab_size"].contents()) == 1
    del slim_r

    # 3. S2-Pro Slow (tied token_embd.weight -> 原始 Q8_0 零损切片 11 行 output.weight)
    slow_src = tmp_path / "slow_hf_q8_0.gguf"
    _build_synthetic_q8_gguf(slow_src, arch="qwen3", n_embd=64, n_vocab=80, tied=True, with_tokenizer_arrays=True)
    rows = [3, *range(20, 30)]
    slow_out = tmp_path / "slow_split"
    slow_res = split_gguf_heads(
        slow_src,
        slow_out,
        target="s2_pro_slow",
        row_indices=rows,
        external_dtype="raw",
        verify=True,
    )
    assert slow_res["new_vocab_size"] == 11
    assert Path(slow_res["slim_gguf"]).name == "slow_hf_q8_0_subset_head.gguf"
    assert Path(slow_res["external_safetensors"]).name == "slow_hf_q8_0_subset_head_token_embd.safetensors"
    assert Path(slow_res["subset_head_map"]).name == "slow_hf_q8_0_subset_head_map.json"
    assert slow_res["verification"]["passed"] is True
    assert slow_res["verification"]["cos_similarity"] > 0.99999
    slow_disk_map = json.loads(Path(slow_res["subset_head_map"]).read_text(encoding="utf-8"))
    assert slow_disk_map["source_gguf"] == "slow_hf_q8_0.gguf"
    assert slow_disk_map["slim_gguf"] == "slow_hf_q8_0_subset_head.gguf"
    assert slow_disk_map["external_safetensors"] == "slow_hf_q8_0_subset_head_token_embd.safetensors"
    assert slow_disk_map["subset_head_map"] == "slow_hf_q8_0_subset_head_map.json"
    assert str(tmp_path) not in Path(slow_res["subset_head_map"]).read_text(encoding="utf-8")

    src_r = gguf.GGUFReader(str(slow_src))
    dst_r = gguf.GGUFReader(slow_res["slim_gguf"])
    src_emb = next(t for t in src_r.tensors if t.name == "token_embd.weight")
    dst_out = next(t for t in dst_r.tensors if t.name == "output.weight")
    np.testing.assert_array_equal(dst_out.data, slice_gguf_rows_raw(src_emb, rows))
    del src_r, dst_r


@pytest.mark.parametrize("opset", [17, 18])
def test_onnx_cuda_bf16_rmsnorm_fusion_and_whitelist_guards(tmp_path: Path, opset: int) -> None:
    """验证 opset 17/18 RMSNorm 融合为默认域 SimplifiedLayerNormalization 且 Conv/Softmax 保 FP32。"""
    src_onnx = tmp_path / f"model_opset{opset}.onnx"
    dst_onnx = tmp_path / f"model_opset{opset}.cuda_bf16.onnx"
    save_onnx_model(_build_synthetic_rmsnorm_model(opset=opset), src_onnx)

    summary = convert_onnx_to_cuda_bf16(src_onnx, dst_onnx, external_data=(opset == 17), verify=False)
    assert summary["fused_rmsnorm_count"] == 1
    assert summary["converted_matmul_count"] == 1
    assert summary["removed_redundant_cast_count"] >= 1

    out_model = load_onnx_model(dst_onnx)
    op_types = [n.op_type for n in out_model.graph.nodes]
    assert "SimplifiedLayerNormalization" in op_types
    assert "ReduceMean" not in op_types

    sln = next(n for n in out_model.graph.nodes if n.op_type == "SimplifiedLayerNormalization")
    # 实测红线：必须为默认域 ""，绝不能写入 com.microsoft。
    assert sln.domain == ""
    assert sln.get_attr("axis").i == -1

    inits = out_model.graph.initializer_map()
    assert inits["proj.weight"].data_type == TENSOR_BFLOAT16
    # Conv 权重必须严格保持 FP32，不破坏白名单边界。
    assert inits["conv.weight"].data_type == TENSOR_FLOAT

    if opset == 17:
        assert summary["external_data_path"] is not None
        assert Path(summary["external_data_path"]).is_file()
        assert inits["proj.weight"].data_location == DATA_LOCATION_EXTERNAL


def test_eliminate_redundant_casts_transitive_chain() -> None:
    """验证多跳连续 BF16<->FP32 冗余 Cast 链按传递闭包改线，绝不遗留悬空张量名。"""
    w = TensorProtoData(name="w_bf16", dims=[4, 4], data_type=TENSOR_BFLOAT16)
    w.set_inline_bytes(b"\x00" * 32, data_type=TENSOR_BFLOAT16, dims=[4, 4])
    graph = GraphProtoData(
        name="multi_hop_cast",
        initializers=[w],
        nodes=[
            NodeProtoData(op_type="Cast", name="c0", inputs=["x"], outputs=["x_bf16"], attributes=[AttributeProtoData.make_int("to", TENSOR_BFLOAT16)]),
            NodeProtoData(op_type="Cast", name="c1", inputs=["x_bf16"], outputs=["t1_fp32"], attributes=[AttributeProtoData.make_int("to", TENSOR_FLOAT)]),
            NodeProtoData(op_type="Cast", name="c2", inputs=["t1_fp32"], outputs=["t2_bf16"], attributes=[AttributeProtoData.make_int("to", TENSOR_BFLOAT16)]),
            NodeProtoData(op_type="Cast", name="c3", inputs=["t2_bf16"], outputs=["t3_fp32"], attributes=[AttributeProtoData.make_int("to", TENSOR_FLOAT)]),
            NodeProtoData(op_type="Cast", name="c4", inputs=["t3_fp32"], outputs=["t4_bf16"], attributes=[AttributeProtoData.make_int("to", TENSOR_BFLOAT16)]),
            NodeProtoData(op_type="MatMul", name="mm", inputs=["t4_bf16", "w_bf16"], outputs=["y"]),
        ],
        raw_inputs=[make_value_info_bytes("x", TENSOR_FLOAT, [1, 4], field_num=11)],
        raw_outputs=[make_value_info_bytes("y", TENSOR_BFLOAT16, [1, 4], field_num=12)],
    )
    removed = eliminate_redundant_casts(graph)
    assert removed == 4
    produced = {"x", "w_bf16"} | {out for node in graph.nodes for out in node.outputs}
    for node in graph.nodes:
        for inp in node.inputs:
            assert inp in produced, f"存在悬空张量引用：{inp}"
    mm = next(n for n in graph.nodes if n.op_type == "MatMul")
    assert mm.inputs == ["x_bf16", "w_bf16"]


def test_pack_breeze_weights_290_files_and_manifest_v2(tmp_path: Path) -> None:
    """验证 290 个零散外部权重合并为 2 个连续文件、偏移重写与 ModelBundle v2 清单。"""
    rng = np.random.default_rng(2026)
    src_root = tmp_path / "breeze_src"
    src_ckpt = src_root / "ckpt"
    weights_dir = src_ckpt / "text_encoder.weights"
    weights_dir.mkdir(parents=True)

    # 1. 写入 embed_tokens 外部文件 + lookup.json + lookup.onnx。
    embed_bytes = rng.standard_normal((16, 8)).astype("<f4").tobytes()
    embed_file = weights_dir / "text_encoder.embed_tokens.weight"
    embed_file.write_bytes(embed_bytes)
    (src_ckpt / "text_encoder_lookup.json").write_text(
        json.dumps(
            {
                "version": 1,
                "embedding": {
                    "location": "text_encoder.weights/text_encoder.embed_tokens.weight",
                    "offset": 0,
                    "length": len(embed_bytes),
                    "shape": [16, 8],
                    "dtype": "float32",
                },
            }
        ),
        encoding="utf-8",
    )
    emb_init = TensorProtoData(name="text_encoder.embed_tokens.weight", dims=[16, 8], data_type=TENSOR_FLOAT)
    emb_init.set_external("text_encoder.weights/text_encoder.embed_tokens.weight", 0, len(embed_bytes))
    save_onnx_model(
        ModelProtoData(
            ir_version=9,
            opset_imports=[("", 17)],
            graph=GraphProtoData(name="lookup", initializers=[emb_init]),
        ),
        src_ckpt / "text_encoder_lookup.onnx",
    )

    # 2. 写入其余 289 个外部权重文件并注册到 text_encoder_trunk.onnx。
    trunk_inits: list[TensorProtoData] = []
    for idx in range(289):
        raw = rng.standard_normal((4, 4)).astype("<f4").tobytes()
        rel_w = f"text_encoder.weights/layer_{idx:03d}.weight"
        (src_ckpt / rel_w).write_bytes(raw)
        t = TensorProtoData(name=f"layer.{idx}.weight", dims=[4, 4], data_type=TENSOR_FLOAT)
        t.set_external(rel_w, 0, len(raw))
        trunk_inits.append(t)
    save_onnx_model(
        ModelProtoData(
            ir_version=9,
            opset_imports=[("", 17)],
            graph=GraphProtoData(name="trunk", initializers=trunk_inits),
        ),
        src_ckpt / "text_encoder_trunk.onnx",
    )

    # 3. 写入运行期文件、非运行期冗余文件、可选 CUDA 变体及瞬态校验票据。
    (src_ckpt / "backbone.gguf").write_bytes(b"GGUF_DUMMY_BACKBONE")
    (src_ckpt / "decoder_step.onnx").write_bytes(b"ONNX_STREAM_DECODER")
    (src_ckpt / "decoder_step.cuda_bf16.onnx").write_bytes(b"ONNX_CUDA_BF16_DECODER")
    (src_ckpt / "decoder.onnx").write_bytes(b"OFFLINE_BATCH_DECODER")
    (src_ckpt / "q8-validation.json").write_text('{"ok": true}', encoding="utf-8")
    (src_root / "LICENSE").write_text("Apache-2.0", encoding="utf-8")
    (src_root / "configuration.json").write_text('{"framework": "onnx"}', encoding="utf-8")
    (src_root / ".streamvox_verified.json").write_text('{"manifest_sha256": "stale"}', encoding="utf-8")
    (src_ckpt / "leftover.tmp").write_bytes(b"TEMP_JUNK")
    (src_root / "manifest.json").write_text(json.dumps({"model": "breeze-tts-2-gguf", "assets": []}), encoding="utf-8")

    # 默认模式：跳过 decoder.onnx 与 q8-validation.json，跳过校验票据/tmp，合并全部 290 个外部张量并校验 SHA256。
    dst_root = tmp_path / "breeze_packed"
    summary = pack_breeze_bundle(src_root, dst_root, verify=True)
    assert summary["total_packed_tensors"] == 290
    assert summary["verification"]["passed"] is True
    assert summary["verification"]["verified_total_tensors"] == 290
    assert not (dst_root / "ckpt" / "text_encoder.weights").exists()
    assert not (dst_root / "ckpt" / "decoder.onnx").exists()
    assert not (dst_root / "ckpt" / "q8-validation.json").exists()
    assert not (dst_root / ".streamvox_verified.json").exists()
    assert not (dst_root / "ckpt" / "leftover.tmp").exists()
    assert set(summary["skipped_offline_assets"]) == {"ckpt/decoder.onnx", "ckpt/q8-validation.json"}

    packed_trunk = load_onnx_model(dst_root / "ckpt" / "text_encoder_trunk.onnx")
    for init in packed_trunk.graph.initializers:
        assert init.external_data["location"] == "text_encoder_trunk.data"
        assert int(init.external_data["offset"]) % 64 == 0

    manifest = json.loads((dst_root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    by_path = {item["path"]: item for item in manifest["assets"]}
    assert ".streamvox_verified.json" not in by_path
    assert "ckpt/leftover.tmp" not in by_path
    assert by_path["ckpt/text_encoder_embed.bin"]["asset_role"] == "runtime_required"
    assert by_path["ckpt/text_encoder_trunk.data"]["asset_role"] == "runtime_required"
    assert by_path["LICENSE"]["asset_role"] == "license"
    assert by_path["configuration.json"]["role"] == "offline_only"
    assert by_path["configuration.json"]["asset_role"] == "offline_only"
    assert by_path["ckpt/decoder_step.cuda_bf16.onnx"]["role"] == "optional_cuda"
    assert by_path["ckpt/decoder_step.cuda_bf16.onnx"]["stage"] == "vocoder"

    # include_offline_assets=True 模式：保留文件并标记 offline_only。
    dst_full = tmp_path / "breeze_packed_full"
    pack_breeze_bundle(src_root, dst_full, include_offline_assets=True, verify=True)
    manifest_full = json.loads((dst_full / "manifest.json").read_text(encoding="utf-8"))
    by_path_full = {item["path"]: item for item in manifest_full["assets"]}
    assert by_path_full["ckpt/decoder.onnx"]["role"] == "offline_only"
    assert by_path_full["ckpt/q8-validation.json"]["asset_role"] == "offline_only"


@pytest.mark.parametrize(
    "subargs",
    [
        ["--help"],
        ["moss-to-gguf", "--help"],
        ["split-gguf-heads", "--help"],
        ["onnx-cuda-bf16", "--help"],
        ["pack-breeze", "--help"],
    ],
)
def test_cli_help_exits_zero(subargs: list[str]) -> None:
    """验证统一 CLI 主入口与全部 4 个子命令 `--help` 正常退出。"""
    proc = subprocess.run(
        [sys.executable, "-m", "tools.convert_assets.cli", *subargs],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
