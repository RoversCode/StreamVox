"""Qwen3-TTS Talker + code predictor. The reference GGUF supplies only structure and tokenizer."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .export import pack_codec
from .reader import Tensors

_NAMES = {
    "attn_q": "self_attn.q_proj",
    "attn_v": "self_attn.v_proj",
    "attn_k": "self_attn.k_proj",
    "attn_output": "self_attn.o_proj",
    "attn_k_norm": "self_attn.k_norm",
    "attn_q_norm": "self_attn.q_norm",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def source_name(name: str, predictor: bool) -> str:
    model = "talker.code_predictor.model" if predictor else "talker.model"
    if name == "output_norm.weight":
        return model + ".norm.weight"
    if not predictor and name in {"output.weight", "token_embd.weight"}:
        return "talker.codec_head.weight" if name == "output.weight" else "talker.model.codec_embedding.weight"
    match = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", name)
    if match and match[2] in _NAMES:
        return f"{model}.layers.{match[1]}.{_NAMES[match[2]]}.weight"
    raise ValueError(f"Unknown source binding {name}")


def predictor_order(name: str) -> tuple[int, int]:
    """A regular GGUF whose adjacent matrices are also fused MLX views."""
    top = ("output.weight", "output_norm.weight", "token_embd.weight")
    if name in top:
        return (-1, top.index(name))
    fields = (
        "attn_norm",
        "attn_k_norm",
        "attn_q_norm",
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_norm",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    )
    prefix, number, field, suffix = name.split(".")
    if prefix != "blk" or suffix != "weight":
        raise ValueError(f"Invalid tensor {name}")
    return int(number), fields.index(field)


def _gguf(src, template, target, predictor, mode, projected, *, fused=False):
    import gguf

    reader = gguf.GGUFReader(template)
    arch = "qwen3" if predictor else "qwen3vl"
    if reader.fields["general.architecture"].contents() != arch:
        raise ValueError("GGUF template architecture mismatch")
    writer = gguf.GGUFWriter(target, arch, use_temp_file=True)
    for key, field in reader.fields.items():
        if key in (
            "general.architecture",
            "general.file_type",
            "general.quantization_version",
        ) or key.startswith("GGUF."):
            continue
        writer.add_key_value(
            key, field.contents(), field.types[0], field.types[-1] if len(field.types) == 2 else None
        )
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16 if mode == "fp16" else gguf.LlamaFileType.MOSTLY_Q8_0)
    if mode != "fp16":
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    tensors = reader.tensors
    if predictor and fused:
        writer.add_uint32("streamvox.apple.fused_predictor", 1)
        tensors = sorted(tensors, key=lambda t: predictor_order(t.name))
    for t in tensors:
        if predictor and t.name == "output.weight":
            x = np.concatenate([src.numpy(f"talker.code_predictor.lm_head.{i}.weight") for i in range(15)])
        elif predictor and t.name == "token_embd.weight":
            x = np.concatenate(projected[1:])
        else:
            x = src.numpy(source_name(t.name, predictor))
        if tuple(t.shape[::-1]) != x.shape or not np.isfinite(x).all():
            raise ValueError(f"Unexpected shape or values in {t.name}")
        if x.ndim == 1:
            writer.add_tensor(t.name, x.astype(np.float32))
        elif mode == "q8" and t.name.startswith("blk."):
            kind = gguf.GGMLQuantizationType.Q8_0
            writer.add_tensor(t.name, gguf.quantize(x, kind), raw_dtype=kind)
        else:
            writer.add_tensor(t.name, x.astype(np.float16))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    out = gguf.GGUFReader(target)
    if [(t.name, t.shape.tolist()) for t in tensors] != [(t.name, t.shape.tolist()) for t in out.tensors]:
        raise ValueError("GGUF tensor contract changed")


def _tables(src, root, *, fused=False, indexed=False, full_text=False):
    folder = root / "embeddings"
    folder.mkdir(parents=True)
    projection = "talker.code_predictor.small_to_mtp_projection"
    p = bias = None
    if projection + ".weight" in src.names:
        p = np.ascontiguousarray(src.numpy(projection + ".weight").T)
        bias = src.numpy(projection + ".bias")
        np.save(folder / "proj_weight_t.npy", p, allow_pickle=False)
        np.save(folder / "proj_bias.npy", bias, allow_pickle=False)
    projected = []
    for i in range(16):
        name = (
            f"talker.code_predictor.model.codec_embedding.{i - 1}.weight"
            if i
            else "talker.model.codec_embedding.weight"
        )
        bits = src.raw(name)
        if bits.dtype != np.uint16:
            raise ValueError("Expected original BF16 storage")
        np.save(folder / f"codec_embedding_{i}.npy", bits, allow_pickle=False)
        unfolded = src.numpy(name)
        if p is not None:
            unfolded = unfolded @ p + bias
            if not fused or i == 0:
                np.save(folder / f"predictor_embedding_{i}.npy", unfolded, allow_pickle=False)
            elif indexed:
                np.save(folder / f"predictor_embedding_{i}.npy", unfolded.astype("f2"), allow_pickle=False)
        projected.append(unfolded)
    # Evaluate SiLU and both affine maps in FP32. Retain those outputs in
    # the FP32 control and round only the final rows in the compact table.
    rows, _ = src.raw("talker.model.text_embedding.weight").shape
    layers = [
        (
            src.numpy(f"talker.text_projection.linear_fc{i}.weight").T,
            src.numpy(f"talker.text_projection.linear_fc{i}.bias"),
        )
        for i in (1, 2)
    ]
    table = np.lib.format.open_memmap(
        folder / "text_embedding_projected.npy",
        mode="w+",
        dtype="<f4" if full_text else "<f2",
        shape=(rows, layers[-1][1].size),
    )
    for i in range(0, rows, 4096):
        x = src.numpy("talker.model.text_embedding.weight", slice(i, i + 4096))
        x = x @ layers[0][0] + layers[0][1]
        x = x / (1 + np.exp(-x))
        table[i : i + 4096] = x @ layers[1][0] + layers[1][1]
    table.flush()
    return projected


def convert(b, original: Path, mode: str, *, mimi=False, speaker=False):
    requested = mode
    bfloat = mode in {"bf16-indexed-stream", "bf16-indexed-stream32"}
    indexed = bfloat or mode == "fp16-indexed-stream"
    if indexed:
        mode = "fp16-stream32" if requested.endswith("32") else "fp16-stream"
    causal = mode.endswith(("-stream", "-stream32"))
    fused = causal or mode in {"fp16-mlx", "q8-mlx"}
    mode = mode.removesuffix("-mlx").removesuffix("-stream").removesuffix("-stream32")
    if mode not in {"fp16", "q8"}:
        raise ValueError("Qwen native export requires fp16 or q8")
    src = Tensors(original, b.sources["upstream"])
    if speaker:
        from .speaker import pack_speaker

        pack_speaker(b, src)
    if mimi:
        from .mimi import pack_mimi

        pack_mimi(b, original)
    for name in sorted(b.inputs):
        if (
            name.endswith("tokenizer.json")
            or (not speaker and name.endswith("_speaker_encoder.fp16.onnx"))
            or (not mimi and name.endswith("_codec_encoder.fp16.onnx"))
        ):
            b.reuse(name)
    if causal:
        from .qwen_codec import pack_decoder

        pack_decoder(b, original, full=requested.endswith("32"))
    else:
        pack_codec(b, "qwen")
    core = "clone_0.6B" if "0.6b" in b.model else "clone_1.7B"
    full_text = requested == "bf16-indexed-stream32"
    tables = _tables(src, b.ckpt / core, fused=fused and not bfloat, indexed=indexed, full_text=full_text)
    for predictor in (False, True):
        if bfloat or (predictor and indexed):
            from .qwen_indexed import pack_network

            pack_network(b, src, predictor=predictor, bfloat=bfloat)
            continue
        stem = "qwen3_tts_predictor" if predictor else "qwen3_tts_talker"
        kind = "fp16" if predictor and fused else mode
        template = b.base / core / (stem + (".q8_0.gguf" if predictor else ".q5_k.gguf"))
        target = b.ckpt / core / (stem + (".f16.gguf" if kind == "fp16" else ".q8_0.gguf"))
        _gguf(src, template, target, predictor, kind, tables, fused=fused)
    fmt = "GGUF F16" if mode == "fp16" else "GGUF Q8_0, FP16 heads"
    if bfloat:
        fmt = "MLX BF16 / lossless uint12 indices"
    b.finish(
        {
            "talker": fmt,
            "predictor": fmt
            if bfloat
            else "MLX FP16 / lossless uint12 indices"
            if indexed
            else ("GGUF F16 / MLX" if fused else fmt),
            "tables": "BF16/FP32" if full_text else "BF16/FP16/FP32",
            "codec": "FP32" if requested.endswith("32") else "FP16/FP32",
            **({"speaker_encoder": "ECAPA-TDNN BF16, FP32 compute"} if speaker else {}),
            **({"reference_encoder": "Mimi MLX FP32"} if mimi else {}),
        },
        mode=requested,
    )
