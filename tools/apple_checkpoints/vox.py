"""High-precision control for the two VoxCPM2 autoregressive transformers.

Use the verified GGUF only for architecture metadata, the unused zero input of the
residual network, and position constants. All learned matrices come from upstream.
"""

from __future__ import annotations

import re

import numpy as np

from .reader import Tensors


def interleaved_rope(data):
    if data.ndim != 2 or data.shape[0] % 128:
        raise ValueError("VoxCPM2 has 128 channels per rotary head")
    return np.ascontiguousarray(
        data.reshape(-1, 2, 64, data.shape[1]).transpose(0, 2, 1, 3).reshape(data.shape)
    )


_NAMES = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_down": "mlp.down_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
}


def original_lms(builder, original):
    import gguf

    src = Tensors(original, builder.sources["upstream"])
    for name, architecture in (("base_lm", "minicpm"), ("residual_lm", "granite")):
        template = gguf.GGUFReader(builder.base / (name + "_q8_0.gguf"))
        if template.fields["general.architecture"].contents() != architecture:
            raise ValueError(f"Unexpected template architecture for {name}")
        target = builder.ckpt / (name + ".bf16.gguf")
        writer = gguf.GGUFWriter(target, architecture, use_temp_file=True)
        for key, field in template.fields.items():
            if key.startswith("GGUF.") or key in (
                "general.architecture",
                "general.quantization_version",
                "general.file_type",
            ):
                continue
            writer.add_key_value(
                key, field.contents(), field.types[0], field.types[-1] if len(field.types) == 2 else None
            )
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
        used = set()

        def source(t):
            if t.name in ("rope_factors_short.weight", "rope_factors_long.weight"):
                if t.data.shape != (64,) or not np.isfinite(t.data).all():
                    raise ValueError("Wrong rotary constants")
                return t.data, None
            match = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", t.name)
            if t.name == "token_embd.weight":
                if name == "residual_lm":
                    if np.any(t.data):
                        raise ValueError("Residual token placeholder must be zero")
                    return t.data, None
                path = "base_lm.embed_tokens.weight"
            elif t.name == "output_norm.weight":
                path = name + ".norm.weight"
            elif match and match[2] in _NAMES:
                path = f"{name}.layers.{match[1]}.{_NAMES[match[2]]}.weight"
            else:
                raise ValueError(f"Unexpected tensor: {t.name}")
            used.add(path)
            raw = src.raw(path)
            if raw.dtype != np.uint16 or raw.shape != tuple(t.shape[::-1]):
                raise ValueError(f"Unexpected source shape or dtype {path}")
            if raw.ndim == 1:
                return src.numpy(path), None
            if match and match[2] in ("attn_q", "attn_k"):
                raw = interleaved_rope(raw)
            return raw.view(np.uint8), gguf.GGMLQuantizationType.BF16

        for t in template.tensors:
            array, dtype = source(t)
            writer.add_tensor(t.name, array, raw_dtype=dtype)
        missing = {key for key in src.names if key.startswith(name + ".") and key.endswith(".weight")} - used
        if missing:
            raise ValueError(f"Unbound original tensors {missing}")
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        control = gguf.GGUFReader(target)
        for t, restored in zip(template.tensors, control.tensors, strict=True):
            original_bits, _ = source(t)
            if (
                t.name != restored.name
                or not np.array_equal(t.shape, restored.shape)
                or not np.array_equal(original_bits.view(np.uint8), restored.data.view(np.uint8))
            ):
                raise ValueError(f"VoxCPM2 original tensor was not preserved: {t.name}")
        print(f"Verified original BF16 data: {name}, {len(used)} learned tensors", flush=True)
