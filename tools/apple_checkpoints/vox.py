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


def encoder_precision(key):
    """Reference encoding is particularly sensitive to small signals entering the first strides."""
    if key.endswith(".alpha") or key.startswith(("block.0.", "block.1.", "block.2.")):
        return "float32"
    return "float16"


def original_encoder(builder, original, *, full=False):
    """Fold weight norm once from upstream, always preserving the first strides and periodic coefficients."""
    import mlx.core as mx
    import torch
    from .export import verified_weight

    src = builder.sources["upstream"]
    raw = verified_weight(original, src, "audiovae.pth")
    obj = torch.load(raw, weights_only=True, map_location="cpu")
    data = obj.get("state_dict", obj)
    params = {}
    for name, t in data.items():
        if (
            not name.startswith("encoder.")
            or name.startswith("encoder.fc_logvar.")
            or name.endswith(".weight_g")
        ):
            continue
        key = name.removeprefix("encoder.")
        if t.dtype != torch.float32:
            raise ValueError(f"Unexpected original precision: {name}")
        if key.endswith(".weight_v"):
            t = torch._weight_norm(t, data[name.removesuffix("_v") + "_g"], 0)
            key = key.removesuffix("_v")
            t = t.transpose(1, 2).contiguous()
        elif key.endswith(".alpha"):
            t = t.reshape(-1)
        elif not key.endswith(".bias"):
            raise ValueError(f"Unexpected layer: {name}")
        dtype = mx.float32 if full or encoder_precision(key) == "float32" else mx.float16
        params[key] = mx.array(t.numpy(), dtype=dtype)
    if (
        len(params) != 88
        or params["block.0.weight"].shape != (128, 7, 1)
        or params["fc_mu.weight"].shape != (64, 3, 2048)
    ):
        raise ValueError(f"Unexpected VoxCPM2 encoder structure ({len(params)} tensors)")
    mx.eval(params)
    builder.pack(
        "vox_encoder",
        {"w": params},
        {
            "file": "audiovae.pth",
            "sha256": src["files"]["audiovae.pth"]["sha256"],
            "layout": "NLC",
            "fp32": ["*"] if full else ["block.0", "block.1", "block.2", "*.alpha"],
        },
    )


def original_decoder(builder, original):
    """Pack the upstream FP32 causal 48 kHz path, retaining convolution weights and biases."""
    import mlx.core as mx
    import torch
    from .export import verified_weight

    source = builder.sources["upstream"]
    raw = verified_weight(original, source, "audiovae.pth")
    payload = torch.load(raw, weights_only=True, map_location="cpu")
    state = payload.get("state_dict", payload)
    bins = state["decoder.sr_bin_boundaries"].reshape(-1)
    if bins.tolist() != [20000, 30000, 40000]:
        raise ValueError("Unexpected VoxCPM2 output sample rate bins")
    index = int((bins < 48000).sum())
    params = {}
    for name, tensor in state.items():
        if not name.startswith("decoder.") or name.endswith(".weight_g") or name == "decoder.sr_bin_boundaries":
            continue
        key = name.removeprefix("decoder.")
        if tensor.dtype != torch.float32:
            raise ValueError(f"Unexpected original precision: {name}")
        if key.endswith(".weight_v"):
            tensor = torch._weight_norm(tensor, state[name.removesuffix("_v") + "_g"], 0)
            key = key.removesuffix("_v")
            tensor = tensor.transpose(1, 2).contiguous()
            if key.endswith(".block.1.weight") and key.count(".block.") == 1:
                tensor = tensor.reshape(tensor.shape[0], -1)
        elif key.endswith(".alpha"):
            tensor = tensor.reshape(-1)
        elif key.startswith("sr_cond_model.") and key.endswith("_embed.weight"):
            if len(tensor) != len(bins) + 1:
                raise ValueError(f"Invalid rate table: {name}")
            tensor = tensor[index]
        elif not key.endswith(".bias"):
            raise ValueError(f"Unexpected layer: {name}")
        params[key] = mx.array(tensor.numpy())
    if (
        len(params) != 145
        or params["model.0.weight"].shape != (64, 7, 1)
        or params["model.9.weight"].shape != (1, 7, 32)
    ):
        raise ValueError(f"Unexpected VoxCPM2 decoder structure ({len(params)} tensors)")
    mx.eval(params)
    builder.pack(
        "vox_decoder",
        {"w": params},
        {
            "file": "audiovae.pth",
            "sha256": source["files"]["audiovae.pth"]["sha256"],
            "layout": "NLC",
            "fp32": ["*"],
            "sample_rate": 48000,
        },
    )
