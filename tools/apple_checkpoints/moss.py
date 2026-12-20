"""Convert the pinned upstream tied BF16 parameters to a tensor-only MLX checkpoint."""

from __future__ import annotations

from .export import verified_weight


def convert(b, original, mode, tokenizer=None):
    import mlx.core as mx
    import torch

    if mode not in {"bf16", "fp32", "fp16"}:
        raise ValueError("Expected bf16 (FP32 compute), fp32 or fp16")
    source = b.sources["upstream"]
    verified_weight(original, source, "config.json")
    raw = verified_weight(original, source, "pytorch_model.bin")
    weights = torch.load(raw, map_location="cpu", mmap=True, weights_only=True)
    compute = mx.float16 if mode == "fp16" else mx.float32
    storage = mx.bfloat16 if mode == "bf16" else compute

    def take(name, dtype):
        array = weights.pop(name)
        if array.dtype is not torch.bfloat16:
            raise ValueError(f"Unexpected upstream dtype {name}")
        return mx.array(array.contiguous().view(torch.uint16).numpy()).view(mx.bfloat16).astype(dtype)

    def pair(name):
        return take(name + ".weight", compute if ".ln_" in name else storage), take(name + ".bias", compute)

    def layer(name):
        return tuple(
            pair(name + "." + k)
            for k in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.fc_in", "mlp.fc_out")
        )

    def tied(embedding, head):
        if not torch.equal(weights[embedding], weights.pop(head)):
            raise ValueError(f"Unexpected untied output projection: {head}")
        return take(embedding, storage)

    state = dict(
        text=tied("transformer.wte.weight", "text_lm_head.weight"),
        audio=mx.stack([tied(f"audio_embeddings.{i}.weight", f"audio_lm_heads.{i}.weight") for i in range(16)]),
        main=[layer(f"transformer.h.{i}") for i in range(12)],
        final=pair("transformer.ln_f"),
        local=layer("local_transformer.h.0"),
        tail=pair("local_transformer.ln_f"),
    )
    if weights:
        raise ValueError(f"Unexpected upstream parameters {list(weights)}")
    if tokenizer is not None:
        pack_codec(b, tokenizer)
    for filename in sorted(b.inputs):
        if (
            tokenizer is not None
            and filename.startswith("MOSS-Audio-Tokenizer-Nano-ONNX/")
            and not filename.endswith(".json")
        ):
            continue
        if (
            filename.startswith("MOSS-Audio-Tokenizer-Nano-ONNX/")
            or filename.startswith("MOSS-TTS-Nano-100M-ONNX/")
            and filename.endswith((".json", "tokenizer.model"))
        ):
            b.reuse(filename)
    b.pack(
        "moss_transformer",
        state,
        {"sha256": source["files"]["pytorch_model.bin"]["sha256"], "precision": mode, "tied_embeddings": True},
    )
    b.finish(
        {
            "main": mode,
            "local": mode,
            "accumulate": "FP16" if mode == "fp16" else "FP32",
            "codec": "ONNX FP32" if tokenizer is None else "MLX FP32",
        },
        requires=["bfloat-simd"] if mode == "bf16" else [],
    )


def pack_codec(b, path):
    """Fold the official audio tokenizer normalization in FP32. Both directions share the VQ table."""
    import mlx.core as mx
    import torch
    from safetensors.torch import load_file

    src = b.sources["audio_tokenizer"]
    verified_weight(path, src, "config.json")
    filename = "model-00001-of-00001.safetensors"
    weights = load_file(str(verified_weight(path, src, filename)))

    def take(name):
        w = weights.pop(name)
        if w.dtype != torch.float32:
            raise ValueError("Expected original FP32 codec parameters")
        return w

    def matrix(name):
        return mx.array(take(name + ".weight").T.contiguous().numpy())

    def pair(name):
        return (mx.array(take(name + ".weight").numpy()), mx.array(take(name + ".bias").numpy()))

    def conv(name):
        g, v = (take(name + ".parametrizations.weight.original" + str(i)) for i in (0, 1))
        w = torch._weight_norm(v, g, 0).squeeze(2).T.contiguous()
        return (mx.array(w.numpy()), mx.array(take(name + ".bias").numpy()))

    def layer(key):
        def scale(i):
            return mx.array(take(key + ".layer_scale_" + i + ".scale").numpy())

        return (
            pair(key + ".norm1"),
            matrix(key + ".self_attn.in_proj"),
            matrix(key + ".self_attn.out_proj"),
            scale("1"),
            pair(key + ".norm2"),
            matrix(key + ".ffn.0"),
            matrix(key + ".ffn.2"),
            scale("2"),
        )

    def block(root, n):
        return (
            matrix(root + ".input_proj"),
            [layer(f"{root}.transformer.layers.{i}") for i in range(n)],
            matrix(root + ".output_proj"),
        )

    def network(side):
        return [block(f"{side}.{i * 2 + 1}", n) for i, n in enumerate((4, 2, 2, 4))]

    groups = [f"quantizer.quantizers.{i}" for i in range(16)]
    books = mx.stack([mx.array(take(name + ".codebook.weight").numpy()) for name in groups])
    up = [conv(name + ".out_proj") for name in groups]
    state = dict(
        encoder=network("encoder"),
        decoder=network("decoder"),
        input=conv("quantizer.input_proj"),
        output=conv("quantizer.output_proj"),
        down=[conv(name + ".in_proj") for name in groups],
        up=tuple(mx.stack(v) for v in zip(*up, strict=True)),
        books=books,
    )
    if weights:
        raise ValueError(f"Unused codec tensors: {list(weights)[:5]}")
    mx.eval(state)
    b.pack(
        "moss_codec",
        state,
        {
            "sha256": src["files"][filename]["sha256"],
            "precision": "fp32",
            "channels": 2,
            "rate": 48000,
            "quantizers": 16,
            "transformer": "NLC",
        },
    )
