"""S2-Pro codec.pth → NLC; fold weight normalization before publication."""

from __future__ import annotations

import mlx.core as mx
from .export import verified_weight


def convert(b, original, *, full=False):
    import torch

    source = b.sources["upstream"]
    raw = verified_weight(original, source, "codec.pth")
    weights = torch.load(raw, weights_only=True, mmap=True, map_location="cpu")
    if len(weights) != 541:
        raise ValueError("Unexpected S2 codec revision")
    meta = {"file": "codec.pth", "sha256": source["files"]["codec.pth"]["sha256"], "layout": "causal-nlc-1"}
    if full:
        meta = dict(meta, compute="FP32")
    for enc in (True, False):
        b.pack("s2_encoder" if enc else "s2_decoder", state(weights, encoder=enc, full=full), meta)


def state(weights, *, encoder, full=False):
    import torch

    compute = mx.float32 if encoder or full else mx.float16

    def fetch(key, dtype=compute):
        val = weights[key]
        if val.dtype != torch.float32:
            raise ValueError(key)
        return mx.array(val.numpy(), dtype=dtype)

    def norm(key):
        if key + ".parametrizations.weight.original0" in weights:
            a, b = (weights[key + ".parametrizations.weight.original" + str(i)] for i in (0, 1))
        else:
            a, b = weights[key + ".weight_g"], weights[key + ".weight_v"]
        return mx.array(torch._weight_norm(b, a, 0).numpy(), dtype=compute)

    matrices = []
    consumed = set()

    def project(prefix):
        consumed.add(prefix + ".weight")
        matrices.append(mx.contiguous(fetch(prefix + ".weight").T))

    def transformer(prefix, count):
        for i in range(count):
            for sub in (
                "attention.wqkv",
                "attention.wo",
                "feed_forward.w1",
                "feed_forward.w3",
                "feed_forward.w2",
            ):
                project(f"{prefix}.layers.{i}.{sub}")

    def convnext(direction):
        for i in range(2):
            for j in (1, 2):
                project(f"quantizer.{direction}.{i}.1.pwconv{j}")

    if encoder:
        roots = ("encoder.", "quantizer.pre_module.", "quantizer.downsample.")
        transformer("encoder.block.4.block.5", 4)
        convnext("downsample")
        transformer("quantizer.pre_module", 8)
        rotary = weights["quantizer.pre_module.freqs_cis"][:672]
        if not torch.equal(rotary, weights["encoder.block.4.block.5.freqs_cis"][:672]):
            raise ValueError("S2 encoder frequencies disagree")
    else:
        roots = ("decoder.", "quantizer.post_module.", "quantizer.upsample.")
        transformer("quantizer.post_module", 8)
        convnext("upsample")
        # Same frequency grid as the official model. Preserve the SDK's long
        # streaming range and the exact original BF16 values on their domain.
        base = weights["quantizer.post_module.freqs_cis"]
        frequencies = 1 / (10000.0 ** (torch.arange(0, 64, 2).float() / 64))
        phase = torch.outer(torch.arange(327680, dtype=torch.float32), frequencies)
        rotary = torch.stack([phase.cos(), phase.sin()], -1).to(torch.bfloat16)
        rotary[: len(base)] = base
    positional = mx.array(rotary.float().numpy())
    w = {}
    for key in sorted(weights):
        if (
            not key.startswith(roots)
            or key in consumed
            or key.endswith((".causal_mask", ".freqs_cis", ".weight.original1"))
        ):
            continue
        if key.endswith(".parametrizations.weight.original0"):
            name = key.removesuffix(".parametrizations.weight.original0")
            value = norm(name)
            name += ".weight"
        else:
            value = fetch(key)
            name = key
        if value.ndim == 3:
            value = value.transpose(0, 2, 1)
            if (
                name.startswith("quantizer.upsample.")
                and name.endswith(".0.conv.weight")
                or name.startswith("decoder.model.")
                and name.count(".block.") == 1
                and name.endswith(".block.1.conv.weight")
            ):
                value = value.reshape(value.shape[0], -1)
        w["model." + name] = mx.contiguous(value)
        if value.size >= 500000:
            mx.eval(w["model." + name])

    books = []
    for i in range(10):
        part = "semantic_quantizer.quantizers.0" if i == 0 else f"quantizer.quantizers.{i - 1}"
        name = "quantizer." + part
        if encoder:
            for field in ("in_proj.bias", "codebook.weight"):
                w[f"model.{name}.{field}"] = fetch(name + "." + field)
            w[f"model.{name}.in_proj.weight"] = mx.contiguous(norm(name + ".in_proj").transpose(0, 2, 1))
            if i < 9:
                w[f"model.{name}.out_proj.bias"] = fetch(name + ".out_proj.bias")
                w[f"model.{name}.out_proj.weight"] = mx.contiguous(norm(name + ".out_proj").transpose(0, 2, 1))
        else:
            books.append(
                (
                    fetch(name + ".codebook.weight"),
                    mx.contiguous(norm(name + ".out_proj").squeeze(2).T),
                    fetch(name + ".out_proj.bias"),
                )
            )
    if len(matrices) != (64 if encoder else 44):
        raise ValueError("Unexpected number of S2 projections")
    payload = dict(mats=matrices, rotary=positional, w=w)
    if not encoder:
        payload["books"] = books
    mx.eval(payload)
    return payload
