"""Paired S2-Pro waveform reconstruction from identical real codes.

Reference implements the full FP32, unchunked network on PyTorch MPS directly
from the pinned codec.pth. Architecture: fishaudio/fish-speech models/dac,
revision 0f8a12e8a651062fdee9c33a894bdccd3a8513f1.
"""

from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

from streamvox.assets.safetensors_io import load_safetensors
from tools.apple_checkpoints.export import source_for, verified_weight
from .generate import write
from .qwen_codec import score


def reference(original, *, include_encoder=False):
    import torch
    import torch.nn.functional as F

    pin = source_for("s2-pro-4b-gguf")["upstream"]
    raw = verified_weight(original, pin, "codec.pth")
    weights = torch.load(raw, weights_only=True, mmap=True, map_location="cpu")
    tensors = {}

    def get(name):
        if name in tensors:
            return tensors[name]
        if name in weights:
            t = weights[name]
        else:
            key = name.removesuffix(".weight")
            g, v = ((key + ".parametrizations.weight.original" + str(i)) for i in (0, 1))
            if g not in weights:
                g, v = key + ".weight_g", key + ".weight_v"
            t = torch._weight_norm(weights[v], weights[g], 0)
        tensors[name] = t.float().to("mps")
        return tensors[name]

    def affine(x, key):
        return F.linear(x, get(key + ".weight"), get(key + ".bias"))

    def conv(x, key, *, up=0, dilation=1, groups=1, stride=1):
        w, b = get(key + ".weight"), get(key + ".bias")
        if up:
            return F.conv_transpose1d(x, w, b, stride=up)[..., : x.shape[-1] * up].contiguous()
        z = F.pad(x, (dilation * (w.shape[-1] - 1) + 1 - stride, 0))
        return F.conv1d(z, w, b, dilation=dilation, groups=groups, stride=stride)

    def snake(x, key):
        a = get(key + ".alpha")
        return x + torch.sin(x * a).square() / (a + 1e-9)

    def rms(x, name):
        return x * torch.rsqrt(torch.mean(x.square(), dim=-1, keepdim=True) + 1e-5) * get(name + ".weight")

    def transformer(x, name="quantizer.post_module", layers=8, window=128):
        n = x.shape[1]
        rot = get(name + ".freqs_cis")[:n].reshape(1, n, 1, 32, 2)
        delta = torch.arange(n, device="mps")
        delta = delta[:, None] - delta[None, :]
        active = (delta >= 0) & (delta < window)

        def rotate(y):
            real, imag = y.reshape(1, n, 16, 32, 2).unbind(-1)
            c, s = rot.unbind(-1)
            return torch.stack([real * c - imag * s, real * s + imag * c], -1).flatten(3).transpose(1, 2)

        for i in range(layers):
            root = f"{name}.layers.{i}."
            h = rms(x, root + "attention_norm")
            q, k, v = F.linear(h, get(root + "attention.wqkv.weight")).chunk(3, dim=-1)
            v = v.reshape(1, n, 16, 64).transpose(1, 2)
            z = F.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=active[None, None])
            x = x + F.linear(z.transpose(1, 2).reshape(1, n, -1), get(root + "attention.wo.weight")) * get(
                root + "attention_layer_scale.gamma"
            )
            h = rms(x, root + "ffn_norm")
            w1, w2, w3 = (get(root + f"feed_forward.w{idx}.weight") for idx in range(1, 4))
            x = x + F.linear(F.silu(F.linear(h, w1)) * F.linear(h, w3), w2) * get(
                root + "ffn_layer_scale.gamma"
            )
        return rms(x, name + ".norm")

    @torch.inference_mode()
    def decode(codes):
        allcodes = torch.from_numpy(np.ascontiguousarray(codes)).long().to("mps")

        def quant(i):
            key = "semantic_quantizer.quantizers.0" if i == 0 else f"quantizer.quantizers.{i - 1}"
            root = "quantizer." + key
            table = get(root + ".codebook.weight")
            emb = F.embedding(allcodes[i].clamp_max(len(table) - 1), table)
            return F.linear(emb, get(root + ".out_proj.weight").squeeze(2), get(root + ".out_proj.bias"))

        residual = quant(1)
        for i in range(2, 10):
            residual = residual + quant(i)
        x = transformer((quant(0) + residual)[None]).transpose(1, 2)
        for i in range(2):
            root = f"quantizer.upsample.{i}."
            x = conv(x, root + "0.conv", up=2)
            k = root + "1."
            y = conv(x, k + "dwconv.conv", groups=1024).transpose(1, 2)
            y = F.layer_norm(y, (1024,), get(k + "norm.weight"), get(k + "norm.bias"), 1e-6)
            y = affine(F.gelu(affine(y, k + "pwconv1")), k + "pwconv2") * get(k + "gamma")
            x = x + y.transpose(1, 2)
        x = conv(x, "decoder.model.0.conv")
        for i, factor in enumerate((8, 8, 4, 2)):
            block = f"decoder.model.{i + 1}.block."
            x = conv(snake(x, block + "0"), block + "1.conv", up=factor)
            for j, dilation in enumerate((1, 3, 9)):
                r = block + f"{j + 2}.block."
                y = conv(snake(x, r + "0"), r + "1.conv", dilation=dilation)
                x = x + conv(snake(y, r + "2"), r + "3.conv")
        y = torch.tanh(conv(snake(x, "decoder.model.5"), "decoder.model.6.conv"))
        return y[0, 0].cpu().numpy()

    @torch.inference_mode()
    def encode(audio):
        if audio.ndim != 1 or not 0 < audio.size <= 344064:
            raise ValueError("Exceeds the reference clip size")
        x = torch.from_numpy(np.ascontiguousarray(audio, dtype="f")).to("mps").reshape(1, 1, -1)
        x = F.pad(x, (0, -audio.size % 2048))
        x = conv(x, "encoder.block.0.conv")
        for i, stride in enumerate((2, 4, 8, 8)):
            root = f"encoder.block.{i + 1}.block."
            for j, dilation in enumerate((1, 3, 9)):
                r = root + f"{j}.block."
                y = conv(snake(x, r + "0"), r + "1.conv", dilation=dilation)
                x = x + conv(snake(y, r + "2"), r + "3.conv")
            x = conv(snake(x, root + "3"), root + "4.conv", stride=stride)
        x = transformer(x.transpose(1, 2), "encoder.block.4.block.5", 4, 512).transpose(1, 2)
        x = conv(snake(x, "encoder.block.5"), "encoder.block.6.conv")
        for i in range(2):
            root = f"quantizer.downsample.{i}."
            x = conv(x, root + "0.conv", stride=2)
            k = root + "1."
            y = conv(x, k + "dwconv.conv", groups=1024).transpose(1, 2)
            y = F.layer_norm(y, (1024,), get(k + "norm.weight"), get(k + "norm.bias"), 1e-6)
            y = affine(F.gelu(affine(y, k + "pwconv1")), k + "pwconv2") * get(k + "gamma")
            x = x + y.transpose(1, 2)
        x = transformer(x.transpose(1, 2), "quantizer.pre_module", 8, 128)
        codes = []
        margins = []
        for i in range(10):
            part = "semantic_quantizer.quantizers.0" if i == 0 else f"quantizer.quantizers.{i - 1}"
            key = "quantizer." + part
            table = get(key + ".codebook.weight")
            z = F.linear(x, get(key + ".in_proj.weight").squeeze(2), get(key + ".in_proj.bias"))
            a, b = F.normalize(z, dim=-1), F.normalize(table, dim=-1)
            distance = (a * a).sum(-1, keepdim=True) - 2 * (a @ b.T) + (b * b).sum(-1)
            idx = distance.argmin(dim=-1)
            codes.append(idx)
            best = torch.topk(distance, 2, dim=-1, largest=False).values
            margins.append(best[..., 1] - best[..., 0])
            if i < 9:
                chosen = z + (F.embedding(idx, table) - z)
                x = x - F.linear(chosen, get(key + ".out_proj.weight").squeeze(2), get(key + ".out_proj.bias"))
        return torch.stack(codes, dim=1)[0].cpu().numpy(), torch.stack(margins, dim=1)[0].cpu().numpy()

    return (encode, decode) if include_encoder else decode


def run(args):
    import soundfile as sf
    import mlx.core as mx
    from streamvox.families.s2_pro.vocoder import load_codec_meta
    from streamvox.families.s2_pro.apple import AppleVocoder

    mx.set_cache_limit(128 << 20)
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    inputs = {}
    for file in sorted(args.voices.glob("*/prompt/features.safetensors"))[: args.limit]:
        tables = load_safetensors(file)
        if isinstance(tables, tuple):
            tables = tables[0]
        codes = tables["prompt_codes"]
        if codes.shape[0] != 10 or not codes.size:
            raise ValueError("Invalid voice")
        n = 2 * ((176 + codes.shape[1] - 1) // codes.shape[1])
        inputs[file.parents[1].name] = np.tile(codes, (1, n))[:, :176]
    if not inputs:
        raise ValueError("No speakers")
    control = reference(args.original)
    expected = {name: control(c) for name, c in inputs.items()}
    del control
    import torch
    import gc

    gc.collect()
    torch.mps.empty_cache()
    meta = load_codec_meta(args.ckpt / "codec_true_streaming_meta.json")
    v = AppleVocoder(args.ckpt / "s2_decoder.mlx.json", meta)
    results = []
    for name, c in inputs.items():
        y = expected[name]
        sf.write(output / (name + "-reference.wav"), y, meta.sample_rate)
        for group, sizes in (("former", (5, 3, 4)), ("single", (1, 2, 4)), ("wide", (21,))):
            blocks = []
            v.reset()
            pos = 0
            while pos < c.shape[1]:
                n = sizes[min(len(blocks), len(sizes) - 1)]
                blocks.append(v.decode_chunk(c[:, pos : pos + n].T, frame_offset=pos))
                pos += n
            z = np.concatenate(blocks)
            edge = np.unique((np.cumsum(list(map(len, blocks)))[:-1, None] + np.arange(-256, 256)).reshape(-1))
            edge = edge[(edge >= 0) & (edge < z.size)]
            record = dict(voice=name, schedule=group, total=score(y, z), boundary=score(y[edge], z[edge]))
            print(
                name,
                group,
                round(record["total"]["snr_db"], 2),
                round(record["boundary"]["snr_db"], 2),
                flush=True,
            )
            results.append(record)
            sf.write(output / (name + "-" + group + ".wav"), z, meta.sample_rate)
    v.close()
    write(output / "results.json", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("voices", "original", "ckpt", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--limit", type=int)
    run(p.parse_args())


if __name__ == "__main__":
    main()
