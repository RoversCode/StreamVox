"""Teacher-forced MOSS verification on real reference + generated rows (MPS vs MLX vs llama.cpp Metal)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .generate import digest, write
from .probe import Observations, differences, distributions


def _torch_block(x, w, prefix):
    import torch
    from torch.nn import functional as F

    def pair(name):
        return (w[prefix + name + ".weight"], w[prefix + name + ".bias"])

    def norm(v, name):
        return F.layer_norm(v, (768,), *pair(name), 1e-5)

    y = F.linear(norm(x, "ln_1"), *pair("attn.c_attn"))
    b, t, _ = x.shape
    q, k, v = (a.reshape(b, t, 12, 64).transpose(1, 2) for a in torch.chunk(y, 3, dim=-1))
    pos = torch.arange(t, device=x.device, dtype=torch.float32)
    freq = 1.0 / (10000 ** (torch.arange(0, 64, 2, device=x.device, dtype=torch.float32) / 64))
    rot = pos[:, None] * freq[None, :]
    cos, sin = rot.cos(), rot.sin()

    def rope(z):
        left, right = z[..., ::2], z[..., 1::2]
        return torch.stack((left * cos - right * sin, right * cos + left * sin), dim=-1).flatten(-2)

    attention = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
    x = x + F.linear(attention.transpose(1, 2).reshape(b, t, 768), *pair("attn.c_proj"))
    y = F.linear(norm(x, "ln_2"), *pair("mlp.fc_in"))
    return x + F.linear(F.gelu(y, approximate="tanh"), *pair("mlp.fc_out"))


def _reference(state, rows, targets, ix):
    import torch
    from torch.nn import functional as F

    w = state
    device = "mps"
    table = w["transformer.wte.weight"]
    codes = torch.as_tensor(rows, device=device, dtype=torch.long)
    x = table[codes[:, 0]]
    for j in range(16):
        index = codes[:, j + 1]
        x = x + w[f"audio_embeddings.{j}.weight"][index.clamp(max=1023)] * (index != 1024)[:, None]
    x = x[None]
    layers = []
    for j in range(12):
        x = _torch_block(x, w, f"transformer.h.{j}.")
        layers.append(x[0, ix])

    def norm(a, p):
        return F.layer_norm(a, (768,), w[p + "ln_f.weight"], w[p + "ln_f.bias"], 1e-5)

    global_hidden = norm(x[0, ix], "transformer.")
    pred = torch.as_tensor(targets, device=device, dtype=torch.long)
    sequence = [global_hidden, table[9].expand(len(ix), 768)]
    sequence.extend(w[f"audio_embeddings.{j}.weight"][pred[:, j]] for j in range(15))
    local = norm(_torch_block(torch.stack(sequence, dim=1), w, "local_transformer.h.0."), "local_transformer.")
    control = F.linear(local[:, 0], w["text_lm_head.weight"][[9, 7]])
    scores = torch.stack([F.linear(local[:, j + 1], w[f"audio_lm_heads.{j}.weight"]) for j in range(16)], dim=1)
    return tuple(t.cpu().numpy() for t in (torch.stack(layers), global_hidden, local, control, scores))


def _mlx(net, rows, targets, ix):
    import mlx.core as mx
    from streamvox.backends.apple.moss_native import block, norm, linear

    x = net.embed(mx.array(rows))
    indices = mx.array(ix)
    layers = []
    for layer in net.main:
        x, *_ = block(x, layer, 0)
        layers.append(x[0, indices])
    h = norm(x[0, indices], net.final)
    prompt = mx.array(targets)
    controls = []
    all_scores = []
    locals_ = []
    for i in range(len(ix)):
        embeds = net.audio[mx.arange(15), prompt[i, :15]].astype(net.dtype)
        x = mx.concatenate((h[i : i + 1], net.slot[0], embeds))[None]
        pred, *_ = block(x, net.local, 0)
        local = norm(pred, net.tail)[0]
        locals_.append(local)
        controls.append(local[0] @ net.control.T)
        scores = mx.stack([linear(local[j + 1 : j + 2], (net.audio[j], net.zero))[0] for j in range(16)])
        all_scores.append(scores)
    out = [mx.stack(layers), h, mx.stack(locals_), mx.stack(controls), mx.stack(all_scores)]
    mx.eval(out)
    return tuple(np.array(a.astype(mx.float32)) for a in out)


def _metal(runner, rows, targets, ix):
    def decode(ctx, x, indices):
        ctx.clear_memory()
        _, h = ctx.decode_embeddings(
            x,
            np.arange(len(x), dtype=np.int32),
            np.zeros(len(x), dtype=np.int32),
            logits_indices=tuple(map(int, indices)),
            extract_logits=False,
            extract_embeddings=True,
        )
        return h.copy()

    emb = runner._embed_rows(rows)
    h = decode(runner._global_stage.context, emb, ix)
    locals_ = []
    scores = []
    for hidden, frame in zip(h, targets, strict=True):
        inputs = [hidden, runner._assistant_slot_emb[0]]
        inputs.extend(runner._audio_embeddings[i][frame[i]] for i in range(15))
        v = decode(runner._local_stage.context, np.stack(inputs), range(17))
        locals_.append(v)
        scores.append(
            np.stack(
                [runner._local_stage.split_heads.project(i, v[i + 1 : i + 2])[0].copy() for i in range(16)]
            )
        )
    local = np.stack(locals_)
    control = runner._gpu_ops.linear("moss_text_control_head", local[:, 0].copy())
    return None, h, local, control, np.stack(scores)


def _audit_weights(original, base):
    import gguf
    from streamvox.assets.safetensors_io import load_safetensors
    from tools.convert_assets.moss_onnx_to_gguf import permute_interleaved_to_neox

    entries = {}

    def add(k, a, b):
        if a.shape != b.shape:
            raise ValueError(k)
        delta = np.abs(a.astype(np.float32) - b.astype(np.float32))
        entries[k] = dict(total=a.size, changed=int(np.count_nonzero(delta)), max_abs=float(delta.max()))

    directory = base / "ckpt/gguf"
    for prefix, name in [("transformer.", "global"), ("local_transformer.", "local")]:
        reader = gguf.GGUFReader(directory / (name + ".gguf"))
        for t in reader.tensors:
            if t.name in {"token_embd.weight", "output.weight"} and t.shape.tolist() == [768, 1]:
                continue
            layer, kind = t.name.rsplit(".", 1)
            if layer == "output_norm":
                value = original[prefix + "ln_f." + kind].float().numpy()
            else:
                _, ix, member = layer.split(".")
                op = {
                    "attn_norm": "ln_1",
                    "ffn_norm": "ln_2",
                    "ffn_up": "mlp.fc_in",
                    "ffn_down": "mlp.fc_out",
                    "attn_output": "attn.c_proj",
                }.get(member, "attn.c_attn")
                value = original[prefix + "h." + ix + "." + op + "." + kind].float().numpy()
                if op == "attn.c_attn":
                    slot = "qkv".index(member[-1])
                    value = value[slot * 768 : (slot + 1) * 768]
                    if slot != 2:
                        value = permute_interleaved_to_neox(value, 12)
            add(name + "." + t.name, value, t.data)
    arrays, _ = load_safetensors(directory / "moss_embeddings_and_heads.safetensors", mmap=True)
    for key, v in arrays.items():
        name = "transformer.wte" if key == "text_embedding" else key
        add(key, original[name + ".weight"].float().numpy(), v)
    return dict(
        tensors=len(entries),
        values=sum(r["total"] for r in entries.values()),
        changed=sum(r["changed"] for r in entries.values()),
        max_abs=max(r["max_abs"] for r in entries.values()),
        details=entries,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "gguf", "voices", "native", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--sentences", default="0,7,8,17,24,32,35")
    p.add_argument("--samples", type=int, default=10)
    p.add_argument("--roles", type=int, default=6)
    args = p.parse_args()
    import torch
    import mlx.core as mx
    from streamvox import TTSEngine
    from streamvox.assets.safetensors_io import load_safetensors
    from streamvox.backends.apple.moss_native import MossNetwork
    from streamvox.families.moss_tts_nano.gguf_runner import MossGenerationOptions
    from tools.apple_checkpoints.export import source_for, verified_weight

    if not torch.backends.mps.is_available() or not mx.metal.is_available():
        raise RuntimeError("MPS and Metal required")
    torch.set_num_threads(2)
    model = "moss-tts-nano-onnx"
    pf = verified_weight(args.original, source_for(model)["upstream"], "pytorch_model.bin")
    raw = torch.load(pf, map_location="cpu", mmap=True, weights_only=True)
    audit = _audit_weights(raw, args.gguf)
    print("weights", audit["changed"], audit["values"], audit["max_abs"])
    props = {k: v.float().to("mps") for k, v in raw.items()}
    del raw
    corpus = [line.split("\t")[1] for line in Path(__file__).with_name("corpus.tsv").read_text().splitlines()]
    nets = {
        k: MossNetwork(args.native / (model + s) / "ckpt/moss_transformer.mlx.json")
        for k, s in [("BF16-FP32", ""), ("FP32", "-fp32"), ("FP16", "-fp16")]
    }
    observations = Observations()
    records = []
    with torch.inference_mode(), TTSEngine(model=args.gguf, device="gpu", llama_backend="metal") as engine:
        assert engine.actual_backends.get("llama") == "metal"
        rt = engine.runtime
        data = asdict(rt.config.sample)
        data.pop("sample_mode")
        opts = MossGenerationOptions(max_new_frames=rt.config.max_new_frames, **data)
        for prompt in sorted(args.voices.glob("*/prompt/features.safetensors"))[: args.roles]:
            reference = load_safetensors(prompt, mmap=True)[0]["prompt_audio_codes"]
            for j in map(int, args.sentences.split(",")):
                req = rt.prompt_builder.build_request(
                    text=corpus[j], mode="voice_clone", prompt_audio_codes=reference
                )
                network = nets["BF16-FP32"]
                network.begin(req)
                rng = np.random.default_rng(42)
                codes = []
                for _ in range(opts.max_new_frames):
                    frame = network.generate(rng.random(17).astype("f"), opts)
                    if frame is None:
                        break
                    codes.append(np.array(frame))
                network.reset()
                if not codes:
                    raise ValueError("Empty reference trajectory")
                ids = np.array(codes)
                frames = np.column_stack([np.full(len(ids), 9, dtype=np.int32), ids])
                rows = np.concatenate([req.full_rows, frames[:-1]]).astype(np.int32)
                take = np.unique(np.linspace(0, len(ids) - 1, args.samples).astype(np.int32))
                positions = (len(req.full_rows) - 1 + take).tolist()
                target = ids[take]
                ref = _reference(props, rows, target, positions)
                for key, net in [*nets.items(), ("GGUF-Metal", None)]:
                    test = (
                        _mlx(net, rows, target, positions)
                        if net is not None
                        else _metal(rt.runner, rows, target, positions)
                    )
                    if test[0] is not None:
                        for index in range(12):
                            observations.add(key + f"/block{index}", differences(ref[0][index], test[0][index]))
                    for n, item in enumerate(("global", "local", "control", "codes"), 1):
                        fn = differences if n <= 2 else distributions
                        observations.add(key + "/" + item, fn(ref[n], test[n]))
                    for channel in range(16):
                        observations.add(
                            key + f"/q{channel}", distributions(ref[4][:, channel], test[4][:, channel])
                        )
                records.append(
                    dict(
                        role=prompt.parents[1].name,
                        ix=j,
                        generated=len(ids),
                        positions=positions,
                        prompt=digest(prompt),
                    )
                )
                print("step", len(records), j, len(ids), flush=True)
                write(args.out, dict(weights=audit, cases=records, statistics=observations.export()))
                torch.mps.empty_cache()
    for net in nets.values():
        net.close()


if __name__ == "__main__":
    main()
