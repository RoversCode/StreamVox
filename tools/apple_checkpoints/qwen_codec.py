"""Export the original Qwen3-TTS 12 Hz decoder. One conversion covers both Talker sizes."""

from __future__ import annotations
import mlx.core as mx
import numpy as np
from .export import verified_weight


def pack_decoder(b, original, full=False):
    filename = "speech_tokenizer/model.safetensors"
    pin = b.sources["upstream"]
    weight = verified_weight(original, pin, filename)
    # Tensors reads a top-level model; this weight intentionally has its own subdirectory.
    from safetensors import safe_open

    with safe_open(weight, framework="np") as checkpoint:
        state = _pack(checkpoint, mx.float32 if full else mx.float16)
        mx.eval(state)
        b.pack(
            "qwen_decoder",
            state,
            {
                "file": filename,
                "sha256": pin["files"][filename]["sha256"],
                "layout": "causal-nlc-1",
                "dtype": "float32" if full else "float16",
            },
        )


def _pack(checkpoint, dtype):
    remaining = {name for name in checkpoint.keys() if name.startswith("decoder.")}

    def source(name):
        key = "decoder." + name
        remaining.remove(key)
        data = checkpoint.get_tensor(key)
        if data.dtype != np.float32 or not np.isfinite(data).all():
            raise ValueError(f"Invalid parameter {key}")
        return data

    def read(name):
        return mx.array(source(name), dtype=dtype)

    books = []
    for i in range(16):
        group = "first.vq.layers.0" if i == 0 else f"rest.vq.layers.{i - 1}"
        key = f"quantizer.rvq_{group}._codebook."
        mean = source(key + "embedding_sum") / np.maximum(source(key + "cluster_usage")[:, None], 1.0e-5)
        books.append(mx.array(mean, dtype=dtype))
    # Only the input projection of each VQ encoder is outside the decoder graph.
    for group in ("first", "rest"):
        remaining.remove(f"decoder.quantizer.rvq_{group}.input_proj.weight")
    snake = []

    def activation(key):
        a = np.exp(source(key + ".alpha"))
        b = 1.0 / (np.exp(source(key + ".beta")) + 1.0e-9)
        snake.append((mx.array(a, dtype=dtype), mx.array(b, dtype=dtype)))

    for i in range(1, 5):
        root = f"decoder.{i}.block."
        activation(root + "0")
        for j in range(2, 5):
            for layer in ("act1", "act2"):
                activation(root + f"{j}." + layer)
    activation("decoder.5")
    mats = []

    def projection(name):
        mats.append(mx.contiguous(read(name + ".weight").T))

    projection("pre_transformer.input_proj")
    for i in range(8):
        for suffix in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ):
            projection(f"pre_transformer.layers.{i}." + suffix)
    projection("pre_transformer.output_proj")
    for i in range(2):
        for j in (1, 2):
            projection(f"upsample.{i}.1.pwconv{j}")
    weights = {}
    for key in sorted(remaining):
        name = key.removeprefix("decoder.")
        x = read(name)
        if name.startswith("pre_transformer."):
            dest = "part2.trans." + name.removeprefix("pre_transformer.")
        elif name.startswith(("pre_conv.", "quantizer.")):
            dest = "part1." + name
        else:
            dest = "part3." + name
        if x.ndim == 3:
            transposed = (
                name.startswith("upsample.")
                and ".0.conv.weight" in name
                and ".dwconv." not in name
                or ".block.1.conv.weight" in name
            )
            x = x.transpose(0, 2, 1)
            if transposed:
                x = x.reshape(x.shape[0], -1)
        weights[dest] = mx.contiguous(x)
    if remaining or len(weights) != 117 or len(mats) != 62 or len(snake) != 29:
        raise ValueError("Wrong Qwen3 decoder tensor count")
    freq = 1.0 / (10000.0 ** (np.arange(0, 64, 2, dtype="f") / 64.0))
    return {"books": books, "w": weights, "snake": snake, "mats": mats, "rotary": mx.array(freq)}


def pack_breeze(b, original, *, full=False):
    """Breeze uses the same Qwen codec checkpoint, with FP32 codebook reductions."""
    from safetensors import safe_open

    filename = "audio_tokenizer/model.safetensors"
    pin = b.sources["upstream"]
    weight = verified_weight(original, pin, filename)
    with safe_open(weight, framework="np") as handle:
        raw = _pack(handle, mx.float32 if full else mx.float16)
        # Keep the established FP32 codebook interface of the Breeze graph.
        project = []
        books = []
        for group, count in (("first", 1), ("rest", 15)):
            prefix = "decoder.quantizer.rvq_" + group + "."
            project.append(mx.array(handle.get_tensor(prefix + "output_proj.weight")[:, :, 0].T))
            for i in range(count):
                name = prefix + f"vq.layers.{i}._codebook."
                a, bins = (handle.get_tensor(name + t) for t in ("embedding_sum", "cluster_usage"))
                books.append(mx.array(a / np.maximum(bins[:, None], 1e-5)))
        weights = {}
        for key, value in raw["w"].items():
            if key.startswith("part1.quantizer."):
                continue
            if key.startswith("part2."):
                name = "decoder.pre_transformer." + key.removeprefix("part2.trans.")
            else:
                name = "decoder." + key.split(".", 1)[1]
            weights[name] = value
        result = dict(
            books=mx.stack(books),
            project=project,
            mats=raw["mats"],
            w=weights,
            snakes=[tuple(y.reshape(1, 1, -1) for y in x) for x in raw["snake"]],
        )
        mx.eval(result)
        b.pack(
            "breeze_decoder",
            result,
            dict(file=filename, sha256=pin["files"][filename]["sha256"], layout="causal-nlc-1"),
        )
