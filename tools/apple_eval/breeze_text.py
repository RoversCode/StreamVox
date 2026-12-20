"""Compare the actual target and prompt text projections across frameworks.

No audio synthesis. Use only the six designed voices and two repository text
sets. Save per-position features locally. Publish only aggregate statistics.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import re
import sys
import numpy as np

from .breeze_reference import COMMIT, MODEL, checked_weights, inspect_checkout
from .generate import digest, write
from .probe import differences
from .report import stats


def score(token_ids, features, groups):
    a, b = token_ids
    x, y = features
    if not np.array_equal(a, b):
        raise ValueError("Different text tokens")
    if x.ndim != 2 or x.shape != y.shape or len(x) != len(a) or a.shape != groups.shape:
        raise ValueError("Expected aligned samples")
    values = differences(x, y)
    return {
        key: {metric: stats(z[mask]) for metric, z in values.items()}
        for key, mask in (("all", np.ones(len(a), bool)), ("mixed", groups == 1))
    }


def segments(design):
    voices = json.loads((design / "voices.json").read_bytes())
    if len(voices) != 6 or any(v["id"] != f"design{i + 1}" for i, v in enumerate(voices)):
        raise ValueError("Use the completed synthetic reference panel")
    texts = [v["prompt"] for v in voices]
    for name, subset in (("breeze_language", None), ("dialogue", {0, 20, 27, 30})):
        lines = Path(__file__).with_name(name + ".tsv").read_text(encoding="utf-8").splitlines()
        texts.extend(line.split("\t", 1)[1] for i, line in enumerate(lines) if subset is None or i in subset)
    return ["[S0]" + t for t in texts]


def original(args):
    import torch
    from transformers import AutoTokenizer

    if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("MPS only")
    inspect_checkout(args.code)
    source = checked_weights(args.original)
    sys.path.insert(0, str(args.code.resolve()))
    from models.breeze import BreezeForConditionalGeneration

    texts = segments(args.design)
    args.output.mkdir(exist_ok=True, parents=True)
    tok = AutoTokenizer.from_pretrained(args.original, fix_mistral_regex=False, local_files_only=True)
    with torch.inference_mode():
        model = BreezeForConditionalGeneration.from_pretrained(
            args.original, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
        ).eval()
        if not isinstance(
            model.text_encoder_proj, torch.nn.Linear
        ) or model.text_encoder_feature_layer_idx not in ((-1,), [-1], -1):
            raise ValueError("Unexpected text conditioning")
        enc, proj = model.text_encoder, model.text_encoder_proj
        del model
        gc.collect()
        ids = []
        for text in texts:
            decoded = tok.decode(tok(text, add_special_tokens=True)["input_ids"], skip_special_tokens=False)
            ids.append(tok(decoded, add_special_tokens=False)["input_ids"])
        info = {"sources": source, "commit": COMMIT, "torch": torch.__version__, "lengths": list(map(len, ids))}
        data = {"ids": np.concatenate(ids)}
        for label, dtype in (("bf16", torch.bfloat16), ("fp32", torch.float32)):
            results = []
            enc.to("mps", dtype=dtype)
            proj.to("mps", dtype=dtype)
            for seq in ids:
                tokens = torch.tensor([seq], dtype=torch.long, device="mps")
                positions = torch.arange(len(seq), device="mps").unsqueeze(0)
                out = enc(
                    input_ids=tokens,
                    attention_mask=torch.ones_like(tokens),
                    position_ids=positions,
                    output_hidden_states=False,
                )
                values = proj(out.last_hidden_state)[0].float().cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Invalid text output")
                results.append(values)
            data[label] = np.concatenate(results)
            print(label, data[label].shape, flush=True)
    path = args.output / "text.npz"
    np.savez(path, **data)
    write(args.output / "text.json", dict(info, sha256=digest(path)))


def verify(args):
    import mlx.core as mx
    from tokenizers import Tokenizer
    from streamvox.backends.apple.breeze_text import BreezeTextEncoder
    from streamvox.families.breeze.templates import tokenize_segment

    if not mx.metal.is_available():
        raise ValueError("Metal required")
    mx.set_cache_limit(128 << 20)
    texts = segments(args.design)
    probe = json.loads((args.teacher / "text.json").read_bytes())
    if probe["commit"] != COMMIT or probe["sha256"] != digest(args.teacher / "text.npz"):
        raise ValueError("Changed upstream control")
    with np.load(args.teacher / "text.npz", allow_pickle=False) as f:
        baseline = f["ids"]
        raw, fp = f["bf16"], f["fp32"]
    report = {k: probe[k] for k in ("commit", "torch", "sources")}
    report["mlx"] = mx.__version__
    report["segments"] = len(texts)
    report["positions"] = len(baseline)
    report["variants"] = {}
    for model in args.model:
        manifest = json.loads((model / "manifest.json").read_bytes())
        pin = digest(model / "manifest.json")
        if manifest["model"] != MODEL or manifest["apple"]["sources"]["upstream"] != probe["sources"]:
            raise ValueError("Mismatched source")
        root = model / "ckpt"
        tok = Tokenizer.from_file(str(root / "tokenizer.json"))
        ids = [tokenize_segment(tok, text) for text in texts]
        if list(map(len, ids)) != probe["lengths"] or not np.array_equal(np.concatenate(ids), baseline):
            raise ValueError("Unaligned text tokens")
        groups = np.concatenate(
            [
                np.full(
                    len(seq), int(bool(re.search("[A-Za-z]", text[4:]) and re.search("[\u3400-\u9fff]", text)))
                )
                for text, seq in zip(texts, ids, strict=True)
            ]
        )
        report["mps_bf16_vs_fp32"] = score([baseline] * 2, [fp, raw], groups)
        enc = BreezeTextEncoder(root / "breeze_text.mlx.json", None)
        try:
            out = []
            for seq in ids:
                token = np.asarray([seq], dtype=np.int64)
                x = enc._encode(dict(input_ids=token, attention_mask=np.ones_like(token)))["embeddings"][0]
                out.append(x)
            candidate = np.concatenate(out)
            variant = report["variants"][pin] = dict(precision=str(enc.dtype))
            for label, ref in (("mps_fp32", fp), ("mps_bf16", raw)):
                variant[label] = score([baseline, np.concatenate(ids)], [ref, candidate], groups)
                print(pin[:12], label, variant[label]["all"]["relative_l2"], flush=True)
        finally:
            enc.close()
        del enc
        gc.collect()
        mx.clear_cache()
    write(args.output, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_subparsers(dest="task", required=True)
    for key in ("teacher", "check"):
        q = actions.add_parser(key)
        q.add_argument("--design", type=Path, required=True)
        q.add_argument("--output", type=Path, required=True)
        if key == "teacher":
            q.add_argument("--code", type=Path, required=True)
            q.add_argument("--original", type=Path, required=True)
        else:
            q.add_argument("--teacher", type=Path, required=True)
            q.add_argument("--model", type=Path, nargs="+", required=True)
    args = p.parse_args()
    (original if args.task == "teacher" else verify)(args)
