"""Offline UTMOS22 strong learner, revision eecd3e6e7ad9dd794308a4338c3ac7cb34691af9.

Install Torch, safetensors and soxr in the evaluation environment only. The audited encoder
is loaded from a separate local checkout after verifying its exact SHA-256. Batches contain
only equal-length inputs so the BLSTM sees exactly the true number of frames on MPS.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib.util
import json
from pathlib import Path

import numpy as np

from .generate import digest, write
from .metrics import audio16

MODEL_SHA = "42c822767345583f03a6955ff7ae19fb57f67f4cd31a57a62675af46d15d5e1f"
ENCODER_SHA = "9e33bfa08714e9dd2b328e4caeaa8ee912a4b5bed8482e2207e966b52aa8353d"


def load(folder):
    import torch
    from torch import nn
    from safetensors.torch import load_file

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    source, params = folder / "modeling_wav2vec2.py", folder / "model.safetensors"
    if digest(source) != ENCODER_SHA or digest(params) != MODEL_SHA:
        raise ValueError("UTMOS22 revision mismatch")
    spec = importlib.util.spec_from_file_location("utmos22_wav2vec2", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = nn.Module()
    model.wav2vec2 = mod.Wav2Vec2Model()
    model.blstm = nn.LSTM(768, 512, batch_first=True, bidirectional=True)
    model.projection = nn.Sequential(nn.Linear(1024, 2048), nn.ReLU(), nn.Linear(2048, 1))
    model.load_state_dict(load_file(params), strict=True)
    # Freeze weight_norm once, avoiding a parametrization backend dependency on MPS.
    nn.utils.parametrize.remove_parametrizations(model.wav2vec2.encoder.pos_conv[0], "weight")
    return model.eval().to("mps")


def predict(model, batch):
    import torch

    x = torch.from_numpy(np.stack(batch))
    if x.shape[1] < 400:
        x = torch.nn.functional.pad(x, (0, 400 - x.shape[1]))
    with torch.inference_mode():
        h, lengths = model.wav2vec2(x.to("mps"), torch.full((len(x),), x.shape[1], dtype=torch.int64))
        if torch.any(lengths != h.shape[1]):
            raise ValueError("Unexpected encoder padding")
        y = model.blstm(h)[0]
        return (model.projection(y).mean(dim=1).squeeze(-1) * 2 + 3).cpu().numpy()


def main():
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("folders", nargs="+", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        model_sha256=MODEL_SHA,
        encoder=ENCODER_SHA,
        device="mps",
        resample="soxr HQ 16000",
        torch=torch.__version__,
    )
    stamp = args.out / "method.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != meta:
        raise ValueError("UTMOS metric setup differs from existing cache")
    write(stamp, meta)
    todo = {}
    for folder in args.folders:
        for file in sorted(folder.glob("*.wav")):
            if not file.with_suffix(".json").is_file():
                continue
            row = json.loads(file.with_suffix(".json").read_bytes())
            if "error" in row or (args.out / (row["sha256"] + ".json")).is_file():
                continue
            todo[row["sha256"]] = file
    if not todo:
        return
    model = load(args.model)
    done = 0
    print("LOADED", len(todo), flush=True)

    def flush(batch):
        nonlocal done
        values = predict(model, [v for k, v in batch])
        for (sha, _), score in zip(batch, values, strict=True):
            if not np.isfinite(score):
                raise ValueError("Nonfinite score")
            done += 1
            write(args.out / (sha + ".json"), dict(sha256=sha, score=float(score)))
            if done <= 4 or done % 50 == 0:
                print(done, len(todo), sha[:8], round(float(score), 4), flush=True)
        batch.clear()
        if done % 80 == 0:
            torch.mps.empty_cache()

    groups = defaultdict(list)
    for i, (sha, f) in enumerate(todo.items()):
        if args.limit and i >= args.limit or (args.out / "STOP").exists():
            break
        if digest(f) != sha:
            raise ValueError("Audio file changed")
        data = audio16(f)[2]
        bucket = groups[len(data)]
        bucket.append((sha, data))
        if len(bucket) >= max(1, min(8, 320000 // len(data))):
            flush(bucket)
    for bucket in groups.values():
        if bucket:
            flush(bucket)
    print("DONE", done)


if __name__ == "__main__":
    main()
