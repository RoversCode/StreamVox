"""Offline MPS reference batches using the original MOSS generation and codec methods.

Use greedy mode unmodified. In the sampled control only replace the source of
random draws and inverse CDF order after the upstream probability filters.
This lets each utterance receive the same PCG64 stream as the SDK, independent
of other examples in the batch. Keep the direct torch.multinomial control
separate. No packet, power or individual latency estimates from batch runs.
"""

from __future__ import annotations

from contextlib import nullcontext
from functools import lru_cache
import json
import time
from unittest.mock import patch

import numpy as np
from .generate import digest, write
from .moss_alignment import fingerprint


def draws(states, frames):
    def values(seed, offset):
        rng = np.random.default_rng(seed)
        rng.bit_generator.advance(offset)
        return rng.random(frames * 17).astype("f")

    return np.stack([values(*state) for state in states], axis=1)


def select(probabilities, u):
    if probabilities.ndim != 2 or len(probabilities) != len(u) or not np.isfinite(probabilities).all():
        raise ValueError("Unexpected probability rows")
    order = np.argsort(-probabilities, kind="stable", axis=1)
    ranked = np.take_along_axis(probabilities, order, axis=1)
    cdf = np.cumsum(ranked, axis=1)
    if np.any(cdf[:, -1] <= 0) or np.any(ranked < 0):
        raise ValueError("Invalid probabilities")
    idx = np.minimum((cdf <= (u * cdf[:, -1])[:, None]).sum(1), np.sum(ranked > 0, axis=1) - 1)
    return order[np.arange(len(order)), idx]


def coupled(states, frames):
    import torch

    uniforms = draws(states, frames)
    cursor = 0

    def sample(probabilities, num_samples):
        nonlocal cursor
        width = 2 if cursor % 17 == 0 else 1024
        if num_samples != 1 or probabilities.shape != (len(states), width) or cursor >= len(uniforms):
            raise ValueError("Changed upstream sampling loop")
        token = select(probabilities.detach().cpu().numpy(), uniforms[cursor])
        cursor += 1
        return torch.tensor(token[:, None], dtype=torch.long, device=probabilities.device)

    return patch.object(torch, "multinomial", sample)


def run(args, cases, model, tokenizer, acoustic, params, session, corpus):
    import torch
    from .moss_reference import store_pcm

    device = torch.device("mps")
    params = dict(params)
    limit = params.pop("voice_clone_max_text_tokens", 50)
    budget = int(params.get("max_new_frames", 300))
    generation = dict(
        do_sample=False,
        max_new_frames=300,
        text_temperature=1.5,
        text_top_k=50,
        text_top_p=1.0,
        audio_temperature=1.7,
        audio_top_k=25,
        audio_top_p=0.8,
        audio_repetition_penalty=1.0,
    )
    generation.update(params)

    @lru_cache(maxsize=32)
    def prompt(file):
        waveform, rate = model._load_reference_audio(file, 48000, 2)
        encoded = model._call_audio_encode(
            audio_tokenizer=acoustic, waveform=waveform.to(device), sample_rate=rate
        )
        return model._mask_unused_audio_channels(model._normalize_audio_codes(encoded), nq=16).to(device)

    with torch.inference_mode():
        todo = []
        for v, i, seed in cases:
            label = f"{v['id']}-{i:03d}-{seed}-000"
            dest = args.output / (label + ".json")
            if (
                dest.exists()
                and dest.with_suffix(".wav").exists()
                and digest(dest.with_suffix(".wav")) == json.loads(dest.read_bytes())["sha256"]
            ):
                continue
            category, text = corpus[i]
            pieces = model._split_text_into_best_sentences(
                text_tokenizer=tokenizer, text=text, max_tokens=limit
            )
            pieces = pieces if len(pieces) > 1 else [text]
            info = dict(
                role=v["id"],
                gender=v["gender"],
                ix=i,
                seed=seed,
                cycle=0,
                category=category,
                text=text,
                session=session,
                segments=pieces,
                inputs=[],
                offline=True,
            )
            todo.append([dest, info, v["reference"]])
        todo.sort(key=lambda x: (len(x[1]["segments"]), len(x[1]["text"])))
        if args.limit:
            todo = todo[: args.limit]
        for start in range(0, len(todo), args.batch):
            if (args.output / "STOP").exists():
                break
            items = todo[start : start + args.batch]
            begin = time.perf_counter()
            data = [[] for _ in items]
            offsets = [0] * len(items)
            for seg in range(max(len(it[1]["segments"]) for it in items)):
                ids, masks, selected, states = [], [], [], []
                for j, (output, info, file) in enumerate(items):
                    parts = info["segments"]
                    if seg >= len(parts):
                        continue
                    rows, mask = model.build_inference_input_ids(
                        text=parts[seg],
                        text_tokenizer=tokenizer,
                        mode="voice_clone",
                        prompt_audio_codes=prompt(file),
                        device=device,
                    )
                    info["inputs"].append(fingerprint(rows.cpu().numpy()))
                    ids.append(rows)
                    masks.append(mask)
                    selected.append(j)
                    states.append((info["seed"], offsets[j]))
                batch, mask = model._left_pad_inference_batch(
                    input_id_batches=ids, attention_mask_batches=masks, device=device
                )
                with coupled(states, budget) if args.sample else nullcontext():
                    generated = model._generate_audio_token_ids_with_fallback(
                        prompt_input_ids=batch,
                        attention_mask=mask,
                        effective_nq=16,
                        use_kv_cache=True,
                        resolved_device=device,
                        **generation,
                    )
                for j, g in zip(selected, generated, strict=True):
                    valid = model._trim_generated_audio_token_ids(g, effective_nq=16)
                    if valid.ndim != 2 or valid.shape[1] != 16 or not len(valid):
                        raise ValueError("Missing or invalid MOSS codes")
                    data[j].append(valid.clone())
                    offsets[j] += len(valid) * 17 + int(len(valid) < budget)
                del generated
            for j, (file, info, reference) in enumerate(items):
                segments = []
                for codes in data[j]:
                    y, sr = model._decode_audio_token_ids_to_waveform(
                        audio_tokenizer=acoustic,
                        audio_token_ids=codes,
                        target_sample_rate=48000,
                        effective_nq=16,
                        resolved_device=device,
                    )
                    if sr != 48000:
                        raise ValueError("Unexpected sample rate")
                    segments.append(y)
                y = (
                    segments[0]
                    if len(segments) == 1
                    else model._concat_voice_clone_waveform_chunks(
                        waveform_chunks=segments, text_chunks=info["segments"], sample_rate=48000
                    )
                )
                wav = file.with_suffix(".wav")
                duration = store_pcm(wav, {"waveform": y, "sample_rate": 48000})
                ids = torch.cat(data[j], dim=0).cpu().numpy()
                np.savez_compressed(
                    file.with_suffix(".npz"),
                    reference=prompt(reference).cpu().numpy(),
                    codes=ids,
                    inputs=info["inputs"],
                )
                write(
                    file,
                    dict(
                        **info,
                        ordinal=start + j,
                        rate=48000,
                        frames=len(ids),
                        audio_s=duration,
                        sha256=digest(wav),
                    ),
                )
            print(
                "BATCH",
                start + len(items),
                len(todo),
                round(time.perf_counter() - begin, 2),
                [list(map(len, g)) for g in data],
                flush=True,
            )
            torch.mps.empty_cache()
