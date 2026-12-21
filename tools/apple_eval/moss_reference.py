"""End-to-end upstream MOSS-TTS-Nano controls on Metal via PyTorch MPS.

Use the model and Python files from the pinned OpenMOSS-Team snapshot and
the audio tokenizer consumed by moss_codec. This offline reference calls the
upstream inference method, including its tokenizer, splitting, sampling,
and full FP32 waveform decoding. No model code is downloaded by this tool.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time
import types
import wave

import numpy as np

from .generate import digest, write
from .moss_codec import official as codec
from tools.apple_checkpoints.export import source_for, verified_weight

MODEL = "moss-tts-nano-onnx"
CODE = {
    "configuration_moss_tts_nano": "6f77da729d829e57f08872fcee10e05bb4358305cb175747650d8d05f23c1020",
    "gpt2_decoder": "cee01966c5eeeb8f84b83c7a197615b2d7fa876118992dae8a8f851688d868d7",
    "prompting": "24c1675e08071fc4b70fbc8f531c5f073234b029c55f3f6a8590891c2cb5f583",
    "tokenization_moss_tts_nano": "22872a5cf91aaefcd93b2563a7c9f01996ec4c8da8f1efd670cbe4710474a6cd",
    "modeling_moss_tts_nano": "b68ffef1173eb39625dc9321f4ca4bfb7644dff54463e08df348e045b8cb5e04",
}
TOKENIZER = "c353ee1479b536bf414c1b247f5542b6607fb8ae91320e5af1781fee200fddff"


def upstream(root):
    import torch

    package = types.ModuleType("_streamvox_moss_control")
    package.__path__ = []
    sys.modules[package.__name__] = package
    for name, sha in CODE.items():
        path = root / (name + ".py")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("Unexpected MOSS module " + name)
        module = types.ModuleType(package.__name__ + "." + name)
        module.__file__ = str(path)
        module.__package__ = package.__name__
        sys.modules[module.__name__] = module
        exec(compile(data, str(path), "exec"), module.__dict__)
    vocab = root / "tokenizer.model"
    if digest(vocab) != TOKENIZER:
        raise ValueError("Unexpected SentencePiece vocabulary")
    tokenizer = module.MossTTSNanoSentencePieceTokenizer(vocab_file=str(vocab))
    pin = source_for(MODEL)["upstream"]
    config = json.loads(verified_weight(root, pin, "config.json").read_bytes())
    # Upstream's non-CUDA reference path. Keep all layers, heads, codebooks and context.
    config.update(attn_implementation="eager", local_transformer_attn_implementation="eager")
    net = module.MossTTSNanoForCausalLM(module.MossTTSNanoConfig(**config))
    weights = torch.load(
        verified_weight(root, pin, "pytorch_model.bin"), map_location="cpu", mmap=True, weights_only=True
    )
    net.load_state_dict(weights, strict=True)
    if next(net.parameters()).dtype != torch.float32:
        raise ValueError("Expected original weights promoted to FP32")
    return net.eval(), tokenizer


def store_pcm(target, result):
    wave_data = result["waveform"].detach().float().cpu().numpy()
    rate = int(result["sample_rate"])
    if (
        rate != 48000
        or wave_data.ndim != 2
        or wave_data.shape[0] not in (1, 2)
        or not wave_data.size
        or not np.isfinite(wave_data).all()
    ):
        raise ValueError("Invalid original waveform")
    mono = wave_data.mean(0)
    with wave.open(str(target), "wb") as out:
        out.setparams((1, 2, rate, 0, "NONE", ""))
        out.writeframes(np.clip(np.rint(mono * 32768), -32768, 32767).astype("<i2").tobytes())
    return len(mono) / rate


def run(args):
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required")
    torch.set_num_threads(2)
    source = source_for(MODEL)
    voices = json.loads(args.voices.read_bytes())
    refs = {}
    for item in voices:
        key = item["id"]
        if (
            not key.replace("-", "").replace("_", "").isalnum()
            or key in refs
            or digest(item["reference"]) != item["sha256"]
        ):
            raise ValueError("Invalid input or reference changed")
        refs[key] = [item["sha256"], item["prompt"]]
    selected = [voices[i] for i in map(int, args.speakers.split(","))]
    corpus = [line.split("\t", 1) for line in args.corpus.read_text().splitlines() if line.strip()]
    indices = list(map(int, args.sentences.split(","))) if args.sentences else range(len(corpus))
    seeds = list(map(int, args.seeds.split(",")))
    greedy = not args.sample
    if greedy and len(seeds) != 1:
        raise ValueError("Greedy reference requires exactly one seed")
    config = dict(
        references=refs,
        corpus=digest(args.corpus),
        sdk="OpenMOSS upstream " + source["upstream"]["revision"],
        model_manifest=source["upstream"]["files"]["pytorch_model.bin"]["sha256"],
        source=source,
        modules=CODE,
        tokenizer=TOKENIZER,
        torch=str(torch.__version__),
        requested_precision="original BF16 loaded in FP32, upstream eager attention, MPS",
        options={"do_sample": False, "audio_repetition_penalty": 1.0, "max_length": 50, "max_new_frames": 300}
        if greedy
        else {},
    )
    if args.batch:
        if not 1 <= args.batch <= 48:
            raise ValueError("Use a batch of 1..48")
        config["experiment"] = {"upstream_batch": args.batch, "rng": "SDK PCG64" if args.sample else "greedy"}
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    path = output / "settings.json"
    if path.exists() and json.loads(path.read_bytes()) != config:
        raise ValueError("Experiment inputs changed")
    write(path, config)
    session = time.time_ns()
    model, tokenizer = upstream(args.original)
    model = model.to("mps")
    acoustic = codec(args.codec)
    params = (
        {}
        if greedy
        else dict(
            voice_clone_max_text_tokens=80,
            do_sample=True,
            max_new_frames=375,
            audio_temperature=0.8,
            text_temperature=1.0,
            audio_top_k=25,
            audio_top_p=0.95,
            audio_repetition_penalty=1.2,
        )
    )
    write(
        output / f"run-{session}.json",
        dict(
            model=MODEL,
            backends={"torch": "mps"},
            streaming=False,
            attention="eager",
            mode="upstream control batch" if args.batch else "upstream.inference",
            params=params,
        ),
    )
    cases = [(v, i, seed) for seed in seeds for v in selected for i in indices]
    if args.batch:
        from .moss_batch import run as batch

        return batch(args, cases, model, tokenizer, acoustic, params, session, corpus)
    ordinal = 0
    with torch.inference_mode(), tempfile.TemporaryDirectory() as temp:
        for v, i, seed in cases:
            if (output / "STOP").exists():
                break
            label = f"{v['id']}-{i:03d}-{seed}-000"
            file = output / (label + ".json")
            wav = file.with_suffix(".wav")
            if file.exists() and wav.exists() and digest(wav) == json.loads(file.read_bytes())["sha256"]:
                continue
            category, text = corpus[i]
            torch.manual_seed(seed)
            torch.mps.manual_seed(seed)
            begin = time.perf_counter()
            result = model.inference(
                text=text,
                mode="voice_clone",
                prompt_audio_path=v["reference"],
                output_audio_path=str(Path(temp) / "reference.wav"),
                text_tokenizer=tokenizer,
                audio_tokenizer=acoustic,
                tts_max_batch_size=1,
                codec_max_batch_size=1,
                device="mps",
                nq=16,
                **params,
            )
            duration = store_pcm(wav, result)
            elapsed = time.perf_counter() - begin
            ref = result["reference_audio_token_ids"].cpu().numpy()
            codes = result["audio_token_ids"].cpu().numpy()
            if ref.shape[-1] != 16 or codes.shape[-1] != 16 or codes.size == 0:
                raise ValueError(f"Unexpected upstream code shapes {ref.shape}, {codes.shape}")
            np.savez_compressed(output / (label + ".npz"), reference=ref, codes=codes)
            write(
                file,
                dict(
                    role=v["id"],
                    gender=v["gender"],
                    ix=i,
                    seed=seed,
                    cycle=0,
                    category=category,
                    text=text,
                    session=session,
                    ordinal=ordinal,
                    elapsed_s=elapsed,
                    rate=48000,
                    frames=codes.size // 16,
                    segments=result["voice_clone_text_chunks"],
                    rtf=elapsed / duration,
                    offline=True,
                    audio_s=duration,
                    sha256=digest(wav),
                ),
            )
            ordinal += 1
            print(
                "REFERENCE",
                ordinal,
                label,
                round(elapsed, 2),
                round(duration, 2),
                ref.shape,
                codes.shape,
                flush=True,
            )
            if args.limit and ordinal >= args.limit:
                break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "codec", "voices", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--corpus", type=Path, default=Path(__file__).with_name("corpus.tsv"))
    p.add_argument("--sentences")
    p.add_argument("--batch", type=int, help="Offline batch with matched PCG64 when sampled")
    p.add_argument("--seeds", default="42")
    p.add_argument("--speakers", default="0,1,2,3,4,5")
    p.add_argument("--limit", type=int)
    p.add_argument(
        "--sample", action="store_true", help="Use the SDK's sampling controls and the upstream PRNG"
    )
    run(p.parse_args())


if __name__ == "__main__":
    main()
