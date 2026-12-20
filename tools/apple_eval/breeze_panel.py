"""Create six fictional research references for Breeze, using only Breeze voice design.

No reference audio or voice names are provided to the synthesizer. Keep the
generated material local to this Breeze experiment. Record settings and WAV
digests. Reuse those exact files for both precision conditions.
"""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path
import wave

import numpy as np

from .generate import digest, write


PROFILES = [
    ("female", "一位年轻女性，清楚明亮，说话自然轻快。", "晚风从窗户吹进来，桌上的书页轻轻翻了两下。"),
    ("male", "成年男性，音色温暖，略微沙哑，语速适中。", "我在窗边站了一会儿，隔着街道看见了那盏小灯。"),
    (
        "female",
        "一位成熟女性，音色沉静柔和，像在和朋友聊天。",
        "我们可以等雨停了再去街角，那里有一家很小的花店。",
    ),
    (
        "male",
        "A calm adult male speaker with a clear low voice and conversational pacing.",
        "The old bicycle stood by the door while we waited for the rain to stop.",
    ),
    (
        "female",
        "An adult female voice with a lively tone and crisp diction, speaking naturally.",
        "The light filled the kitchen as I set a cup of tea beside the open book.",
    ),
    (
        "male",
        "A younger adult male with a bright, relaxed voice and gentle intonation.",
        "We took the quiet path home and watched the birds fly over the lake.",
    ),
]


def main():
    from streamvox import TTSEngine

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    known = json.loads((args.model / "manifest.json").read_bytes())
    if known["model"] != "breeze-tts-2-gguf" or known["apple"]["mode"] != "bf16":
        raise ValueError("Use the original Breeze BF16 reference")
    manifest = digest(args.model / "manifest.json")
    voices = []
    for file in ("voices.json", "generation.json"):
        if (root / file).exists():
            raise FileExistsError("Retain the previous prompts and select a new output directory")
    with TTSEngine(model=args.model, device="gpu", voice_store_dir=root / "empty") as engine:
        if "backbone" not in engine.actual_backends["mlx"]:
            raise RuntimeError("Expected MLX")
        for i, (gender, instruction, prompt) in enumerate(PROFILES):
            code = f"design{i + 1}"
            path = root / (code + ".wav")
            with closing(engine.stream(prompt, instruction=instruction, cfg_scale=4.0, seed=843 + i)) as chunks:
                signal = np.concatenate(list(chunks))
            if signal.ndim != 1 or not np.isfinite(signal).all() or np.max(np.abs(signal)) < 1e-3:
                raise ValueError("Invalid reference")
            with wave.open(str(path), "wb") as f:
                f.setparams((1, 2, engine.sample_rate, 0, "NONE", ""))
                f.writeframes(np.rint(np.clip(signal * 32768, -32768, 32767)).astype("<i2").tobytes())
            voices.append(
                dict(
                    id=code,
                    gender=gender,
                    reference=str(path),
                    prompt=prompt,
                    sha256=digest(path),
                    source="Synthetic Breeze voice design",
                    sample_rate=engine.sample_rate,
                    duration_s=len(signal) / engine.sample_rate,
                )
            )
            print(code, voices[-1]["duration_s"], voices[-1]["sha256"], flush=True)
    write(root / "generation.json", dict(manifest=manifest, profiles=PROFILES, first_seed=843, cfg_scale=4.0))
    write(root / "voices.json", voices)


if __name__ == "__main__":
    main()
