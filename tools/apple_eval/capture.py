"""Capture real private reference and generation activations for offline replay; never publish the traces."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
from pathlib import Path

import numpy as np

from .generate import digest, write


class Traces:
    def __init__(self, rt, s2):
        self.s2 = s2
        self.slow = rt.slow_stage if s2 else rt._backbone_stage
        self.fast = rt.fast_stage if s2 else rt._depth_stage
        self.clear()
        if s2:
            self._slow, self._fast = self.slow._decode, self.fast._generate_codes
            self.slow._decode, self.fast._generate_codes = self._in_slow, self._in_fast
        else:
            self._slow, self._fast = self.slow._advance, self.fast.frame
            self.slow._advance, self.fast.frame = self._in_backbone, self._in_depth

    def close(self):
        if self.s2:
            self.slow._decode, self.fast._generate_codes = self._slow, self._fast
        else:
            self.slow._advance, self.fast.frame = self._slow, self._fast

    def clear(self):
        self.x = []
        self.positions = []
        self.condition = []
        self.codes = []
        self.slow.worker.call(self.slow.invalidate_all)

    def _append(self, position, x):
        if position != len(self.x):
            raise RuntimeError(f"discontinuous trace {len(self.x)} -> {position}")
        self.x.extend(np.array(x, dtype=np.float32, copy=True))

    def _in_slow(self, emb, start, **kwargs):
        self._append(start, emb)
        return self._slow(emb, start, **kwargs)

    def _in_fast(self, semantic_token, hidden_state, *args):
        self.positions.append(len(self.x) - 1)
        self.condition.append(np.array(hidden_state, copy=True).ravel())
        output = self._fast(semantic_token, hidden_state, *args)
        self.codes.append(output.copy())
        return output

    def _in_backbone(self, seq, position, data):
        if seq == 0:
            self._append(position, data[0])
        return self._slow(seq, position, data)

    def _in_depth(self, hidden, first, sampler, parameters):
        self.positions.append(len(self.x) - 1)
        if self.fast.conditioner is not None:
            import mlx.core as mx
            from streamvox.backends.apple.precise import product

            value = np.asarray(product(mx.array(hidden), self.fast.conditioner))
        else:
            value = hidden
        self.condition.append(value[0].copy())
        output = self._fast(hidden, first, sampler, parameters)
        self.codes.append(output.copy())
        return output

    def save(self, file, n):
        count = min(len(self.codes), n)
        if count < 1:
            raise ValueError("No codec frames")
        positions = np.array(self.positions[:count], dtype=np.int32)
        if (np.diff(positions) != 1).any():
            raise ValueError("Trace crossed a segment boundary")
        inputs = np.stack(self.x[: positions[-1] + 1])
        codes = np.stack(self.codes[:count]).astype(np.int32)
        condition = np.stack(self.condition[:count]).astype(np.float32)
        if not np.isfinite(inputs).all() or not np.isfinite(condition).all():
            raise ValueError("Nonfinite capture")
        np.savez(file, inputs=inputs, positions=positions, codes=codes, condition=condition)
        return inputs.shape, condition.shape, codes.shape


def capture(args):
    from streamvox import TTSEngine

    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    corpus = Path(__file__).with_name("corpus.tsv")
    texts = [line.split("\t", 1)[1] for line in corpus.read_text(encoding="utf-8").splitlines()]
    voices = json.loads(args.voices.read_bytes())
    selected = [voices[int(i)] for i in args.speakers.split(",")]
    meta = dict(
        manifest=digest(args.model / "manifest.json"),
        seed=args.seed,
        corpus=digest(corpus),
        count=args.frames,
        references={v["id"]: [v["sha256"], v["prompt"]] for v in selected},
    )
    stamp = out / "fingerprint.json"
    if stamp.exists() and json.loads(stamp.read_bytes()) != meta:
        raise ValueError("Trace setup changed")
    write(stamp, meta)
    with TTSEngine(
        model=args.model, device="gpu", llama_backend="metal", voice_store_dir=out / "voices"
    ) as engine:
        recorder = Traces(engine.runtime, engine.model.startswith("s2-"))
        with closing(recorder):
            for v in selected:
                role = v["id"]
                if digest(v["reference"]) != v["sha256"]:
                    raise ValueError("Invalid reference")
                if role not in engine.list_voices():
                    recorder.clear()
                    engine.create_voice(role, audio_path=v["reference"], prompt_text=v["prompt"], persist=True)
                for ix in map(int, args.sentences.split(",")):
                    file = out / f"{role}-{ix:03d}.npz"
                    if file.exists():
                        continue
                    recorder.clear()
                    with closing(engine.stream(texts[ix], voice=role, seed=args.seed)) as stream:
                        for _ in stream:
                            if len(recorder.codes) >= args.frames:
                                break
                    print(file.stem, recorder.save(file, args.frames), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "output", "voices"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--speakers", default="0,1,2,3,4,5,6,7")
    p.add_argument("--sentences", default="2,3,4,7")
    p.add_argument("--seed", type=int, default=7717)
    p.add_argument("--frames", type=int, default=24)
    capture(p.parse_args())


if __name__ == "__main__":
    main()
