"""Per-clip objective speech measurements. No combined 'quality' score or release policy."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

import numpy as np

from .generate import digest, write


def normalize(s):
    return "".join(ch for ch in unicodedata.normalize("NFKC", s).casefold() if ch.isalnum())


def edit_counts(a, b):
    """Return substitutions, deletions and insertions with deterministic tie breaking."""
    prev = [(i, 0, 0, i) for i in range(len(b) + 1)]
    for i, ca in enumerate(a, 1):
        row = [(i, 0, i, 0)]
        for j, cb in enumerate(b, 1):
            if ca == cb:
                row.append(prev[j - 1])
                continue
            v, s, d, n = prev[j - 1]
            vv, ss, dd, nn = prev[j]
            w, x, y, z = row[-1]
            row.append(min((v + 1, s + 1, d, n), (vv + 1, ss, dd + 1, nn), (w + 1, x, y, z + 1)))
        prev = row
    return prev[-1][1:]


def score_transcript(expected, actual):
    ref, hyp = map(normalize, (expected, actual))
    s, d, i = edit_counts(ref, hyp)

    # A diagnostic for excessive recurring phrases, including non-adjacent loops.
    def counts(text):
        return Counter(text[j : j + 3] for j in range(len(text) - 2))

    base = counts(ref)
    repeated = any(n > max(1, base[k]) for k, n in counts(hyp).items())
    result = dict(
        cer=(s + d + i) / max(len(ref), 1),
        substitutions=s,
        deletions=d,
        insertions=i,
        chars=len(ref),
        repeated=repeated,
        missed=not hyp,
        transcript=actual,
    )
    from streamvox.families.moss_tts_nano.phrases import spoken_zh

    spoken_ref, spoken_hyp = (normalize(spoken_zh(v)) for v in (expected, actual))
    edits = edit_counts(spoken_ref, spoken_hyp) if (spoken_ref, spoken_hyp) != (ref, hyp) else (s, d, i)
    result.update(
        spoken_cer=sum(edits) / max(1, len(spoken_ref)), spoken_edits=sum(edits), spoken_chars=len(spoken_ref)
    )
    if expected.isascii():

        def words(a):
            return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", a.lower().replace("’", "'"))

        ref_words = words(expected)
        result["wer"] = sum(edit_counts(ref_words, words(actual))) / max(1, len(ref_words))
    return result


def silence_intervals(active):
    """10 ms activity grid. Separate endpoints from pauses of at least 150 ms."""
    speech = np.flatnonzero(active)
    if not len(speech):
        return len(active) * 10, 0, []
    gaps = np.diff(speech) - 1
    return int(speech[0]) * 10, int(len(active) - 1 - speech[-1]) * 10, (10 * gaps[gaps >= 15]).tolist()


def acoustics(audio, rate):
    hop = rate // 100
    x = np.asarray(audio, dtype=np.float32)
    frames = np.pad(x, (0, -len(x) % hop)).reshape(-1, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    active = rms > max(1e-4, np.percentile(rms, 95) * 10 ** (-35 / 20))
    lead, tail, pauses = silence_intervals(active)
    windowed = frames * np.hanning(hop)
    power = np.abs(np.fft.rfft(windowed, axis=-1)) ** 2
    hi = np.fft.rfftfreq(hop, 1 / rate) >= 7000
    ratio = np.sum(power[:, hi]) / max(1e-12, power.sum())
    speech = power[active, 1:] + 1e-12
    flatness = np.exp(np.log(speech).mean(axis=1)) / speech.mean(axis=1) if len(speech) else []

    def db(v):
        return 20.0 * np.log10(max(float(v), 1e-7))

    return dict(
        lead_ms=lead,
        tail_ms=tail,
        pause_ms=pauses,
        pause_count=len(pauses),
        pause_fraction=sum(pauses) / (len(active) * 10),
        speech_fraction=float(np.mean(active)),
        rms_dbfs=db(np.sqrt(np.mean(rms**2))),
        peak_dbfs=db(np.max(np.abs(x))),
        dynamic_db=db(np.percentile(rms[active], 95)) - db(np.percentile(rms[active], 10))
        if active.any()
        else 0,
        high_band_ratio=float(ratio),
        flatness=float(np.median(flatness)) if len(flatness) else 0.0,
        step_p999=float(np.percentile(np.abs(np.diff(x)), 99.9)),
    )


def pitch(y):
    import parselmouth as pm

    snd = pm.Sound(y, sampling_frequency=16000)
    curve = snd.to_pitch_ac(time_step=0.01, pitch_floor=65, pitch_ceiling=550).selected_array["frequency"]
    hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=65).values.ravel()
    voiced = curve[curve > 0]
    result = {
        "voiced_fraction": float(len(voiced) / max(1, len(curve))),
        "hnr_db": float(np.median(hnr[hnr > -100])) if np.any(hnr > -100) else None,
    }
    if len(voiced):
        lo, mid, hi = np.percentile(voiced, [5, 50, 95])
        jumps = np.abs(np.diff(np.log2(np.maximum(curve, 1))))[(curve[:-1] > 0) & (curve[1:] > 0)] * 12
        result.update(
            f0_median=float(mid),
            f0_p05=float(lo),
            f0_p95=float(hi),
            range_st=float(12 * np.log2(hi / lo)),
            jumps_st_p95=float(np.percentile(jumps, 95)) if len(jumps) else None,
        )
    return result, np.round(curve, 2).astype(np.float32)


def audio16(path):
    import soundfile as sf
    import soxr

    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if not np.isfinite(x).all() or not x.size:
        raise ValueError(f"Invalid clip: {path}")
    return x, sr, soxr.resample(x, sr, 16000, quality="HQ") if sr != 16000 else x


def extractor(path):
    import sherpa_onnx

    cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(path.resolve()), num_threads=2, provider="cpu")
    if not cfg.validate():
        raise ValueError(path)
    model = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)

    def embed(samples):
        stream = model.create_stream()
        stream.accept_waveform(sample_rate=16000, waveform=samples)
        stream.input_finished()
        v = np.array(model.compute(stream), np.float32)
        if not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8:
            raise ValueError("Missing speaker signature")
        return v / np.linalg.norm(v)

    return embed


def feature(path, embed):
    audio, rate, samples = audio16(path)
    fields = acoustics(audio, rate)
    stats, contour = pitch(samples)
    fields.update(stats)
    voice = embed(samples)
    # Analyse full 4 s speech windows, with a final right-aligned window.
    if len(samples) >= 8 * 16000:
        size = 4 * 16000
        starts = sorted(set(range(0, len(samples) - size + 1, size)) | {len(samples) - size})
        parts = [embed(samples[j : j + size]) for j in starts if np.max(np.abs(samples[j : j + size])) > 0.002]
    else:
        parts = []
    return fields, dict(voice=voice, pitch=contour, parts=np.asarray(parts))


def features(args):
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    stamp = root / "method.json"
    method = dict(version=1, model_sha256=digest(args.speaker_model), extractor="CAM++", pitch="Praat AC")
    if stamp.exists() and json.loads(stamp.read_bytes()) != method:
        raise ValueError("Choose a fresh output directory for a different metric or model.")
    write(stamp, method)
    embed = extractor(args.speaker_model)
    todo = {Path(v["reference"]): v["sha256"] for v in json.loads(args.voices.read_bytes())}
    for folder in args.folders:
        for wav in sorted(folder.glob("*.wav")):
            if wav.with_suffix(".json").exists():
                row = json.loads(wav.with_suffix(".json").read_bytes())
                if "error" not in row:
                    todo[wav] = row["sha256"]
    for ix, (path, fingerprint) in enumerate(todo.items()):
        target = root / (fingerprint + ".json")
        if target.exists() and target.with_suffix(".npz").exists():
            continue
        if digest(path) != fingerprint:
            raise ValueError(f"Edited recording: {path}")
        fields, arrays = feature(path, embed)
        np.savez(target.with_suffix(".npz"), **arrays)
        write(target, dict(sha256=fingerprint, **fields))
        if ix < 7 or (ix + 1) % 25 == 0:
            print(ix + 1, len(todo), path.stem, fields.get("f0_median"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "voices", "speaker-model"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("folders", nargs="+", type=Path)
    features(p.parse_args())


if __name__ == "__main__":
    main()
