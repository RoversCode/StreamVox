"""Build reproducible speech cohorts. No voices or speech recordings are shipped with the SDK."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile
import wave

from .generate import digest, write

AISHELL_REV = "e1af0fa23933585f1844b3c07b71006f86589bab"
CONTENT = {
    "test": "26187c611df08e7274afb1b0019c0688f1b15a80c17b9e85bf83d8dc3b1f937e",
    "train": "b0a901f663be12036cdc22de1ff3db26e02283c8ecba82399c179fd17b2c0bc1",
}
TEST_CLEAN = "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23"


def aishell_list(path=Path(__file__).with_name("aishell-3.tsv"), *, brief=False):
    cohorts = {"short"} if brief else {"calibration", "clone", "balanced", "test"}
    with path.open("r", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    hashes, names = set(), set()
    for r in rows:
        if not (
            r["split"] in CONTENT
            and r["gender"] in {"male", "female"}
            and r["cohort"] in cohorts
            and re.fullmatch(r"SSB\d{8}", r["clip"])
            and re.fullmatch(r"[a-f0-9]{64}", r["sha256"])
            and r["sha256"] not in hashes
            and r["clip"] not in names
            and (r["test_index"] == "" or (r["test_index"] or "").isdigit())
        ):
            raise ValueError("Invalid or duplicate AISHELL-3 clip")
        names.add(r["clip"])
        hashes.add(r["sha256"])
    calibration = {r["clip"][:7] for r in rows if r["cohort"] == "calibration"}
    if any(r["cohort"] in {"clone", "balanced"} and r["clip"][:7] in calibration for r in rows):
        raise ValueError("TTS calibration speaker in held-out set")
    return rows


def short_aishell_list():
    """Complete one to three character recordings, never cropped prefixes."""
    rows = aishell_list(Path(__file__).with_name("aishell-short.tsv"), brief=True)
    seen = {r["sha256"] for r in aishell_list()}
    if any(r["split"] != "test" or r["sha256"] in seen or r["test_index"] for r in rows):
        raise ValueError("Expected an independent short-speech set")
    return rows


def select_english(transcripts):
    groups = defaultdict(list)
    for key in transcripts:
        if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]+", key):
            raise ValueError("Invalid LibriSpeech clip")
        groups[key.split("-")[0]].append(key)

    def rank(key):
        return hashlib.sha256(("svx3.1:" + key).encode("ascii")).digest()

    return [k for sp in sorted(groups) for k in sorted(groups[sp], key=rank)[:6]]


def save_clip(root, i, sp, sex, text, source, payload):
    root.mkdir(exist_ok=True, parents=True)
    dst = root / f"{sp}-{i:03d}-0-000.wav"
    if dst.exists() and dst.read_bytes() != payload:
        raise ValueError(f"Choose an empty output directory for {dst.name}")
    if not dst.exists():
        dst.write_bytes(payload)
    with wave.open(str(dst)) as wav:
        seconds = wav.getnframes() / wav.getframerate()
    write(
        dst.with_suffix(".json"),
        dict(sha256=digest(dst), audio_s=seconds, text=text, ix=i, role=sp, gender=sex, source=source),
    )


def english(archive, out):
    import soundfile as sf

    if digest(archive) != TEST_CLEAN:
        raise ValueError("Wrong OpenSLR 12 test-clean.tar.gz")
    people, texts, paths = {}, {}, {}
    with tarfile.open(archive, "r|gz") as tar:
        for file in tar:
            if file.name == "LibriSpeech/SPEAKERS.TXT":
                for line in tar.extractfile(file).read().decode("utf-8").splitlines():
                    if "test-clean" in line and "|" in line:
                        sp, sex, *_ = map(str.strip, line.split("|"))
                        people[sp] = {"M": "male", "F": "female"}[sex]
            if file.name.endswith(".trans.txt"):
                for line in tar.extractfile(file).read().decode("utf-8").splitlines():
                    key, text = line.split(" ", 1)
                    texts[key] = text
            if file.name.endswith(".flac"):
                paths[Path(file.name).stem] = file.name
    chosen = {key: i for i, key in enumerate(select_english(texts))}
    if len(chosen) != 240 or len(people) != 40:
        raise ValueError("Incomplete test-clean archive")
    with tarfile.open(archive, "r|gz") as tar:
        for file in tar:
            key = Path(file.name).stem
            if key not in chosen or paths[key] != file.name:
                continue
            sp = key.split("-")[0]
            audio, rate = sf.read(io.BytesIO(tar.extractfile(file).read()), dtype="int16")
            if audio.ndim != 1 or rate != 16000:
                raise ValueError(f"Unexpected audio format {key}")
            data = io.BytesIO()
            with wave.open(data, "wb") as wav:
                wav.setparams((1, 2, rate, 0, "NONE", ""))
                wav.writeframes(audio.astype("<i2").tobytes())
            save_clip(
                out / "asr-librispeech",
                chosen.pop(key),
                "L" + sp,
                people[sp],
                texts[key],
                file.name,
                data.getvalue(),
            )
    if chosen:
        raise ValueError("Missing audio in test-clean")


def aishell(root, out, download, extra, *, brief=False):
    def require(file, sha):
        target = root / file
        if not target.exists() and download:
            from urllib.request import urlopen

            url = f"https://huggingface.co/datasets/shenyunhang/AISHELL-3/resolve/{AISHELL_REV}/{file}"
            with urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"Unexpected file content {file}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as staged:
                staged.write(data)
        if digest(target) != sha:
            raise ValueError(f"Unverified AISHELL-3 file {target}")
        return target

    rows = short_aishell_list() if brief else aishell_list()
    subjects, calibration = [], []
    transcripts = {}
    for split, sha in CONTENT.items():
        if brief and split != "test":
            continue
        with require(split + "/content.txt", sha).open("r", encoding="utf-8") as stream:
            for line in stream:
                fields = line.split()
                if fields:
                    transcripts[split, fields[0]] = "".join(fields[1::2])
    i = 0
    for r in rows:
        clip, split = r["clip"], r["split"]
        sp, sex = clip[:7], r["gender"]
        name = f"{split}/wav/{sp}/{clip}.wav"
        file = require(name, r["sha256"])
        text = transcripts[split, clip + ".wav"]
        if brief:
            if not 0 < len(text) <= 3:
                raise ValueError("Unexpected short transcript")
            save_clip(out / "asr-short-zh", i, sp, sex, text, "aishell/" + name, file.read_bytes())
            i += 1
            continue
        if r["cohort"] in {"clone", "calibration"}:
            with wave.open(str(file)) as w:
                entry = dict(
                    id=sp,
                    reference=str(file.resolve()),
                    sha256=r["sha256"],
                    prompt=text + "。",
                    source=f"AISHELL-3 {split} {file.name}",
                    sample_rate=w.getframerate(),
                    gender=sex,
                    duration_s=w.getnframes() / w.getframerate(),
                )
            (subjects if r["cohort"] == "clone" else calibration).append(entry)
        if r["cohort"] == "balanced":
            save_clip(out / "asr-balanced", i, sp, sex, text, "aishell/" + name, file.read_bytes())
            i += 1
        if r["test_index"]:
            save_clip(
                out / "asr-aishell", int(r["test_index"]), sp, sex, text, "aishell/" + name, file.read_bytes()
            )
    if brief:
        return
    if extra:
        subjects = json.loads(extra.read_bytes()) + subjects
    write(out / "voices.json", subjects)
    write(out / "probe-voices.json", subjects + calibration)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--aishell", type=Path)
    p.add_argument(
        "--brief", action="store_true", help="Prepare only the complete AISHELL short-utterance control"
    )
    p.add_argument("--download", action="store_true", help="Fetch missing AISHELL-3 clips and transcripts")
    p.add_argument("--extra", type=Path, help="Optional client-supplied reference list with rights to use")
    p.add_argument("--test-clean", type=Path)
    args = p.parse_args()
    if not (args.aishell or args.test_clean):
        p.error("Pass --aishell or --test-clean")
    if args.brief and (not args.aishell or args.extra or args.test_clean):
        p.error("Use --brief with --aishell only")
    if args.test_clean:
        english(args.test_clean, args.out)
    if args.aishell:
        aishell(args.aishell, args.out, args.download, args.extra, brief=args.brief)


if __name__ == "__main__":
    main()
