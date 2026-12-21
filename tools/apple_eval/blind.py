"""Build an offline, local-only, randomized ABX page. No microphone, uploads or server."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import secrets
import shutil
import tempfile
import wave

from .generate import digest


def read(file):
    return json.loads(file.read_bytes())


def concatenate(sources, media):
    """Join unmodified mono PCM with a 350 ms gap. No loudness or timing edits."""
    with tempfile.TemporaryDirectory(dir=media) as work:
        file = Path(work) / "dialogue.wav"
        rate = None
        with wave.open(str(file), "wb") as writer:
            for name in sources:
                with wave.open(str(media.parent / name), "rb") as src:
                    if (src.getnchannels(), src.getsampwidth(), src.getcomptype()) != (1, 2, "NONE"):
                        raise ValueError("Expected uncompressed mono PCM16")
                    if rate is None:
                        rate = src.getframerate()
                        writer.setparams((1, 2, rate, 0, "NONE", ""))
                    elif rate != src.getframerate():
                        raise ValueError("Do not combine different speech sample rates")
                    else:
                        writer.writeframesraw(bytes(2 * round(rate * 0.35)))
                    audio = src.readframes(src.getnframes())
                    if not audio or len(audio) != 2 * src.getnframes():
                        raise ValueError("Truncated recording")
                    writer.writeframesraw(audio)
        target = media / (digest(file) + ".wav")
        if not target.exists() or digest(target) != target.stem:
            file.replace(target)
        return target.relative_to(media.parent).as_posix()


def dialogues(sequences, matches, group, media, rng):
    rows = []
    for key, items in sorted(matches.items()):
        role, seed, cycle = key
        for n, indices in enumerate(sequences):
            if len(indices) < 2 or not all(type(i) is int and i in items for i in indices):
                raise ValueError("Missing or invalid dialogue component")
            parts = [items[i] for i in indices]
            swap = rng.randrange(2)
            audio = [concatenate([v["files"][i ^ v["swap"]] for v in parts], media) for i in (swap, 1 - swap)]
            rows.append(
                dict(
                    id=f"{group}-{role}-{n:03d}-{seed}-{cycle:03d}",
                    group=group,
                    role=role,
                    seed=seed,
                    category="跨句音色",
                    turns=len(parts),
                    text="  /  ".join(v["text"] for v in parts),
                    ref=parts[0]["ref"],
                    files=audio,
                    swap=swap,
                    x=rng.randrange(2),
                    flag=any(v["flag"] for v in parts),
                )
            )
    return rows


def build(root, voices, spec, out, seed, reports=None):
    rng = random.Random(seed)
    media = out / "audio"
    media.mkdir(parents=True, exist_ok=True)
    seen = {}

    def attach(file, key):
        if file not in seen:
            if digest(file) != key:
                raise ValueError(f"Edited recording: {file.name}")
            seen[file] = key
        if seen[file] != key:
            raise ValueError("Conflicting audio digests")
        target = media / (key + ".wav")
        if not target.is_file() or digest(target) != key:
            tmp = target.with_suffix(".part")
            shutil.copyfile(file, tmp)
            tmp.replace(target)
        return target.relative_to(out).as_posix()

    refs = {v["id"]: v for v in voices}
    pairs, groups = [], {}
    for group in spec:
        key = group["id"]
        if key in groups or len(group["names"]) != 2:
            raise ValueError("Need a unique comparison ID and two display names")
        left, right = root / group["left"], root / group["right"]
        a, b = (read(p / "settings.json") for p in (left, right))
        if any(a[k] != b[k] for k in ("references", "corpus")):
            raise ValueError("Both sources must use identical prompts, reference audio and corpus")
        if a["options"] != b["options"] and not group.get("strategy"):
            raise ValueError("Label strategy comparisons explicitly")
        flags = set()
        if reports:
            for folder in (left, right):
                record = reports / (folder.name + "-records.json")
                if record.is_file():
                    for r in read(record):
                        if (
                            r.get("duration_outlier")
                            or r.get("repeated")
                            or r.get("delete3")
                            or r.get("insert5")
                            or r.get("other_margin", 1) < 0
                            or r.get("speaker_floor", 1) < 0.3
                        ):
                            flags.add(r["case"])
        matched = []
        sequences = group.get("sequences")
        members = {}
        if sequences is not None and not sequences:
            raise ValueError("Specify dialogue components")
        for file in sorted(left.glob("*-*-*-*.json")):
            other = right / file.name
            if not other.exists():
                continue
            x, y = read(file), read(other)
            if "error" in x or "error" in y:
                continue
            if any(x[v] != y[v] for v in ("role", "ix", "seed", "cycle", "text")):
                raise ValueError(f"Case mismatch: {file.name}")
            if sequences and all(x["ix"] not in seq for seq in sequences):
                continue
            if x.get("direction") != y.get("direction") or x.get("category") != y.get("category"):
                raise ValueError("Different speaking instruction")
            speaker = refs[x["role"]]
            if [speaker["sha256"], speaker["prompt"]] != a["references"][x["role"]]:
                raise ValueError("Incorrect voice")
            ref = attach(Path(speaker["reference"]), speaker["sha256"])
            files = [attach(p.with_suffix(".wav"), row["sha256"]) for p, row in ((file, x), (other, y))]
            reverse = rng.randrange(2)
            if reverse:
                files.reverse()
            matched.append(
                dict(
                    id=key + "-" + file.stem,
                    group=key,
                    role=x["role"],
                    seed=x["seed"],
                    category=x["category"],
                    text=x["text"],
                    ref=ref,
                    files=files,
                    swap=reverse,
                    x=rng.randrange(2),
                    flag=file.stem in flags or x.get("priority") is True or y.get("priority") is True,
                )
            )
            if sequences:
                slot = members.setdefault((x["role"], x["seed"], x["cycle"]), {})
                if x["ix"] in slot:
                    raise ValueError("Duplicate dialogue component")
                slot[x["ix"]] = matched[-1]
        if sequences:
            matched = dialogues(sequences, members, key, media, rng)
        if not matched:
            raise ValueError(f"No matching samples for {key}")
        rng.shuffle(matched)
        pairs.extend(matched)
        groups[key] = dict(title=group["title"], names=group["names"], count=len(matched))
    data = dict(groups=groups, pairs=pairs)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    version = hashlib.sha256(blob.encode()).hexdigest()[:16]
    html = Path(__file__).with_name("blind.html").read_text(encoding="utf-8")
    bookmarks = {hashlib.sha256(r["id"].encode()).hexdigest()[:24]: i for i, r in enumerate(pairs)}
    # Listening instructions can be amended without reassigning A/B or
    # changing the saved-vote key. Substitute template markers only once.
    notes = {row["id"]: str(row.get("note", "")) for row in spec}
    values = {
        "__FINGERPRINT__": version,
        "__BOOKMARKS__": json.dumps(bookmarks),
        "__NOTES__": json.dumps(notes, ensure_ascii=False).replace("<", "\\u003c"),
        "__DATA__": blob,
    }
    page = re.sub("|".join(values), lambda match: values[match[0]], html)
    tmp = out / "index.tmp"
    tmp.write_text(page, encoding="utf-8", newline="\n")
    tmp.replace(out / "index.html")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "voices", "spec", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--reports", type=Path)
    p.add_argument("--seed", type=int, default=None)
    opts = p.parse_args()
    data = build(
        opts.root,
        read(opts.voices),
        read(opts.spec),
        opts.out,
        opts.seed if opts.seed is not None else secrets.randbits(64),
        opts.reports,
    )
    print(len(data["pairs"]), opts.out / "index.html")


if __name__ == "__main__":
    main()
