"""Build an offline, local-only, randomized ABX page. No microphone, uploads or server."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import secrets
import shutil

from .generate import digest


def read(file):
    return json.loads(file.read_bytes())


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
        for file in sorted(left.glob("*-*-*-*.json")):
            other = right / file.name
            if not other.exists():
                continue
            x, y = read(file), read(other)
            if "error" in x or "error" in y:
                continue
            if any(x[v] != y[v] for v in ("role", "ix", "seed", "cycle", "text")):
                raise ValueError(f"Case mismatch: {file.name}")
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
                    flag=file.stem in flags,
                )
            )
        if not matched:
            raise ValueError(f"No matching samples for {key}")
        rng.shuffle(matched)
        pairs.extend(matched)
        groups[key] = dict(title=group["title"], names=group["names"], count=len(matched))
    data = dict(groups=groups, pairs=pairs)
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    version = hashlib.sha256(blob.encode()).hexdigest()[:16]
    html = Path(__file__).with_name("blind.html").read_text(encoding="utf-8")
    page = html.replace("__FINGERPRINT__", version).replace("__DATA__", blob)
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
