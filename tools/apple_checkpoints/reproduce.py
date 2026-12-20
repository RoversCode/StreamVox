"""Rebuild an exact Apple weight manifest from pinned local sources. Never invoked during SDK startup."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from streamvox.assets.model_bundle import normalize_safe_relative_path, validate_local_bundle
from .export import source_for


def recipe(model):
    entries = json.loads(Path(__file__).with_name("recipes.json").read_bytes())
    if model not in entries:
        raise ValueError("No build recipe for this model")
    return entries[model]


def require(directory, digests):
    for name, expected in digests.items():
        if directory is None:
            raise ValueError(f"Missing input directory for {name}")
        path = directory / normalize_safe_relative_path(name)
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or unsafe input {name}")
        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != expected:
            raise ValueError(f"Input digest mismatch for {name}, got {sha}")


def reproduce(args):
    r = recipe(args.model)
    target = args.output.resolve()
    source = args.bundle.resolve(strict=True)
    if (
        target.exists()
        or args.output.is_symlink()
        or any(
            target.is_relative_to(p.resolve())
            for p in (args.bundle, args.upstream, args.audio_tokenizer, args.conversion)
            if p is not None
        )
    ):
        raise ValueError("Select a new, separate output directory")
    specs = source_for(args.model)
    if args.upstream is None and (args.model != "voxcpm2-gguf" or r["mode"].endswith("-reference")):
        raise ValueError("Pass --upstream for the original model")
    if "audio_tokenizer" in specs and args.audio_tokenizer is None:
        raise ValueError("Pass --audio-tokenizer for the original MOSS codec")
    require(args.upstream, r.get("license", {}))
    require(args.conversion, r.get("calibration", {}))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".streamvox-export-") as stage:
        prepared = Path(stage) / args.model
        cmd = [
            sys.executable,
            "-m",
            "tools.apple_checkpoints.export",
            "--bundle",
            str(source),
            "--output",
            str(prepared),
            "--mode",
            r["mode"],
        ]
        if r.get("speaker"):
            cmd.append("--speaker")
        if r.get("fp32_dac"):
            cmd.append("--fp32-dac")
        if r.get("mimi"):
            cmd.append("--mimi")
        if args.upstream:
            cmd.extend(["--upstream", str(args.upstream)])
        if args.audio_tokenizer:
            cmd.extend(["--audio-tokenizer", str(args.audio_tokenizer)])
        if "calibration" in r:
            cmd.extend(
                [
                    "--plan",
                    str(args.conversion / "plan.json"),
                    "--calibration",
                    str(args.conversion / "moments.npz"),
                ]
            )
        subprocess.run(cmd, check=True)
        require(prepared, {"manifest.json": r["expected_manifest_sha256"]})
        validate_local_bundle(prepared, args.model, verify_model_sha256=True)
        if target.exists():
            raise FileExistsError(target)
        prepared.rename(target)
    print(args.model, r["expected_manifest_sha256"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument(
        "--bundle", type=Path, required=True, help="Universal bundle, or original ASR ckpt directory"
    )
    p.add_argument("--upstream", type=Path)
    p.add_argument("--audio-tokenizer", type=Path)
    p.add_argument("--conversion", type=Path, help="Pinned developer-only conversion/ folder")
    p.add_argument("--output", type=Path, required=True)
    reproduce(p.parse_args())


if __name__ == "__main__":
    main()
