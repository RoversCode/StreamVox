"""Build a separate, self-contained MLX bundle from the pinned Apple BF16 release."""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import tempfile

from ..assets.apple import catalog, validate_runtime
from ..assets.apple_install import _private_copy
from ..assets.model_bundle import load_local_manifest, validate_local_bundle
from ..assets.verified_files import cached_sha256, checked_sha256, file_digests
from ..backends.apple.checkpoint import load_component, save_component
from ..backends.apple.inference_thread import InferenceThread
from . import FAMILY, MODE, VARIANT

_STAGES = ("breeze_backbone", "breeze_depth")
_BASE_SHA = "d92f479dcc18de20af334fa6c31738dadf8a45584f3255a694c19c59fe1f1287"


def _check_source(root: Path):
    pin = catalog()[FAMILY]
    manifest = root / "manifest.json"
    if pin["manifest_sha256"] != _BASE_SHA or manifest.is_symlink() or checked_sha256(manifest) != _BASE_SHA:
        raise ValueError("需要原始 Breeze TTS 2 Apple BF16 版本，不能从其他量化版再次转换")
    paths = []
    for entry in pin["files"]:
        path = root / entry["path"]
        if path.resolve() != path or not path.is_file() or path.stat().st_size != entry["size_bytes"]:
            raise ValueError(f"原始 Apple 文件不完整或存在链接 {path.name}")
        paths.append(path)
    if file_digests(paths) != [entry["sha256"] for entry in pin["files"]]:
        raise ValueError("原始 Apple 文件校验不符")
    return pin


def _plan(component, i):
    """Order is QKV, attention output, gate/up, down. Each entry gives bits and group size."""
    if component == "breeze_backbone":
        return ((8, 32), (8, 32), (6, 32), (6, 32))
    # The middle MLPs are more sensitive to compression than the outside ones.
    group = 32 if 5 <= i <= 8 else 64
    return ((8, 32), (8, 32), (6 if i == 6 else 4, group), (4, group))


def _network(ckpt: Path, dest: Path, name: str, stats):
    import mlx.core as mx
    from .quantize import pack, restore

    state = load_component(
        ckpt / (name + ".mlx.json"), name, {"layers", "norm", "embedding", "output", "rotary_freqs"}
    )
    layers = state.pop("layers")
    gc.collect()
    presets = [_plan(name, i) for i in range(len(layers))]
    precision = dict(
        compute=str(mx.float16),
        order=["qkv", "out", "gate_up", "down"],
        projections=[[bits for bits, _ in row] for row in presets],
        group_sizes=[[group for _, group in row] for row in presets],
    )

    def cast(t):
        return t.astype(mx.float16) if t is not None else None

    def generate():
        for i, (layer, config, power) in enumerate(zip(layers, presets, stats, strict=True)):
            output = list(layer)
            for slot in (0, 2, 3, 5):
                output[slot] = cast(layer[slot])
            for slot, (bits, group), energy in zip((1, 4, 6, 7), config, power, strict=True):
                matrix = cast(restore(layer[slot]))
                output[slot] = pack(matrix, energy, bits=bits, group_size=group)
                mx.eval(output[slot])
            mx.eval(output)
            layers[i] = None
            yield tuple(output)

    for key in ("norm", "output", "embedding"):
        state[key] = cast(state[key])
    state["layers"] = generate()
    save_component(dest / (name + ".mlx.json"), name, state, provenance=precision, verify=_equal)
    return precision


def _equal(before, after):
    """Safetensors serialization of the packed representation must be exact."""
    import mlx.core as mx

    return before.keys() == after.keys() and all(
        x.shape == after[k].shape
        and x.dtype == after[k].dtype
        and mx.array_equal(x.view(mx.uint8), after[k].view(mx.uint8)).item()
        for k, x in before.items()
    )


def decoder_state(data):
    import mlx.core as mx

    return dict(
        books=data["books"],
        project=data["project"],
        w={name: value.astype(mx.float16) for name, value in data["w"].items()},
        mats=[x.astype(mx.float16) for x in data["mats"]],
        snakes=[(a.astype(mx.float16), b.astype(mx.float16)) for a, b in data["snakes"]],
    )


def _export(ckpt, dest, worker):
    import mlx.core as mx
    from .calibration import measure

    stats = measure(ckpt, worker)
    gc.collect()
    precision = dict(tables="BF16", text="BF16/FP32", encoder="Mimi MLX FP32", decoder="FP16/FP32")
    for name in _STAGES:
        precision[name] = _network(ckpt, dest, name, stats[name])
        gc.collect()

    decoder = "breeze_decoder.mlx.json"
    src = load_component(ckpt / decoder, "breeze_decoder", {"books", "project", "mats", "snakes", "w"})
    state = decoder_state(src)
    mx.eval(state)
    provenance = json.loads((ckpt / decoder).read_bytes())["provenance"]
    provenance["precision"] = "FP16 with FP32 codebook reduction"
    save_component(dest / decoder, "breeze_decoder", state, provenance=provenance, verify=_equal)
    return precision


def _write(source, stage, pin):
    manifest = load_local_manifest(source)
    validate_runtime(manifest["apple"])
    ckpt = stage / "ckpt"
    ckpt.mkdir()
    for entry in pin["files"]:
        rel = entry["path"]
        if rel.startswith(("ckpt/breeze_backbone", "ckpt/breeze_depth", "ckpt/breeze_decoder")):
            continue
        target = stage / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        _private_copy(source / rel, target)
        if checked_sha256(target) != entry["sha256"]:
            raise ValueError(f"复制后文件校验不符 {rel}")
    with (stage / "NOTICE").open("a", encoding="utf-8") as f:
        f.write(
            "\nLocal modification of the above Apple bundle, Breeze realtime v1.\n"
            "The generation projections now use mixed affine quantization. "
            "The streaming decoder uses FP16 with FP32 codebook reduction. "
            "All 16 codebooks, the BF16 text model and FP32 reference encoder are retained.\n"
            "Derived from Breeze TTS 2 by BreezeBlue and licensed for research and non-commercial use only.\n"
        )
    worker = InferenceThread("breeze-convert")
    try:
        precision = worker.call(_export, source / "ckpt", ckpt, worker)
    finally:
        worker.close()

    manifest["apple"].update(
        mode=MODE,
        variant=VARIANT,
        base_manifest_sha256=_BASE_SHA,
        precision=precision,
        calibration="synthetic-bilingual-v1",
        min_sdk="3.1.2",
    )
    manifest["sources"] = ["local"]
    manifest["assets"] = [
        dict(path="ckpt/" + path.name, sha256=cached_sha256(path), size=path.stat().st_size)
        for path in sorted(ckpt.iterdir())
    ]
    (stage / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    validate_local_bundle(stage, FAMILY)


def convert(source: Path, target: Path) -> Path:
    source = source.expanduser().resolve(strict=True)
    target = target.expanduser()
    if target.is_symlink() or target.exists():
        raise FileExistsError(f"输出目录已存在，保留原目录 {target}")
    target = target.resolve()
    if target.is_relative_to(source) or target.name == FAMILY:
        raise ValueError("请在原始模型以外选择单独的实时版目录")
    pin = _check_source(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".breeze-rt-", dir=target.parent))
    try:
        _write(source, stage, pin)
        if target.is_symlink() or target.exists():
            raise FileExistsError(target)
        stage.rename(target)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return target
