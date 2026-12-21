"""Compare upstream MPS whole utterances to streaming MLX on a predefined subset.

The two random number generators differ. These are paired engineering
controls, not a way to isolate one precision change.
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np

from .breeze_reference import COMMIT, MODEL
from .evidence import crossed, index
from .generate import digest, write
from .report import read, Store


def select(rows, roles, sentences, seeds):
    wanted = set(product(roles, sentences, seeds, [0]))
    group = [r for r in rows if r["ix"] in sentences]
    if not wanted or set(index(group)) != wanted:
        raise ValueError("Missing, duplicate or failed MPS comparison cases")
    return group


def code_differences(original, observed):
    if (
        observed.ndim != 2
        or observed.shape[-1] != 16
        or not len(observed)
        or original.shape != (1, *observed.shape)
        or any(a.dtype.kind not in "iu" or a.min() < 0 or a.max() >= 2048 for a in (original, observed))
    ):
        raise ValueError("Expected two aligned 16-book reference histories")
    return np.count_nonzero(original[0] != observed, axis=0).tolist()


def prefix(a, b):
    if any(
        x.ndim != 2
        or x.shape[-1] != 16
        or not x.size
        or x.dtype.kind not in "iu"
        or x.min() < 0
        or x.max() >= 2048
        for x in (a, b)
    ):
        raise ValueError("Malformed generated codebooks")
    n = min(len(a), len(b))
    diff = np.flatnonzero(a[:n] != b[:n])
    return (int(diff[0]), False) if diff.size else (16 * n, len(a) == len(b))


def compare(cache, source, candidate, sentences=(3, 7, 16, 23)):
    from streamvox.assets.safetensors_io import load_safetensors
    from tools.apple_checkpoints.export import source_for
    from .language import paired_languages, force_reader

    labels = source, candidate
    base, test = [read(d / "settings.json") for d in labels]
    if (
        base["sdk"] != "Breeze upstream " + COMMIT
        or base["source"] != source_for(MODEL)["upstream"]
        or len(base["references"]) != 6
        or any(base[k] != test[k] for k in ("references", "options", "corpus"))
    ):
        raise ValueError("Mismatched conditions or upstream revision")
    store = Store(cache)
    groups, readers = [], []
    paths = cache / "reports"
    for folder, setup in zip(labels, (base, test), strict=True):
        report = read(paths / (folder.name + "-report.json"))
        if report["model"] != MODEL or any(
            report["config"][k] != setup[k] for k in ("model_manifest", "references", "options", "corpus")
        ):
            raise ValueError("Unrelated report metadata")
        rows = select(read(paths / (folder.name + "-records.json")), base["references"], sentences, (17, 2026))
        for row in rows:
            if digest(folder / (row["case"] + ".wav")) != row["sha256"]:
                raise ValueError("Changed audio")
            store.open(row["sha256"])
        store.group_metrics(rows)
        groups.append(rows)
        reader = read(cache / "alternative" / (folder.name + "-records.json"))
        readers.append(dict(reader, rows={r["case"]: reader["rows"][r["case"]] for r in rows}))
    panel = crossed(*groups)
    if not all(
        panel[field]["delta"]["n"] == len(groups[0]) for field in ("speaker", "utmos", "cer", "role_similarity")
    ):
        raise ValueError("Missing quality measurements")
    refs, counts = {}, np.zeros(16, dtype=int)
    for row in groups[0]:
        role = row["role"]
        with np.load(source / (row["case"] + ".npz"), allow_pickle=False) as values:
            original = values["reference"]
            if role in refs:
                if not np.array_equal(original, refs[role]):
                    raise ValueError("Upstream audio conditioning depends on target text or seed")
                continue
            refs[role] = original
            path = candidate / "voices" / MODEL / role / "prompt/features.safetensors"
            counts += code_differences(original, load_safetensors(path)[0]["audio_codes"])
    panel.update(
        framework="Breeze upstream MPS, text segments encoded independently, vs StreamVox MLX",
        rng="Same seed labels with independent PyTorch and PCG64 samplers",
        streaming=[False, True],
        commit=COMMIT,
        torch=base["torch"],
        manifests=[m["model_manifest"] for m in (base, test)],
        corpus=base["corpus"],
        reference_codes=dict(n=sum(v.size for v in refs.values()), different=counts.tolist()),
        words=paired_languages(*groups, *readers, base["references"]),
    )
    trial = test.get("experiment", {})
    if trial.get("sampler") == "MPS multinomial Exp(1) replay":
        from .report import stats

        witness = trial["witness"]
        if witness["torch"] != base["torch"] or set(witness["seeds"]) != {"17", "2026"}:
            raise ValueError("Draw recording does not match reference")
        if any(s["changed"] or s["verified"] < 17 for s in witness["seeds"].values()):
            raise ValueError("Draw matching not verified")
        history = []
        for row in groups[0]:
            paths = [d / (row["case"] + ".npz") for d in labels]
            with np.load(paths[0], allow_pickle=False) as left, np.load(paths[1], allow_pickle=False) as right:
                history.append(prefix(left["codes"], right["codes"]))
        panel["rng"] = "PyTorch MPS Exp(1) streams at matched seed labels. Independent token choices."
        panel["draw_proof"] = witness
        panel["trajectory"] = dict(
            exact=sum(same for _, same in history),
            first_token=sum(value >= 1 for value, _ in history),
            first_frame=sum(value >= 16 for value, _ in history),
            shared_prefix=stats(value for value, _ in history),
        )
    elif trial:
        raise ValueError("Unknown random stream or model intervention")
    en = cache / "asr-en"
    if dict(read(cache / "asr" / "recognizer.json"), language="English") != read(en / "recognizer.json"):
        raise ValueError("Constrained and unconstrained ASR readers differ")
    manual = [force_reader(rows, r, en) for rows, r in zip(groups, readers, strict=True)]
    panel["english_only_reader"] = paired_languages(*groups, *manual, base["references"])
    return panel


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "reference", "candidate", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sentences", type=lambda s: [int(x) for x in s.split(",")], default=(3, 7, 16, 23))
    args = p.parse_args()
    result = compare(args.cache, args.reference, args.candidate, args.sentences)
    write(args.out, result)
    print(result["n"], result["reference_codes"], result["micro_cer"])


if __name__ == "__main__":
    main()
