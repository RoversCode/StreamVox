"""Paired teacher-forced tensor diagnostics. KL is reference || candidate in natural log units."""

from collections import defaultdict

import numpy as np

from .report import stats


def _paired(a, b):
    x, y = (np.asarray(z, dtype=np.float64) for z in (a, b))
    if x.shape != y.shape or x.ndim < 2 or not all(np.isfinite(z).all() for z in (x, y)):
        raise ValueError("Nonfinite or unaligned observations")
    return (v.reshape(-1, v.shape[-1]) for v in (x, y))


def differences(reference, candidate):
    a, b = _paired(reference, candidate)
    size = np.maximum(np.linalg.norm(a, axis=-1), 1e-15)
    error = a - b
    return dict(
        relative_l2=np.linalg.norm(error, axis=-1) / size,
        cosine=(a * b).sum(axis=-1) / size / np.maximum(np.linalg.norm(b, axis=-1), 1e-15),
        max_abs=np.max(np.abs(error), axis=-1),
    )


def distributions(reference, candidate):
    a, b = _paired(reference, candidate)

    def logprob(scores):
        scores = scores - scores.max(axis=-1, keepdims=True)
        return scores - np.log(np.sum(np.exp(scores), axis=-1, keepdims=True))

    x, y = logprob(a), logprob(b)
    prob = np.exp(x)
    return dict(
        kl=np.maximum(0, (prob * (x - y)).sum(axis=-1)),
        tv=0.5 * np.sum(np.abs(prob - np.exp(y)), axis=-1),
        argmax_flip=(a.argmax(axis=-1) != b.argmax(axis=-1)).astype(float),
    )


class Observations:
    def __init__(self):
        self.values = defaultdict(lambda: defaultdict(list))

    def add(self, name, values):
        for k, v in values.items():
            self.values[name][k].extend(np.array(v).reshape(-1).tolist())

    def export(self):
        return {k: {name: stats(values) for name, values in row.items()} for k, row in self.values.items()}


def choose_projections(relative_errors, threshold, bits=8, fallback=None):
    """Use dense original tensors if the calibrated projection exceeds its error budget."""
    data = np.asarray(relative_errors, dtype="d")
    if (
        data.ndim != 2
        or data.shape[1] != 4
        or not data.size
        or not np.isfinite(data).all()
        or np.any(data < 0)
        or not 0 < threshold < 1
    ):
        raise ValueError("Invalid calibration errors or threshold")
    if fallback is None:
        fallback = [0] * 4
    if (
        bits not in (4, 6, 8)
        or len(fallback) != 4
        or any(value not in (0, 6, 8) or 0 < value <= bits for value in fallback)
    ):
        raise ValueError("Can only restore a higher precision")
    return np.where(data.mean(axis=0) > np.nextafter(threshold, np.inf), fallback, bits).tolist()


def candidate_config(manifest, model, upstream, stage, count):
    """Require a pinned source and an explicit projection schedule per layer."""
    try:
        apple = manifest["apple"]
        schedule = apple["precision"][stage]["projections"]
        if (
            manifest["model"] != model
            or apple["sources"]["upstream"] != upstream
            or len(schedule) != count
            or any(not isinstance(row, list) or len(row) != 4 for row in schedule)
        ):
            raise ValueError("Candidate source or schedule mismatch")
    except (TypeError, KeyError) as exc:
        raise ValueError("Missing candidate data") from exc
    return {str(i): r for i, r in enumerate(schedule)}
