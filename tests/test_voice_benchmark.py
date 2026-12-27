"""回归样本必须能通过两个模型真实的参数校验，报告的统计口径与脚本一致。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from streamvox.families import default_registry
from tools.benchmark_voices import cases_for, summarize


@pytest.mark.parametrize(
    "alias,model", [("ZONOS3", "zonos3-mini-gguf"), ("Ming-3.0-TTS", "ming-3.0-tts-0.5b")]
)
def test_published_voice_cases_and_timings(alias, model):
    samples = cases_for(alias)
    assert len(samples) == 40
    assert {row["voice"] for row in samples} == {"F", "M", None}
    family = default_registry.get(model)
    for entry in samples:
        family.normalize_synthesize_kwargs(
            seed=entry["seed"], max_frames=entry["max_frames"], **entry["options"]
        )
    report = Path(__file__).resolve().parents[1] / "docs/performance-voices-3.3.0.json"
    runs = [run for run in json.loads(report.read_text(encoding="utf-8"))["runs"] if run["model"] == alias]
    assert {run["run"] for run in runs} >= {"A", "B", "CUDA"}
    for run in runs:
        assert [row["case"] for row in run["cases"]] == list(range(1, 41))
        actual = summarize(run["cases"])
        for key, value in actual.items():
            assert value == pytest.approx(run["summary"][key], abs=1.0e-5)
        if run["run"] == "CUDA":
            assert run["backends"]["cuda"] == list(family.cuda_stages)
