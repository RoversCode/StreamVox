"""Public evaluation controls are deterministic and cannot silently include calibration audio."""

from pathlib import Path

import pytest

from tools.apple_eval.datasets import aishell_list, select_english


def test_balanced_and_held_out():
    rows = aishell_list()
    assert sum(r["cohort"] == "calibration" for r in rows) == 2
    controls = [r for r in rows if r["cohort"] == "balanced"]
    assert len(controls) == 320
    for gender in ("male", "female"):
        from collections import Counter

        counts = Counter(r["clip"][:7] for r in controls if r["gender"] == gender)
        assert len(counts) == 8 and set(counts.values()) == {20}
    assert not {r["clip"][:7] for r in controls} & {"SSB0784", "SSB1055"}


def test_reject_duplicate_and_unsafe_clip(tmp_path: Path):
    public = Path(__file__).parents[1] / "tools/apple_eval/aishell-3.tsv"
    header, line, *_ = public.read_text().splitlines()
    bad = tmp_path / "bad.tsv"
    for row in [line, line.replace("SSB", "../"), line[:-2]]:
        bad.write_text("\n".join([header, line, row]))
        with pytest.raises(ValueError):
            aishell_list(bad)


def test_english_is_stratified_and_independent_of_archive_order():
    transcripts = {f"{i}-4-{n:04d}": "HELLO" for i in [101, 102] for n in range(15)}
    clips = select_english(transcripts)
    assert clips == select_english(dict(reversed(list(transcripts.items()))))
    assert len(set(clips)) == 12
    assert sum(k.startswith("101-") for k in clips) == 6


def test_short_speech_uses_complete_test_recordings_outside_other_groups():
    from collections import Counter
    from tools.apple_eval.datasets import short_aishell_list

    rows = short_aishell_list()
    assert len(rows) == 344 and len(Counter(r["clip"][:7] for r in rows)) == 40
    assert all(r["cohort"] == "short" and r["split"] == "test" for r in rows)
    assert not {r["sha256"] for r in aishell_list()} & {r["sha256"] for r in rows}
