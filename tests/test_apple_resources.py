"""Power measurements are system-wide and are weighted only by overlap with a request."""

import pytest
from tools.apple_eval.resources import active_weights, resource_report


def test_no_warmup_prompt_or_dead_time_in_the_measured_energy(tmp_path):
    stamp = [1, 2, 3, 4, 5, 6]
    intervals = [(1.25, 2.5), (4.5, 6.5)]
    # Each counter is the average for the preceding sampling interval.
    assert active_weights(stamp, intervals).tolist() == [0.0, 0.75, 0.5, 0.0, 0.5, 1.0]
    with pytest.raises(ValueError):
        active_weights([1, 3, 2], [(1.0, 2.0)])


def test_no_duplicate_samples_across_restart_and_timing_windows(tmp_path):
    import json

    for s in [111, 222]:

        def write(file, body):
            (tmp_path / file).write_text(json.dumps(body))

        write(
            f"run-{s}.json",
            dict(
                load_s=0.42,
                model="example",
                precision="apple_mixed",
                backends={"mlx": ["slow"]},
                peak_mib=129,
                mlx_peak_mib=211,
                peak_rss_mib=81,
                prompt_s={"voice": [0.31]},
            ),
        )
        for i in range(3):
            write(
                f"voice-{i}-{s}-000.json",
                dict(
                    role="voice",
                    ix=i,
                    session=s,
                    ordinal=i,
                    seed=s,
                    unix=i,
                    first_ms=300 - 100 * i,
                    elapsed_s=0.8,
                    audio_s=2,
                    rtf=0.4,
                    prefill_ms=9,
                    deficit_ms=0,
                    clipped=0.0,
                    footprint_mib=120,
                    rss_mib=90,
                    mlx_mib=196,
                ),
            )
    output = resource_report(tmp_path)
    assert output["starts"] == 2 and output["hot"]["first_ms"]["n"] == 4
    assert output["hot"]["first_ms"]["p50"] == 150
    assert output["first_ms"]["min"] == 300
    assert output["rtf_total"] == pytest.approx(0.4)
    assert output["power"] is None
    assert output["peak"]["mlx_peak_mib"] == 211 and output["peak"]["peak_mib"] == 129


def test_power_monitor_is_available_when_an_isolated_legacy_wheel_runs_the_driver():
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "tools" / "apple_eval" / "generate.py"
    command = (
        "import runpy,sys; ns = runpy.run_path(sys.argv[1]); "
        "watch = ns['power_monitor'](None, None); "
        "assert type(watch).__name__ == 'Monitor' and 'streamvox' not in sys.modules"
    )
    subprocess.run([sys.executable, "-I", "-c", command, str(script)], check=True)
