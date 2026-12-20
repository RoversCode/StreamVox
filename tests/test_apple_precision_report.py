import json

import pytest

from tools.apple_eval import precision_report as page


def trial():
    def stat(count, avg=0.001):
        return dict(n=count, mean=avg, p50=avg, p95=avg, p99=avg, max=avg)

    def metrics(size):
        return dict(relative_l2=stat(size), cosine=stat(size, 0.999), max_abs=stat(size))

    data = dict(
        reference_math={"precision": "float32", "MLX_ENABLE_TF32": 0, "matmul_relative_l2": 1e-6},
        files={f"private-{i}": "a" * 64 for i in range(3)},
        sources="2" * 64,
        calibration_roles="secret",
        stages={},
    )
    for name, (_, layers) in page.STAGES.items():
        deltas = {}
        for mode in page.MODES:
            deltas[mode + "/distribution"] = {k: stat(128) for k in ("kl", "tv", "argmax_flip")}
            deltas[mode + "/final"] = metrics(128)
            for j in range(layers):
                for key in page.SCOPES:
                    deltas[f"{mode}/{j}/{key}"] = metrics(128 if key == "hidden" else 64)
        data["stages"][name] = dict(
            test_positions=128, held_out=2, calibration=1, calibration_positions=80, statistics=deltas
        )
    return data


def test_numerical_export_is_complete_and_has_no_trace_paths(tmp_path):
    data = trial()
    raw = page.stage_data(data, "s2_slow")
    assert len(raw["modes"]) == len(page.MODES)
    assert len(raw["modes"]["fit6"]["layers"]) == 36
    assert raw["modes"]["legacy"]["distribution"]["kl"]["mean"] == 0.001
    f = tmp_path / "raw.json"
    f.write_text(json.dumps(data))
    page.build(f, f, tmp_path)
    text = (tmp_path / "index.html").read_text()
    assert "private-" not in text and "secret" not in text and "__PANEL__" not in text
    assert len((tmp_path / "projections.csv").read_text().splitlines()) == 1 + 80 * 5 * len(page.MODES)
    assert len((tmp_path / "distributions.csv").read_text().splitlines()) == 1 + 4 * len(page.MODES)


def test_numerics_rejects_tf32_incomplete_or_wrong_held_out_counts():
    data = trial()
    data["reference_math"]["MLX_ENABLE_TF32"] = 1
    with pytest.raises(ValueError, match="FP32"):
        page.stage_data(data, "s2_slow")
    data["reference_math"]["MLX_ENABLE_TF32"] = 0
    del data["stages"]["s2_slow"]["statistics"]["fit4/3/down"]
    with pytest.raises(ValueError, match="projection"):
        page.stage_data(data, "s2_slow")
    data["stages"]["s2_fast"]["statistics"]["gguf/distribution"]["kl"]["n"] = 16
    with pytest.raises(ValueError, match="count"):
        page.stage_data(data, "s2_fast")
    data["stages"]["breeze_depth"]["statistics"]["legacy/2/out"]["cosine"]["p99"] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        page.stage_data(data, "breeze_depth")


def test_extra_mixed_schedule_is_trace_bound_and_bit_checked():
    from copy import deepcopy

    data = trial()
    extra = deepcopy(data)
    z = extra["stages"]["s2_fast"]
    z.update(adaptive_bits=6, schedule={str(i): [8, 0, 8, 6] for i in range(4)})
    stats = z["statistics"]
    stats.update({k.replace("fit6/", "adaptive/"): v for k, v in stats.items() if k.startswith("fit6/")})
    row = page.stage_data(data, "s2_fast", [extra])
    assert row["modes"]["adaptive6"]["plan"][2] == [8, 0, 8, 6]
    z["schedule"]["2"][0] = 4
    with pytest.raises(ValueError, match="schedule"):
        page.stage_data(data, "s2_fast", [extra])
    extra["calibration_roles"] = "other"
    with pytest.raises(ValueError, match="histories"):
        page.stage_data(data, "s2_fast", [extra])
