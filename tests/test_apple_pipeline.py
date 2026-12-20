import pytest


def test_stage_overlap_is_time_union_not_a_sum_of_nested_calls():
    from tools.apple_eval.pipeline import timeline

    t = timeline([("a", 0.0, 4.0), ("b", 2.0, 5.0), ("a", 2.0, 3.0), ("a", 7.0, 8.0)], 10.0)
    assert t["stages"]["a"]["active_ms"] == 5.0
    assert t["stages"]["a"]["calls"] == 3
    assert t["stages"]["b"]["active_ms"] == 3.0
    assert t["overlap_ms"] == 2.0
    assert t["unattributed_ms"] == 4.0
    with pytest.raises(ValueError):
        timeline([("a", 3.0, 1.0)], 10.0)


def test_stage_trace_restores_methods_after_aborted_generation():
    from tools.apple_eval.pipeline import observed

    class Model:
        def frame(self, n):
            raise RuntimeError("abort")

    fn = Model.frame
    with pytest.raises(RuntimeError):
        with observed([(Model, "frame", "emit")]) as trace:
            Model().frame(3)
    assert Model.frame is fn
    assert trace and trace[0][0] == "emit" and trace[0][2] >= trace[0][1]
