"""平台无关的计时和资源采样回归测试。"""

from __future__ import annotations

import ctypes as c
from ctypes import wintypes
from types import SimpleNamespace

import pytest

from tools import benchmark_windows as bench


def test_synthesis_weighting_keeps_load_peak_but_excludes_idle_time():
    # (wall seconds, process seconds, GPU MiB, GPU utilization %, GPU W)
    samples = [
        (0, 0, 700, 0, 10),
        (1, 2, 2700, 90, 200),  # loading can set the peak
        (2, 3, 2400, 50, 100),
        (3, 3, 1900, 0, 10),  # no synthesis
        (5, 7, 2400, 80, 160),
    ]
    data = bench.summarize(samples, [(1.5, 2), (3, 4.5)], cores=4)
    assert data["gpu_baseline_mib"] == 700
    assert data["gpu_peak_mib"] == 2700
    assert data["gpu_delta_mib"] == 2000
    assert data["gpu_active_pct"] == pytest.approx(72.5)
    assert data["gpu_power_w"] == pytest.approx(145)
    assert data["process_cpu_pct"] == pytest.approx(43.75)


def test_cpu_only_keeps_gpu_measurements_absent():
    data = bench.summarize([(0, 0), (1, 2), (3, 3)], [(1, 3)], cores=2)
    assert data == {"process_cpu_pct": 25, "sample_count": 3}


@pytest.mark.parametrize("samples,intervals", [
    ([], [(0, 1)]),
    ([(0, 1), (1, 2)], []),
    ([(0, 1), (1, 2)], [(0, 2)]),
    ([(1, 0), (1, 1)], [(1, 2)]),
    ([(0, 1), (1, 0)], [(0, 1)]),
])
def test_incomplete_observations_are_not_reported_as_zero(samples, intervals):
    with pytest.raises(ValueError):
        bench.summarize(samples, intervals, cores=2)


def test_windows_handle_width_and_peak_working_set(monkeypatch):
    handle = 0xFFFFFFFFFFFFFFFF

    def current_process():
        assert current_process.restype is wintypes.HANDLE
        return handle

    def memory(process, data, size):
        assert memory.argtypes[0] is wintypes.HANDLE
        assert process == handle and size == c.sizeof(bench._ProcessMemory)
        info = c.cast(data, c.POINTER(bench._ProcessMemory)).contents
        assert info.cb == size
        info.working_set = 200 * bench.MIB
        info.peak_working_set = 512 * bench.MIB
        return True

    libraries = {
        "kernel32": SimpleNamespace(GetCurrentProcess=current_process),
        "psapi": SimpleNamespace(GetProcessMemoryInfo=memory),
    }
    monkeypatch.setattr(c, "WinDLL", lambda name, **kwargs: libraries[name], raising=False)
    assert bench.peak_working_set_mib() == 512


def test_nvml_reads_v2_used_memory_without_driver_reservation():
    class Stub:
        device = object()

        def call(self, symbol, device, ptr):
            assert device is self.device
            if symbol == "nvmlDeviceGetMemoryInfo_v2":
                info = c.cast(ptr, c.POINTER(bench._GpuMemory)).contents
                assert info.version == (2 << 24) | c.sizeof(bench._GpuMemory)
                info.reserved = 422 * bench.MIB
                info.used = 712 * bench.MIB
            elif symbol == "nvmlDeviceGetUtilizationRates":
                c.cast(ptr, c.POINTER(bench._GpuUse)).contents.gpu = 60
            else:
                assert symbol == "nvmlDeviceGetPowerUsage"
                c.cast(ptr, c.POINTER(c.c_uint)).contents.value = 115500

    assert bench.Nvidia.read(Stub()) == (712, 60, 115.5)
