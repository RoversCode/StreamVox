"""Optional development-only energy samples from macmon pipe. All counters cover the whole machine."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
import time


class Monitor:
    def __init__(self, executable: Path | None, target: Path):
        self.executable = executable
        self.target = target
        self.problem = None
        self.count = 0

    def __enter__(self):
        if self.executable is not None:
            self.process = subprocess.Popen(
                [str(self.executable), "pipe", "-i", "800"], stdout=subprocess.PIPE, text=True, encoding="utf-8"
            )
            self.thread = threading.Thread(target=self.collect, daemon=True)
            self.thread.start()
        return self

    def collect(self):
        keys = (
            "gpu_active_ratio",
            "gpu_freq_mhz",
            "gpu_power",
            "gpu_ram_power",
            "gpu_mem_in_use",
            "ram_power",
            "cpu_power",
            "chip_power",
            "sys_power",
            "ane_power",
            "timestamp",
        )
        try:
            with self.target.open("x") as out:
                for line in self.process.stdout:
                    if not line.strip():
                        continue
                    sample = json.loads(line)
                    keep = {k: sample.get(k) for k in keys}
                    out.write(json.dumps(dict(**keep, unix=time.time()), allow_nan=False) + "\n")
                    out.flush()
                    self.count += 1
        except Exception as exc:
            self.problem = exc

    def __exit__(self, kind, *args):
        if self.executable is None:
            return
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        self.thread.join()
        self.process.stdout.close()
        if kind is None:
            if self.problem:
                raise self.problem
            if self.count < 1:
                raise RuntimeError("No GPU counters returned by macmon")
