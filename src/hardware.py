"""System-wide readings. Only the sampler thread talks to GPU drivers."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import psutil

GIB = 1024 ** 3


@dataclass(frozen=True)
class GPU:
    name: str = "GPU counters unavailable"
    load: float | None = None
    used: float | None = None
    total: float | None = None
    temp: float | None = None


def number(s):
    try:
        return float(s)
    except ValueError:
        return None


def nvidia(line):
    name, load, used, total, temp = next(csv.reader([line], skipinitialspace=True))
    return GPU(name, number(load), number(used) / 1024 if number(used) is not None else None,
               number(total) / 1024 if number(total) else None, number(temp))


def query(*args):
    return subprocess.check_output(args, text=True, errors="replace", timeout=4, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).strip()


def read_gpu():
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            return nvidia(query(smi, "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                                "--format=csv,noheader,nounits").splitlines()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    if sys.platform == "win32":
        # Sum processes on each physical engine, then report the busiest engine.
        script = """
        $e = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine
        $m = Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory
        $busy = $e | Group-Object { $_.Name -replace '^pid_[0-9]+_', '' } |
            ForEach-Object { ($_.Group | Measure-Object UtilizationPercentage -Sum).Sum } |
            Measure-Object -Maximum
        if ($e -and $m) { "$($busy.Maximum),$(($m | Measure-Object DedicatedUsage -Sum).Sum)" }
        """
        load, used = query("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script).split(",")
        return GPU("Windows GPU engines", min(100, float(load)), float(used) / GIB)
    for busy in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
        used, total = (int(busy.with_name("mem_info_vram_" + key).read_text()) / GIB for key in ("used", "total"))
        return GPU("DRM graphics", float(busy.read_text()), used, total)
    return GPU()


def percent(value):
    return "N/A" if value is None else f"{value:.0f}%"


def memory(used, total):
    if used is None:
        return "N/A"
    return f"{used:.1f}" + (f" / {total:.1f}" if total else "") + " GB"


@dataclass(frozen=True)
class Sample:
    cpu: float
    used: float
    total: float
    gpu: GPU

    def meters(self):
        g = self.gpu
        return (("CPU", percent(self.cpu), self.cpu),
                ("RAM", memory(self.used, self.total), 100 * self.used / self.total),
                ("GPU", percent(g.load) + (f"   {g.temp:.0f}°C" if g.temp is not None else ""), g.load),
                ("VRAM", memory(g.used, g.total), 100 * g.used / g.total if g.total and g.used is not None else None))

    def compact(self):
        return "  ".join(f"{key} {percent(value)}" for key, _, value in self.meters())


class Monitor:
    def __init__(self):
        self.sample = None
        self.stop = threading.Event()
        threading.Thread(target=self._run, daemon=True, name="Hardware readings").start()

    def _run(self):
        psutil.cpu_percent()
        while not self.stop.wait(0.25 if self.sample is None else 2):
            try:
                gpu = read_gpu()
            except (OSError, subprocess.SubprocessError, ValueError, IndexError, csv.Error):
                gpu = GPU()
            ram = psutil.virtual_memory()
            self.sample = Sample(psutil.cpu_percent(), (ram.total - ram.available) / GIB, ram.total / GIB, gpu)


def players(mode, cores=None, available=None):
    """Conservative estimates for CPU training, leaving memory for the OS and policy."""
    cores = cores or os.cpu_count() or 1
    if available is None:
        available = psutil.virtual_memory().available / GIB
    target = {"Light": 1, "Balanced": min(4, cores // 2), "Maximum": min(16, cores - 1)}[mode]
    return max(1, min(target, int(available - 2)))
