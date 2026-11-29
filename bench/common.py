"""Machine description, SoC temperature, cooling between runs, and summary statistics for the benchmarks."""
from __future__ import annotations

import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / ".cache"
TEMPS = CACHE / "bin/temps"


def _run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""


def sysinfo() -> dict:
    """Everything a reader needs to place a number: machine, OS, MLX, Metal, power state."""
    info = mx.device_info()
    display = _run(["system_profiler", "SPDisplaysDataType"])
    field = lambda name: next((l.split(":", 1)[1].strip() for l in display.splitlines() if name in l), None)  # noqa: E731
    batt = _run(["pmset", "-g", "batt"]).splitlines()
    power_mode = next((l.split()[-1] for l in _run(["pmset", "-g"]).splitlines() if "powermode" in l), None)
    return dict(
        model=_run(["sysctl", "-n", "hw.model"]).strip(),
        chip=info.get("device_name"),
        gpu_architecture=info.get("architecture"),
        gpu_cores=field("Total Number of Cores"),
        memory_gb=round(info.get("memory_size", 0) / 2 ** 30),
        macos=f"{platform.mac_ver()[0]} ({_run(['sw_vers', '-buildVersion']).strip()})",
        metal=field("Metal Support"),
        mlx=mx.__version__,
        python=platform.python_version(),
        power_source=batt[0].split("'")[1] if batt and "'" in batt[0] else None,
        battery=batt[1].split("\t")[-1].split(";")[0].strip() if len(batt) > 1 else None,
        power_mode={"0": "Automatic", "1": "Low Power", "2": "High Power"}.get(power_mode, power_mode),
        date=time.strftime("%Y-%m-%d %H:%M:%S %z"),
    )


def temperature():
    """Hottest SoC die sensor in Celsius (the GPU's own sensors are not exposed), or None if unavailable.
    Builds tools/temps.swift on first use (needs the Command Line Tools)."""
    if not TEMPS.exists():
        TEMPS.parent.mkdir(parents=True, exist_ok=True)
        _run(["swiftc", "-O", str(ROOT / "tools/temps.swift"), "-o", str(TEMPS)])
    try:
        d = json.loads(_run([str(TEMPS)]))
        return max(v for k, v in d.items() if "tdie" in k)
    except Exception:
        return None


def cool(celsius=50.0, least=30.0, timeout=600.0) -> dict:
    """Idle (no GPU work) for at least `least` seconds and until the SoC is at or below `celsius`."""
    start = time.time()
    time.sleep(least)
    while True:
        t = temperature()
        if t is None or t <= celsius or time.time() - start > timeout:
            return dict(idle_s=round(time.time() - start), celsius=t)
        time.sleep(5)


def summary(values) -> dict:
    v = sorted(values)
    q = statistics.quantiles(v, n=4) if len(v) >= 2 else [v[0]] * 3
    return dict(median=statistics.median(v), min=v[0], max=v[-1], q1=q[0], q3=q[2], n=len(v))
