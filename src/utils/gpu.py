"""NVML helpers (nvidia-ml-py). Everything degrades gracefully to None when no NVIDIA GPU."""
from __future__ import annotations

import os
from dataclasses import dataclass

try:
    import pynvml  # provided by the nvidia-ml-py package

    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:  # noqa: BLE001
    pynvml = None  # type: ignore[assignment]
    _NVML_OK = False


@dataclass
class GpuSnapshot:
    index: int
    name: str
    util_pct: int
    mem_used_mb: int
    mem_total_mb: int
    temp_c: int
    power_w: float

    @property
    def mem_pct(self) -> float:
        return 100.0 * self.mem_used_mb / max(self.mem_total_mb, 1)

    def short(self) -> str:
        return (
            f"GPU {self.util_pct}% util, {self.mem_used_mb / 1024:.1f}/{self.mem_total_mb / 1024:.1f} GB, "
            f"{self.temp_c}C, {self.power_w:.0f}W"
        )


def nvml_available() -> bool:
    return _NVML_OK


def physical_index(logical: int = 0) -> int:
    """Map a torch device index to the NVML index honouring CUDA_VISIBLE_DEVICES."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if logical < len(parts) and parts[logical].isdigit():
            return int(parts[logical])
    return logical


def snapshot(index: int = 0) -> GpuSnapshot | None:
    if not _NVML_OK:
        return None
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        name = pynvml.nvmlDeviceGetName(h)
        if isinstance(name, bytes):
            name = name.decode()
        util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
        try:
            power = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
        except Exception:  # noqa: BLE001
            power = 0.0
        return GpuSnapshot(index, name, int(util), int(mem.used // 2**20), int(mem.total // 2**20), int(temp), power)
    except Exception:  # noqa: BLE001
        return None


def _cmdline(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read().replace(b"\0", b" ").decode(errors="replace").strip()[:120]
    except OSError:
        return "?"


def gpu_processes(index: int = 0) -> list[tuple[int, int, str]]:
    """[(pid, used_mb, cmdline)] of compute processes on the GPU."""
    if not _NVML_OK:
        return []
    try:
        h = pynvml.nvmlDeviceGetHandleByIndex(index)
        procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for p in procs:
        used = int((p.usedGpuMemory or 0) // 2**20)
        out.append((int(p.pid), used, _cmdline(int(p.pid))))
    return out
