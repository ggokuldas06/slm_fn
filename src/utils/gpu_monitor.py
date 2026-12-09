"""GPU monitor sidecar: samples NVML every N seconds into a CSV and warns about problems.

Warnings (rate-limited, printed into the same log as training):
  - utilisation < 50% for > 2 min  -> dataloader/CPU bottleneck or training not on GPU
  - memory > 95%                    -> close to OOM
  - temperature > 83C               -> thermal throttling likely
  - a new foreign process on the GPU (e.g. someone restarted vLLM)

Stops automatically when --pid exits.

  python -m src.utils.gpu_monitor --pid 12345 --csv logs/gpu_run.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

from src.utils import gpu
from src.utils.logging import get_logger

log = get_logger("gpu-monitor")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True, help="process to watch; monitor exits when it exits")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--interval", type=float, default=10.0)
    ap.add_argument("--grace", type=float, default=240.0, help="seconds to ignore low utilisation (model loading)")
    ap.add_argument("--low-util", type=int, default=50)
    ap.add_argument("--low-util-window", type=float, default=120.0)
    ap.add_argument("--index", type=int, default=None)
    args = ap.parse_args()

    if not gpu.nvml_available():
        log.warning("[GPU] NVML not available: GPU monitor disabled")
        return 0
    idx = args.index if args.index is not None else gpu.physical_index(0)
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    low_since: float | None = None
    last_warn: dict[str, float] = {}
    known_pids = {p for p, _, _ in gpu.gpu_processes(idx)}
    own_tree = {args.pid}
    samples = util_sum = 0
    peak_mem = 0

    def warn(key: str, msg: str, every: float = 600.0) -> None:
        now = time.time()
        if now - last_warn.get(key, 0) >= every:
            last_warn[key] = now
            log.warning(f"[GPU] {msg}")

    with open(args.csv, "a", newline="") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["time", "util_pct", "mem_used_mb", "mem_total_mb", "temp_c", "power_w", "n_procs"])
        while _alive(args.pid):
            s = gpu.snapshot(idx)
            procs = gpu.gpu_processes(idx)
            if s:
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), s.util_pct, s.mem_used_mb, s.mem_total_mb, s.temp_c, f"{s.power_w:.0f}", len(procs)])
                f.flush()
                samples += 1
                util_sum += s.util_pct
                peak_mem = max(peak_mem, s.mem_used_mb)
                elapsed = time.time() - t_start
                if elapsed > args.grace:
                    if s.util_pct < args.low_util:
                        low_since = low_since or time.time()
                        if time.time() - low_since > args.low_util_window:
                            warn("low", f"utilisation {s.util_pct}% for >{int(time.time() - low_since)}s: GPU is under-used "
                                        "(evaluation phase, dataloader/CPU bottleneck, or job stalled). Check the [TRAIN] lines.")
                    else:
                        low_since = None
                if s.mem_pct > 95:
                    warn("mem", f"memory {s.mem_used_mb}/{s.mem_total_mb} MiB ({s.mem_pct:.0f}%): close to OOM", 900)
                if s.temp_c > 83:
                    warn("temp", f"temperature {s.temp_c}C: likely thermal throttling; check case airflow", 900)
            for pid, mb, cmd in procs:
                if pid not in known_pids and pid not in own_tree:
                    known_pids.add(pid)
                    # Child processes of the training job (dataloader workers) are fine.
                    try:
                        with open(f"/proc/{pid}/stat") as sf:
                            ppid = int(sf.read().split(")")[-1].split()[1])
                    except OSError:
                        ppid = -1
                    if ppid in own_tree:
                        own_tree.add(pid)
                        continue
                    warn(f"proc{pid}", f"new process on the GPU: pid {pid} using {mb} MiB: {cmd}", 0)
            time.sleep(args.interval)
    if samples:
        log.info(f"[GPU] monitor summary: avg util {util_sum / samples:.0f}% over {samples} samples, peak memory {peak_mem} MiB -> {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
