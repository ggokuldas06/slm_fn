"""Pre-flight checks: is this machine ready to train/evaluate?

Prints a PASS / WARN / FAIL table and exits non-zero if anything FAILs.

  python -m src.utils.preflight --venv train
  python -m src.utils.preflight --venv eval
  python -m src.utils.preflight --venv train --allow-cpu   # dev laptop dry-run
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass

from src.utils.logging import get_logger

log = get_logger()

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"


@dataclass
class Result:
    name: str
    status: str
    detail: str
    fix: str = ""


results: list[Result] = []


def add(name: str, status: str, detail: str, fix: str = "") -> None:
    results.append(Result(name, status, detail, fix))
    fn = {PASS: log.ok, WARN: log.warning, FAIL: log.error, INFO: log.info}[status]
    fn(f"{name}: {detail}")


def check_python() -> None:
    v = sys.version_info
    ok = (3, 10) <= (v.major, v.minor) <= (3, 12)
    add("python", PASS if ok else WARN, platform.python_version(), "" if ok else "use Python 3.11 (00_setup.sh does this)")


def check_nvidia_smi(allow_cpu: bool) -> None:
    if not shutil.which("nvidia-smi"):
        add("nvidia-smi", WARN if allow_cpu else FAIL, "not found", "install the NVIDIA driver (>= 550)")
        return
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], timeout=20
        ).decode().strip()
        add("nvidia-smi", PASS, out)
    except Exception as e:  # noqa: BLE001
        add("nvidia-smi", FAIL, f"failed: {e}", "driver problem: reboot or reinstall the NVIDIA driver")


def check_torch(allow_cpu: bool, min_free_gb: float, bench: bool) -> None:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        add("torch", FAIL, f"import failed: {e}", "bash scripts/00_setup.sh --force")
        return
    add("torch", PASS, f"{torch.__version__} (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        add("cuda", WARN if allow_cpu else FAIL, "torch.cuda.is_available() = False",
            "nvidia-smi must work; torch CUDA build must be <= driver CUDA version (rerun 00_setup.sh --force)")
        return
    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    add("cuda", PASS, f"{torch.cuda.device_count()} GPU(s); using {name} (compute {cc[0]}.{cc[1]})")
    add("bf16", PASS if torch.cuda.is_bf16_supported() else WARN, str(torch.cuda.is_bf16_supported()),
        "" if torch.cuda.is_bf16_supported() else "fp16 will be used (less stable)")

    free, total = torch.cuda.mem_get_info(0)
    free_gb, total_gb = free / 2**30, total / 2**30
    from src.utils import gpu as g

    procs = g.gpu_processes(g.physical_index(0))
    proc_txt = "; ".join(f"pid {p} uses {mb} MiB: {cmd}" for p, mb, cmd in procs if p != os.getpid())
    status = PASS if free_gb >= min_free_gb else FAIL
    add("vram_free", status, f"{free_gb:.1f} / {total_gb:.1f} GB free (need >= {min_free_gb})" + (f" | other GPU processes: {proc_txt}" if proc_txt else ""),
        "" if status == PASS else "GPU is shared with a company service: do NOT stop it; ask its owner for a free window, or lower memory use (QLoRA config / gpu_memory_utilization)")

    if bench:
        try:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            n = 4096
            a = torch.randn(n, n, device="cuda", dtype=dtype)
            b = torch.randn(n, n, device="cuda", dtype=dtype)
            for _ in range(3):
                (a @ b)
            torch.cuda.synchronize()
            iters, t0 = 0, time.time()
            while time.time() - t0 < 5:
                c = a @ b
                iters += 1
            torch.cuda.synchronize()
            dt = time.time() - t0
            tflops = 2 * n**3 * iters / dt / 1e12
            finite = bool(torch.isfinite(c).all())
            # RTX 4060 Ti dense bf16 tensor-core peak ~ 44 TFLOPS (FP32 accum ~22); >10 is healthy.
            st = PASS if tflops > 10 and finite else (WARN if tflops > 3 else FAIL)
            add("gpu_compute", st, f"bf16 matmul {tflops:.1f} TFLOPS over {dt:.1f}s, results finite={finite}",
                "" if st == PASS else "GPU is throttled or shared; check nvidia-smi (power/thermal) and other processes")
            del a, b, c
            torch.cuda.empty_cache()
        except Exception as e:  # noqa: BLE001
            add("gpu_compute", FAIL, f"matmul benchmark failed: {e}", "driver/CUDA problem")


def check_imports(venv: str) -> None:
    if venv == "train":
        mods = [("transformers", True), ("peft", True), ("datasets", True), ("accelerate", True),
                ("unsloth", False), ("bitsandbytes", False), ("trackio", False), ("datasketch", False), ("pynvml", False)]
    else:
        mods = [("vllm", True), ("transformers", True), ("datasets", True), ("requests", True),
                ("trackio", False), ("datasketch", False), ("pynvml", False)]
    for m, required in mods:
        try:
            if m == "unsloth":
                import torch

                if not torch.cuda.is_available():
                    add("import unsloth", INFO, "skipped (no CUDA)")
                    continue
            mod = __import__(m)
            add(f"import {m}", PASS, getattr(mod, "__version__", "ok"))
        except Exception as e:  # noqa: BLE001
            add(f"import {m}", FAIL if required else WARN, f"{type(e).__name__}: {str(e)[:150]}", "bash scripts/00_setup.sh --force")


def check_host(min_disk_gb: float) -> None:
    try:
        with open("/proc/meminfo") as f:
            info = {l.split(":")[0]: int(l.split()[1]) for l in f}
        avail = info.get("MemAvailable", 0) / 2**20
        add("ram", PASS if avail >= 24 else WARN, f"{avail:.0f} GB available")
    except OSError:
        add("ram", INFO, "could not read /proc/meminfo (not Linux)")
    du = shutil.disk_usage(os.environ.get("PROJECT_ROOT", "."))
    free = du.free / 2**30
    add("disk", PASS if free >= min_disk_gb else FAIL, f"{free:.0f} GB free on project disk (need >= {min_disk_gb})",
        "" if free >= min_disk_gb else "free disk space")
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    add("hf_cache", INFO, hf_home)
    add("tmux", PASS if shutil.which("tmux") else WARN, "available" if shutil.which("tmux") else "not installed",
        "" if shutil.which("tmux") else "sudo apt install tmux (training will run in the foreground without it)")


def check_hf(repos: list[tuple[str, str]]) -> None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import HfApi
    except ImportError as e:
        add("huggingface_hub", FAIL, str(e))
        return
    api = HfApi(token=token)
    try:
        who = api.whoami()
        add("hf_token", PASS, f"logged in as {who.get('name')}")
    except Exception as e:  # noqa: BLE001
        add("hf_token", FAIL, f"no valid token ({type(e).__name__})", "put HF_TOKEN=hf_xxx in .env (or run: huggingface-cli login)")
        return
    for repo, rtype in repos:
        try:
            from huggingface_hub import auth_check

            auth_check(repo, repo_type=rtype, token=token)
            add(f"access {repo}", PASS, "granted")
        except ImportError:
            add(f"access {repo}", WARN, "huggingface_hub too old for auth_check; will find out at download time")
        except Exception as e:  # noqa: BLE001
            add(f"access {repo}", FAIL, f"{type(e).__name__}: {str(e).splitlines()[0][:150]}",
                f"open https://huggingface.co/{'datasets/' if rtype == 'dataset' else ''}{repo} and accept the terms")


def check_dashboard() -> None:
    """Online dashboard (Trackio on a HF Space). Problems are WARN: jobs fall back to local logging."""
    space = os.environ.get("TRACKIO_SPACE_ID")
    if not space:
        add("dashboard", WARN, "TRACKIO_SPACE_ID not set: progress is only visible on this box",
            "set TRACKIO_SPACE_ID=<org>/<space> in .env (see README: Sharing progress with clients)")
        return
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    try:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        who = api.whoami()
        role = ((who.get("auth") or {}).get("accessToken") or {}).get("role", "?")
        if role not in ("write", "fineGrained", "admin"):
            add("dashboard", WARN, f"HF token role is '{role}': Trackio needs WRITE access to update {space}",
                "create a token with write access (huggingface.co/settings/tokens) and put it in HF_TOKEN")
            return
        orgs = {o.get("name") for o in who.get("orgs", [])} | {who.get("name")}
        owner = space.split("/")[0]
        if owner not in orgs:
            add("dashboard", WARN, f"token user '{who.get('name')}' is not a member of '{owner}'", "use a token from a member of that organisation")
            return
        try:
            info = api.space_info(space)
            add("dashboard", PASS, f"https://huggingface.co/spaces/{space} (exists, private={info.private})")
        except Exception:  # noqa: BLE001
            add("dashboard", PASS, f"https://huggingface.co/spaces/{space} will be created (private) on the first run")
    except Exception as e:  # noqa: BLE001
        add("dashboard", WARN, f"could not verify ({type(e).__name__}: {str(e)[:120]})", "check HF_TOKEN / internet; jobs will log locally")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--venv", choices=["train", "eval"], default="train")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--min-free-vram-gb", type=float, default=13.0)
    ap.add_argument("--min-disk-gb", type=float, default=80.0)
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument("--skip-hf", action="store_true")
    ap.add_argument("--extra-repo", action="append", default=[], help="model repo ids that must be accessible")
    args = ap.parse_args()

    check_python()
    check_nvidia_smi(args.allow_cpu)
    check_torch(args.allow_cpu, args.min_free_vram_gb, not args.no_bench)
    check_imports(args.venv)
    check_host(args.min_disk_gb)
    if not args.skip_hf:
        repos = [("meta-llama/Llama-3.2-3B-Instruct", "model"), ("allenai/wildjailbreak", "dataset")]
        repos += [(r, "model") for r in args.extra_repo]
        check_hf(repos)
        check_dashboard()
    if args.venv == "eval":
        add("NVIDIA_API_KEY", PASS if os.environ.get("NVIDIA_API_KEY") else WARN,
            "set" if os.environ.get("NVIDIA_API_KEY") else "not set (only needed for remote NIM targets/judges)",
            "" if os.environ.get("NVIDIA_API_KEY") else "add NVIDIA_API_KEY=nvapi-... to .env")

    print()
    w = max(len(r.name) for r in results) + 2
    print(f"{'CHECK'.ljust(w)} STATUS  DETAIL")
    print("-" * 100)
    for r in results:
        print(f"{r.name.ljust(w)} {r.status.ljust(6)}  {r.detail[:140]}")
        if r.fix and r.status in (FAIL, WARN):
            print(f"{''.ljust(w)}         -> fix: {r.fix}")
    n_fail = sum(r.status == FAIL for r in results)
    n_warn = sum(r.status == WARN for r in results)
    print("-" * 100)
    print(f"{len(results)} checks: {n_fail} FAIL, {n_warn} WARN")
    if n_fail:
        first = next(r for r in results if r.status == FAIL)
        print("ERROR_CODE=PREFLIGHT_FAILED")
        print(f"ERROR_MESSAGE={n_fail} preflight check(s) failed, first: {first.name}: {first.detail[:160]}")
        print(f"ERROR_HINT={first.fix or 'see the table above'}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
