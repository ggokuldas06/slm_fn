"""Structured failures that the bash layer can diagnose.

Every CLI entry point is wrapped with `run_main(main)`. On failure it prints:

    ERROR_CODE=<CODE>
    ERROR_MESSAGE=<what went wrong>
    ERROR_HINT=<what to do>

scripts/lib/common.sh greps these lines and shows them in the FAILED summary box.
"""
from __future__ import annotations

import errno
import sys
import traceback
from typing import Callable

from src.utils.logging import get_logger

log = get_logger()


class PipelineError(RuntimeError):
    def __init__(self, code: str, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint


def _emit(code: str, message: str, hint: str) -> None:
    log.error(f"{code}: {message}")
    if hint:
        log.error(f"hint: {hint}")
    # Plain machine-readable lines (no timestamp) for the bash diagnoser.
    print(f"ERROR_CODE={code}", flush=True)
    print(f"ERROR_MESSAGE={message}", flush=True)
    print(f"ERROR_HINT={hint}", flush=True)


def classify(exc: BaseException) -> tuple[str, str, str]:
    name = type(exc).__name__
    text = str(exc)
    if isinstance(exc, PipelineError):
        return exc.code, exc.message, exc.hint
    if "less than desired GPU memory utilization" in text or ("Free memory on device" in text and "less than" in text):
        return (
            "GPU_BUSY",
            "vLLM could not reserve its share of GPU memory: another process holds VRAM",
            "another service holds VRAM (do NOT stop it; ask its owner): lower gpu_memory_utilization in the eval config or run in a free window",
        )
    if any(s in text for s in ("No available memory for the cache blocks", "stored in KV cache",
                                "larger than the available KV cache memory")):
        return (
            "VLLM_KV_CACHE",
            "vLLM loaded the model but had no GPU memory left for its KV cache",
            "lower max_num_batched_tokens/max_model_len or raise gpu_memory_utilization for that model in the eval config; "
            "check nothing else is on the GPU: bash scripts/eval_status.sh",
        )
    if "Ninja build failed" in text or "nvcc fatal" in text:
        return (
            "JIT_BUILD",
            "a GPU kernel failed to compile at runtime (the system CUDA compiler is too old for this library)",
            "send the log to the developer; for vLLM sampling set VLLM_USE_FLASHINFER_SAMPLER=0 (already the default here)",
        )
    if "Unknown quantization method" in text:
        q = text.split("Unknown quantization method:", 1)[-1].split(".")[0].strip()[:40]
        return (
            "VLLM_QUANT",
            f"this vLLM version does not support quantization '{q}'",
            "use quantization: fp8_per_channel in the eval config (online, quantizes while loading)",
        )
    if name == "OutOfMemoryError" or "CUDA out of memory" in text:
        return (
            "CUDA_OOM",
            "GPU ran out of memory",
            "lower per_device_train_batch_size (and raise gradient_accumulation_steps), lower max_seq_len, "
            "or set load_in_4bit: true; make sure nothing else (vLLM) holds VRAM: nvidia-smi",
        )
    if name == "GatedRepoError" or "gated" in text.lower() and "repo" in text.lower():
        return (
            "HF_GATED",
            f"no access to a gated Hugging Face repo: {text.splitlines()[0][:200]}",
            "accept the licence on the repo page with the account whose token is in .env, then wait for approval",
        )
    if name in {"LocalTokenNotFoundError"} or "401" in text and "huggingface" in text.lower():
        return "HF_AUTH", "Hugging Face token missing/invalid", "set HF_TOKEN=hf_xxx in .env"
    if name == "RepositoryNotFoundError":
        return "HF_NOT_FOUND", text.splitlines()[0][:200], "check the model/dataset id in the config (and token access)"
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "DISK_FULL", "no space left on device", "free disk space (df -h); delete old outputs/runs/*/checkpoint-*"
    if isinstance(exc, KeyboardInterrupt):
        return "INTERRUPTED", "stopped by user (Ctrl+C)", "rerun the script; training can resume with --resume"
    if isinstance(exc, (ModuleNotFoundError, ImportError)):
        return "IMPORT_ERROR", text, "rerun bash scripts/00_setup.sh (add --force to rebuild the venvs)"
    if name in {"ConnectionError", "ReadTimeout", "Timeout", "ConnectTimeout"}:
        return "NETWORK", text[:200], "check internet/proxy on the box and rerun"
    return "UNEXPECTED", f"{name}: {text[:300]}", "paste the summary box + the Traceback above to the developer"


def run_main(main: Callable[[], int | None]) -> None:
    try:
        rc = main()
    except BaseException as exc:  # noqa: BLE001 - we want every failure classified
        if isinstance(exc, SystemExit):
            raise
        code, message, hint = classify(exc)
        if code == "UNEXPECTED" or code == "IMPORT_ERROR":
            traceback.print_exc()
        _emit(code, message, hint)
        _tracking_close(code, message)
        sys.exit(1)
    _tracking_close(None, "", rc or 0)
    sys.exit(rc or 0)


def _tracking_close(code: str | None, message: str, rc: int = 1) -> None:
    """Mark the online dashboard run as failed/finished. Never raises."""
    try:
        from src.utils import tracking

        if code:
            tracking.fail(code, message)
        else:
            tracking.finish(exit_code=rc)
    except Exception:  # noqa: BLE001
        pass
