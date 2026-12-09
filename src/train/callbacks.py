"""Training callbacks that make the run observable from the terminal.

ProgressCallback prints one line per logging step:
  [TRAIN] step 1200/5100 (23.5%) | epoch 0.47 | loss 1.213 | lr 1.9e-04 | gnorm 0.41 | 3,850 tok/s |
          GPU 97% util, 14.1/16.0 GB, 71C, 160W | peak 13.2 GB | elapsed 0:52:10 | ETA 2:48:03
and writes <run_dir>/progress.json (read by scripts/status.sh).

It also:
  - asserts on train start that the model is really on the GPU (no silent CPU fallback)
  - aborts with a clear error on NaN/inf or exploding loss
  - prints validation loss vs. best-so-far after every evaluation
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path

from transformers import TrainerCallback

from src.common.config import dump_json
from src.utils import gpu, tracking
from src.utils.errors import PipelineError
from src.utils.logging import get_logger

log = get_logger()


def _hms(seconds: float) -> str:
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


class ProgressCallback(TrainerCallback):
    def __init__(self, run_dir: Path, token_counter, expect_cuda: bool, loss_explode_factor: float = 4.0,
                 dashboard_config: dict | None = None) -> None:
        self.dashboard_config = dashboard_config or {}
        self._dash_ready = False
        self._milestones_sent: set[int] = set()
        self.run_dir = Path(run_dir)
        self.token_counter = token_counter  # callable -> total tokens seen so far
        self.expect_cuda = expect_cuda
        self.loss_explode_factor = loss_explode_factor
        self.t_start = None
        self.start_step = 0
        self.last_t = None
        self.last_tokens = 0
        self.first_losses: list[float] = []
        self.losses: list[tuple[int, float]] = []
        self.eval_losses: list[tuple[int, float]] = []
        self.best_eval = math.inf
        self.base_eval_loss: float | None = None
        self.gpu_index = gpu.physical_index(0)

    # ------------------------------------------------------------------ dashboard
    def _dashboard(self) -> None:
        """One-time dashboard bookkeeping once the tracking run exists."""
        if self._dash_ready or tracking.active() is None:
            return
        self._dash_ready = True
        tracking.announce_url(self.run_dir)

    # ------------------------------------------------------------------ start
    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.t_start = self.last_t = time.time()
        self.start_step = state.global_step
        self.last_tokens = self.token_counter()
        if model is not None:
            devices = {str(p.device) for p in model.parameters()}
            log.info(f"model parameter devices: {sorted(devices)}")
            if self.expect_cuda and not any(d.startswith("cuda") for d in devices):
                raise PipelineError(
                    "NOT_ON_GPU",
                    f"model parameters are on {sorted(devices)}, not on the GPU",
                    "torch cannot see the GPU or the model was loaded on CPU; run bash scripts/01_preflight.sh",
                )
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            log.info(f"trainable params: {trainable:,} / {total:,} ({100 * trainable / max(total, 1):.2f}%)")
        log.info(
            f"training: {state.max_steps} optimizer steps, logging every {args.logging_steps}, "
            f"eval every {args.eval_steps if args.eval_steps else 'epoch'} steps"
        )
        snap = gpu.snapshot(self.gpu_index)
        if snap:
            log.info(f"GPU at start: {snap.name} | {snap.short()}")
        self._dashboard()
        tracking.alert(
            f"Training started: {self.dashboard_config.get('run_name', self.run_dir.name)}",
            f"{state.max_steps} steps planned on {self.dashboard_config.get('gpu', '?')} (starting at step {state.global_step})",
        )

    # ------------------------------------------------------------------ log
    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" not in logs:
            return
        loss = float(logs["loss"])
        step = state.global_step
        if not math.isfinite(loss):
            raise PipelineError("NAN_LOSS", f"loss became {loss} at step {step}", "lower learning_rate (e.g. 1e-4) or check the data; resume from the last checkpoint")
        if len(self.first_losses) < 5:
            self.first_losses.append(loss)
        ref = min(self.first_losses) if self.first_losses else loss
        if len(self.losses) > 10 and loss > self.loss_explode_factor * ref:
            raise PipelineError("LOSS_EXPLODED", f"loss {loss:.3f} at step {step} is >{self.loss_explode_factor}x the initial loss {ref:.3f}", "lower learning_rate and rerun")
        self.losses.append((step, loss))

        now = time.time()
        tokens = self.token_counter()
        dt = max(now - self.last_t, 1e-6)
        tok_s = (tokens - self.last_tokens) / dt
        self.last_t, self.last_tokens = now, tokens

        elapsed = now - self.t_start
        done = max(step - self.start_step, 1)
        remaining = max(state.max_steps - step, 0)
        eta = elapsed / done * remaining
        pct = 100.0 * step / max(state.max_steps, 1)

        parts = [
            f"[TRAIN] step {step}/{state.max_steps} ({pct:.1f}%)",
            f"epoch {state.epoch:.2f}" if state.epoch is not None else "",
            f"loss {loss:.4f}",
            f"lr {float(logs.get('learning_rate', 0)):.2e}",
        ]
        if "grad_norm" in logs and logs["grad_norm"] is not None:
            parts.append(f"gnorm {float(logs['grad_norm']):.2f}")
        parts.append(f"{tok_s:,.0f} tok/s")
        snap = gpu.snapshot(self.gpu_index)
        peak_gb = None
        try:
            import torch

            if torch.cuda.is_available():
                peak_gb = torch.cuda.max_memory_allocated() / 2**30
        except Exception:  # noqa: BLE001
            pass
        if snap:
            parts.append(snap.short())
        if peak_gb is not None:
            parts.append(f"peak {peak_gb:.1f} GB")
        parts.append(f"elapsed {_hms(elapsed)}")
        parts.append(f"ETA {_hms(eta)}")
        log.info(" | ".join(p for p in parts if p))

        self._dashboard()
        tracking.log_metrics(
            {
                "train/loss": loss,
                "train/learning_rate": float(logs.get("learning_rate", 0) or 0),
                "train/grad_norm": float(logs["grad_norm"]) if logs.get("grad_norm") is not None else None,
                "train/epoch": float(state.epoch) if state.epoch is not None else None,
                "progress/percent": round(pct, 2),
                "progress/eta_hours": round(eta / 3600, 3),
                "progress/elapsed_hours": round(elapsed / 3600, 3),
                "perf/tokens_per_sec": round(tok_s, 1),
                "perf/peak_vram_gb": round(peak_gb, 2) if peak_gb is not None else None,
                "gpu/util_pct": snap.util_pct if snap else None,
                "gpu/mem_used_gb": round(snap.mem_used_mb / 1024, 2) if snap else None,
                "gpu/temp_c": snap.temp_c if snap else None,
            },
            step=step,
        )
        for m in (25, 50, 75):
            if pct >= m and m not in self._milestones_sent:
                self._milestones_sent.add(m)
                tracking.alert(
                    f"Training {m}%: {self.dashboard_config.get('run_name', self.run_dir.name)}",
                    f"step {step}/{state.max_steps} | loss {loss:.4f} | best val {self.best_eval if math.isfinite(self.best_eval) else 'n/a'} | ETA {_hms(eta)}",
                )

        dump_json(
            {
                "pid": os.getpid(),
                "status": "training",
                "step": step,
                "max_steps": state.max_steps,
                "percent": round(pct, 2),
                "epoch": state.epoch,
                "loss": loss,
                "best_eval_loss": None if math.isinf(self.best_eval) else self.best_eval,
                "tokens_per_sec": round(tok_s),
                "elapsed_sec": round(elapsed),
                "eta_sec": round(eta),
                "gpu": snap.short() if snap else None,
                "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            self.run_dir / "progress.json",
        )

    # ------------------------------------------------------------------ eval
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        metrics = metrics or {}
        if "eval_loss" not in metrics:
            return
        ev = float(metrics["eval_loss"])
        if state.global_step == 0 and self.base_eval_loss is None:
            self.base_eval_loss = ev
            log.info(f"[EVAL] step 0 (before training) val_loss {ev:.4f}  <- base model reference")
            self._dashboard()
            tracking.log_metrics({"eval/loss": ev, "eval/base_loss": ev}, step=state.global_step)
            tracking.update_config({"summary/base_val_loss": ev})
            return
        improved = ev < self.best_eval
        self.best_eval = min(self.best_eval, ev)
        self.eval_losses.append((state.global_step, ev))
        vs_base = f" | base {self.base_eval_loss:.4f}" if self.base_eval_loss is not None else ""
        log.info(
            f"[EVAL] step {state.global_step} val_loss {ev:.4f} | best {self.best_eval:.4f}"
            f"{' (new best)' if improved else ''}{vs_base}"
        )
        self._dashboard()
        metrics_out = {"eval/loss": ev, "eval/best_loss": self.best_eval}
        if self.base_eval_loss is not None:
            metrics_out["eval/base_loss"] = self.base_eval_loss
        tracking.log_metrics(metrics_out, step=state.global_step)
        tracking.update_config({"summary/best_val_loss": self.best_eval})

    def on_save(self, args, state, control, **kwargs):
        log.info(f"[CKPT] saved checkpoint-{state.global_step} in {args.output_dir}")

    def summary(self) -> dict:
        first = self.first_losses[0] if self.first_losses else None
        tail = [l for _, l in self.losses[-5:]]
        return {
            "first_loss": first,
            "first_losses_mean": sum(self.first_losses) / len(self.first_losses) if self.first_losses else None,
            "last_losses_mean": sum(tail) / len(tail) if tail else None,
            "base_eval_loss": self.base_eval_loss,
            "best_eval_loss": None if math.isinf(self.best_eval) else self.best_eval,
            "eval_history": self.eval_losses,
            "train_seconds": round(time.time() - self.t_start) if self.t_start else None,
        }
