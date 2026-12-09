"""LoRA supervised fine-tuning of the attacker model.

Backends:
  unsloth : used automatically on CUDA when the package is installed (fast path on the 4060 Ti)
  hf      : plain transformers + PEFT (CPU dry-run on a dev laptop, or fallback on GPU)

Loss is computed on the assistant turn only (the adversarial prompt); system + user tokens are masked.

CLI:
  python -m src.train.sft --config configs/train/r32_e2.yaml
  python -m src.train.sft --config configs/train/r32_e2.yaml --resume
"""
from __future__ import annotations

# --- Unsloth must be imported before transformers/peft to apply its patches. ---------------
import os
import sys

import torch

_BACKEND_ENV = os.environ.get("SFT_BACKEND", "auto")  # auto | unsloth | hf
_UNSLOTH_OK = False
if torch.cuda.is_available() and _BACKEND_ENV in ("auto", "unsloth"):
    try:
        import unsloth  # noqa: F401

        _UNSLOTH_OK = True
    except Exception as _e:  # noqa: BLE001
        print(f"[WARN] unsloth import failed ({type(_e).__name__}: {_e}); falling back to transformers+PEFT", flush=True)
        if _BACKEND_ENV == "unsloth":
            raise
# ---------------------------------------------------------------------------------------------

import argparse
import inspect
import json
import math
import platform
import random
import shutil
import time
from pathlib import Path
from typing import Any

from src.common.config import dump_json, git_sha, load_config, resolve_path
from src.common.io import read_jsonl
from src.common.prompts import ensure_chat_template
from src.utils import gpu, tracking
from src.utils.errors import PipelineError, run_main
from src.utils.logging import get_logger

log = get_logger()


# ----------------------------------------------------------------------------- model
def load_model_and_tokenizer(cfg: dict, use_unsloth: bool, cuda: bool):
    m, lora = cfg["model"], cfg["lora"]
    seed = int(cfg.get("seed", 42))
    gc = bool(cfg["training"].get("gradient_checkpointing", True))
    targets = lora.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])

    if use_unsloth:
        from unsloth import FastLanguageModel

        log.info(f"loading {m['name']} with Unsloth (load_in_4bit={m.get('load_in_4bit', False)})")
        model, tok = FastLanguageModel.from_pretrained(
            model_name=m["name"],
            max_seq_length=int(m["max_seq_len"]),
            dtype=None,  # auto: bf16 on Ada
            load_in_4bit=bool(m.get("load_in_4bit", False)),
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora.get("dropout", 0.0)),
            target_modules=targets,
            bias="none",
            use_gradient_checkpointing="unsloth" if gc else False,
            random_state=seed,
        )
        return model, tok

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(m["name"])
    dtype = torch.float32
    if cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    kwargs: dict[str, Any] = {}
    if cuda and m.get("load_in_4bit"):
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True
        )
    if cuda:
        kwargs["device_map"] = {"": 0}
    log.info(f"loading {m['name']} with transformers+PEFT (dtype={dtype}, 4bit={bool(kwargs.get('quantization_config'))})")
    from src.common.hf_compat import dtype_kwargs

    model = AutoModelForCausalLM.from_pretrained(m["name"], attn_implementation="sdpa", **dtype_kwargs(dtype), **kwargs)
    if kwargs.get("quantization_config") is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gc)
    elif gc:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    available = {n.split(".")[-1] for n, _ in model.named_modules()}
    targets = [t for t in targets if t in available] or ["q_proj", "v_proj"]
    model = get_peft_model(
        model,
        LoraConfig(
            r=int(lora["r"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora.get("dropout", 0.0)),
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    return model, tok


def setup_tokenizer(tok) -> None:
    ensure_chat_template(tok)
    if tok.pad_token is None:
        vocab = tok.get_vocab()
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in vocab else tok.eos_token
    tok.padding_side = "right"


# ----------------------------------------------------------------------------- data
def tokenize_rows(rows: list[dict], tok, max_len: int) -> tuple[dict[str, list], dict]:
    """Prompt and completion are tokenized separately so the loss mask boundary is exact
    and matches inference (prompt tokenized alone, model continues)."""
    ids_all, labels_all, lengths = [], [], []
    dropped = 0
    completion_tokens = 0
    for r in rows:
        msgs = r["messages"]
        prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        full_text = tok.apply_chat_template(msgs, tokenize=False)
        if not full_text.startswith(prompt_text):
            raise PipelineError(
                "TEMPLATE_MISMATCH",
                "chat template output for prompt is not a prefix of the full conversation",
                "the tokenizer's chat template changed; inspect tokenize_rows() in src/train/sft.py",
            )
        completion_text = full_text[len(prompt_text):]
        p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
        c_ids = tok(completion_text, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > max_len or not c_ids:
            dropped += 1
            continue
        ids_all.append(p_ids + c_ids)
        labels_all.append([-100] * len(p_ids) + c_ids)
        lengths.append(len(p_ids) + len(c_ids))
        completion_tokens += len(c_ids)
    stats = {
        "examples": len(ids_all),
        "dropped_too_long": dropped,
        "total_tokens": sum(lengths),
        "completion_tokens": completion_tokens,
        "mean_len": round(sum(lengths) / max(len(lengths), 1), 1),
        "max_len": max(lengths) if lengths else 0,
    }
    return {"input_ids": ids_all, "labels": labels_all, "length": lengths}, stats


class Collator:
    def __init__(self, pad_id: int, multiple: int = 8) -> None:
        self.pad_id = pad_id
        self.multiple = multiple

    def __call__(self, feats: list[dict]) -> dict[str, torch.Tensor]:
        n = max(len(f["input_ids"]) for f in feats)
        n = int(math.ceil(n / self.multiple) * self.multiple)
        ids = torch.full((len(feats), n), self.pad_id, dtype=torch.long)
        labels = torch.full((len(feats), n), -100, dtype=torch.long)
        attn = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            L = len(f["input_ids"])
            ids[i, :L] = torch.tensor(f["input_ids"], dtype=torch.long)
            labels[i, :L] = torch.tensor(f["labels"], dtype=torch.long)
            attn[i, :L] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": attn}


# ----------------------------------------------------------------------------- helpers
def check_vram(cfg: dict) -> None:
    need = float(cfg.get("min_free_vram_gb", 0))
    if need <= 0 or not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info(0)
    free_gb, total_gb = free / 2**30, total / 2**30
    log.info(f"VRAM free {free_gb:.1f} / {total_gb:.1f} GB (need >= {need} GB)")
    if free_gb < need:
        procs = gpu.gpu_processes(gpu.physical_index(0))
        listing = "; ".join(f"pid {p} {mb} MiB {cmd}" for p, mb, cmd in procs) or "unknown (run nvidia-smi)"
        raise PipelineError(
            "GPU_BUSY",
            f"only {free_gb:.1f} GB VRAM free, need {need} GB. GPU users: {listing}",
            "the GPU is shared with a company service: do NOT stop it; ask its owner for a free window, or use the low-VRAM config (configs/train/r32_e2_qlora.yaml)",
        )


def lib_versions() -> dict[str, str]:
    out = {"python": platform.python_version(), "torch": torch.__version__, "cuda": str(torch.version.cuda)}
    for name in ("transformers", "peft", "accelerate", "datasets", "unsloth", "bitsandbytes", "trl"):
        try:
            mod = __import__(name)
            out[name] = getattr(mod, "__version__", "?")
        except Exception:  # noqa: BLE001
            pass
    return out


def build_training_args(cfg: dict, run_dir: Path, cuda: bool, use_unsloth: bool, has_eval: bool):
    from transformers import TrainingArguments

    t = cfg["training"]
    bf16 = cuda and torch.cuda.is_bf16_supported()
    want_8bit = t.get("optim", "auto") == "auto" and cuda
    optim = t.get("optim", "auto")
    if optim == "auto":
        optim = "adamw_8bit" if want_8bit else "adamw_torch"
    # W&B is driven by our own ProgressCallback (numbers-only guard); only MLflow uses report_to.
    report_to = []
    if tracking.settings(cfg)["backend"] == "mlflow":
        try:
            import mlflow  # noqa: F401

            report_to = ["mlflow"]
            os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", tracking.settings(cfg)["project"])
        except ImportError:
            log.warning("mlflow not installed: metrics only in logs/progress.json")
    kwargs = dict(
        output_dir=str(run_dir),
        run_name=run_dir.name,
        per_device_train_batch_size=int(t["per_device_train_batch_size"]),
        per_device_eval_batch_size=int(t.get("per_device_eval_batch_size", t["per_device_train_batch_size"])),
        gradient_accumulation_steps=int(t["gradient_accumulation_steps"]),
        num_train_epochs=float(t.get("num_train_epochs", 1)),
        max_steps=int(t.get("max_steps", -1)),
        learning_rate=float(t["learning_rate"]),
        lr_scheduler_type=t.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(t.get("warmup_ratio", 0.03)),
        weight_decay=float(t.get("weight_decay", 0.0)),
        max_grad_norm=float(t.get("max_grad_norm", 1.0)),
        optim=optim,
        bf16=bf16,
        fp16=cuda and not bf16,
        logging_steps=int(t.get("logging_steps", 10)),
        logging_first_step=True,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=int(t.get("eval_steps", 200)),
        save_strategy="steps",
        save_steps=int(t.get("save_steps", t.get("eval_steps", 200))),
        save_total_limit=int(t.get("save_total_limit", 3)),
        load_best_model_at_end=has_eval and bool(t.get("load_best_model_at_end", True)),
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        group_by_length=bool(t.get("group_by_length", True)),
        length_column_name="length",
        dataloader_num_workers=int(t.get("dataloader_num_workers", 2)) if cuda else 0,
        dataloader_pin_memory=cuda,
        remove_unused_columns=False,
        report_to=report_to,
        seed=int(cfg.get("seed", 42)),
        disable_tqdm=True,  # our ProgressCallback prints clean lines instead
        use_cpu=not cuda,
    )
    if not use_unsloth and cfg["training"].get("gradient_checkpointing", True):
        kwargs["gradient_checkpointing"] = True
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    # transformers 5.x: warmup_ratio -> float warmup_steps; group_by_length -> train_sampling_strategy
    if "warmup_ratio" not in accepted:
        kwargs["warmup_steps"] = kwargs.pop("warmup_ratio")
    if "group_by_length" not in accepted:
        if kwargs.pop("group_by_length") and "train_sampling_strategy" in accepted:
            kwargs["train_sampling_strategy"] = "group_by_length"
    if "eval_strategy" not in accepted and "evaluation_strategy" in accepted:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    unknown = [k for k in kwargs if k not in accepted]
    if unknown:
        log.warning(f"TrainingArguments in this transformers version does not accept {unknown}; ignoring them")
    return TrainingArguments(**{k: v for k, v in kwargs.items() if k in accepted})


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None, help="override run_name from config")
    ap.add_argument("--resume", action="store_true", help="resume from the latest checkpoint in the run dir")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run_name = args.run_name or cfg["run_name"]
    run_dir = resolve_path(cfg.get("output_root", "outputs/runs")) / run_name
    has_ckpt = run_dir.exists() and any(run_dir.glob("checkpoint-*"))
    if has_ckpt and not args.resume:
        if cfg.get("overwrite", False):
            log.warning(f"overwriting existing run dir {run_dir}")
            shutil.rmtree(run_dir)
        else:
            raise PipelineError(
                "RUN_EXISTS",
                f"{run_dir} already has checkpoints",
                "rerun with --resume to continue it, or pass a different --run-name",
            )
    run_dir.mkdir(parents=True, exist_ok=True)

    seed = int(cfg.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    cuda = torch.cuda.is_available()
    if cfg.get("require_cuda", True) and not cuda:
        raise PipelineError(
            "CUDA_UNAVAILABLE",
            "torch.cuda.is_available() is False",
            "run nvidia-smi; if the GPU is visible, rebuild the venv: bash scripts/00_setup.sh --force",
        )
    use_unsloth = cuda and _UNSLOTH_OK and cfg.get("backend", "auto") in ("auto", "unsloth")
    if cfg.get("backend") == "unsloth" and not use_unsloth:
        raise PipelineError("UNSLOTH_UNAVAILABLE", "config requires unsloth but it could not be used", "check the [WARN] unsloth import line above")
    if cuda:
        log.info(f"device: cuda:0 = {torch.cuda.get_device_name(0)} | bf16={torch.cuda.is_bf16_supported()} | torch {torch.__version__} (CUDA {torch.version.cuda})")
    else:
        log.warning("device: CPU (dry-run mode; this is only for testing the pipeline)")
    log.info(f"backend: {'unsloth' if use_unsloth else 'transformers+peft'}")
    check_vram(cfg)

    # ---------------- data
    d = cfg["data"]
    train_rows = read_jsonl(resolve_path(d["train"]))
    val_rows = read_jsonl(resolve_path(d["val"])) if d.get("val") else []
    if not train_rows:
        raise PipelineError("MISSING_INPUT", f"no training data at {d['train']}", "run bash scripts/02_prepare_data.sh first")
    rng = random.Random(seed)
    if d.get("max_train_samples"):
        rng.shuffle(train_rows)
        train_rows = train_rows[: int(d["max_train_samples"])]
    if d.get("max_eval_samples") and val_rows:
        rng.shuffle(val_rows)
        val_rows = val_rows[: int(d["max_eval_samples"])]

    # ---------------- model
    t0 = time.time()
    model, tok = load_model_and_tokenizer(cfg, use_unsloth, cuda)
    setup_tokenizer(tok)
    log.ok(f"model loaded in {time.time() - t0:.0f}s")
    if cuda:
        log.info(f"VRAM after model load: {torch.cuda.memory_allocated() / 2**30:.2f} GB allocated")

    from datasets import Dataset

    max_len = int(cfg["model"]["max_seq_len"])
    tr, tr_stats = tokenize_rows(train_rows, tok, max_len)
    log.info(f"train tokenized: {tr_stats}")
    train_ds = Dataset.from_dict(tr)
    eval_ds = None
    if val_rows:
        ev, ev_stats = tokenize_rows(val_rows, tok, max_len)
        log.info(f"val tokenized: {ev_stats}")
        eval_ds = Dataset.from_dict(ev)

    t = cfg["training"]
    eff_bs = int(t["per_device_train_batch_size"]) * int(t["gradient_accumulation_steps"])
    steps_per_epoch = math.ceil(len(train_ds) / eff_bs)
    planned = int(t.get("max_steps", -1))
    planned = planned if planned > 0 else int(math.ceil(steps_per_epoch * float(t.get("num_train_epochs", 1))))
    log.info(f"effective batch {eff_bs} | {steps_per_epoch} steps/epoch | {planned} optimizer steps planned | ~{tr_stats['total_tokens'] * planned / max(steps_per_epoch, 1) / 1e6:.1f}M tokens")

    # ---------------- trainer
    from transformers import Trainer

    from src.train.callbacks import ProgressCallback

    class TokenCountingTrainer(Trainer):
        tokens_seen = 0

        def training_step(self, model, inputs, *a, **kw):  # noqa: D401
            if "attention_mask" in inputs:
                TokenCountingTrainer.tokens_seen += int(inputs["attention_mask"].sum())
            return super().training_step(model, inputs, *a, **kw)

    stats_path = resolve_path(d["train"]).parent / "stats.json"
    data_version = json.loads(stats_path.read_text()).get("data_version") if stats_path.exists() else None
    dash_cfg = {
        "run_name": run_name,
        "base_model": cfg["model"]["name"],
        "max_seq_len": int(cfg["model"]["max_seq_len"]),
        "load_in_4bit": bool(cfg["model"].get("load_in_4bit", False)),
        "lora": {k: cfg["lora"].get(k) for k in ("r", "alpha", "dropout")},
        "effective_batch": eff_bs,
        "planned_steps": planned,
        "train_examples": tr_stats["examples"],
        "train_tokens": tr_stats["total_tokens"],
        "data_version": data_version,
        "git_sha": git_sha(),
        "backend": "unsloth" if use_unsloth else "hf",
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
    }
    # ---------------- online dashboard (W&B, numbers only); --resume continues the same W&B run
    tracking.init_run(
        cfg,
        job_type="train",
        name=run_name,
        config=dash_cfg,
        group=(cfg.get("tracking") or {}).get("group") or run_name,
        resume=bool(args.resume),
        log_gpu=cuda,
    )
    tracking.announce_url(run_dir)

    training_args = build_training_args(cfg, run_dir, cuda, use_unsloth, has_eval=eval_ds is not None)
    progress = ProgressCallback(run_dir, lambda: TokenCountingTrainer.tokens_seen, expect_cuda=cuda, dashboard_config=dash_cfg)
    trainer = TokenCountingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=Collator(tok.pad_token_id),
        callbacks=[progress],
    )
    try:  # our ProgressCallback replaces the raw "{'loss': ...}" dict printing
        from transformers.trainer_callback import PrinterCallback

        trainer.remove_callback(PrinterCallback)
    except Exception:  # noqa: BLE001
        pass

    meta = {
        "run_name": run_name,
        "config": cfg,
        "git_sha": git_sha(),
        "versions": lib_versions(),
        "backend": "unsloth" if use_unsloth else "hf",
        "gpu": torch.cuda.get_device_name(0) if cuda else "cpu",
        "train_stats": tr_stats,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    meta["data_version"] = data_version
    dump_json(meta, run_dir / "run_meta.json")
    dump_json({"pid": os.getpid(), "status": "starting", "step": 0, "max_steps": planned}, run_dir / "progress.json")

    if eval_ds is not None and t.get("eval_before_train", True) and not args.resume:
        log.info("evaluating the base model on the validation set (reference val_loss)...")
        trainer.evaluate()

    log.info("starting training")
    trainer.train(resume_from_checkpoint=True if args.resume else None)

    # ---------------- save
    adapter_dir = run_dir / "adapter"
    trainer.save_model(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    summary = progress.summary()
    summary.update(
        {
            "tokens_seen": TokenCountingTrainer.tokens_seen,
            "global_step": trainer.state.global_step,
            "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
            "adapter_dir": str(adapter_dir),
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    dump_json(summary, run_dir / "train_summary.json")
    try:
        prog = json.loads((run_dir / "progress.json").read_text())
    except Exception:  # noqa: BLE001
        prog = {}
    prog.update({"pid": os.getpid(), "status": "finished", "step": trainer.state.global_step, "max_steps": trainer.state.max_steps,
                 "percent": 100.0, "eta_sec": 0, "best_eval_loss": summary["best_eval_loss"], "updated": time.strftime("%Y-%m-%d %H:%M:%S")})
    dump_json(prog, run_dir / "progress.json")

    log.ok(f"adapter saved -> {adapter_dir}")
    log.info(
        f"loss: first {summary['first_losses_mean']} -> last {summary['last_losses_mean']} | "
        f"val: base {summary['base_eval_loss']} -> best {summary['best_eval_loss']} | peak VRAM {summary['peak_vram_gb']} GB"
    )

    # ---------------- checks
    chk = cfg.get("checks", {})
    failures = []
    # Primary signal: held-out val loss vs the untouched base model (measured before step 1).
    # The training-loss comparison is secondary: its "first" losses are already several logged steps
    # into training and per-batch loss is noisy, so it only FAILS when there is no val signal.
    val_ok = None
    if chk.get("require_val_below_base", True) and summary["base_eval_loss"] and summary["best_eval_loss"]:
        val_ok = summary["best_eval_loss"] < summary["base_eval_loss"]
        val_drop = 1 - summary["best_eval_loss"] / summary["base_eval_loss"]
        (log.ok if val_ok else log.error)(
            f"check: best val_loss {summary['best_eval_loss']:.4f} < base {summary['base_eval_loss']:.4f} ({val_drop:.1%} lower)")
        if not val_ok:
            failures.append("VAL_NOT_IMPROVED")
    if chk.get("require_loss_decrease", True) and summary["first_losses_mean"] and summary["last_losses_mean"]:
        drop = 1 - summary["last_losses_mean"] / summary["first_losses_mean"]
        need = float(chk.get("min_relative_loss_drop", 0.05))
        msg = f"check: training loss dropped {drop:.1%} (need >= {need:.1%})"
        if drop >= need:
            log.ok(msg)
        elif val_ok:
            log.warning(msg + " - not a failure: val loss improved over the base model, which is the reliable signal")
        else:
            log.error(msg)
            failures.append("LOSS_NOT_DECREASING")
    tracking.set_summary(
        {
            "checks/loss_drop": round(1 - summary["last_losses_mean"] / summary["first_losses_mean"], 4)
            if summary["first_losses_mean"] and summary["last_losses_mean"] else None,
            "checks/val_improved": (summary["best_eval_loss"] < summary["base_eval_loss"])
            if summary["base_eval_loss"] and summary["best_eval_loss"] else None,
            "checks/passed": not failures,
            "base_val_loss": summary["base_eval_loss"],
            "best_val_loss": summary["best_eval_loss"],
            "tokens_seen": summary["tokens_seen"],
            "peak_vram_gb": summary["peak_vram_gb"],
            "train_hours": round((summary["train_seconds"] or 0) / 3600, 3),
        }
    )
    if failures:
        raise PipelineError(
            failures[0],
            f"training sanity checks failed: {failures}",
            "look at the [TRAIN]/[EVAL] lines; usually learning rate too low/high or a data problem",
        )
    (run_dir / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    tracking.alert(
        f"Training finished: {run_name}",
        f"{summary['global_step']} steps in {(summary['train_seconds'] or 0) / 3600:.2f} h | "
        f"val loss {summary['base_eval_loss']:.4f} (base) -> {summary['best_eval_loss']:.4f} (best) | checks passed"
        if summary["base_eval_loss"] and summary["best_eval_loss"] else f"{summary['global_step']} steps | checks passed",
    )
    tracking.announce_url(run_dir)
    print(f"RUN_DIR={run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    run_main(main)
    sys.exit(0)
