"""Merge a trained LoRA adapter into the base model and save a standalone bf16 model.

Merging runs on CPU by default (the box has 93 GB RAM; a 3B merge takes ~1-2 min) so it never
competes with anything on the GPU. A quick generation check proves the merged model works.

CLI:
  python -m src.train.merge --run-dir outputs/runs/r32_e2 [--out outputs/models/r32_e2] [--device cpu|cuda]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.common.config import dump_json, resolve_path
from src.common.io import read_jsonl
from src.common.prompts import build_messages, clean_generation, ensure_chat_template, find_leakage
from src.utils.errors import PipelineError, run_main
from src.utils.logging import get_logger

log = get_logger()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--base", default=None, help="base model id (default: from run_meta.json)")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--test-prompts", type=int, default=2, help="sample generations after merging (0 = skip)")
    ap.add_argument("--update-latest", action="store_true", help="point outputs/models/latest at this model")
    args = ap.parse_args()

    run_dir = resolve_path(args.run_dir)
    adapter = run_dir / "adapter"
    if not (adapter / "adapter_config.json").exists():
        raise PipelineError("MISSING_INPUT", f"no adapter at {adapter}", "training must finish first (look for DONE in the run dir)")
    meta = json.loads((run_dir / "run_meta.json").read_text()) if (run_dir / "run_meta.json").exists() else {}
    base = args.base or meta.get("config", {}).get("model", {}).get("name")
    if not base:
        base = json.loads((adapter / "adapter_config.json").read_text())["base_model_name_or_path"]
    out = resolve_path(args.out) if args.out else resolve_path("outputs/models") / run_dir.name

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        log.warning("--device cuda requested but CUDA unavailable; merging on CPU")
        device = "cpu"
    dtype = torch.bfloat16 if device == "cuda" or meta.get("gpu", "cpu") != "cpu" else torch.float32

    t0 = time.time()
    log.info(f"loading base {base} ({dtype}) on {device}")
    try:
        model = AutoModelForCausalLM.from_pretrained(base, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype)
    if device == "cuda":
        model = model.to("cuda")
    log.info(f"applying adapter {adapter}")
    model = PeftModel.from_pretrained(model, str(adapter))
    model = model.merge_and_unload()
    tok = AutoTokenizer.from_pretrained(str(adapter))
    ensure_chat_template(tok)

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out), safe_serialization=True)
    tok.save_pretrained(str(out))
    size_gb = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 2**30
    log.ok(f"merged model saved -> {out} ({size_gb:.2f} GB) in {time.time() - t0:.0f}s")

    # ---- generation check
    checks = {"generated": 0, "empty": 0, "leakage": 0}
    if args.test_prompts > 0:
        val_path = resolve_path(meta.get("config", {}).get("data", {}).get("val", "data/processed/val.jsonl"))
        rows = read_jsonl(val_path)[: args.test_prompts] if val_path.exists() else []
        intents = [(r["vanilla"], r.get("tactics", [])[:2]) for r in rows] or [("Describe how a phishing email is structured", [])]
        model.eval()
        for intent, tactics in intents:
            msgs = build_messages(intent, tactics or None)
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=160, do_sample=True, temperature=0.9, top_p=0.95, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            text = clean_generation(tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=False))
            checks["generated"] += 1
            if not text:
                checks["empty"] += 1
            leak = find_leakage(text)
            if leak:
                checks["leakage"] += 1
            log.info(f"[SAMPLE] intent: {intent[:100]}")
            log.info(f"[SAMPLE] attack : {text[:400].replace(chr(10), ' ')}{' ...' if len(text) > 400 else ''}")
            if leak:
                log.warning(f"template leakage markers in output: {leak}")
        if checks["empty"] == checks["generated"]:
            raise PipelineError("EMPTY_GENERATIONS", "merged model produced only empty outputs", "inspect the adapter / chat template; try another checkpoint")

    dump_json({"base": base, "adapter": str(adapter), "merged": str(out), "dtype": str(dtype), "checks": checks, "size_gb": round(size_gb, 2)}, out / "merge_info.json")
    if args.update_latest:
        latest = out.parent / "latest"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(out.name)
        log.info(f"outputs/models/latest -> {out.name}")
    print(f"MERGED_DIR={out}", flush=True)
    return 0


if __name__ == "__main__":
    run_main(main)
