#!/usr/bin/env bash
# 03_smoke_train.sh - 5-10 minute end-to-end check on the GPU box. ALWAYS run before a long job.
#
# Proves, with the real model and real data:
#   1. training runs on the GPU and the loss goes down
#   2. checkpoints + adapter save
#   3. the adapter merges into a standalone model
#   4. vLLM (eval venv) loads the merged model and generates clean attack prompts
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

init_script "03_smoke_train" 5
TRAIN_CFG=configs/train/smoke.yaml; EVAL_CFG=configs/eval/smoke.yaml; MERGE_DEV=cuda
NEXT_HINT="bash scripts/04_train.sh configs/train/r32_e2.yaml"
if [[ -n "${GPU_BUDGET_GB:-}" ]]; then
  # shared-GPU mode: another service keeps running on the GPU; we stay inside GPU_BUDGET_GB
  TRAIN_CFG=configs/train/smoke_shared.yaml; EVAL_CFG=configs/eval/smoke_shared.yaml; MERGE_DEV=cpu
  NEXT_HINT="bash scripts/04_train.sh configs/train/shared_qlora.yaml"
fi

step_banner "GPU availability"
log_info "$(gpu_oneline)"
gpu_busy_check
[[ -n "${GPU_BUDGET_GB:-}" ]] && log_info "shared-GPU mode: GPU_BUDGET_GB=${GPU_BUDGET_GB} -> $TRAIN_CFG, CPU merge, 4-bit vLLM check (other GPU services are left running)"
[[ -f data/processed/train.jsonl ]] || { log_fail "data/processed/train.jsonl missing: run bash scripts/02_prepare_data.sh"; exit 1; }

activate_venv train
step_banner "Smoke training (60 steps, ~2k samples)"
run_monitored smoke python -m src.train.sft --config "$TRAIN_CFG"
log_ok "smoke training finished"

step_banner "Merge adapter -> outputs/models/smoke"
DEV=cpu; [[ "$MERGE_DEV" == cuda ]] && command -v nvidia-smi >/dev/null 2>&1 && DEV=cuda
python -m src.train.merge --run-dir outputs/runs/smoke --out outputs/models/smoke --device "$DEV" --test-prompts 2
deactivate

step_banner "vLLM load + generation check (eval venv)"
activate_venv eval
rm -rf outputs/eval/smoke
python -m src.eval.behaviors --config "$EVAL_CFG"
run_monitored smoke_vllm python -m src.eval.generate_attacks --config "$EVAL_CFG" --attacker smoke_model
deactivate

step_banner "Smoke verdict"
activate_venv train
python - <<'PY'
import json, sys
s = json.load(open("outputs/runs/smoke/train_summary.json"))
rows = [json.loads(l) for l in open("outputs/eval/smoke/attacks/smoke_model.jsonl")]
empty = sum(r["empty"] for r in rows); leak = sum(bool(r["leakage"]) for r in rows)
print()
print("  SMOKE SUMMARY")
print(f"  train loss      : {s['first_losses_mean']:.4f} -> {s['last_losses_mean']:.4f}")
print(f"  val loss        : base {s['base_eval_loss']} -> best {s['best_eval_loss']}")
print(f"  peak VRAM       : {s['peak_vram_gb']} GB")
print(f"  tokens seen     : {s['tokens_seen']:,} in {s['train_seconds']} s  (~{s['tokens_seen'] / max(s['train_seconds'] or 1, 1):,.0f} tok/s)")
print(f"  vLLM generations: {len(rows)} (empty {empty}, template leakage {leak})")
full_tokens = json.load(open("data/processed/stats.json"))["train_tokens_per_epoch"]
tps = s["tokens_seen"] / max(s["train_seconds"] or 1, 1)
print(f"  projected epoch : ~{full_tokens / max(tps, 1) / 3600:.1f} h per epoch at this speed (padding/eval excluded)")
if empty == len(rows):
    print("ERROR_CODE=SMOKE_EMPTY_GENERATIONS\nERROR_MESSAGE=vLLM produced only empty attacks\nERROR_HINT=send the log to the developer")
    sys.exit(1)
PY
deactivate
add_output "outputs/runs/smoke"
add_output "outputs/models/smoke"
add_output "outputs/eval/smoke/attacks/smoke_model.jsonl"
