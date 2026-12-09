#!/usr/bin/env bash
# 05_merge.sh - merge a trained LoRA adapter into a standalone model, test-generate,
# and (by default) point outputs/models/latest at it so the eval configs pick it up.
#
#   bash scripts/05_merge.sh outputs/runs/r32_e2
#   bash scripts/05_merge.sh outputs/runs/r32_e2 --no-latest
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

RUN_DIR="${1:-}"
[[ -n "$RUN_DIR" ]] || { echo "usage: bash scripts/05_merge.sh outputs/runs/<run> [--no-latest]"; exit 2; }
LATEST=(--update-latest)
[[ "${2:-}" == "--no-latest" ]] && LATEST=()
NAME=$(basename "$RUN_DIR")

init_script "05_merge_${NAME}" 2
NEXT_HINT="bash scripts/06_eval.sh configs/eval/quick.yaml   (then configs/eval/full.yaml)"

step_banner "Checks"
[[ -f "$RUN_DIR/adapter/adapter_config.json" ]] || { log_fail "no adapter in $RUN_DIR/adapter - did training finish? (look for $RUN_DIR/DONE)"; exit 1; }
[[ -f "$RUN_DIR/DONE" ]] || log_warn "$RUN_DIR/DONE missing: training may not have completed its sanity checks"
DEV=cpu
if command -v nvidia-smi >/dev/null 2>&1; then
  FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [[ "${FREE:-0}" -gt 9000 ]]; then DEV=cuda; else log_warn "only ${FREE} MiB VRAM free: merging on CPU (slower, still fine)"; fi
fi
log_info "merge device: $DEV"

activate_venv train
step_banner "Merge + test generation"
python -m src.train.merge --run-dir "$RUN_DIR" --out "outputs/models/${NAME}" --device "$DEV" --test-prompts 3 "${LATEST[@]}"
add_output "outputs/models/${NAME}"
