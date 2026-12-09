#!/usr/bin/env bash
# 01_preflight.sh - is this machine ready? GPU visible, VRAM free, GPU actually computes,
# packages import, disk/RAM OK, Hugging Face access granted.
#
#   bash scripts/01_preflight.sh                 # both venvs
#   bash scripts/01_preflight.sh --only train
#   MIN_FREE_VRAM_GB=10 bash scripts/01_preflight.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

ONLY=""
[[ "${1:-}" == "--only" ]] && ONLY="${2:-}"
# shared-GPU mode (GPU_BUDGET_GB in .env): only require what our jobs will use
MIN_VRAM="${MIN_FREE_VRAM_GB:-${GPU_BUDGET_GB:-13}}"

init_script "01_preflight" 3
NEXT_HINT="bash scripts/03_smoke_train.sh   (needs data/processed from 02_prepare_data.sh)"

step_banner "GPU snapshot"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi
  gpu_busy_check
else
  log_fail "nvidia-smi not found"
fi

if [[ -z "$ONLY" || "$ONLY" == "train" ]]; then
  step_banner "Training environment checks"
  activate_venv train
  python -m src.utils.preflight --venv train --min-free-vram-gb "$MIN_VRAM"
  deactivate
else
  step_banner "Training environment checks (skipped)"
fi

if [[ -z "$ONLY" || "$ONLY" == "eval" ]]; then
  step_banner "Evaluation environment checks"
  activate_venv eval
  # model repos referenced by the full eval config must be accessible too
  EXTRA=()
  for r in $(python -m src.eval.plan --config configs/eval/full.yaml model_repos); do EXTRA+=(--extra-repo "$r"); done
  python -m src.utils.preflight --venv eval --min-free-vram-gb "$MIN_VRAM" --no-bench ${EXTRA[@]+"${EXTRA[@]}"}
  deactivate
else
  step_banner "Evaluation environment checks (skipped)"
fi
