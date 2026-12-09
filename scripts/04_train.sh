#!/usr/bin/env bash
# 04_train.sh - full training run. Starts inside tmux so it survives SSH disconnects/closing the terminal.
#
#   bash scripts/04_train.sh configs/train/r32_e2.yaml                 # new run, in tmux
#   bash scripts/04_train.sh configs/train/r32_e2.yaml --resume        # continue from last checkpoint
#   bash scripts/04_train.sh configs/train/r32_e2.yaml --run-name r32_e2_v2
#   bash scripts/04_train.sh configs/train/r32_e2.yaml --foreground    # no tmux
#
# While it runs:  bash scripts/status.sh        (progress, ETA, GPU)
#                 tmux attach -t train-<run>    (live log; detach with Ctrl+b then d)
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/.."

CONFIG="${1:-}"
[[ -n "$CONFIG" ]] || { echo "usage: bash scripts/04_train.sh <configs/train/X.yaml> [--resume] [--run-name NAME] [--foreground]"; exit 2; }
shift
RESUME=0; RUN_NAME=""; FOREGROUND=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) RESUME=1 ;;
    --run-name) RUN_NAME="$2"; shift ;;
    --foreground) FOREGROUND=1 ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
  shift
done

if [[ -z "$RUN_NAME" ]]; then
  [[ -f "$CONFIG" ]] || { echo "[FAIL] config not found: $CONFIG"; exit 1; }
  RUN_NAME=$(grep -E '^run_name:' "$CONFIG" | awk '{print $2}' || true)
  RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .yaml)}"
fi

# ---------------------------------------------------------------- tmux launcher
if [[ $FOREGROUND -eq 0 && -z "${TMUX:-}" ]] && command -v tmux >/dev/null 2>&1; then
  SESSION="train-${RUN_NAME}"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "[FAIL] a tmux session '$SESSION' already exists (training may still be running)."
    echo "       check: bash scripts/status.sh   |   attach: tmux attach -t $SESSION"
    exit 1
  fi
  ARGS=("$CONFIG" --foreground --run-name "$RUN_NAME")
  [[ $RESUME -eq 1 ]] && ARGS+=(--resume)
  printf -v CMD '%q ' bash "$HERE/04_train.sh" "${ARGS[@]}"
  tmux new-session -d -s "$SESSION" "$CMD; echo; echo '[training script exited - press Enter to close this tmux window]'; read -r"
  echo
  echo "  Training launched in tmux session: $SESSION"
  echo "  run name : $RUN_NAME"
  echo
  echo "  watch progress : bash scripts/status.sh            (anytime, from any terminal)"
  echo "  live log       : tmux attach -t $SESSION           (detach: Ctrl+b then d - training keeps running)"
  echo "  stop training  : tmux send-keys -t $SESSION C-c    (resume later with --resume)"
  echo
  exit 0
fi

# ---------------------------------------------------------------- the actual run
source "$HERE/lib/common.sh"
init_script "04_train_${RUN_NAME}" 3
NEXT_HINT="bash scripts/05_merge.sh outputs/runs/${RUN_NAME}"

step_banner "Pre-run checks"
[[ -f "$CONFIG" ]] || { log_fail "config not found: $CONFIG"; exit 1; }
[[ -f data/processed/train.jsonl ]] || { log_fail "data/processed/train.jsonl missing: run bash scripts/02_prepare_data.sh"; exit 1; }
[[ -f outputs/runs/smoke/DONE ]] || log_warn "smoke test has not passed on this box (outputs/runs/smoke/DONE missing). Strongly recommended: bash scripts/03_smoke_train.sh"
log_info "config: $CONFIG | run: $RUN_NAME | resume: $RESUME"
log_info "$(gpu_oneline)"
gpu_busy_check
activate_venv train

step_banner "Training"
SFT_ARGS=(--config "$CONFIG" --run-name "$RUN_NAME")
[[ $RESUME -eq 1 ]] && SFT_ARGS+=(--resume)
run_monitored "train_${RUN_NAME}" python -m src.train.sft "${SFT_ARGS[@]}"

step_banner "Training summary"
python - "outputs/runs/${RUN_NAME}" <<'PY'
import json, sys
d = sys.argv[1]
s = json.load(open(f"{d}/train_summary.json"))
print()
print("  TRAINING SUMMARY")
print(f"  steps           : {s['global_step']}")
print(f"  train loss      : {s['first_losses_mean']:.4f} -> {s['last_losses_mean']:.4f}")
print(f"  val loss        : base {s['base_eval_loss']} -> best {s['best_eval_loss']}")
print(f"  best checkpoint : {s['best_checkpoint']}")
print(f"  peak VRAM       : {s['peak_vram_gb']} GB")
print(f"  time            : {s['train_seconds'] / 3600:.2f} h, {s['tokens_seen'] / max(s['train_seconds'], 1):,.0f} tok/s")
print(f"  adapter         : {s['adapter_dir']}")
PY
add_output "outputs/runs/${RUN_NAME}"
