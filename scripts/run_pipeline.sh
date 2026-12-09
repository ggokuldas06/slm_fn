#!/usr/bin/env bash
# run_pipeline.sh - preflight -> data -> smoke test -> full training (in tmux). Stops at the first failure.
#
#   bash scripts/run_pipeline.sh                                  # trains configs/train/r32_e2.yaml
#   bash scripts/run_pipeline.sh configs/train/r16_e1.yaml
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG="${1:-configs/train/r32_e2.yaml}"

run() {
  echo; echo ">>>>>> $*"
  if ! "$@"; then
    echo; echo "[FAIL] pipeline stopped at: $*  (see the RESULT box above)"; exit 1
  fi
}

run bash "$HERE/01_preflight.sh"
if [[ -f "$HERE/../data/processed/stats.json" ]]; then
  echo "[INFO] data/processed already built (delete data/processed to rebuild) - skipping 02_prepare_data"
else
  run bash "$HERE/02_prepare_data.sh"
fi
run bash "$HERE/03_smoke_train.sh"
run bash "$HERE/04_train.sh" "$CONFIG"
