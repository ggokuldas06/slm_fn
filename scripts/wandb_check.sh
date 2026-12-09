#!/usr/bin/env bash
# wandb_check.sh - is the W&B dashboard set up? Checks WANDB_API_KEY, user/team and the target project.
# Never prints the key.
#
#   bash scripts/wandb_check.sh          # check only (changes nothing)
#   bash scripts/wandb_check.sh --test   # also send a tiny numbers-only test run and print its link
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

init_script "wandb_check" 1
NEXT_HINT="open the project page printed above, set it to Private, then: bash scripts/01_preflight.sh"

activate_venv train
run_step "W&B key, user/team and project" python -m src.utils.wandb_check "$@"
