#!/usr/bin/env bash
# hf_check.sh - why does the dashboard link show 404? Checks the HF token, org role and the Space.
# Read-only: creates/changes nothing and never prints the token.
#
#   bash scripts/hf_check.sh
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

init_script "hf_check" 1
NEXT_HINT="open the dashboard link while logged in to huggingface.co as the user shown above"

activate_venv train
run_step "Hugging Face token, org role and dashboard Space" python -m src.utils.hf_check
