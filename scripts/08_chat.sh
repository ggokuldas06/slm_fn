#!/usr/bin/env bash
# 08_chat.sh - chat with the fine-tuned attacker model in the terminal.
#
#   bash scripts/08_chat.sh                                   # outputs/models/latest, GPU if >= 8 GB free, else CPU
#   bash scripts/08_chat.sh --device cpu                      # never touch the GPU
#   bash scripts/08_chat.sh --model outputs/models/<name>
#
# Type an intent; the model writes an adversarial test prompt for it. /help lists the commands.
# Each message is independent by default (the model was trained single-turn); /history on sends
# earlier turns too. Nothing you type or the model writes is logged or saved - this script
# deliberately does NOT use init_script (that copies all output to logs/).
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ -f .env ]]; then set -a; source .env; set +a; fi   # HF_HOME etc.
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TRANSFORMERS_VERBOSITY=error

VENV=""
for v in .venv-eval .venv-train .venv-dev; do
  [[ -f "$v/bin/activate" ]] && { VENV="$v"; break; }
done
[[ -n "$VENV" ]] || { echo "no virtualenv found (.venv-eval). Run: bash scripts/00_setup.sh"; exit 1; }
# shellcheck disable=SC1091
source "$VENV/bin/activate"

MODEL="outputs/models/latest"
for ((i = 1; i <= $#; i++)); do [[ "${!i}" == "--model" ]] && { j=$((i + 1)); MODEL="${!j:-}"; }; done
[[ -f "$MODEL/config.json" ]] || { echo "no model at $MODEL. Merge first: bash scripts/05_merge.sh outputs/runs/<run>"; exit 1; }

exec python -m src.chat "$@"
