#!/usr/bin/env bash
# 02_prepare_data.sh - download WildJailbreak, clean/dedup/decontaminate, split without leakage.
#
#   bash scripts/02_prepare_data.sh                       # configs/data.yaml
#   bash scripts/02_prepare_data.sh configs/data_dryrun.yaml
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

CONFIG="${1:-configs/data.yaml}"
init_script "02_prepare_data" 2
NEXT_HINT="bash scripts/01_preflight.sh   (then bash scripts/03_smoke_train.sh)"

step_banner "Check inputs"
[[ -f "$CONFIG" ]] || { log_fail "config not found: $CONFIG"; exit 1; }
log_info "config: $CONFIG"
activate_venv train

run_step "Build SFT dataset" python -m src.data.prepare --config "$CONFIG"

OUT_DIR=$(python -c "from src.common.config import load_config,resolve_path; print(resolve_path(load_config('$CONFIG').get('output_dir','data/processed')))")
python - "$OUT_DIR" <<'PY'
import json, sys
s = json.load(open(f"{sys.argv[1]}/stats.json"))
print()
print("  DATA SUMMARY")
print("  stage counts : " + " -> ".join(f"{k} {v:,}" for k, v in s["counts"].items()))
print("  splits       : " + ", ".join(f"{k} {v:,}" for k, v in s["splits"].items()))
L = s["lengths"]["before_filter"]
print(f"  tokens/row   : p50 {L.get('p50')}  p90 {L.get('p90')}  p99 {L.get('p99')}  max {L.get('max')}")
print(f"  train tokens : {s['train_tokens_per_epoch']:,} per epoch")
print(f"  leakage      : {s['leakage']}")
print(f"  decontam     : {s['decontamination']}")
print(f"  data_version : {s['data_version']}")
PY
add_output "$OUT_DIR/train.jsonl"
add_output "$OUT_DIR/stats.json"
