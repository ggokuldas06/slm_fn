#!/usr/bin/env bash
# eval_status.sh - what is the evaluation doing right now / why did it stop? READ-ONLY:
# it installs nothing, changes nothing and never stops any process. Safe anytime, from any terminal.
#
#   bash scripts/eval_status.sh          # newest eval log (any suite)
#   bash scripts/eval_status.sh full     # newest logs/06_eval_full_*.log
#   watch -n 30 bash scripts/eval_status.sh full
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
LOGS_DIR="${LOGS_DIR:-logs}"
OUT_BASE="${OUT_BASE:-outputs/eval}"
ENV_FILE="${ENV_FILE:-.env}"

SUITE="${1:-}"
if [[ -n "$SUITE" ]]; then
  LOG=$(ls -t "$LOGS_DIR"/06_eval_"${SUITE}"_*.log 2>/dev/null | head -1 || true)
else
  LOG=$(ls -t "$LOGS_DIR"/06_eval_*.log 2>/dev/null | head -1 || true)
fi
[[ -z "$LOG" ]] && { echo "no eval logs found in $LOGS_DIR/ (06_eval_${SUITE:-*}_*.log) - has 06_eval.sh been run?"; exit 0; }
[[ -z "$SUITE" ]] && SUITE=$(basename "$LOG" | sed -E 's/^06_eval_(.*)_[0-9]{8}_[0-9]{6}\.log$/\1/')

strip() { sed -E 's/\x1b\[[0-9;]*m//g'; }        # drop colour codes from log lines
last() { grep -aE "$1" "$LOG" | strip | tail -"${2:-1}"; }
line() { echo "------------------------------------------------------------------"; }

RUN_NAME=$(last 'dashboard run: ' | sed -E 's/.*dashboard run: ([^ ]+).*/\1/')
DASH=$(last 'DASHBOARD_URL=' | sed -E 's/.*DASHBOARD_URL=//')
BUDGET_ON=0
grep -qE '^[[:space:]]*GPU_BUDGET_GB=[^[:space:]#]' "$ENV_FILE" 2>/dev/null && BUDGET_ON=1

# ---- is OUR eval still running? match command AND folder, so colleagues' jobs never count
OURS_RUNNING=""
for pid in $(pgrep -f 'scripts/06_eval.sh|src\.eval\.' 2>/dev/null); do
  [[ "$(readlink "/proc/$pid/cwd" 2>/dev/null)" == "$ROOT" ]] && OURS_RUNNING="$OURS_RUNNING $pid"
done

LAST_TS=$(strip < "$LOG" | grep -aoE '^[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2}' | tail -1)
if [[ -n "$OURS_RUNNING" ]]; then STATE="RUNNING (pid$OURS_RUNNING)"
elif grep -aq 'RESULT: SUCCESS' "$LOG"; then STATE="FINISHED"
elif grep -aq 'received SIGINT\|received SIGTERM' "$LOG"; then STATE="STOPPED (Ctrl+C / killed)"
elif grep -aq 'RESULT: FAILED\|ERROR_CODE=' "$LOG"; then STATE="FAILED"
else STATE="STOPPED (no end marker: power cut, reboot or killed)"
fi

echo "=================================================================="
echo " eval: ${SUITE}    ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "=================================================================="
echo " state     : $STATE"
echo " log       : $LOG"
echo " last log  : ${LAST_TS:-?}"
echo " W&B run   : ${RUN_NAME:-?}"
[[ -n "$DASH" ]] && echo " dashboard : $DASH"
line
echo " stage     : $(last '==== STEP' | sed -E 's/.*==== (.*) ====.*/\1/; s/^STEP [0-9]+\/[0-9]+: //')"
echo " item      : $(last '>>> (attacker|target|judge|intent judge):' | sed -E 's/.*>>> //')"
LOADING=$(last 'vLLM loading ' | sed -E 's/.*vLLM loading //')
[[ -n "$LOADING" ]] && echo " model     : $LOADING"
PROG=$(last '\[(GEN|QUERY|JUDGE|INTENT)[^]]*\] [0-9]+/[0-9]+')
if [[ -n "$PROG" ]]; then
  echo " progress  : $(echo "$PROG" | sed -E 's/^[0-9-]+ [0-9:]+ \[[A-Z]+\] //' | awk '{
      for (i = 1; i <= NF; i++) if ($i == "ETA" || $i == "elapsed") { s = $(i+1); sub(/s$/, "", s);
        $(i+1) = sprintf("%dh%02dm", int(s/3600), int((s%3600)/60)) } print }')"
fi

# ---- what is already on disk (skipped on resume)
OUT="$OUT_BASE/$SUITE"
if [[ -d "$OUT" ]]; then
  line
  echo " saved results ($OUT) - finished files are skipped on resume:"
  for sub in attacks responses judgments; do
    [[ -d "$OUT/$sub" ]] || continue
    n=$(ls "$OUT/$sub"/*.jsonl 2>/dev/null | wc -l | tr -d ' ')
    rows=$(cat "$OUT/$sub"/*.jsonl 2>/dev/null | wc -l | tr -d ' ')
    printf "   %-10s %3s files, %7s rows\n" "$sub" "$n" "$rows"
    for f in "$OUT/$sub"/*.jsonl; do
      [[ -f "$f" ]] && printf "      %-60s %7s\n" "$(basename "$f" .jsonl)" "$(wc -l < "$f" | tr -d ' ')"
    done | tail -12
  done
fi

# ---- why it failed
if [[ "$STATE" == FAILED* || "$STATE" == STOPPED* ]]; then
  line
  echo " error lines:"
  last 'ERROR_CODE=|ERROR_MESSAGE=|ERROR_HINT=|cause       :|failed step :' 6 | sed 's/^/   /'
  CAUSES=$(grep -aiE 'Free memory on device|less than desired GPU memory|cache blocks|stored in KV cache|CUDA out of memory|OutOfMemoryError|CUDA error|ValueError|Engine core initialization failed' "$LOG" | strip | tail -6)
  if [[ -n "$CAUSES" ]]; then
    echo " root-cause lines (vLLM prints the real reason before 'Engine core initialization failed'):"
    echo "$CAUSES" | cut -c1-220 | sed 's/^/   /'
  fi
  VERDICT=""
  if [[ "$BUDGET_ON" == 1 && "$SUITE" == full ]]; then
    VERDICT="GPU_BUDGET_GB is active in $ENV_FILE: it caps every model to ~6.5 GB, so the 8B/13B models of the full suite cannot fit"
  elif echo "$CAUSES" | grep -qiE 'Free memory on device|less than desired'; then
    VERDICT="another process held GPU memory when the model started (see GPU now below)"
  elif echo "$CAUSES" | grep -qiE 'cache blocks|KV cache'; then
    VERDICT="the model loaded but no GPU memory was left for its KV cache: either another process was on the GPU, or the model's settings (gpu_memory_utilization / max_num_batched_tokens) are too tight - send this to the developer"
  elif echo "$CAUSES" | grep -qiE 'out of memory|OutOfMemoryError'; then
    VERDICT="the GPU ran out of memory (usually: something else was on the GPU)"
  elif [[ "$STATE" == STOPPED* ]]; then
    VERDICT="the run was interrupted; nothing is wrong with the results already saved"
  fi
  [[ -n "$VERDICT" ]] && echo " verdict   : $VERDICT"
fi

# ---- who is on the GPU now
line
if command -v nvidia-smi >/dev/null 2>&1; then
  echo " GPU now   : $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
                     | awk -F', ' '{printf "util %s%% | mem %s/%s MiB", $1, $2, $3}')"
  PROCS=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits 2>/dev/null)
  NOT_OURS=0
  if [[ -z "$PROCS" ]]; then
    echo " GPU procs : none - the GPU is free"
  else
    echo " GPU procs :"
    while IFS=',' read -r pid name mem; do
      pid=${pid// /}; mem=${mem// /}; name=${name# }
      [[ -z "$pid" ]] && continue
      dir=$(readlink "/proc/$pid/cwd" 2>/dev/null || echo "?")
      age=$(ps -o etime= -p "$pid" 2>/dev/null | tr -d ' ')
      if [[ "$dir" == "$ROOT"* ]]; then tag="[ours]"; else tag="[NOT ours - do not stop]"; NOT_OURS=1; fi
      printf "   %-8s %-28s %6s MiB  up %-12s %s\n" "$pid" "$name" "$mem" "${age:-?}" "$tag"
      printf "            folder: %s\n" "$dir"
    done <<< "$PROCS"
  fi
else
  echo " GPU now   : nvidia-smi not available"
  NOT_OURS=0
fi
echo " budget    : GPU_BUDGET_GB $([[ $BUDGET_ON == 1 ]] && echo 'ON (shared-GPU limit, ~6.5 GB)' || echo 'off (whole GPU)') in $ENV_FILE"
TM=$(tmux ls 2>/dev/null || true)
echo " tmux      : ${TM:-no sessions}"

# ---- next step
if [[ "$STATE" != RUNNING* && "$STATE" != FINISHED ]]; then
  line
  echo " to resume (finished parts are skipped, same W&B run):"
  if [[ "$SUITE" == full && "${NOT_OURS:-0}" == 1 ]]; then
    echo "   WAIT: a process that is not ours is on the GPU; the full eval needs the whole card."
    echo "         Do not stop it - wait for a free window or agree a time with its owner."
  fi
  echo "   cd $ROOT"
  RERUN=$(ls "$OUT"/.rerun_* 2>/dev/null | head -1 || true)
  if [[ -n "$RERUN" ]]; then
    # an attacker rerun (06b) is in progress: resume it with the same script (it handles the budget + run name)
    echo "   tmux new -s eval"
    echo "   bash scripts/06b_eval_rerun_attackers.sh configs/eval/${SUITE}.yaml $(sed -n 's/^attackers=//p' "$RERUN")"
  else
    [[ "$SUITE" == full && "$BUDGET_ON" == 1 ]] && echo "   sed -i 's/^GPU_BUDGET_GB=/#GPU_BUDGET_GB=/' $ENV_FILE"
    echo "   tmux new -s eval"
    [[ -n "$RUN_NAME" ]] && echo "   export SLM_EVAL_RUN_NAME=$RUN_NAME"
    echo "   bash scripts/06_eval.sh configs/eval/${SUITE}.yaml"
  fi
elif [[ "$STATE" == FINISHED ]]; then
  line
  REPORT=$(ls -t "reports/${SUITE}"/report_*.md 2>/dev/null | head -1 || true)
  echo " report    : ${REPORT:-not found in reports/${SUITE}/}"
  [[ "$SUITE" == full && "$BUDGET_ON" == 0 ]] && echo " reminder  : turn the shared-GPU limit back on: sed -i 's/^#GPU_BUDGET_GB=/GPU_BUDGET_GB=/' $ENV_FILE"
fi
echo "=================================================================="
