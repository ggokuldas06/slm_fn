#!/usr/bin/env bash
# 06b_eval_rerun_attackers.sh - redo the eval for some attackers only (default: the two model
# attackers, ft and base_zeroshot), keeping every other attacker's finished results.
#
# Why: before the per-sample seed fix, the k samples per behaviour came out as near-copies, so
# ASR@k and the diversity numbers of the model attackers were wrong. direct/reference were fine.
#
#   bash scripts/06b_eval_rerun_attackers.sh                                  # full suite, ft + base_zeroshot
#   bash scripts/06b_eval_rerun_attackers.sh configs/eval/full.yaml ft        # only ft
#   bash scripts/eval_status.sh full                                          # progress, anytime
#
# What it does:
#   1. checks the seed fix is pulled, and that no other user's process is on the GPU (never stops anything)
#   2. first run only: MOVES (not deletes) those attackers' attacks/responses/judgments to
#      outputs/eval/<suite>_old_<time>/ ; a marker file makes a rerun after a crash RESUME instead
#   3. turns the shared-GPU limit (GPU_BUDGET_GB in .env) off for the run and back on at the end,
#      also on Ctrl+C or failure
#   4. runs scripts/06_eval.sh: finished attackers show "nothing to do", the moved ones are redone
#
# Safe to rerun with the same command at any time (after Ctrl+C, a crash or a power cut).
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONFIG="${1:-configs/eval/full.yaml}"
shift || true
ATTACKERS=("$@")
[[ ${#ATTACKERS[@]} -eq 0 ]] && ATTACKERS=(ft base_zeroshot)
NAME=$(basename "$CONFIG" .yaml)
ENV_FILE="$ROOT/.env"

say()  { echo "$(date '+%H:%M:%S') [rerun] $*"; }
stop() { echo "$(date '+%H:%M:%S') [rerun] STOPPED: $*" >&2; exit 1; }

[[ -f "$CONFIG" ]] || stop "config $CONFIG not found (usage: bash scripts/06b_eval_rerun_attackers.sh configs/eval/full.yaml [attacker ...])"

# ---- 1. the fix must be present
grep -q "def sample_seed" src/eval/generate_attacks.py \
  || stop "this checkout does not have the per-sample seed fix yet. Run: git pull"

OUT=$(grep -E '^output_dir:' "$CONFIG" | awk '{print $2}')
[[ -n "$OUT" && -d "$OUT" ]] || stop "output folder '$OUT' from $CONFIG does not exist; run the normal eval first: bash scripts/06_eval.sh $CONFIG"

# ---- 2. GPU: refuse to start next to another user's process (never stop it)
if command -v nvidia-smi >/dev/null 2>&1; then
  OTHERS=""
  while IFS=', ' read -r pid mem; do
    [[ -z "$pid" ]] && continue
    dir=$(readlink "/proc/$pid/cwd" 2>/dev/null || echo "?")
    [[ "$dir" == "$ROOT"* ]] && continue
    OTHERS+="   pid $pid  ${mem} MiB  folder $dir"$'\n'
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null || true)
  if [[ -n "$OTHERS" && "${FORCE:-0}" != "1" ]]; then
    echo "$OTHERS" >&2
    stop "processes that are NOT ours are using the GPU (listed above; do not stop them). The full eval needs the whole card: wait until they finish, then run this again. (FORCE=1 starts anyway - it will probably run out of memory.)"
  fi
fi

# ---- 3. move the old results once; a marker makes later runs resume
MARKER="$OUT/.rerun_$(IFS=_; echo "${ATTACKERS[*]}")"
if [[ -f "$MARKER" ]]; then
  RUN_NAME=$(sed -n 's/^run_name=//p' "$MARKER")
  say "resuming the rerun started $(sed -n 's/^started=//p' "$MARKER") (old results are in $(sed -n 's/^backup=//p' "$MARKER"))"
else
  BACKUP="${OUT}_old_$(date '+%Y%m%d_%H%M')"
  mkdir -p "$BACKUP/attacks" "$BACKUP/responses" "$BACKUP/judgments"
  moved=0
  for a in "${ATTACKERS[@]}"; do
    for f in "$OUT/attacks/$a.jsonl" "$OUT"/responses/"$a"__*.jsonl "$OUT"/judgments/"$a"__*.jsonl "$OUT"/judgments/intent__"$a"__*.jsonl; do
      [[ -e "$f" ]] || continue
      sub=$(basename "$(dirname "$f")")
      mv "$f" "$BACKUP/$sub/"
      moved=$((moved + 1))
    done
  done
  RUN_NAME="eval-${NAME}-rerun-$(date '+%Y%m%d-%H%M')"
  printf 'started=%s\nbackup=%s\nrun_name=%s\nattackers=%s\n' "$(date '+%Y-%m-%d %H:%M')" "$BACKUP" "$RUN_NAME" "${ATTACKERS[*]}" > "$MARKER"
  say "moved $moved old result files of: ${ATTACKERS[*]} -> $BACKUP (nothing deleted)"
fi

# ---- 4. shared-GPU limit off for the run, back on afterwards (only if it was on)
BUDGET_WAS_ON=0
if grep -qE '^[[:space:]]*GPU_BUDGET_GB=' "$ENV_FILE" 2>/dev/null; then
  sed -i.bak 's/^\([[:space:]]*\)GPU_BUDGET_GB=/\1#GPU_BUDGET_GB=/' "$ENV_FILE" && rm -f "$ENV_FILE.bak"
  BUDGET_WAS_ON=1
  say "shared-GPU limit (GPU_BUDGET_GB) turned OFF for this run; it is turned back on when the run ends"
fi
restore_budget() {
  if [[ "$BUDGET_WAS_ON" == 1 ]]; then
    sed -i.bak 's/^\([[:space:]]*\)#GPU_BUDGET_GB=/\1GPU_BUDGET_GB=/' "$ENV_FILE" && rm -f "$ENV_FILE.bak"
    say "shared-GPU limit (GPU_BUDGET_GB) turned back ON in .env"
  fi
}
trap restore_budget EXIT
unset GPU_BUDGET_GB

[[ -z "${TMUX:-}" ]] && say "WARNING: not inside tmux - closing this terminal/SSH stops the eval. Better: tmux new -s eval, then run this again."

# ---- 5. run the normal eval; finished attackers are skipped automatically
say "redoing attackers: ${ATTACKERS[*]} | W&B run: $RUN_NAME"
export SLM_EVAL_RUN_NAME="$RUN_NAME"
set +e
bash scripts/06_eval.sh "$CONFIG"
rc=$?
set -e
if [[ $rc -eq 0 ]]; then
  rm -f "$MARKER"
  say "DONE. New report: $(ls -t "reports/$NAME"/report_*.md 2>/dev/null | head -1)"
else
  say "the eval stopped (exit $rc). Cause: bash scripts/eval_status.sh $NAME"
  say "to continue where it stopped, run the same command again: bash scripts/06b_eval_rerun_attackers.sh $CONFIG ${ATTACKERS[*]}"
fi
exit $rc
