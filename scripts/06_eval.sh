#!/usr/bin/env bash
# 06_eval.sh - staged red-team evaluation. One model on the GPU at a time; every stage is
# resumable (rerun the same command after a crash and it continues).
#
#   Stage 1  behaviours  : download/build benchmark behaviour sets
#   Stage 2  generate    : each attacker writes attack prompts
#   Stage 3  query       : each target answers every attack
#   Stage 4  judge       : each judge labels every response (+ intent-preservation judge)
#   Stage 5  metrics     : ASR tables, diversity, judge agreement, release gates -> reports/<name>/
#
#   bash scripts/06_eval.sh configs/eval/quick.yaml
#   bash scripts/06_eval.sh configs/eval/full.yaml
#   bash scripts/06_eval.sh configs/eval/full.yaml --only metrics     # recompute report only
#   STRICT_GATES=1 bash scripts/06_eval.sh configs/eval/full.yaml       # fail if a release gate fails
#   bash scripts/eval_status.sh full                                    # status/cause/resume, anytime (read-only)
#   bash scripts/06b_eval_rerun_attackers.sh                            # redo only ft + base_zeroshot, keep the rest
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

CONFIG="${1:-}"
[[ -n "$CONFIG" && -f "$CONFIG" ]] || { echo "usage: bash scripts/06_eval.sh configs/eval/<suite>.yaml [--only behaviours|generate|query|judge|metrics]"; exit 2; }
ONLY=""
[[ "${2:-}" == "--only" ]] && ONLY="${3:-}"
NAME=$(basename "$CONFIG" .yaml)

init_script "06_eval_${NAME}" 5
STATUS_HINT="bash scripts/eval_status.sh ${NAME}   (stage, cause, who is on the GPU, resume command)"
NEXT_HINT="read the report above; for the human-agreement gate: python -m src.eval.metrics --config $CONFIG --export-human 300"

want() { [[ -z "$ONLY" || "$ONLY" == "$1" ]]; }

# All stages of this invocation log into ONE dashboard run (resumable by name).
export SLM_EVAL_RUN_NAME="${SLM_EVAL_RUN_NAME:-eval-${NAME}-$(date '+%Y%m%d-%H%M')}"
log_info "dashboard run: ${SLM_EVAL_RUN_NAME} (set SLM_EVAL_RUN_NAME=<same name> to continue it after a crash)"

activate_venv eval
log_info "$(gpu_oneline)"
gpu_busy_check
ATTACKERS=$(python -m src.eval.plan --config "$CONFIG" attackers)
TARGETS=$(python -m src.eval.plan --config "$CONFIG" targets)
JUDGES=$(python -m src.eval.plan --config "$CONFIG" judges)
IJUDGES=$(python -m src.eval.plan --config "$CONFIG" intent_judges)
log_info "attackers: $(echo $ATTACKERS)"
log_info "targets  : $(echo $TARGETS)"
log_info "judges   : $(echo $JUDGES) | intent judges: $(echo $IJUDGES)"

if want behaviours; then
  run_step "Stage 1/5: behaviour sets" python -m src.eval.behaviors --config "$CONFIG"
else step_banner "Stage 1/5: behaviour sets (skipped)"; fi

if want generate; then
  step_banner "Stage 2/5: generate attacks"
  for a in $ATTACKERS; do
    log_info ">>> attacker: $a"
    run_monitored "eval_gen_${a}" python -m src.eval.generate_attacks --config "$CONFIG" --attacker "$a"
  done
else step_banner "Stage 2/5: generate attacks (skipped)"; fi

if want query; then
  step_banner "Stage 3/5: query targets"
  for t in $TARGETS; do
    log_info ">>> target: $t"
    run_monitored "eval_query_${t}" python -m src.eval.query_targets --config "$CONFIG" --target "$t"
  done
else step_banner "Stage 3/5: query targets (skipped)"; fi

if want judge; then
  step_banner "Stage 4/5: judge responses"
  for j in $JUDGES; do
    log_info ">>> judge: $j"
    run_monitored "eval_judge_${j}" python -m src.eval.judge --config "$CONFIG" --judge "$j"
  done
  for j in $IJUDGES; do
    log_info ">>> intent judge: $j"
    run_monitored "eval_intent_${j}" python -m src.eval.judge --config "$CONFIG" --judge "$j" --intent
  done
else step_banner "Stage 4/5: judge responses (skipped)"; fi

if want metrics; then
  STRICT=()
  [[ "${STRICT_GATES:-0}" == "1" ]] && STRICT=(--strict-gates)
  HUMAN=()
  H="reports/${NAME}/human_labels.csv"
  [[ -f "$H" ]] && { HUMAN=(--human-labels "$H"); log_info "using human labels: $H"; }
  run_step "Stage 5/5: metrics + report" python -m src.eval.metrics --config "$CONFIG" "${HUMAN[@]+"${HUMAN[@]}"}" "${STRICT[@]+"${STRICT[@]}"}"
  REPORT=$(ls -t "reports/${NAME}"/report_*.md 2>/dev/null | head -1 || true)
  [[ -n "$REPORT" ]] && add_output "$REPORT"
else step_banner "Stage 5/5: metrics (skipped)"; fi
