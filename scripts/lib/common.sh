#!/usr/bin/env bash
# Shared helpers for every pipeline script:
#   - timestamped, colour-coded logging ([INFO] [OK] [WARN] [FAIL])
#   - every line tee'd to logs/<script>_<timestamp>.log
#   - step banners + per-step timing
#   - ERR/EXIT traps that print a SUCCESS / FAILED summary box with a diagnosed cause
#
# Usage (at the top of a script):
#   source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"
#   init_script "02_prepare_data" 3            # name, total number of steps
#   NEXT_HINT="bash scripts/03_smoke_train.sh"  # printed on success
#   run_step "Download + clean WildJailbreak" python -m src.data.prepare ...

set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROJECT_ROOT
cd "$PROJECT_ROOT"

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # less fragmentation when VRAM is tight
export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-0}"
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file://$PROJECT_ROOT/mlruns}"

# Load secrets / overrides (HF_TOKEN, NVIDIA_API_KEY, CUDA_VISIBLE_DEVICES ...)
if [[ -f "$PROJECT_ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.env"
  set +a
fi

# ---------------------------------------------------------------- colours
if [[ -t 1 ]]; then
  C_RESET=$'\033[0m'; C_BOLD=$'\033[1m'; C_DIM=$'\033[2m'
  C_RED=$'\033[31m'; C_GREEN=$'\033[32m'; C_YELLOW=$'\033[33m'; C_BLUE=$'\033[34m'; C_CYAN=$'\033[36m'
else
  C_RESET=""; C_BOLD=""; C_DIM=""; C_RED=""; C_GREEN=""; C_YELLOW=""; C_BLUE=""; C_CYAN=""
fi

_ts() { date '+%Y-%m-%d %H:%M:%S'; }
log_info() { echo "${C_DIM}$(_ts)${C_RESET} ${C_BLUE}[INFO]${C_RESET} $*"; }
log_ok()   { echo "${C_DIM}$(_ts)${C_RESET} ${C_GREEN}[OK]${C_RESET}   $*"; }
log_warn() { echo "${C_DIM}$(_ts)${C_RESET} ${C_YELLOW}[WARN]${C_RESET} $*"; }
log_fail() { echo "${C_DIM}$(_ts)${C_RESET} ${C_RED}[FAIL]${C_RESET} $*"; }

fmt_duration() {
  local s=$1
  printf '%dh %02dm %02ds' $((s / 3600)) $(((s % 3600) / 60)) $((s % 60))
}

# ---------------------------------------------------------------- state
SCRIPT_NAME=""
LOG_FILE=""
STEP_NUM=0
STEP_TOTAL=0
CURRENT_STEP="(startup)"
FAILED_CMD=""
FAILED_LINE=""
NEXT_HINT=""
OUTPUTS=()
SCRIPT_START=$(date +%s)
_SUMMARY_PRINTED=0

init_script() {
  SCRIPT_NAME="$1"
  STEP_TOTAL="${2:-0}"
  mkdir -p "$PROJECT_ROOT/logs"
  LOG_FILE="$PROJECT_ROOT/logs/${SCRIPT_NAME}_$(date '+%Y%m%d_%H%M%S').log"
  export LOG_FILE
  # Duplicate all output (stdout + stderr) to the log file.
  exec > >(tee -a "$LOG_FILE") 2>&1
  echo
  echo "${C_BOLD}${C_CYAN}################################################################${C_RESET}"
  echo "${C_BOLD}${C_CYAN}#  ${SCRIPT_NAME}${C_RESET}"
  echo "${C_BOLD}${C_CYAN}#  host: $(hostname)   user: $(whoami)   started: $(_ts)${C_RESET}"
  echo "${C_BOLD}${C_CYAN}#  log : ${LOG_FILE}${C_RESET}"
  echo "${C_BOLD}${C_CYAN}################################################################${C_RESET}"
  trap '_on_err $? "$BASH_COMMAND" $LINENO' ERR
  trap '_on_exit $?' EXIT
  trap '_on_signal INT' INT
  trap '_on_signal TERM' TERM
}

add_output() { OUTPUTS+=("$1"); }

step_banner() {
  STEP_NUM=$((STEP_NUM + 1))
  CURRENT_STEP="$1"
  echo
  echo "${C_BOLD}==== STEP ${STEP_NUM}/${STEP_TOTAL}: ${CURRENT_STEP} ====${C_RESET}"
}

# run_step "description" cmd args...
run_step() {
  local desc="$1"; shift
  step_banner "$desc"
  log_info "running: $*"
  local t0; t0=$(date +%s)
  "$@"
  local t1; t1=$(date +%s)
  log_ok "${desc} finished in $(fmt_duration $((t1 - t0)))"
}

_on_err() {
  local code=$1 cmd=$2 line=$3
  # Only record the first failure (nested function errors re-trigger).
  if [[ -z "$FAILED_CMD" ]]; then
    FAILED_CMD="$cmd"
    FAILED_LINE="$line"
    log_fail "command failed (exit ${code}) at ${SCRIPT_NAME}:${line}: ${cmd}"
  fi
}

_on_signal() {
  FAILED_CMD="interrupted by SIG$1"
  log_fail "received SIG$1, stopping"
  exit 130
}

# ---------------------------------------------------------------- diagnosis
# Prints "CODE|plain-english cause|what to do". Python scripts emit
# "ERROR_CODE=<CODE>" lines (see src/utils/errors.py); those take priority.
diagnose() {
  [[ -f "$LOG_FILE" ]] || { echo "UNKNOWN|no log file|check terminal output"; return; }
  local py_code
  py_code=$(grep -o 'ERROR_CODE=[A-Z_]*' "$LOG_FILE" | tail -1 | cut -d= -f2 || true)
  local hint
  hint=$(grep -o 'ERROR_HINT=.*' "$LOG_FILE" | tail -1 | cut -d= -f2- || true)
  if [[ -n "$py_code" && "$py_code" != "UNEXPECTED" ]]; then
    echo "${py_code}|$(grep -o 'ERROR_MESSAGE=.*' "$LOG_FILE" | tail -1 | cut -d= -f2- || true)|${hint}"
    return
  fi
  if grep -qE 'nvcc fatal|Ninja build failed' "$LOG_FILE"; then
    echo "JIT_BUILD|a GPU kernel failed to compile at runtime ($(grep -o 'nvcc fatal.*' "$LOG_FILE" | head -1 | cut -c1-80))|the system CUDA compiler is too old for this library: send the log to the developer"
  elif grep -qiE 'No available memory for the cache blocks|stored in KV cache|larger than the available KV cache memory' "$LOG_FILE"; then
    echo "VLLM_KV_CACHE|vLLM loaded the model but had no GPU memory left for its KV cache|the model + its startup activations fill gpu_memory_utilization: lower max_num_batched_tokens/max_model_len or raise gpu_memory_utilization for that model in the eval config; check nothing else is on the GPU: bash scripts/eval_status.sh"
  elif grep -qiE 'less than desired GPU memory utilization|Free memory on device .* is less than' "$LOG_FILE"; then
    echo "GPU_BUSY|vLLM could not reserve GPU memory (another process holds VRAM)|another service holds VRAM (do NOT stop it; ask its owner): lower gpu_memory_utilization in the eval config or run in a free window"
  elif grep -qiE 'CUDA out of memory|OutOfMemoryError' "$LOG_FILE"; then
    echo "CUDA_OOM|GPU ran out of memory|lower per_device_train_batch_size (raise gradient_accumulation_steps to keep the effective batch), lower max_seq_len, or set load_in_4bit: true. Check nothing else (vLLM) is using the GPU: nvidia-smi"
  elif grep -qiE 'no CUDA GPUs are available|CUDA driver version is insufficient|Found no NVIDIA driver|torch.cuda.is_available\(\) *= *False' "$LOG_FILE"; then
    echo "CUDA_UNAVAILABLE|PyTorch cannot see the GPU|run nvidia-smi; if it works, the torch wheel's CUDA version does not match the driver: rerun bash scripts/00_setup.sh --force"
  elif grep -qiE 'GatedRepoError|Access to model .* is restricted|awaiting a review' "$LOG_FILE"; then
    echo "HF_GATED|Hugging Face gated repo access missing|open the model/dataset page on huggingface.co with the account whose token is in .env, accept the licence, wait for approval"
  elif grep -qiE '401 Client Error|Invalid user token|LocalTokenNotFoundError' "$LOG_FILE"; then
    echo "HF_AUTH|Hugging Face token missing or invalid|put HF_TOKEN=hf_xxx in .env (read access is enough)"
  elif grep -qiE 'No space left on device' "$LOG_FILE"; then
    echo "DISK_FULL|disk is full|free space (df -h); old checkpoints are in outputs/runs/*/checkpoint-*"
  elif grep -qiE 'ConnectionError|Read timed out|Temporary failure in name resolution|Max retries exceeded' "$LOG_FILE"; then
    echo "NETWORK|network / download failure|check internet/proxy on the box, then rerun (downloads resume)"
  elif grep -qiE "No module named|ImportError|ModuleNotFoundError" "$LOG_FILE"; then
    echo "IMPORT_ERROR|a Python package is missing or broken ($(grep -oE "No module named '[^']+'" "$LOG_FILE" | tail -1))|rerun bash scripts/00_setup.sh (use --force to rebuild the venvs)"
  elif grep -qiE 'Killed|oom-kill' "$LOG_FILE"; then
    echo "HOST_OOM|process killed by the OS (system RAM)|reduce dataloader workers / batch size; check free -g"
  elif [[ -n "$py_code" ]]; then
    echo "${py_code}|$(grep -o 'ERROR_MESSAGE=.*' "$LOG_FILE" | tail -1 | cut -d= -f2- || true)|${hint}"
  else
    echo "UNKNOWN|see the last [FAIL] / Traceback lines in the log|paste the summary box + 'tail -n 80 ${LOG_FILE}' to the developer"
  fi
}

_on_exit() {
  local code=$1
  [[ $_SUMMARY_PRINTED -eq 1 ]] && return
  _SUMMARY_PRINTED=1
  [[ -z "$SCRIPT_NAME" ]] && return
  local elapsed=$(( $(date +%s) - SCRIPT_START ))
  local dash=""
  [[ -f "$LOG_FILE" ]] && dash=$(grep -o 'DASHBOARD_URL=.*' "$LOG_FILE" | tail -1 | cut -d= -f2- || true)
  echo
  if [[ $code -eq 0 ]]; then
    echo "${C_GREEN}${C_BOLD}+--------------------------------------------------------------+${C_RESET}"
    echo "${C_GREEN}${C_BOLD}|  RESULT: SUCCESS   (${SCRIPT_NAME})${C_RESET}"
    echo "${C_GREEN}${C_BOLD}+--------------------------------------------------------------+${C_RESET}"
    echo "  elapsed : $(fmt_duration $elapsed)"
    echo "  log     : ${LOG_FILE}"
    for o in "${OUTPUTS[@]+"${OUTPUTS[@]}"}"; do echo "  output  : $o"; done
    [[ -n "$dash" ]] && echo "  dashboard: $dash"
    [[ -n "$NEXT_HINT" ]] && echo "  next    : ${NEXT_HINT}"
  else
    local d; d=$(diagnose)
    local dcode="${d%%|*}"; local rest="${d#*|}"; local dmsg="${rest%%|*}"; local dfix="${rest#*|}"
    echo "${C_RED}${C_BOLD}+--------------------------------------------------------------+${C_RESET}"
    echo "${C_RED}${C_BOLD}|  RESULT: FAILED    (${SCRIPT_NAME})${C_RESET}"
    echo "${C_RED}${C_BOLD}+--------------------------------------------------------------+${C_RESET}"
    echo "  failed step : ${STEP_NUM}/${STEP_TOTAL} - ${CURRENT_STEP}"
    [[ -n "$FAILED_CMD" ]] && echo "  command     : ${FAILED_CMD}"
    echo "  exit code   : ${code}"
    echo "  cause       : [${dcode}] ${dmsg}"
    echo "  fix         : ${dfix}"
    echo "  elapsed     : $(fmt_duration $elapsed)"
    echo "  full log    : ${LOG_FILE}"
    [[ -n "$dash" ]] && echo "  dashboard   : $dash  (run marked failed there)"
    [[ -n "${STATUS_HINT:-}" ]] && echo "  status      : ${STATUS_HINT}"
    echo "  share       : the box above + output of: tail -n 80 ${LOG_FILE}"
  fi
  echo
}

# ---------------------------------------------------------------- helpers
require_cmd() {
  local c
  for c in "$@"; do
    command -v "$c" >/dev/null 2>&1 || { log_fail "required command not found: $c"; return 1; }
  done
}

# activate_venv train|eval
activate_venv() {
  local which="$1"
  local dir="$PROJECT_ROOT/.venv-${which}"
  if [[ ! -f "$dir/bin/activate" ]]; then
    log_fail "virtualenv ${dir} not found. Run: bash scripts/00_setup.sh"
    echo "ERROR_CODE=VENV_MISSING"
    return 1
  fi
  # shellcheck disable=SC1091
  source "$dir/bin/activate"
  log_info "using venv .venv-${which} ($(python --version 2>&1))"
}

# Warn loudly (not fail) if something else is on the GPU.
gpu_busy_check() {
  command -v nvidia-smi >/dev/null 2>&1 || return 0
  local procs
  procs=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
  if [[ -n "$procs" ]]; then
    log_warn "other processes are using the GPU right now:"
    echo "$procs" | sed 's/^/           /'
    log_warn "they reduce the VRAM available to this job (vLLM typically reserves ~90%)."
  fi
}

gpu_oneline() {
  command -v nvidia-smi >/dev/null 2>&1 || { echo "nvidia-smi not available"; return 0; }
  nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw \
    --format=csv,noheader,nounits 2>/dev/null | \
    awk -F', ' '{printf "%s | util %s%% | mem %s/%s MiB | %sC | %sW\n",$1,$2,$3,$4,$5,$6}'
}

# run_monitored <label> <cmd...>
# Runs a GPU job in the background with the GPU-monitor sidecar attached, waits for it,
# and returns the job's exit code. The monitor's CSV goes to logs/gpu_<label>_<ts>.csv.
run_monitored() {
  local label="$1"; shift
  local csv="$PROJECT_ROOT/logs/gpu_${label}_$(date '+%Y%m%d_%H%M%S').csv"
  "$@" &
  local job=$!
  local mon=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    python -m src.utils.gpu_monitor --pid "$job" --csv "$csv" &
    mon=$!
    log_info "GPU monitor attached (pid $mon) -> $csv"
  fi
  local rc=0
  wait "$job" || rc=$?
  if [[ -n "$mon" ]]; then
    wait "$mon" 2>/dev/null || true
    add_output "$csv"
  fi
  if [[ $rc -ne 0 && -z "$FAILED_CMD" ]]; then
    FAILED_CMD="$*"
    log_fail "command failed (exit ${rc}): $*"
  fi
  return $rc
}
