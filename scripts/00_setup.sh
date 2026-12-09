#!/usr/bin/env bash
# 00_setup.sh - create the two Python environments and verify them.
#
#   .venv-train : torch + unsloth + transformers/peft (training, merging)
#   .venv-eval  : vLLM (+ its own torch) (attack generation, targets, judges)
#
# Usage:
#   bash scripts/00_setup.sh            # create what is missing
#   bash scripts/00_setup.sh --force    # delete and rebuild both venvs
#   bash scripts/00_setup.sh --only train|eval
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

FORCE=0; ONLY=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --force) FORCE=1 ;;
    --only) ONLY="$2"; shift ;;
    *) echo "unknown arg $1"; exit 2 ;;
  esac
  shift
done

init_script "00_setup" 5
if [[ -f "$PROJECT_ROOT/.env" ]]; then
  NEXT_HINT="bash scripts/02_prepare_data.sh   (CPU only), then: bash scripts/01_preflight.sh"
else
  NEXT_HINT="cp .env.example .env (fill HF_TOKEN), then: bash scripts/01_preflight.sh"
fi

step_banner "System checks"
log_info "OS: $(uname -sr)"
[[ "$(uname -s)" == "Linux" ]] || log_warn "this pipeline targets Linux + NVIDIA; on other OSes use scripts/dev_dry_run.sh"
if command -v nvidia-smi >/dev/null 2>&1; then
  log_ok "NVIDIA driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1) | GPU: $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
  CUDA_DRV=$(nvidia-smi | grep -oE 'CUDA Version: [0-9.]+' | awk '{print $3}' || true)
  log_info "driver supports CUDA up to ${CUDA_DRV:-unknown}"
else
  log_warn "nvidia-smi not found: the GPU driver is missing (training will not work)"
fi
for c in git curl; do command -v "$c" >/dev/null || log_warn "$c not installed: sudo apt install -y $c"; done
command -v gcc >/dev/null || log_warn "gcc not installed: sudo apt install -y build-essential  (Triton/Unsloth compile GPU kernels at runtime and need it)"
command -v tmux >/dev/null || log_warn "tmux not installed: sudo apt install tmux  (recommended: long jobs survive SSH disconnects)"
df -h "$PROJECT_ROOT" | tail -1 | awk '{print "disk free on project volume: "$4}' | while read -r l; do log_info "$l"; done

step_banner "Install uv (Python/venv manager)"
if ! command -v uv >/dev/null 2>&1; then
  if [[ -x "$HOME/.local/bin/uv" ]]; then
    export PATH="$HOME/.local/bin:$PATH"
  else
    log_info "uv not found; installing to ~/.local/bin (https://astral.sh/uv)"
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
  fi
fi
log_ok "uv $(uv --version | awk '{print $2}')"

make_venv() {
  local name="$1" req="$2" lock="$3"
  local dir="$PROJECT_ROOT/.venv-${name}"
  if [[ $FORCE -eq 1 && -d "$dir" ]]; then
    log_warn "removing existing $dir (--force)"
    rm -rf "$dir"
  fi
  if [[ ! -d "$dir" ]]; then
    # Always uv's own Python build: it ships the C headers (Python.h) that Triton/Unsloth need to
    # compile GPU kernels. A distro python3.11 without python3.11-dev breaks training at the first kernel.
    log_info "creating $dir with uv-managed Python 3.11"
    uv venv --python 3.11 --managed-python "$dir" 2>/dev/null \
      || uv venv --python 3.11 --python-preference only-managed "$dir"
  fi
  # shellcheck disable=SC1091
  source "$dir/bin/activate"
  if [[ -f "$lock" ]]; then
    log_info "installing pinned versions from $(basename "$lock") (delete it to re-resolve)"
    uv pip install -r "$lock"
  else
    log_info "resolving and installing $(basename "$req") (first time: 5-15 min, several GB)"
    uv pip install -r "$req"
    uv pip freeze > "$lock"
    log_ok "froze exact versions -> $lock (commit this file)"
  fi
  # Dashboard client (W&B): installed separately and constrained to the versions already
  # installed, so it can never up/downgrade vLLM's or Unsloth's pinned packages.
  local cons; cons=$(mktemp)
  uv pip freeze > "$cons"
  if uv pip install -q "wandb>=0.19" --constraint "$cons"; then
    log_ok "wandb (dashboard) installed in .venv-${name}"
  else
    log_warn "wandb could not be installed without changing pinned packages in .venv-${name}: dashboard disabled there (everything else works)"
  fi
  rm -f "$cons"
  deactivate
}

verify_venv() {
  local name="$1"; shift
  # shellcheck disable=SC1091
  source "$PROJECT_ROOT/.venv-${name}/bin/activate"
  python - "$@" <<'PY'
import importlib, sys
mods = sys.argv[1:]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"    {m:<14} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        bad.append(m)
        print(f"    {m:<14} FAILED: {type(e).__name__}: {str(e)[:160]}")
try:
    print(f"    {'wandb':<14} {importlib.import_module('wandb').__version__}")
except Exception as e:
    print(f"    {'wandb':<14} not available ({type(e).__name__}) - dashboard disabled, training unaffected")
import os, sysconfig
inc = sysconfig.get_paths()["include"]
if not os.path.exists(os.path.join(inc, "Python.h")):
    print(f"    Python.h       MISSING in {inc} (interpreter: {sys.base_prefix})")
    print("ERROR_CODE=PYTHON_HEADERS_MISSING")
    print(f"ERROR_MESSAGE=this venv's Python ({sys.base_prefix}) has no C headers; Triton/Unsloth cannot compile GPU kernels")
    print("ERROR_HINT=rebuild with uv's own Python: bash scripts/00_setup.sh --force")
    sys.exit(1)
print(f"    {'Python.h':<14} ok ({sys.base_prefix})")
import shutil, subprocess, torch
print(f"    torch CUDA build {torch.version.cuda}; cuda available = {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    GPU 0 = {torch.cuda.get_device_name(0)}")
elif shutil.which("nvidia-smi"):
    try:
        smi = subprocess.check_output(["nvidia-smi"], timeout=20).decode()
        import re
        drv = re.search(r"Driver Version: ([0-9.]+)", smi)
        cu = re.search(r"CUDA Version: ([0-9.]+)", smi)
        drv, cu = (drv.group(1) if drv else "?"), (cu.group(1) if cu else "?")
    except Exception:
        drv = cu = "?"
    print("ERROR_CODE=TORCH_CUDA_MISMATCH")
    print(f"ERROR_MESSAGE=nvidia-smi works (driver {drv}, supports CUDA up to {cu}) but torch (built for CUDA {torch.version.cuda}) cannot use the GPU")
    print("ERROR_HINT=the torch wheel needs a newer driver than installed: send this box to the developer (they will pin a matching CUDA wheel), or upgrade the NVIDIA driver")
    sys.exit(1)
if bad:
    print(f"ERROR_CODE=IMPORT_ERROR\nERROR_MESSAGE=failed imports: {bad}\nERROR_HINT=rerun with --force; if it persists send the log")
    sys.exit(1)
PY
  deactivate
}

if [[ -z "$ONLY" || "$ONLY" == "train" ]]; then
  step_banner "Training venv (.venv-train)"
  make_venv train requirements/train.txt requirements/train.lock
  log_info "verifying imports in .venv-train"
  verify_venv train torch transformers peft accelerate datasets bitsandbytes unsloth pynvml datasketch yaml
  log_ok ".venv-train ready"
else
  step_banner "Training venv (skipped)"
fi

if [[ -z "$ONLY" || "$ONLY" == "eval" ]]; then
  step_banner "Evaluation venv (.venv-eval)"
  make_venv eval requirements/eval.txt requirements/eval.lock
  log_info "verifying imports in .venv-eval"
  verify_venv eval torch vllm transformers datasets pynvml datasketch yaml requests
  log_ok ".venv-eval ready"
else
  step_banner "Evaluation venv (skipped)"
fi

[[ -f "$PROJECT_ROOT/.env" ]] || log_warn ".env not found: cp .env.example .env and set HF_TOKEN (and NVIDIA_API_KEY for remote targets)"
mkdir -p data outputs logs reports
add_output "$PROJECT_ROOT/.venv-train"
add_output "$PROJECT_ROOT/.venv-eval"
