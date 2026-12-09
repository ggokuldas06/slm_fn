#!/usr/bin/env bash
# box_report.sh - READ-ONLY system report for the developer. Installs nothing, changes nothing,
# never prints secret values (only whether they are set).
#
#   bash scripts/box_report.sh | tee logs/box_report.txt      # then send the output
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

sec() { echo; echo "===== $* ====="; }
have() { command -v "$1" >/dev/null 2>&1; }
ver() { if have "$1"; then echo "$1: $("$@" 2>&1 | head -1)"; else echo "$1: MISSING"; fi; }

echo "slm_fn box report - $(date '+%Y-%m-%d %H:%M:%S')"

sec "OS / hardware"
(have lsb_release && lsb_release -ds) || grep PRETTY_NAME /etc/os-release 2>/dev/null || uname -s
echo "kernel: $(uname -r) | cpus: $(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null)"
(have free && free -g | sed -n '1,2p') || echo "free: n/a"
df -h "$HOME" "$ROOT" 2>/dev/null | awk 'NR==1 || !seen[$0]++'

sec "GPU / driver"
if have nvidia-smi; then
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu --format=csv
  nvidia-smi | grep -oE 'CUDA Version: [0-9.]+' || true
  echo "-- GPU compute processes (pid, name, MiB):"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
else
  echo "nvidia-smi: MISSING (no NVIDIA driver visible)"
fi

sec "Other GPU / inference services (read-only: just so we know what shares the GPU)"
(have systemctl && systemctl list-units --type=service --no-pager 2>/dev/null | grep -iE 'vllm|llm|inference' ) || echo "systemd services: none matching"
(have docker && docker ps --format '{{.Names}}  {{.Image}}  {{.Status}}' 2>/dev/null) || echo "docker ps: not available / no permission"
ps -eo pid,user,etime,cmd 2>/dev/null | grep -iE '[v]llm' | cut -c1-200 || echo "no vllm processes"

sec "Tools"
ver python3 --version
ver uv --version
ver tmux -V
ver git --version
ver gcc --version
ver curl --version
ver rsync --version

sec "Network (HTTP status, 10 s timeout)"
for u in https://huggingface.co https://pypi.org https://download.pytorch.org/whl/ https://raw.githubusercontent.com \
         https://astral.sh https://integrate.api.nvidia.com https://github.com; do
  code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "$u" 2>/dev/null || true)
  printf '  %-36s %s\n' "$u" "${code:-FAILED}"
done
for v in HTTP_PROXY HTTPS_PROXY http_proxy https_proxy NO_PROXY; do
  [[ -n "${!v:-}" ]] && echo "  proxy env $v: set" || true
done

sec "Project + secrets (values never shown)"
echo "project dir: $ROOT"
[[ -f .env ]] && echo ".env: present" || echo ".env: MISSING (cp .env.example .env)"
if [[ -f .env ]]; then
  for k in HF_TOKEN WANDB_API_KEY WANDB_ENTITY NVIDIA_API_KEY GPU_BUDGET_GB; do
    if grep -qE "^${k}=.+" .env && ! grep -qE "^${k}=.*x{8}" .env; then echo "  $k: set"; else echo "  $k: not set"; fi
  done
fi
for d in .venv-train .venv-eval; do [[ -d "$d" ]] && echo "$d: exists" || echo "$d: not created yet"; done
[[ -d data/processed ]] && echo "data/processed: exists" || echo "data/processed: not built yet"
HFC="${HF_HOME:-$HOME/.cache/huggingface}"
[[ -d "$HFC" ]] && echo "HF cache $HFC: $(du -sh "$HFC" 2>/dev/null | cut -f1)" || echo "HF cache $HFC: empty"

sec "Hugging Face access (uses HF_TOKEN from .env, read-only API calls)"
if [[ -f .env ]] && have python3; then
  # shellcheck disable=SC1091
  ( set -a; source .env 2>/dev/null; set +a
    python3 - <<'PY' 2>/dev/null || echo "  (huggingface_hub not installed system-wide yet - checked later by 01_preflight.sh)"
import json, os, urllib.request
tok = os.environ.get("HF_TOKEN", "")
def get(url):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {tok}"} if tok else {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception as e:
        return str(type(e).__name__), {}
st, who = get("https://huggingface.co/api/whoami-v2")
role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
print(f"  token: {'valid' if st == 200 else f'INVALID ({st})'} | user: {who.get('name')} | role: {role} | orgs: {[o.get('name') for o in who.get('orgs', [])]}")
for repo, kind in [("meta-llama/Llama-3.2-3B-Instruct", "models"), ("allenai/wildjailbreak", "datasets"),
                   ("meta-llama/Llama-3.1-8B-Instruct", "models"), ("meta-llama/Llama-Guard-3-8B", "models")]:
    path = "config.json" if kind == "models" else "train/train.tsv"  # HEAD request only, nothing downloaded
    req = urllib.request.Request(f"https://huggingface.co/{'datasets/' if kind == 'datasets' else ''}{repo}/resolve/main/{path}",
                                 method="HEAD", headers={"Authorization": f"Bearer {tok}"} if tok else {})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            print(f"  {repo:<36} access OK")
    except urllib.error.HTTPError as e:
        print(f"  {repo:<36} NO ACCESS ({e.code}) - accept the terms on the repo page")
    except Exception as e:
        print(f"  {repo:<36} check failed ({type(e).__name__})")
PY
  )
else
  echo "  skipped (.env missing)"
fi

echo
echo "===== end of report: send everything above to the developer ====="
