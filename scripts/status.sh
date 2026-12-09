#!/usr/bin/env bash
# status.sh - what is training doing right now? Safe to run anytime, from any terminal.
#
#   bash scripts/status.sh            # most recent run
#   bash scripts/status.sh r32_e2     # a specific run
#   watch -n 30 bash scripts/status.sh
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

RUN="${1:-}"
if [[ -z "$RUN" ]]; then
  P=$(ls -t outputs/runs/*/progress.json 2>/dev/null | head -1 || true)
  [[ -z "$P" ]] && { echo "no runs found in outputs/runs/"; exit 0; }
  RUN_DIR=$(dirname "$P")
else
  RUN_DIR="outputs/runs/$RUN"
fi

echo "=================================================================="
echo " run: $(basename "$RUN_DIR")    ($(date '+%Y-%m-%d %H:%M:%S'))"
echo "=================================================================="
PY=python3
[[ -x .venv-train/bin/python ]] && PY=.venv-train/bin/python
"$PY" - "$RUN_DIR" <<'PY'
import json, os, sys, time
d = sys.argv[1]
try:
    p = json.load(open(f"{d}/progress.json"))
except Exception as e:
    print(f" no progress.json yet ({e})"); sys.exit(0)
pid = p.get("pid")
alive = False
if pid:
    try:
        os.kill(pid, 0); alive = True
    except OSError:
        pass
def hms(s):
    s = int(s or 0); return f"{s // 3600}h {(s % 3600) // 60:02d}m"
status = p.get("status")
state = "RUNNING" if alive and status != "finished" else ("FINISHED" if status == "finished" or os.path.exists(f"{d}/DONE") else "NOT RUNNING (crashed or stopped - check the log)")
print(f" state     : {state} (pid {pid})")
print(f" progress  : step {p.get('step')}/{p.get('max_steps')} ({p.get('percent', 0)}%)  epoch {p.get('epoch')}")
if p.get("loss") is not None:
    print(f" loss      : {p.get('loss'):.4f}    best val loss: {p.get('best_eval_loss')}")
print(f" speed     : {p.get('tokens_per_sec')} tok/s")
print(f" elapsed   : {hms(p.get('elapsed_sec'))}    ETA: {hms(p.get('eta_sec'))}")
print(f" last log  : {p.get('updated')}  ({int(time.time() - os.path.getmtime(f'{d}/progress.json'))}s ago)")
ck = sorted([c for c in os.listdir(d) if c.startswith("checkpoint-")], key=lambda c: int(c.split("-")[1]))
print(f" checkpts  : {', '.join(ck) if ck else 'none yet'}")
PY
echo "------------------------------------------------------------------"
if command -v nvidia-smi >/dev/null 2>&1; then
  echo " GPU now   : $(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader,nounits | awk -F', ' '{printf "util %s%% | mem %s/%s MiB | %sC | %sW", $1,$2,$3,$4,$5}')"
  echo " GPU procs :"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | sed 's/^/             /'
fi
NAME=$(basename "$RUN_DIR")
LOG=$(ls -t logs/04_train_"${NAME}"_*.log logs/03_smoke_train_*.log 2>/dev/null | head -1 || true)
if [[ -n "$LOG" ]]; then
  echo "------------------------------------------------------------------"
  echo " log: $LOG"
  grep -E '\[TRAIN\]|\[EVAL\]|\[WARN\]|\[FAIL\]|\[CKPT\]' "$LOG" | tail -n 8 | cut -c1-220 | sed 's/^/  /'
fi
if [[ -f "$RUN_DIR/dashboard_url.txt" ]]; then
  echo "------------------------------------------------------------------"
  echo " dashboard: $(cat "$RUN_DIR/dashboard_url.txt")"
fi
command -v tmux >/dev/null 2>&1 && tmux ls 2>/dev/null | grep -E '^train-' | sed 's/^/ tmux: /' || true
