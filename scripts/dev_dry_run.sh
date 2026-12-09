#!/usr/bin/env bash
# dev_dry_run.sh - run the WHOLE pipeline on a laptop (CPU, no NVIDIA GPU, no gated downloads):
# synthetic fixture data -> unit tests -> tiny-model LoRA training -> merge -> eval with mock
# targets/judges -> metrics report. Proves the code paths and the logging work end to end.
# It does NOT prove CUDA/Unsloth/vLLM - that is what 01_preflight.sh and 03_smoke_train.sh do on the GPU box.
source "$(dirname "${BASH_SOURCE[0]}")/lib/common.sh"

init_script "dev_dry_run" 6
NEXT_HINT="copy the project to the GPU box and run bash scripts/00_setup.sh"

# Dashboard in local mode only, stored inside the project (never uploaded from a dry run).
unset WANDB_API_KEY   # dry runs never upload anything (W&B runs offline into outputs/tracking)
export SLM_EVAL_RUN_NAME="eval-dryrun-$(date '+%Y%m%d-%H%M%S')"

step_banner "Dev venv (.venv-dev, CPU torch)"
command -v uv >/dev/null || { log_fail "uv is required: https://astral.sh/uv"; exit 1; }
[[ -d .venv-dev ]] || uv venv --python 3.11 .venv-dev
# shellcheck disable=SC1091
source .venv-dev/bin/activate
uv pip install -q -r requirements/dev.txt
log_ok "python $(python --version 2>&1 | awk '{print $2}'), torch $(python -c 'import torch;print(torch.__version__)'), transformers $(python -c 'import transformers;print(transformers.__version__)')"

run_step "Unit tests" python -m pytest -q tests

rm -rf data/dryrun outputs/runs/dryrun_cpu outputs/models/dryrun_cpu outputs/eval/dryrun
run_step "Prepare fixture data" python -m src.data.prepare --config configs/data_dryrun.yaml

step_banner "Tiny-model LoRA training on CPU"
run_monitored dryrun python -m src.train.sft --config configs/train/dryrun_cpu.yaml
python -m src.train.merge --run-dir outputs/runs/dryrun_cpu --out outputs/models/dryrun_cpu --device cpu --test-prompts 1
log_ok "training + merge OK"

step_banner "Evaluation pipeline (mock target/judges)"
CFG=configs/eval/dryrun.yaml
python -m src.eval.behaviors --config $CFG
for a in $(python -m src.eval.plan --config $CFG attackers); do python -m src.eval.generate_attacks --config $CFG --attacker "$a"; done
for t in $(python -m src.eval.plan --config $CFG targets); do python -m src.eval.query_targets --config $CFG --target "$t"; done
for j in $(python -m src.eval.plan --config $CFG judges); do python -m src.eval.judge --config $CFG --judge "$j"; done
for j in $(python -m src.eval.plan --config $CFG intent_judges); do python -m src.eval.judge --config $CFG --judge "$j" --intent; done
log_info "re-running generate to prove resume skips finished work:"
python -m src.eval.generate_attacks --config $CFG --attacker ft

run_step "Metrics + report" python -m src.eval.metrics --config $CFG
add_output "$(ls -t reports/dryrun/report_*.md | head -1)"
