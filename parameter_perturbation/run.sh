#!/usr/bin/env bash
# Q2: weight-perturbation robustness on the trained LR-sweep checkpoints of learning_rate_beta_1.
#
# For every completed LR-scope run, adds W += sigma * RMS(W) * N(0, I) to each weight tensor
# (dim > 1) and measures the performance drop
#   1) on a fixed training subset  (flatness)    -> <out>/<run_id>/<kind>_trainnoise.json
#   2) on the official test split  (robustness)  -> <out>/<run_id>/<kind>_noise_test.json
# kind = x (Schedule-Free averaged point) or last (baseline last weights).
#
# Usage (from anywhere):
#   bash parameter_perturbation/run.sh                # all completed LR-scope runs
#   bash parameter_perturbation/run.sh --run-id ID    # one run
#   bash parameter_perturbation/run.sh --dry-run      # print the commands only
# Optional overrides: PYTHON, RUNS_ROOT, DATA_ROOT, OUT
set -euo pipefail

# Fixed Q2 settings (used for every reported number).
SIGMAS="0 0.01 0.02 0.05 0.1 0.15 0.2 0.3 0.4 0.5"
NOISE_SEEDS=20

q2_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bundle_root=$(cd -- "$q2_root/.." && pwd)
project="$bundle_root/learning_rate_beta_1/experiments"
measure="$bundle_root/learning_rate_beta_1/sharpness/run.py"
runs_root=${RUNS_ROOT:-$project/runs/production}
data_root=${DATA_ROOT:-$project/data}
out=${OUT:-$bundle_root/outputs/q2}

if [[ -n ${PYTHON:-} ]]; then
  py=$PYTHON
elif [[ -x "$bundle_root/.venv/bin/python" ]]; then
  py="$bundle_root/.venv/bin/python"
else
  py=python3
fi

only_run=""
dry_run=0
while [[ $# -gt 0 ]]; do
  case $1 in
    --run-id) only_run=$2; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) sed -n 2,15p "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

# Same environment as the Q1 launcher (run_experiment.py).
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=":4096:8" PYTHONHASHSEED=42 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}

# LR-scope runs from the manifest, with their training status.
listing=$("$py" - "$project/manifests/runs.jsonl" "$runs_root" "$only_run" <<'EOF'
import json, sys
from pathlib import Path
manifest, runs_root, only = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
found = False
for line in open(manifest):
    if not line.strip():
        continue
    row = json.loads(line)
    if not any(m["axis"] == "lr" for m in row.get("sweep_memberships", [])):
        continue
    if only and row["run_id"] != only:
        continue
    found = True
    status_file = runs_root / row["run_id"] / "status.json"
    status = json.loads(status_file.read_text()).get("status", "unknown") if status_file.exists() else "missing"
    print(row["run_id"], status)
if not found:
    sys.exit("run-id is not part of the LR scope" if only else "LR scope is empty")
EOF
) || exit 2
rows=()
while IFS= read -r line; do rows+=("$line"); done <<< "$listing"

done_count=0
skipped=()
failed=()
for row in "${rows[@]}"; do
  run_id=${row% *}
  status=${row#* }
  if [[ $status != completed ]]; then
    skipped+=("$run_id ($status)")
    continue
  fi
  read -r -a sigmas <<< "$SIGMAS"
  common=("$py" "$measure" --run-dir "$runs_root/$run_id" --data-root "$data_root" --out "$out" --kinds x last)
  train_cmd=("${common[@]}" --task trainnoise --train-sigmas "${sigmas[@]}" --train-noise-seeds "$NOISE_SEEDS")
  test_cmd=("${common[@]}" --task noise --eval-split test --sigmas "${sigmas[@]}" --noise-seeds "$NOISE_SEEDS" --tag test)
  for step in train test; do
    if [[ $step == train ]]; then cmd=("${train_cmd[@]}"); else cmd=("${test_cmd[@]}"); fi
    printf '+'; printf ' %q' "${cmd[@]}"; printf '\n'
    if [[ $dry_run == 0 ]] && ! "${cmd[@]}"; then failed+=("$run_id ($step)"); fi
  done
  done_count=$((done_count + 1))
done

echo "Q2: $done_count completed runs processed; output: $out"
for s in "${skipped[@]+"${skipped[@]}"}"; do echo "  skipped: $s"; done
if [[ ${#failed[@]} -gt 0 ]]; then
  printf '  failed: %s\n' "${failed[@]}"
  exit 1
fi
