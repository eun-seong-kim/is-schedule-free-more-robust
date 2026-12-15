#!/usr/bin/env bash
set -euo pipefail
experiment_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
bundle_root=$(cd -- "$experiment_root/.." && pwd)
if [[ -n ${PYTHON:-} ]]; then
  runtime_python=$PYTHON
elif [[ -x "$bundle_root/.venv/bin/python" ]]; then
  runtime_python="$bundle_root/.venv/bin/python"
else
  runtime_python=python3
fi
if [[ $# == 0 ]]; then set -- --help; fi
exec "$runtime_python" "$bundle_root/run_experiment.py" --experiment learning_rate_beta_1 "$@"
