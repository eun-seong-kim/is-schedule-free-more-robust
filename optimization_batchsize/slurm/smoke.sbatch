#!/usr/bin/env bash
#SBATCH --job-name=sfb-smoke
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/smoke-%A_%a.out
set -euo pipefail
cd /workspace/eskim/optimization_batchsize
source scripts/activate.sh
# User only: sbatch --array=0-29%4 slurm/smoke.sbatch
# Retains production T/W; separate smoke outputs; no official test.
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    srun --ntasks=1 python -m sfh.cli smoke --index "$SLURM_ARRAY_TASK_ID" "$@"
else
    srun --ntasks=1 python -m sfh.cli smoke "$@"
fi
