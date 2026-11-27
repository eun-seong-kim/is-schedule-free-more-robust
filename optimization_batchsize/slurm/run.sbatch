#!/usr/bin/env bash
#SBATCH --job-name=sfb-run
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/run-%A_%a.out
set -euo pipefail
cd /workspace/eskim/optimization_batchsize
source scripts/activate.sh
# User submission: sbatch --array=0-29%4 slurm/run.sbatch
# Single run: sbatch slurm/run.sbatch --index 0 [--resume]
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    srun --ntasks=1 python -m sfh.cli run --index "$SLURM_ARRAY_TASK_ID" "$@"
else
    srun --ntasks=1 python -m sfh.cli run "$@"
fi
