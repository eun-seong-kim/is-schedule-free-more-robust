#!/usr/bin/env bash
#SBATCH --job-name=sfh-smoke
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-5%1
#SBATCH --output=logs/smoke-%A_%a.out
set -euo pipefail
cd /workspace/eskim/optimization_hyperparam
source scripts/activate.sh
# Prefix retains every production batch and production T/W. Never test data.
srun --ntasks=1 python -m sfh.cli run --center-index "$SLURM_ARRAY_TASK_ID" --smoke-updates 3 --smoke-eval-batches 2 "$@"
