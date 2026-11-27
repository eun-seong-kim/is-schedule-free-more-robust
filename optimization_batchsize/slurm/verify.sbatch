#!/usr/bin/env bash
#SBATCH --job-name=sfb-verify
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/verify-%j.out
set -euo pipefail
cd /workspace/eskim/optimization_batchsize
source scripts/activate.sh
export CUDA_VISIBLE_DEVICES=""
# Synthetic tests and read-only cache checks only; no real-data preparation/training/evaluation.
srun --ntasks=1 python -m sfh.cli config validate
srun --ntasks=1 python -m sfh.cli manifest generate
srun --ntasks=1 python -m sfh.cli manifest check
srun --ntasks=1 python scripts/verify_environment.py
srun --ntasks=1 python -m sfh.cli data verify --cache-only > provenance/cache-verification.jsonl
srun --ntasks=1 python -m pytest -q tests --junitxml="provenance/verify-${SLURM_JOB_ID}.xml"
