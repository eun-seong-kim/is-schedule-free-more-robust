#!/usr/bin/env bash
#SBATCH --job-name=sfb-prepare
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/prepare-%j.out
set -euo pipefail
cd /workspace/eskim/optimization_batchsize
source scripts/activate.sh
# User only. Reuses verified read-only corpus cache, writes new batch plans.
srun --ntasks=1 python -m sfh.cli data prepare "$@"
