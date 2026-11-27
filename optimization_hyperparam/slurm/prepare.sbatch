#!/usr/bin/env bash
#SBATCH --job-name=sfh-data
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/prepare-%j.out
set -euo pipefail
cd /workspace/eskim/optimization_hyperparam
source scripts/activate.sh
srun --ntasks=1 python -m sfh.cli prepare --workload "${1:-all}"
