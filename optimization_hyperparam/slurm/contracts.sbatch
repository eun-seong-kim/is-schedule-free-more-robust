#!/usr/bin/env bash
#SBATCH --job-name=sfh-contracts
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/contracts-%j.out
set -euo pipefail
cd /workspace/eskim/optimization_hyperparam
source scripts/activate.sh
srun --ntasks=1 python -m pytest -q tests
