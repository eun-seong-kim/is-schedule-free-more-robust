#!/usr/bin/env bash
#SBATCH --job-name=sfh-test
#SBATCH --partition=R3090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/test-%j.out
set -euo pipefail
cd /workspace/eskim/optimization_hyperparam
source scripts/activate.sh
# Run freeze-test once in a compute allocation before using official test.
srun --ntasks=1 python -m sfh.cli test "$@"
