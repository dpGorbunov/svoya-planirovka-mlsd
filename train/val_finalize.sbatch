#!/usr/bin/env bash
#SBATCH --job-name=mlsd-valfin
#SBATCH --partition=cpu
#SBATCH --qos=general-short
#SBATCH --time=00:20:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
"$HOME/venvs/mlsd-r2s/bin/python" train/val_finalize.py "$HOME/mlsd/runs/${JOB:-pik_split_cc5k}"
