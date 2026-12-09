#!/bin/bash
#SBATCH --job-name=expk
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%j.out
# Repeat-decision welfare weights (2026-12-07), scripts/v2_experience.py --part build (CPU); sim / est on gpu_exp.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=16
cd /home/caroyf/myproject/ACMEC
python scripts/v2_experience_checks.py "$@"
