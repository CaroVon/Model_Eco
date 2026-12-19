#!/bin/bash
#SBATCH --job-name=expworlds
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%j.out
# Worlds welfare and FE bounds (2026-12-09), scripts/v2_experience_worlds.py
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=16
cd /home/caroyf/myproject/ACMEC
python scripts/v2_experience_worlds.py "$@"
