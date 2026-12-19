#!/bin/bash
#SBATCH --job-name=ecoq2
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=12:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%j.out
# Q2's own tilt (2026-12-14), scripts/v2_experience_eco.py; small-scale tier: --part q2tilt --fracs 0.25 --seeds 0 1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=16
cd /home/caroyf/myproject/ACMEC
python scripts/v2_experience_eco.py "$@"
