#!/bin/bash
#SBATCH --job-name=exp_gpu
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=160G
#SBATCH --time=12:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%j.out
# Repeat-decision welfare weights (2026-12-07): scripts/v2_experience.py --part sim | est ; small tiers first
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
cd /home/caroyf/myproject/ACMEC
python scripts/v2_experience.py "$@"
