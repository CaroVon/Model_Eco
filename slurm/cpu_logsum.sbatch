#!/bin/bash
#SBATCH --job-name=logsum
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=4
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%j.out
# Logsum welfare (2026-12-05), scripts/v2_logsum_welfare.py; small tiers first.
# usage: sbatch slurm/cpu_logsum.sbatch --fracs 0.1 0.25 0.5 --seeds 0 1
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=4
cd /home/caroyf/myproject/ACMEC
python scripts/v2_logsum_welfare.py "$@"
