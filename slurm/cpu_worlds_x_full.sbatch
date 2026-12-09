#!/bin/bash
#SBATCH --job-name=worldsx5
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Appendix world W_FITX to 5 seeds at the full horizon (risk check 7, approved 2026-12-04): seeds 2-4
# -> grow/W_FITX_<seed>.parquet (seeds 0-1 from cpu_worlds_x.sbatch).
# usage: sbatch --array=0-2 slurm/cpu_worlds_x_full.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
SEED=$((SLURM_ARRAY_TASK_ID + 2))
echo "task $SLURM_ARRAY_TASK_ID: W_FITX full seed $SEED"
python scripts/v2_grow.py --net W_FITX --seed "$SEED"
