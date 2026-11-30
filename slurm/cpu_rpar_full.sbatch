#!/bin/bash
#SBATCH --job-name=rparfull
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Momentum-parametrization round, full scale (approved 2026-11-30): closed loops of K_RLIN / K_RHINGE (full-sample
# fits of v2_mech --part rpar --fracs 1.0), 5 seeds each, full horizon. Output: grow/<net>_<seed>.parquet
# usage: sbatch --array=0-9 slurm/cpu_rpar_full.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
NETS=(K_RLIN K_RHINGE)
NET=${NETS[$((SLURM_ARRAY_TASK_ID / 5))]}; SEED=$((SLURM_ARRAY_TASK_ID % 5))
echo "task $SLURM_ARRAY_TASK_ID: $NET seed $SEED"
python scripts/v2_grow.py --net "$NET" --seed "$SEED"
