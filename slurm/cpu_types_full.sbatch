#!/bin/bash
#SBATCH --job-name=typesfull
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Type-anchored worlds, full scale (approved 2026-12-03): T_NOV / T_EXP / T_ORG, full horizon, seeds 2-4 (seeds 0-1 from
# the small tier) -> grow/mech/<net>__full__<seed>.parquet.
# usage: sbatch --array=0-8 --exclude=<ds nodes> slurm/cpu_types_full.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in T_NOV T_EXP T_ORG; do for s in 2 3 4; do TASKS+=("$net $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
python scripts/v2_grow.py --net "$NET" --seed "$SEED"
