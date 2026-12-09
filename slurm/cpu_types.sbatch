#!/bin/bash
#SBATCH --job-name=types
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Type-anchored worlds, small-scale tier (2026-12-03): T_NOV / T_EXP / T_ORG (piecewise-kernel full model estimated on
# one author type, 50% subsample, seed 0) at 2024-03, 2024-09 and the full horizon; 2 seeds each ->
# grow/mech/<net>__<until>__<seed>.parquet.
# usage: sbatch --array=0-17 --exclude=<ds nodes> slurm/cpu_types.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in T_NOV T_EXP T_ORG; do for u in 2024-03 2024-09 full; do for s in 0 1; do TASKS+=("$net $u $s"); done; done; done
read -r NET UNTIL SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET until $UNTIL seed $SEED"
if [[ "$UNTIL" == "full" ]]; then
  python scripts/v2_grow.py --net "$NET" --seed "$SEED"
else
  python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL"
fi
