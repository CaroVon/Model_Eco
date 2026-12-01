#!/bin/bash
#SBATCH --job-name=worlds
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Three worlds of the paper, small-scale tier (2026-12-01): W_POP / W_FIT at 2024-03, 2024-09 and the full horizon,
# PF_BASE (world 2) at 2024-03 and 2024-09; 2 seeds each. Full horizon of W_* -> grow/W_*_<seed>.parquet, truncated
# horizons -> grow/mech/<net>__<until>__<seed>.parquet.
# usage: sbatch --array=0-15 --exclude=<ds nodes> slurm/cpu_worlds.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in W_POP W_FIT; do for u in 2024-03 2024-09 full; do for s in 0 1; do TASKS+=("$net $u $s"); done; done; done
for u in 2024-03 2024-09; do for s in 0 1; do TASKS+=("PF_BASE $u $s"); done; done
read -r NET UNTIL SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET until $UNTIL seed $SEED"
if [[ "$UNTIL" == "full" ]]; then
  python scripts/v2_grow.py --net "$NET" --seed "$SEED"
else
  python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL"
fi
