#!/bin/bash
#SBATCH --job-name=popweight2
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Popularity-weight scan, second grid (2026-12-01): PW_<F05|F2|F4>_<c> and the quality upper bound PWQ_<c>,
# c in 0.00 ... 1.50, at 2024-03, 2024-09 and the full horizon, 2 seeds each (168 tasks). Output: grow/mech/.
# usage: sbatch --array=0-167%40 --exclude=<ds nodes>,q001 slurm/cpu_popweight2.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for f in F05 F2 F4; do for c in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do for u in 2024-03 2024-09 full; do for s in 0 1; do
  TASKS+=("PW_${f}_${c} $u $s"); done; done; done; done
for c in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do for u in 2024-03 2024-09 full; do for s in 0 1; do
  TASKS+=("PWQ_${c} $u $s"); done; done; done
read -r NET UNTIL SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET until $UNTIL seed $SEED"
if [[ "$UNTIL" == "full" ]]; then
  python scripts/v2_grow.py --net "$NET" --seed "$SEED"
else
  python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL"
fi
