#!/bin/bash
#SBATCH --job-name=rpargrow
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Momentum-parametrization round, small-scale tier (2026-11-30): closed loops of R_LIN / R_HINGE (1[r>0] + log r,
# 50% author-subsample fits) at three horizons x 2 seeds, plus the full horizon of NP_LIN / NP_HINGE (log(1 + r),
# same subsample) x 2 seeds. Output: grow/mech/<net>__<until|full>__<seed>.parquet
# usage: sbatch --array=0-15 slurm/cpu_rpar.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in R_LIN R_HINGE; do for u in 2024-03 2024-09 full; do for s in 0 1; do TASKS+=("$net $u $s"); done; done; done
for net in NP_LIN NP_HINGE; do for s in 0 1; do TASKS+=("$net full $s"); done; done
read -r NET UNTIL SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET until $UNTIL seed $SEED"
if [[ "$UNTIL" == "full" ]]; then
  python scripts/v2_grow.py --net "$NET" --seed "$SEED"
else
  python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL"
fi
