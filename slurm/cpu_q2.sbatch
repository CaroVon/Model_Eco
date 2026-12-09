#!/bin/bash
#SBATCH --job-name=q2
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Quality tier Q2 (2026-12-04), small-scale tier: PWQ2_0.00 (world 3 + Q2) and PWQ2_1.00 (world 2 + Q2, appendix) at
# 2024-03 and 2024-09, 2 seeds. Needs v2_mech/q_ext_hinge.npy (v2_risk_checks.py --part q2ext). Q0 = PW_F1_<c>,
# Q3 = PWQ_<c> exist at the same horizons.
# usage: sbatch --array=0-7 slurm/cpu_q2.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in PWQ2_0.00 PWQ2_1.00; do
  for u in 2024-03 2024-09; do for s in 0 1; do TASKS+=("$net $u $s"); done; done; done
read -r NET UNTIL SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET until $UNTIL seed $SEED"
python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL"
