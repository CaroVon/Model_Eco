#!/bin/bash
#SBATCH --job-name=q2full
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Quality tier Q2 (2026-12-04), full horizon, 5 seeds (approved after the small tier, cpu_q2.sbatch):
# PWQ2_0.00 (world 3 + Q2, main) and PWQ2_1.00 (world 2 + Q2, appendix). Output grow/mech/<NET>__full__<seed>.
# usage: sbatch --array=0-9 slurm/cpu_q2_full.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in PWQ2_0.00 PWQ2_1.00; do for s in 0 1 2 3 4; do TASKS+=("$net $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET full horizon seed $SEED"
python scripts/v2_grow.py --net "$NET" --seed "$SEED"
