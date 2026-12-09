#!/bin/bash
#SBATCH --job-name=matchq2
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Five match indices (v2_match_robust.py, with M3) on the Q2 full-horizon closed loops, at the same nested author
# subsamples as the other worlds (10 / 25 / 50%, seeds 0-1). Run after cpu_q2_full.sbatch.
# usage: sbatch --array=0-11 --dependency=afterok:<q2full job> slurm/cpu_match_q2.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
TASKS=()
for f in 0.1 0.25 0.5; do for r in PWQ2_0.00__full__0 PWQ2_0.00__full__1 PWQ2_1.00__full__0 PWQ2_1.00__full__1; do
  TASKS+=("$r $f"); done; done
read -r RUN FRAC <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $RUN frac $FRAC"
python scripts/v2_match_robust.py --run "$RUN" --frac "$FRAC" --m3
