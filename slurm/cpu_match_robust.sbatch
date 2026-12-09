#!/bin/bash
#SBATCH --job-name=matchrob
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Match-index robustness (2026-12-04): replay saved closed loops and record alternative match indices of the chosen
# parents (scripts/v2_match_robust.py). Step 0 of the plan; nested author subsamples 10% -> 25% -> 50%.
# usage: FRAC=0.1 M3=1 sbatch --array=0-N slurm/cpu_match_robust.sbatch   (task id -> run in RUNS)
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
RUNS=(real PF_BASE_0 PF_BASE_1 W_POP_0 W_POP_1 W_FIT_0 W_FIT_1 W_FITX_0 W_FITX_1 K_HINGE_FE_0 K_HINGE_FE_1
      PWQ_0.00__full__0 PWQ_0.00__full__1 ${EXTRA_RUNS})
RUN=${RUNS[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID: $RUN frac ${FRAC:-0.1} m3 ${M3:-0}"
python scripts/v2_match_robust.py --run "$RUN" --frac "${FRAC:-0.1}" $([[ "${M3:-0}" == 1 ]] && echo --m3)
