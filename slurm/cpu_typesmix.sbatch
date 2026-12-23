#!/bin/bash
#SBATCH --job-name=typesmix
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Section 7 follow-up (2026-12-22, approved "3项实验全跑"): type worlds with welfare parts and the mixed-type closed loop
# (scripts/v2_grow.py TF_* / MIX_* --welfare-parts -> grow/wel_parts/). Analysis: scripts/v2_types_mix.py.
#   TYPES_TIER=test : 0-7  checks and small tier (MIX_* to 2024-03; TF_NOV seed 0 full)
#   TYPES_TIER=full : 0-38 TF_* seeds 0-4 (without TF_NOV seed 0) and MIX nets seeds 0-4, full horizon
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
TASKS=()
if [ "${TYPES_TIER:-test}" = "test" ]; then
  TASKS=("MIX_ALLN 0 2024-03" "MIX_ALLO 0 2024-03" "MIX 0 2024-03" "MIX 1 2024-03" "MIX_N2E 0 2024-03"
         "MIX_N2O 0 2024-03" "MIX_E2N 0 2024-03" "TF_NOV 0 full")
else
  for s in 1 2 3 4; do TASKS+=("TF_NOV $s full"); done
  for net in TF_EXP TF_ORG MIX MIX_N2E50 MIX_N2E MIX_N2O MIX_E2N; do for s in 0 1 2 3 4; do TASKS+=("$net $s full"); done; done
fi
read -r NET SEED UNTIL <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "tier ${TYPES_TIER:-test} task $SLURM_ARRAY_TASK_ID / ${#TASKS[@]}: $NET seed $SEED until $UNTIL (welfare parts)"
if [ "$UNTIL" = "full" ]; then
  python scripts/v2_grow.py --net "$NET" --seed "$SEED" --welfare-parts
else
  python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL" --welfare-parts
fi
