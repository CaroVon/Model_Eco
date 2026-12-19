#!/bin/bash
#SBATCH --job-name=eco
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Closed-loop logsum, small-scale tier (2026-12-14, approved): v2_grow.py --welfare, full horizon, seeds 0 1
# (the full tier is 5 seeds; 2024-03 / 2024-09 are read off the same runs: the random stream is sequential in time).
# Networks: Q0 = PW_F1_<c> (7 c), W_POP (world 1), W_FIT (world 3: fit + quality Q0), TL_Q0_<r> (3 r);
#           FE = PWQ_<c> (7 c), W1FE (world 1), W3Q3 / W3Q2 (world 3: fit + quality Q3 / Q2), TL_Q3_<r> (3 r).
# Output grow/wel/<NET>__full__<seed>.parquet.  usage: sbatch --array=0-49%25 slurm/cpu_eco.sbatch
# smoke test: sbatch --array=0-2 --export=ALL,ECO_SMOKE=1 --time=01:00:00 slurm/cpu_eco.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
if [[ -n "$ECO_SMOKE" ]]; then
  NETS=(PW_F1_1.00 W3Q2 TL_Q3_0.30)
  NET=${NETS[$SLURM_ARRAY_TASK_ID]}
  echo "smoke $SLURM_ARRAY_TASK_ID: $NET until 2023-09 seed 0"
  python scripts/v2_grow.py --net "$NET" --seed 0 --until 2023-09 --welfare
  exit
fi
TASKS=()
for c in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do for s in 0 1; do TASKS+=("PW_F1_$c $s" "PWQ_$c $s"); done; done
for net in W_POP W_FIT W1FE W3Q3 W3Q2 TL_Q0_0.30 TL_Q0_0.50 TL_Q0_0.70 TL_Q3_0.30 TL_Q3_0.50 TL_Q3_0.70; do
  for s in 0 1; do TASKS+=("$net $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID / ${#TASKS[@]}: $NET full horizon seed $SEED"
python scripts/v2_grow.py --net "$NET" --seed "$SEED" --welfare
