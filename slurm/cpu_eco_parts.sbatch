#!/bin/bash
#SBATCH --job-name=ecoparts
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Closed-loop tilt under the symmetric valuation (2026-12-19, approved: "跑这两个实验"): today (PW_F1_1.00, PWQ_1.00)
# and the tilt networks TL_Q0_<r>, TL_Q3_<r>, 5 seeds, with E_p[B0] split by part (v2_grow.py --welfare-parts).
# Output grow/wel_parts/<NET>__full__<seed>.parquet.  usage: sbatch --array=0 (test), then --array=1-49%30
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
TASKS=()
NETS=(PW_F1_1.00 PWQ_1.00)
for r in 0.00 0.30 0.50 0.70; do NETS+=("TL_Q0_$r" "TL_Q3_$r"); done
for net in "${NETS[@]}"; do for s in 0 1 2 3 4; do TASKS+=("$net $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID / ${#TASKS[@]}: $NET full horizon seed $SEED (welfare parts)"
python scripts/v2_grow.py --net "$NET" --seed "$SEED" --welfare-parts
