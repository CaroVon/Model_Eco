#!/bin/bash
#SBATCH --job-name=ecopartsw
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Closed-loop worlds and popularity-weight scan under the symmetric valuation (2026-12-22, approved: "补跑对称估值的
# 闭环实验"): worlds W_FIT, W_POP, W1FE, W3Q2, W3Q3 and the scan PW_F1_c, PWQ_c (c != 1; c = 1 is in cpu_eco_parts),
# 5 seeds, with E_p[B0] split by part (v2_grow.py --welfare-parts) -> grow/wel_parts/<NET>__full__<seed>.parquet.
# Analysis: python scripts/v2_welfare_decomp.py --part closed_worlds.  usage: sbatch --array=0 (test), then 1-84%30
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
TASKS=()
NETS=(W_FIT W_POP W1FE W3Q2 W3Q3)
for c in 0.00 0.25 0.50 0.75 1.25 1.50; do NETS+=("PW_F1_$c" "PWQ_$c"); done
for net in "${NETS[@]}"; do for s in 0 1 2 3 4; do TASKS+=("$net $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID / ${#TASKS[@]}: $NET full horizon seed $SEED (welfare parts)"
python scripts/v2_grow.py --net "$NET" --seed "$SEED" --welfare-parts
