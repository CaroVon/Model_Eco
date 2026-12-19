#!/bin/bash
#SBATCH --job-name=ecofull
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Closed-loop logsum, full tier (2026-12-15, approved: "一次性挂完"): seeds 2-4 of the 25 small-tier networks
# (cpu_eco.sbatch ran seeds 0-1) + the tilt at r = 0 (popularity removed at today's dispersion), seeds 0-4.
# Output grow/wel/<NET>__full__<seed>.parquet.  usage: sbatch --array=0-84%30 slurm/cpu_eco_full.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
cd /home/caroyf/myproject/ACMEC
TASKS=()
NETS=()
for c in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do NETS+=("PW_F1_$c" "PWQ_$c"); done
NETS+=(W_POP W_FIT W1FE W3Q3 W3Q2 TL_Q0_0.30 TL_Q0_0.50 TL_Q0_0.70 TL_Q3_0.30 TL_Q3_0.50 TL_Q3_0.70)
for net in "${NETS[@]}"; do for s in 2 3 4; do TASKS+=("$net $s"); done; done
for net in TL_Q0_0.00 TL_Q3_0.00; do for s in 0 1 2 3 4; do TASKS+=("$net $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID / ${#TASKS[@]}: $NET full horizon seed $SEED"
python scripts/v2_grow.py --net "$NET" --seed "$SEED" --welfare
