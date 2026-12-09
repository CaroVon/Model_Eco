#!/bin/bash
#SBATCH --job-name=pfb
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Risk check 5 (2026-12-04): cold-start exposure sensitivity in the closed loop, small-scale tier: PFB_<shift>_<rule>
# (v2_grow.py) at 2024-03 and 2024-09, 2 seeds; PF_BASE at the same horizons exists (cpu_worlds.sbatch).
# usage: sbatch --array=0-23 slurm/cpu_pfb.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
TASKS=()
for net in PFB_0.25_d10a90 PFB_0.50_d10a90 PFB_1.00_d10a90 PFB_0.50_d3a30 PFB_0.50_a90 PFB_0.50_d10; do
  for u in 2024-03 2024-09; do for s in 0 1; do TASKS+=("$net $u $s"); done; done; done
read -r NET UNTIL SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET until $UNTIL seed $SEED"
python scripts/v2_grow.py --net "$NET" --seed "$SEED" --until "$UNTIL"
