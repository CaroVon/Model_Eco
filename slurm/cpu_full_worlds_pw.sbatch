#!/bin/bash
#SBATCH --job-name=fullpw
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%A_%a.out
# Full scale (approved 2026-12-02): seeds 2-4 at the full horizon for worlds 1 and 3 (W_POP, W_FIT -> grow/) and for
# every network of the popularity-weight scan except PW_F1_1.00 (= PF_BASE, copied) (-> grow/mech/), 129 tasks.
# usage: sbatch --array=0-128%40 --exclude=<ds nodes>,q001 slurm/cpu_full_worlds_pw.sbatch
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=2
NETS=(W_POP W_FIT)
for f in F05 F1 F2 F4 FK; do for c in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do
  [[ "$f" == "F1" && "$c" == "1.00" ]] || NETS+=("PW_${f}_${c}"); done; done
for c in 0.00 0.25 0.50 0.75 1.00 1.25 1.50; do NETS+=("PWQ_${c}"); done
TASKS=()
for n in "${NETS[@]}"; do for s in 2 3 4; do TASKS+=("$n $s"); done; done
read -r NET SEED <<< "${TASKS[$SLURM_ARRAY_TASK_ID]}"
echo "task $SLURM_ARRAY_TASK_ID: $NET seed $SEED (full horizon)"
python scripts/v2_grow.py --net "$NET" --seed "$SEED"
