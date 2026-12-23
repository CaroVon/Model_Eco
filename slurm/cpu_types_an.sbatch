#!/bin/bash
#SBATCH --job-name=typesan
#SBATCH --partition=general
#SBATCH --account=general_group
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --output=/net/spaces/jevans/klab/caroyf/logs/%x_%j.out
# Section 7 follow-up analysis (2026-12-22): scripts/v2_types_mix.py; args passed through, several parts separated by
# ";" e.g. sbatch cpu_types_an.sbatch "--part replay --fracs 0.1 --seeds 0"
source ~/miniconda3/etc/profile.d/conda.sh; conda activate hfpa
source /home/caroyf/myproject/ACMEC/activate.sh
export OMP_NUM_THREADS=16
cd /home/caroyf/myproject/ACMEC
IFS=';' read -ra CMDS <<< "$1"
for c in "${CMDS[@]}"; do
  echo "=== v2_types_mix.py $c"
  python scripts/v2_types_mix.py $c || exit 1
done
