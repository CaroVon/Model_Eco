#!/bin/bash
# Momentum-parametrization round, full scale: collect (after slurm/cpu_rpar_full.sbatch)
set -e
python scripts/v2_grow.py --collect
python scripts/v2_mech.py --part rpar_full_nets
