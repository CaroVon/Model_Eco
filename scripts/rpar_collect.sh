#!/bin/bash
# Momentum-parametrization round: collect the closed loops (after slurm/cpu_rpar.sbatch)
set -e
python scripts/v2_mech.py --part mechnets
python scripts/v2_mech.py --part rpar_nets
