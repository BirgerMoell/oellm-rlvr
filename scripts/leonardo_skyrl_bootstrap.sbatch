#!/bin/bash
# Run the SkyRL/Harbor venv bootstrap on an internet-enabled serial node (login nodes kill long, heavy installs).
#   source leonardo.env; sbatch scripts/leonardo_skyrl_bootstrap.sbatch
#SBATCH --job-name=skyrl-bootstrap
#SBATCH --partition=lrd_all_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%j.%x.out
set -euo pipefail
: "${OELLM_SCRATCH:?source leonardo.env first}"
export CONTROL_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
export SCRATCH="${SCRATCH:-$OELLM_SCRATCH}"
bash "$CONTROL_ROOT/scripts/leonardo_skyrl_bootstrap.sh"
