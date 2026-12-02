#!/bin/bash
# Load the Python environment and request an AVX-512 node and your site's account.
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
set -eu
: "${LF_BUNDLE:?Set the absolute path to the LicketyFit source directory}"
: "${LF_INPUT:?Set the absolute path to selected observations.npz}"
: "${LF_OUTPUT:?Set a NEW absolute output directory}"
: "${LF_PYTHON:=python}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
cd "$LF_BUNDLE"
"$LF_PYTHON" check_environment.py
"$LF_PYTHON" run_wcsim_iwcd.py "$LF_INPUT" --output "$LF_OUTPUT" \
    --workers "$SLURM_CPUS_PER_TASK" --cache-directory "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/licketyfit-cache-$USER"
