#!/bin/bash
# Submit with your site's account options and an AVX-512F/DQ execution node.
# Use sbatch options to request CPUs, memory, and time for your sample.
set -eu
: "${LF_BUNDLE:?Set the absolute path to the LicketyFit source directory}"
: "${LF_INPUT:?Set the absolute path to selected observations.npz}"
: "${LF_OUTPUT:?Set a NEW absolute output directory}"
: "${LF_PYTHON:=python}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
cd "$LF_BUNDLE"
"$LF_PYTHON" check_environment.py
"$LF_PYTHON" run_wcsim_iwcd.py "$LF_INPUT" --output "$LF_OUTPUT" \
    --workers "${SLURM_CPUS_PER_TASK:-1}"
