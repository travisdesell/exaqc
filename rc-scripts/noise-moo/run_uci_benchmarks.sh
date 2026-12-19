#!/bin/bash
#
# Submits every UCI experiment for the noise-aware paper (iris, wine, seeds,
# breast_cancer) on IBM Fez's 2026-12-13 calibration. Run from the EXAQC repo
# root on the cluster login node, with run_paper_experiments.sh in
# the same folder as this script:
#
#   bash ~/exaqc_paper/run_uci_benchmarks.sh [<min_run> <max_run>]   # default 1 10
#   DRY_RUN=1 bash ~/exaqc_paper/run_uci_benchmarks.sh 1 5            # print, don't submit
#
# Needs data/calibration/ibm_fez/ibm_fez_2026-12-13.json in the repo (no card
# files). EXPERIMENTS picks a subset, e.g.
# EXPERIMENTS="core sweep ladder".

set -euo pipefail

MIN_RUN=${1:-1}
MAX_RUN=${2:-10}
HERE=$(dirname "$0")

export CALIBRATION=ibm_fez:2026-12-13
export GOOD4=142,143,144,145
export GOOD6=142,143,144,145,146,147
export GOOD8=127,137,147,146,145,144,143,142
export BAD4=52,53,54,55
export BAD6=86,87,88,89,90,91
export BAD8=49,50,51,52,53,54,55,59
export DATASETS="iris wine seeds breast_cancer"
export SWEEP_DATASETS="iris wine seeds"
# breast_cancer with 1 output qubit, as in the 2026 PPSN runs (the submit
# script's default is now 8); remove this line to keep 8.
export BREAST_OUTPUT_QUBITS=${BREAST_OUTPUT_QUBITS:-1}

for experiment in ${EXPERIMENTS:-core sweep objectives ladder components placement scaling}; do
    echo "== $experiment" >&2
    bash "$HERE/run_noise_experiments.sh" "$experiment" "$MIN_RUN" "$MAX_RUN"
done
