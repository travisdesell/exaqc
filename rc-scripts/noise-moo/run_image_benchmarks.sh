#!/bin/bash
#
# Submits the noise-aware paper's experiments on the image datasets: the same
# ablations as the UCI runs (core, noise-strength sweep, objectives,
# noise-model ladder, noise components, poor qubit chain), on IBM Fez's
# 2026-12-13 calibration with 4/4 qubits and the CNN encoder (500 genomes, 20
# epochs). The UCI qubit-count scaling study is left out, since the images use
# 4 qubits. 20 jobs per dataset per run index.
#
# By default mnist and fashion_mnist; cifar10 is run separately. Run from the
# EXAQC repo root on the cluster login node, with run_noise_experiments.sh in
# the same folder as this script:
#
#   DRY_RUN=1 bash rc-scripts/noise-moo/run_image_benchmarks.sh 1 1      # print, don't submit
#   bash rc-scripts/noise-moo/run_image_benchmarks.sh 1 3                # mnist + fashion_mnist
#   IMAGE_DATASETS=cifar10 bash rc-scripts/noise-moo/run_image_benchmarks.sh 1 3
#
# Needs the repo's --noise_scale / --noise_depolarize changes, the calibration
# file data/calibration/ibm_fez/ibm_fez_2026-12-13.json, and the datasets in
# DATA_DIR (MNIST/, FashionMNIST/, cifar-10-batches-py/; jobs never download).
# EXPERIMENTS picks a subset, e.g. EXPERIMENTS="core sweep ladder"; SCALES the
# sweep points.

set -euo pipefail

MIN_RUN=${1:-1}
MAX_RUN=${2:-3}
HERE=$(dirname "$0")

export DATA_DIR=${DATA_DIR:-/home/dk7405/datasets}
export CALIBRATION=ibm_fez:2026-12-13
export GOOD4=142,143,144,145
export BAD4=52,53,54,55
IMAGE_DATASETS=${IMAGE_DATASETS:-mnist fashion_mnist}
export DATASETS=$IMAGE_DATASETS SWEEP_DATASETS=$IMAGE_DATASETS
EXPERIMENTS=${EXPERIMENTS:-core sweep objectives ladder components placement}

[ -f data/calibration/ibm_fez/ibm_fez_2026-12-13.json ] || [ -n "${DRY_RUN:-}" ] || {
    echo "error: data/calibration/ibm_fez/ibm_fez_2026-12-13.json is missing; copy it here first" >&2
    exit 2
}
for dataset in $IMAGE_DATASETS; do
    case "$dataset" in
        mnist) dir=MNIST ;;
        fashion_mnist) dir=FashionMNIST ;;
        cifar10) dir=cifar-10-batches-py ;;
        *) echo "error: not an image dataset: $dataset" >&2; exit 2 ;;
    esac
    [ -d "$DATA_DIR/$dir" ] || [ -n "${DRY_RUN:-}" ] || {
        echo "error: $DATA_DIR/$dir is missing; download it first (jobs never download)" >&2
        exit 2
    }
done

for experiment in $EXPERIMENTS; do
    case "$experiment" in
        scaling | images | all)
            echo "error: $experiment is not an image ablation; use core sweep objectives ladder components placement" >&2
            exit 2
            ;;
    esac
    bash "$HERE/run_noise_experiments.sh" "$experiment" "$MIN_RUN" "$MAX_RUN"
done
