#!/bin/bash
#
# Submits the noise-aware paper's experiments through
# scripts/submit_exaqc_moo_jobs.sh, one Slurm job per run. Run it from the
# EXAQC repository root on the cluster's login node:
#
#   bash run_noise_experiments.sh <experiment> [<min_run> <max_run>]
#
#   experiment   core | sweep | objectives | ladder | components | placement |
#                scaling | images | all
#                (all = every UCI experiment; images is separate, see below).
#                Every experiment except scaling also takes the image
#                datasets in DATASETS / SWEEP_DATASETS (needs DATA_DIR), and
#                the RL environments cartpole, frozenlake (4-qubit chains),
#                walker2d (6) and mountaincar_continuous (the first 2 qubits
#                of the 4-qubit chains).
#   min_run/max_run  run (seed) indices, default 1 10
#
# for example:
#
#   DRY_RUN=1 bash run_noise_experiments.sh all      # print every sbatch line
#   bash run_noise_experiments.sh core 1 10
#
# Every noisy arm builds its noise from the IBM calibration file itself
# (--noise_device_card calibration / calibration_full); the noise-strength
# sweep and the depolarizing rung transform it with --noise_scale and
# --noise_depolarize, so no card files are needed. Every arm uses the same
# search settings (the job script's defaults) and, for UCI, an 80/10/10
# stratified split, so arms differ only in what the experiment varies. Each
# arm gets its own tag, since OBJECTIVES and NOISE_IDLE do not appear in the
# run name.
#
# Settings (environment variables):
#   CALIBRATION  IBM calibration used everywhere (default ibm_fez:2026-11-27;
#                fetch it first with src.examples.collect_calibration)
#   GOOD4/GOOD6/GOOD8, BAD4/BAD6/BAD8
#                good and poor qubit chains of 4, 6 and 8 qubits for that
#                calibration (pick them with rank_chains.py)
#   DATASETS     datasets for core/objectives/ladder/components/placement
#                (default "iris wine seeds breast_cancer")
#   SWEEP_DATASETS  datasets for the noise-strength sweep (default "iris wine seeds")
#   SCALES       error scales for the sweep (default "0.5 2 5 10"; scale 1 is
#                core_full / core_noisytrain)
#   BREAST_OUTPUT_QUBITS  output qubits for breast_cancer (unset keeps the
#                submit script's default)
#   IMAGE_DATASETS  datasets for the images experiment (default
#                "mnist fashion_mnist cifar10"); 4/4 qubits on the GOOD4 chain,
#                CNN encoder, the job script's image defaults (500 genomes,
#                20 epochs, batch 32, lr 0.001, full splits, official test set)
#   DATA_DIR     absolute path holding MNIST/, FashionMNIST/ and
#                cifar-10-batches-py/ (required for images; jobs never download)
#   INPUT_QUBITS / OUTPUT_QUBITS  qubit counts for the image datasets (passed
#                to the submit script; the image chains follow INPUT_QUBITS)
#   TAG_SUFFIX   appended to every tag, e.g. _6q
#   DRY_RUN      print the sbatch commands instead of submitting
# Anything else the submit script reads (N_TASKS, TIME_LIMIT, ACCOUNT, ...)
# passes through.

set -euo pipefail

EXPERIMENT=${1:?usage: bash run_noise_experiments.sh <experiment> [<min_run> <max_run>]}
MIN_RUN=${2:-1}
MAX_RUN=${3:-10}

CALIBRATION=${CALIBRATION:-ibm_fez:2026-11-27}
DATASETS=${DATASETS:-iris wine seeds breast_cancer}
SWEEP_DATASETS=${SWEEP_DATASETS:-iris wine seeds}
SCALES=${SCALES:-0.5 2 5 10}
SUBMIT="sh scripts/submit_exaqc_moo_jobs.sh"

# Qubit chains (4 qubits: iris, wine and the images; 6: seeds; 8:
# breast_cancer). The defaults are for ibm_fez 2026-11-27.
GOOD4=${GOOD4:-21,22,23,24}
GOOD6=${GOOD6:-4,3,16,23,22,21}
GOOD8=${GOOD8:-6,5,4,3,16,23,22,21}
BAD4=${BAD4:-60,61,76,81}
BAD6=${BAD6:-61,62,63,64,65,77}
BAD8=${BAD8:-65,77,85,84,83,96,103,104}

export TEST_FRACTION=0.1 VALIDATION_FRACTION=0.1 NOISE_CALIBRATION=$CALIBRATION

# The good (low-error) chain for each dataset's input qubits. The image
# datasets take INPUT_QUBITS (4, 6 or 8; default 4).
good_chain() {
    case "$1" in
        iris | wine | cartpole | frozenlake) echo "$GOOD4" ;;
        mnist | fashion_mnist | cifar10) eval "echo \"\$GOOD${INPUT_QUBITS:-4}\"" ;;
        seeds | walker2d) echo "$GOOD6" ;;
        mountaincar_continuous) echo "$GOOD4" | cut -d, -f1-2 ;;
        breast_cancer) echo "$GOOD8" ;;
    esac
}

# A poor chain of the same length (90th percentile of usable chains).
bad_chain() {
    case "$1" in
        iris | wine | cartpole | frozenlake) echo "$BAD4" ;;
        mnist | fashion_mnist | cifar10) eval "echo \"\$BAD${INPUT_QUBITS:-4}\"" ;;
        seeds | walker2d) echo "$BAD6" ;;
        mountaincar_continuous) echo "$BAD4" | cut -d, -f1-2 ;;
        breast_cancer) echo "$BAD8" ;;
    esac
}

# submit <tag> <dataset> [VAR=value ...]: one job per run index.
submit() {
    # TAG_SUFFIX (e.g. _6q) keeps runs that differ only in qubit counts, which
    # the run name does not show, in separate archives
    local tag=$1${TAG_SUFFIX:-} dataset=$2
    shift 2
    if [ "$dataset" = breast_cancer ] && [ -n "${BREAST_OUTPUT_QUBITS:-}" ]; then
        set -- OUTPUT_QUBITS="$BREAST_OUTPUT_QUBITS" "$@"
    fi
    case "$dataset" in
        mnist | fashion_mnist | cifar10)
            # images are scored on their official test split, not a carved
            # one, and read from DATA_DIR (jobs never download)
            : "${DATA_DIR:?set DATA_DIR to the absolute folder holding the image datasets}"
            env -u TEST_FRACTION -u VALIDATION_FRACTION DATA_DIR="$DATA_DIR" "$@" \
                $SUBMIT "$MIN_RUN" "$MAX_RUN" "$tag" "$dataset"
            ;;
        cartpole | frozenlake | mountaincar_continuous | walker2d)
            # environments have no dataset to split
            env -u TEST_FRACTION -u VALIDATION_FRACTION "$@" \
                $SUBMIT "$MIN_RUN" "$MAX_RUN" "$tag" "$dataset"
            ;;
        *) env "$@" $SUBMIT "$MIN_RUN" "$MAX_RUN" "$tag" "$dataset" ;;
    esac
}

# Core: noiseless search vs noise-aware training vs the full method.
core() {
    local dataset chain
    for dataset in $DATASETS; do
        chain=$(good_chain "$dataset")
        submit core_noiseless "$dataset" DEVICE_CARD=none OBJECTIVES="loss:1 n_enabled_gates:1"
        submit core_noisytrain "$dataset" DEVICE_CARD=calibration_full NOISE_QUBITS="$chain" \
            OBJECTIVES="loss:1 n_enabled_gates:1"
        submit core_full "$dataset" DEVICE_CARD=calibration_full NOISE_QUBITS="$chain" \
            OBJECTIVES="loss:1 p_fail:1"
    done
}

# Noise-strength sweep: the full profile with all of its error scaled, with
# and without the p_fail objective. The scale is part of the run name (_x5).
sweep() {
    local dataset chain scale
    for dataset in $SWEEP_DATASETS; do
        chain=$(good_chain "$dataset")
        for scale in $SCALES; do
            submit sweep_aware "$dataset" DEVICE_CARD=calibration_full NOISE_SCALE="$scale" \
                NOISE_QUBITS="$chain" OBJECTIVES="loss:1 p_fail:1"
            submit sweep_gates "$dataset" DEVICE_CARD=calibration_full NOISE_SCALE="$scale" \
                NOISE_QUBITS="$chain" OBJECTIVES="loss:1 n_enabled_gates:1"
        done
    done
}

# Objectives: which ones matter, and NSGA-II vs NSGA-III.
# (loss + n_enabled_gates and NSGA-II loss + p_fail are core_noisytrain / core_full.)
objectives() {
    local dataset chain
    for dataset in $DATASETS; do
        chain=$(good_chain "$dataset")
        local common=(DEVICE_CARD=calibration_full NOISE_QUBITS="$chain")
        submit obj_pfail "$dataset" "${common[@]}" ALGORITHM=nsga3 OBJECTIVES="loss:1 p_fail:1"
        submit obj_gap "$dataset" "${common[@]}" ALGORITHM=nsga3 OBJECTIVES="loss:1 p_fail:1 noise_gap:1"
        submit obj_time "$dataset" "${common[@]}" OBJECTIVES="loss:1 total_time_ns:1"
        submit obj_entmax "$dataset" "${common[@]}" ALGORITHM=nsga3 OBJECTIVES="loss:1 p_fail:1 n_entanglers:-1"
    done
}

# Noise-model ladder: depolarizing gates only -> median card -> full profile
# (core_full). The depolarizing rung keeps each gate's median total error.
ladder() {
    local dataset chain
    for dataset in $DATASETS; do
        chain=$(good_chain "$dataset")
        submit ladder_depol "$dataset" DEVICE_CARD=calibration NOISE_DEPOLARIZE=1 NOISE_IDLE=0 \
            NOISE_QUBITS="$chain" OBJECTIVES="loss:1 p_fail:1"
        submit ladder_median "$dataset" DEVICE_CARD=calibration NOISE_QUBITS="$chain" \
            OBJECTIVES="loss:1 p_fail:1"
    done
}

# Noise components: median gate errors only (no idle); median + idle is
# ladder_median; full profile without idle here; everything is core_full.
components() {
    local dataset chain
    for dataset in $DATASETS; do
        chain=$(good_chain "$dataset")
        submit comp_gatesonly "$dataset" DEVICE_CARD=calibration NOISE_IDLE=0 NOISE_QUBITS="$chain" \
            OBJECTIVES="loss:1 p_fail:1"
        submit comp_fullnoidle "$dataset" DEVICE_CARD=calibration_full NOISE_IDLE=0 NOISE_QUBITS="$chain" \
            OBJECTIVES="loss:1 p_fail:1"
    done
}

# Placement: a poor qubit chain (the good one is core_full).
placement() {
    local dataset
    for dataset in $DATASETS; do
        submit place_bad "$dataset" DEVICE_CARD=calibration_full NOISE_QUBITS="$(bad_chain "$dataset")" \
            OBJECTIVES="loss:1 p_fail:1"
    done
}

# Scaling: iris on 6 and 8 input qubits (4 is core_full).
scaling() {
    submit scale6q iris INPUT_QUBITS=6 DEVICE_CARD=calibration_full NOISE_QUBITS="$GOOD6" \
        OBJECTIVES="loss:1 p_fail:1"
    submit scale8q iris INPUT_QUBITS=8 DEVICE_CARD=calibration_full NOISE_QUBITS="$GOOD8" \
        OBJECTIVES="loss:1 p_fail:1"
}

# Images: the core comparison plus the noise-model ladder on the image
# datasets. Each image genome takes far longer than a UCI one, so only these
# arms; widen it by running other experiments with DATASETS set to images.
images() {
    : "${DATA_DIR:?set DATA_DIR to the absolute folder holding the image datasets}"
    export DATA_DIR
    # images are scored on their official test split, not a carved one
    unset TEST_FRACTION VALIDATION_FRACTION
    local DATASETS=${IMAGE_DATASETS:-mnist fashion_mnist cifar10}
    core
    ladder
}

case "$EXPERIMENT" in
    core) core ;;
    sweep) sweep ;;
    objectives) objectives ;;
    ladder) ladder ;;
    components) components ;;
    placement) placement ;;
    scaling) scaling ;;
    images) images ;;
    all) core; sweep; objectives; ladder; components; placement; scaling ;;
    *) echo "error: unknown experiment $EXPERIMENT" >&2; exit 2 ;;
esac
