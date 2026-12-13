#!/bin/bash
#
# Submits the noise-aware paper's experiments through
# scripts/submit_exaqc_moo_jobs.sh, one Slurm job per run. Run it from the
# EXAQC repository root on the cluster's login node:
#
#   bash run_paper_experiments.sh <experiment> [<min_run> <max_run>]
#
#   experiment   cards | core | sweep | objectives | ladder | components |
#                placement | scaling | images | all
#                (all = every UCI experiment; images is separate, see below)
#   min_run/max_run  run (seed) indices, default 1 10
#
# for example:
#
#   bash run_paper_experiments.sh cards              # once, before sweep/ladder
#   DRY_RUN=1 bash run_paper_experiments.sh all      # print every sbatch line
#   bash run_paper_experiments.sh core 1 10
#
# Every arm uses the same search settings (the job script's UCI defaults:
# 2000 genomes, population 30, 30 epochs, batch 3, lr 0.005, 1-3 mutations,
# parent strategy uniform 5 5) and an 80/10/10 stratified split, so arms differ
# only in what the experiment varies. Each arm gets its own tag, since
# OBJECTIVES and NOISE_IDLE do not appear in the run name.
#
# Settings (environment variables):
#   CALIBRATION  IBM calibration used everywhere (default ibm_fez:2026-11-27;
#                fetch it first with src.examples.collect_calibration)
#   DATASETS     datasets for core/objectives/ladder/components/placement
#                (default "iris wine seeds breast_cancer")
#   SWEEP_DATASETS  datasets for the noise-strength sweep (default "iris wine seeds")
#   SCALES       error scales for the sweep (default "0.5 1 2 5 10")
#   CARD_DIR     where the generated card files live (default $HOME/exaqc_cards);
#                keep them there: a restarted run reads its card from that path
#   IMAGE_DATASETS  datasets for the images experiment (default
#                "mnist fashion_mnist cifar10"); 4/4 qubits on the GOOD4 chain,
#                CNN encoder, the job script's image defaults (500 genomes,
#                20 epochs, batch 32, lr 0.001, full splits, official test set)
#   DATA_DIR     absolute path holding MNIST/, FashionMNIST/ and
#                cifar-10-batches-py/ (required for images; jobs never download)
#   DRY_RUN      print the sbatch commands instead of submitting
# Anything else the submit script reads (N_TASKS, TIME_LIMIT, ACCOUNT, ...)
# passes through.

set -euo pipefail

EXPERIMENT=${1:?usage: bash run_paper_experiments.sh <experiment> [<min_run> <max_run>]}
MIN_RUN=${2:-1}
MAX_RUN=${3:-10}

CALIBRATION=${CALIBRATION:-ibm_fez:2026-11-27}
DATASETS=${DATASETS:-iris wine seeds breast_cancer}
SWEEP_DATASETS=${SWEEP_DATASETS:-iris wine seeds}
SCALES=${SCALES:-0.5 1 2 5 10}
CARD_DIR=${CARD_DIR:-$HOME/exaqc_cards}
SUBMIT="sh scripts/submit_exaqc_moo_jobs.sh"
CAL_TAG=${CALIBRATION//:/_}

# Qubit chains (4 qubits: iris, wine; 6: seeds; 8: breast_cancer). The defaults
# are for ibm_fez 2026-11-27; for another calibration, pick new ones with
# rank_chains.py and set GOOD4/GOOD6/GOOD8 and BAD4/BAD6/BAD8.
GOOD4=${GOOD4:-21,22,23,24}
GOOD6=${GOOD6:-4,3,16,23,22,21}
GOOD8=${GOOD8:-6,5,4,3,16,23,22,21}
BAD4=${BAD4:-60,61,76,81}
BAD6=${BAD6:-61,62,63,64,65,77}
BAD8=${BAD8:-65,77,85,84,83,96,103,104}

export TEST_FRACTION=0.1 VALIDATION_FRACTION=0.1 NOISE_CALIBRATION=$CALIBRATION

# The good (low-error) chain for each dataset's input qubits.
good_chain() {
    case "$1" in
        iris | wine | mnist | fashion_mnist | cifar10) echo "$GOOD4" ;;
        seeds) echo "$GOOD6" ;;
        breast_cancer) echo "$GOOD8" ;;
    esac
}

# A poor chain of the same length (90th percentile of usable chains).
bad_chain() {
    case "$1" in
        iris | wine | mnist | fashion_mnist | cifar10) echo "$BAD4" ;;
        seeds) echo "$BAD6" ;;
        breast_cancer) echo "$BAD8" ;;
    esac
}

# Card files made by make_ablation_cards.py for a chain: <stem>_x<scale>, <stem>_depol.
card_file() {
    local chain=$1 suffix=$2
    echo "$CARD_DIR/device_card_${CAL_TAG}_${chain//,/-}_${suffix}.json"
}

need_card() {
    [ -f "$1" ] || { echo "error: missing $1; run '$0 cards' first" >&2; exit 2; }
}

# submit <tag> <dataset> [VAR=value ...]: one job per run index.
submit() {
    local tag=$1 dataset=$2
    shift 2
    env "$@" $SUBMIT "$MIN_RUN" "$MAX_RUN" "$tag" "$dataset"
}

cards() {
    local dataset chain scales_csv
    scales_csv=$(echo "$SCALES" | tr ' ' ',')
    for dataset in $DATASETS $SWEEP_DATASETS; do
        chain=$(good_chain "$dataset")
        PYTHONPATH=. python "$(dirname "$0")/make_ablation_cards.py" --calibration "$CALIBRATION" --qubits "$chain" \
            --scales "$scales_csv" --out_dir "$CARD_DIR"
    done
}

# Core 1: noiseless search vs noise-aware training vs the full method.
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

# Core 3: noise-strength sweep, with and without the p_fail objective at each scale.
sweep() {
    local dataset chain scale label card
    for dataset in $SWEEP_DATASETS; do
        chain=$(good_chain "$dataset")
        for scale in $SCALES; do
            label=$(printf '%g' "$scale" | tr . p)
            card=$(card_file "$chain" "x$label")
            need_card "$card"
            submit sweep_aware "$dataset" DEVICE_CARD="$card" NOISE_QUBITS="$chain" \
                OBJECTIVES="loss:1 p_fail:1"
            submit sweep_gates "$dataset" DEVICE_CARD="$card" NOISE_QUBITS="$chain" \
                OBJECTIVES="loss:1 n_enabled_gates:1"
        done
    done
}

# Ablation 5: which objectives matter, and NSGA-II vs NSGA-III.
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

# Ablation 6: noise-model detail ladder, depolarizing -> median card -> full profile.
# (calibration_full is core_full.)
ladder() {
    local dataset chain card
    for dataset in $DATASETS; do
        chain=$(good_chain "$dataset")
        card=$(card_file "$chain" depol)
        need_card "$card"
        submit ladder_depol "$dataset" DEVICE_CARD="$card" NOISE_QUBITS="$chain" OBJECTIVES="loss:1 p_fail:1"
        submit ladder_median "$dataset" DEVICE_CARD=calibration NOISE_QUBITS="$chain" OBJECTIVES="loss:1 p_fail:1"
    done
}

# Ablation 7: noise components. Gate errors only (median, no idle), median +
# idle is ladder_median, full without idle here, full with everything is core_full.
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

# Ablation 8: good vs bad qubit placement (the good chain is core_full).
placement() {
    local dataset
    for dataset in $DATASETS; do
        submit place_bad "$dataset" DEVICE_CARD=calibration_full NOISE_QUBITS="$(bad_chain "$dataset")" \
            OBJECTIVES="loss:1 p_fail:1"
    done
}

# Supporting: qubit scaling on iris, 4 / 6 / 8 input qubits (4 is core_full).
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
    cards) cards ;;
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
