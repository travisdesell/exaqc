#!/bin/sh
#
# Submits one Slurm job per EXAQC classification run.
#
#   sh scripts/submit_exaqc_classification_jobs.sh <min_run> <max_run> <tag> <dataset>
#
# for example:
#
#   POPULATION=steady_state_speciation sh scripts/submit_exaqc_classification_jobs.sh 1 5 all mnist
#   POPULATION=islands sh scripts/submit_exaqc_classification_jobs.sh 1 1 pilot cifar10
#   POPULATION=steady_state sh scripts/submit_exaqc_classification_jobs.sh 1 1 control breast_cancer
#
# POPULATION selects islands, steady_state, or steady_state_speciation.
# Dataset defaults match the speciation study profiles. Override trainer or
# population settings with the environment variables below.
#
# Environment variables:
#   POPULATION                 islands, steady_state, or steady_state_speciation
#                              (default steady_state_speciation)
#   MAX_POPULATION_SIZE        genomes retained (default 100)
#   MAX_SPECIES_SIZE           max genomes in any one species (default 10)
#   POPULATION_CUTOFF          optional initialization cutoff
#   SPECIES_THRESHOLD          join when delta <= this (default 3.0, must be > 0)
#   W_ENCODER / W_CIRCUIT / W_DECODER
#                              distance weights (default 1/3 each)
#   CIRCUIT_DISTANCE           structure, weights, or both (default both)
#   INTER_SPECIES_PARENT_RATE  fraction of multi-parent draws that mix species
#   N_ISLANDS / MAX_ISLAND_SIZE / TOPOLOGY
#                              island layout (defaults 20, 5, "2d_mesh 4 5")
#   NUMBER_GENOMES, EPOCHS, BATCH_SIZE, LEARNING_RATE, IMPROVEMENT_CUTOFF,
#   INPUT_QUBITS, OUTPUT_QUBITS, VALIDATION_FRACTION, TRAINING_SAMPLES,
#   VALIDATION_SAMPLES, INITIALIZER, STARTUP_MUTATION_STRATEGY, USE_ONLY,
#   TIME_LIMIT, DRY_RUN
#   ARCHIVE_DIR, LOG_DIR, SLURM_ACCOUNT, SLURM_PARTITION

set -eu

LOG_DIR=${LOG_DIR:-/home/os9660/exaqc/logs/exaqc_test}
ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}
export ARCHIVE_DIR

POPULATION=${POPULATION:-steady_state_speciation}
export POPULATION
MAX_POPULATION_SIZE=${MAX_POPULATION_SIZE:-100}
export MAX_POPULATION_SIZE
MAX_SPECIES_SIZE=${MAX_SPECIES_SIZE:-10}
export MAX_SPECIES_SIZE
if [ -n "${POPULATION_CUTOFF:-}" ]; then
    export POPULATION_CUTOFF
fi
SPECIES_THRESHOLD=${SPECIES_THRESHOLD:-3.0}
export SPECIES_THRESHOLD
CIRCUIT_DISTANCE=${CIRCUIT_DISTANCE:-both}
export CIRCUIT_DISTANCE
W_ENCODER=${W_ENCODER:-0.3333333333333333}
W_CIRCUIT=${W_CIRCUIT:-0.3333333333333333}
W_DECODER=${W_DECODER:-0.3333333333333333}
export W_ENCODER W_CIRCUIT W_DECODER
INTER_SPECIES_PARENT_RATE=${INTER_SPECIES_PARENT_RATE:-0.1}
export INTER_SPECIES_PARENT_RATE
N_ISLANDS=${N_ISLANDS:-20}
MAX_ISLAND_SIZE=${MAX_ISLAND_SIZE:-5}
TOPOLOGY=${TOPOLOGY:-2d_mesh 4 5}
export N_ISLANDS MAX_ISLAND_SIZE TOPOLOGY

DATASETS="breast_cancer mnist cifar10"

usage() {
    cat >&2 <<'USAGE'
usage: sh scripts/submit_exaqc_classification_jobs.sh <min_run> <max_run> <tag> <dataset>

  min_run  first run index to submit (inclusive)
  max_run  last run index to submit (inclusive); one job per index
  tag      short label for this cell (letters, digits, - and _)
  dataset  breast_cancer, mnist, or cifar10

examples:
  sh scripts/submit_exaqc_classification_jobs.sh 1 5 all mnist
  POPULATION=islands sh scripts/submit_exaqc_classification_jobs.sh 1 1 pilot cifar10
  W_ENCODER=0.2 W_CIRCUIT=0.6 W_DECODER=0.2 CIRCUIT_DISTANCE=both sh scripts/submit_exaqc_classification_jobs.sh 1 2 cal breast_cancer

environment variables (all optional; see the comments at the top of this script):
  POPULATION, MAX_POPULATION_SIZE, MAX_SPECIES_SIZE, POPULATION_CUTOFF,
  SPECIES_THRESHOLD, CIRCUIT_DISTANCE, W_ENCODER, W_CIRCUIT, W_DECODER,
  INTER_SPECIES_PARENT_RATE, N_ISLANDS, MAX_ISLAND_SIZE, TOPOLOGY,
  NUMBER_GENOMES, EPOCHS, BATCH_SIZE, LEARNING_RATE, IMPROVEMENT_CUTOFF,
  INPUT_QUBITS, OUTPUT_QUBITS, VALIDATION_FRACTION, TRAINING_SAMPLES,
  VALIDATION_SAMPLES, INITIALIZER, STARTUP_MUTATION_STRATEGY, USE_ONLY,
  TIME_LIMIT, DRY_RUN, ARCHIVE_DIR, LOG_DIR, SLURM_ACCOUNT, SLURM_PARTITION
USAGE
    exit 2
}

die() {
    printf 'error: %s\n\n' "$*" >&2
    usage
}

log() {
    printf 'submit: %s\n' "$*" >&2
}

is_whole_number() {
    case "$1" in
        '' | *[!0-9]*) return 1 ;;
    esac
    return 0
}

is_tag() {
    case "$1" in
        '' | *[!A-Za-z0-9_-]*) return 1 ;;
    esac
    return 0
}

contains_word() {
    case " $1 " in
        *" $2 "*) return 0 ;;
    esac
    return 1
}

is_decimal() {
    case "$1" in
        '' | *[!0-9.]* | *.*.* | .* | *.) return 1 ;;
    esac
    return 0
}

require_positive_decimal() {
    is_decimal "$2" || die "$1 must be a positive number, but found: $2"
    awk -v t="$2" 'BEGIN { exit !(t > 0) }' ||
        die "$1 must be a positive number (> 0), but found: $2"
}

require_nonnegative_decimal() {
    is_decimal "$2" || die "$1 must be a non-negative number, but found: $2"
    awk -v t="$2" 'BEGIN { exit !(t >= 0) }' ||
        die "$1 must be a non-negative number, but found: $2"
}

require_unit_interval() {
    is_decimal "$2" || die "$1 must be a number in [0, 1], but found: $2"
    awk -v t="$2" 'BEGIN { exit !(t >= 0 && t <= 1) }' ||
        die "$1 must be a number in [0, 1], but found: $2"
}

[ $# -eq 4 ] || usage

MIN_RUN=$1
MAX_RUN=$2
TAG=$3
DATASET=$4

is_whole_number "$MIN_RUN" && [ "$MIN_RUN" -gt 0 ] ||
    die "min_run must be a positive integer, but found: $MIN_RUN"

is_whole_number "$MAX_RUN" && [ "$MAX_RUN" -gt 0 ] ||
    die "max_run must be a positive integer, but found: $MAX_RUN"

[ "$MAX_RUN" -ge "$MIN_RUN" ] ||
    die "max_run ($MAX_RUN) must be >= min_run ($MIN_RUN)"

is_tag "$TAG" ||
    die "tag must be non-empty and contain only letters, digits, '-' and '_', but found: $TAG"

contains_word "$DATASETS" "$DATASET" ||
    die "unknown dataset: $DATASET (choose one of: $DATASETS)"

case "$POPULATION" in
    islands | steady_state | steady_state_speciation) ;;
    *)
        die "POPULATION must be islands, steady_state, or steady_state_speciation, but found: $POPULATION"
        ;;
esac

is_whole_number "$MAX_POPULATION_SIZE" && [ "$MAX_POPULATION_SIZE" -gt 0 ] ||
    die "MAX_POPULATION_SIZE must be a positive integer, but found: $MAX_POPULATION_SIZE"

if [ "$POPULATION" = steady_state_speciation ]; then
    is_whole_number "$MAX_SPECIES_SIZE" && [ "$MAX_SPECIES_SIZE" -gt 0 ] ||
        die "MAX_SPECIES_SIZE must be a positive integer, but found: $MAX_SPECIES_SIZE"
    [ "$MAX_SPECIES_SIZE" -le "$MAX_POPULATION_SIZE" ] ||
        die "MAX_SPECIES_SIZE ($MAX_SPECIES_SIZE) must be <= MAX_POPULATION_SIZE ($MAX_POPULATION_SIZE)"
    require_positive_decimal SPECIES_THRESHOLD "$SPECIES_THRESHOLD"
    require_nonnegative_decimal W_ENCODER "$W_ENCODER"
    require_nonnegative_decimal W_CIRCUIT "$W_CIRCUIT"
    require_nonnegative_decimal W_DECODER "$W_DECODER"
    require_unit_interval INTER_SPECIES_PARENT_RATE "$INTER_SPECIES_PARENT_RATE"
    case "$CIRCUIT_DISTANCE" in
        structure | weights | both) ;;
        *)
            die "CIRCUIT_DISTANCE must be structure, weights, or both, but found: $CIRCUIT_DISTANCE"
            ;;
    esac
fi

if [ "$POPULATION" = islands ]; then
    is_whole_number "$N_ISLANDS" && [ "$N_ISLANDS" -gt 0 ] ||
        die "N_ISLANDS must be a positive integer, but found: $N_ISLANDS"
    is_whole_number "$MAX_ISLAND_SIZE" && [ "$MAX_ISLAND_SIZE" -gt 0 ] ||
        die "MAX_ISLAND_SIZE must be a positive integer, but found: $MAX_ISLAND_SIZE"
fi

if [ -n "${NUMBER_GENOMES:-}" ]; then
    is_whole_number "$NUMBER_GENOMES" && [ "$NUMBER_GENOMES" -gt 0 ] ||
        die "NUMBER_GENOMES must be a positive integer, but found: $NUMBER_GENOMES"
    export NUMBER_GENOMES
fi

if [ -n "${TIME_LIMIT:-}" ]; then
    case "$TIME_LIMIT" in
        *[!0-9:-]* | *-*-* | -* | *- | *::* | :* | *:)
            die "TIME_LIMIT must look like D-HH:MM:SS or HH:MM:SS, but found: $TIME_LIMIT"
            ;;
        *-*:*:* | *:*:*) ;;
        *)
            die "TIME_LIMIT must look like D-HH:MM:SS or HH:MM:SS, but found: $TIME_LIMIT"
            ;;
    esac
fi

SCRIPT_DIR=$(dirname "$0")
JOB_SCRIPT="$SCRIPT_DIR/exaqc_classification_job.sh"

[ -f "$JOB_SCRIPT" ] ||
    die "the job script is missing: $JOB_SCRIPT"

if [ "$POPULATION" = steady_state_speciation ]; then
    RUN_TAG="speciation_p${MAX_POPULATION_SIZE}_ss${MAX_SPECIES_SIZE}_t${SPECIES_THRESHOLD}_${CIRCUIT_DISTANCE}_we${W_ENCODER}_wc${W_CIRCUIT}_wd${W_DECODER}"
elif [ "$POPULATION" = islands ]; then
    TOPOLOGY_TAG=$(printf '%s' "$TOPOLOGY" | tr ' ' '_')
    RUN_TAG="islands_${TOPOLOGY_TAG}_i${N_ISLANDS}_s${MAX_ISLAND_SIZE}"
else
    RUN_TAG="steady_state_p${MAX_POPULATION_SIZE}"
fi

log "arguments ok: runs ${MIN_RUN}-${MAX_RUN} tag=${TAG} dataset=${DATASET} population=${POPULATION}"
log "archives=${ARCHIVE_DIR} logs=${LOG_DIR} job=${JOB_SCRIPT}"

if [ -z "${DRY_RUN:-}" ]; then
    command -v sbatch >/dev/null 2>&1 ||
        die "sbatch is not available, so these jobs cannot be submitted from here"
    mkdir -p "$LOG_DIR"
    log "sbatch is available and ${LOG_DIR} is ready"
else
    log "dry-run: printing sbatch lines, not submitting"
fi

run=$MIN_RUN
while [ "$run" -le "$MAX_RUN" ]; do
    name="exaqc_${TAG}_${RUN_TAG}_${DATASET}_${run}"

    set -- sbatch \
        ${SLURM_ACCOUNT:+-A} ${SLURM_ACCOUNT:+"$SLURM_ACCOUNT"} \
        ${SLURM_PARTITION:+-p} ${SLURM_PARTITION:+"$SLURM_PARTITION"} \
        ${TIME_LIMIT:+-t} ${TIME_LIMIT:+"$TIME_LIMIT"} \
        -J "$name" \
        -o "${LOG_DIR}/${name}_%j.o" \
        -e "${LOG_DIR}/${name}_%j.e" \
        "$JOB_SCRIPT" \
        "$DATASET" \
        "$name"

    if [ -n "${DRY_RUN:-}" ]; then
        log "dry-run run ${run}: ${name}"
        printf '%s\n' "$*"
    else
        log "submitting run ${run}: ${name}"
        "$@"
        log "submitted run ${run}: ${name}"
    fi

    run=$((run + 1))
done

log "finished runs ${MIN_RUN}-${MAX_RUN}"
