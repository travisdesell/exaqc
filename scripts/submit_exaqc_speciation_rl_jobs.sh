#!/bin/sh
#
# Submits one Slurm job per EXAQC reinforcement-learning speciation run.
#
#   sh scripts/submit_exaqc_speciation_rl_jobs.sh <min_run> <max_run> <tag> \
#       <env> <input_qubits> <output_qubits>
#
# for example:
#
#   sh scripts/submit_exaqc_speciation_rl_jobs.sh 1 5 all walker2d 6 6
#
# Override the distance weights by resubmitting with those variables and a new tag.
# Weights land in the archive name, so cells do not resume one another:
#
#   W_ENCODER=0.2 W_CIRCUIT=0.6 W_DECODER=0.2 CIRCUIT_DISTANCE=both sh scripts/submit_exaqc_speciation_rl_jobs.sh 1 5 struct_heavy walker2d 6 6
#
# Defaults: global population 300, at most 15 genomes per species (species
# count uncapped), threshold 3.0, and the full three-term distance
# Equal encoder, circuit, and decoder weights, circuit distance "both".
# The threshold 3.0 was calibrated for the previous distance, not this one.
# The trainer settings live in scripts/exaqc_speciation_rl_job.sh.
#
# Environment variables:
#   MAX_POPULATION_SIZE       genomes retained across species (default 300)
#   MAX_SPECIES_SIZE          max genomes in any one species (default 15;
#                             joining a full niche drops its worst member;
#                             exported to the job script)
#   SPECIES_THRESHOLD         join when delta <= this (default 3.0, must be > 0)
#   W_ENCODER / W_CIRCUIT / W_DECODER
#                             distance weights (default 1/3 each; must sum to 1)
#   CIRCUIT_DISTANCE          structure, weights, or both (default both)
#   INTER_SPECIES_PARENT_RATE fraction of multi-parent draws that mix species
#                             (default 0.1, in [0, 1])
#   EPISODES, IMPROVEMENT_CUTOFF, LOG_EVERY, NUMBER_GENOMES, EVAL_SEED, USE_ONLY,
#   INITIALIZER, STARTUP_MUTATION_STRATEGY, HEALTHY_REWARD, TIME_LIMIT, DRY_RUN
#                             forwarded to the job script (see its header)
#   ARCHIVE_DIR               genome archives
#                             (default /home/os9660/exaqc/genome_archives);
#                             exported so the job writes the same place
#   LOG_DIR                   Slurm stdout/stderr
#                             (default /home/os9660/exaqc/logs/exaqc_test)
#   SLURM_ACCOUNT / SLURM_PARTITION
#                             override the job script's #SBATCH -A / -p

set -eu

LOG_DIR=${LOG_DIR:-/home/os9660/exaqc/logs/exaqc_test}
ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}
export ARCHIVE_DIR

MAX_POPULATION_SIZE=${MAX_POPULATION_SIZE:-300}
MAX_SPECIES_SIZE=${MAX_SPECIES_SIZE:-15}
export MAX_SPECIES_SIZE
if [ -n "${POPULATION_CUTOFF:-}" ]; then
    export POPULATION_CUTOFF
fi
SPECIES_THRESHOLD=${SPECIES_THRESHOLD:-3.0}
CIRCUIT_DISTANCE=${CIRCUIT_DISTANCE:-both}
W_ENCODER=${W_ENCODER:-0.3333333333333333}
W_CIRCUIT=${W_CIRCUIT:-0.3333333333333333}
W_DECODER=${W_DECODER:-0.3333333333333333}
INTER_SPECIES_PARENT_RATE=${INTER_SPECIES_PARENT_RATE:-0.1}

ENVIRONMENTS="cartpole acrobot mountaincar mountaincar_continuous frozenlake pendulum hopper walker2d halfcheetah ant humanoid"

usage() {
    cat >&2 <<'USAGE'
usage: sh scripts/submit_exaqc_speciation_rl_jobs.sh <min_run> <max_run> <tag> <env> <input_qubits> <output_qubits>

  min_run        first run index to submit (inclusive)
  max_run        last run index to submit (inclusive); one job per index
  tag            short label for this calibration cell (letters, digits, - and _)
  env            reinforcement-learning environment
  input_qubits   qubits the encoder feeds the circuit
  output_qubits  qubits the circuit hands the decoder

examples:
  sh scripts/submit_exaqc_speciation_rl_jobs.sh 1 5 all walker2d 6 6
  W_ENCODER=0.2 W_CIRCUIT=0.6 W_DECODER=0.2 CIRCUIT_DISTANCE=both sh scripts/submit_exaqc_speciation_rl_jobs.sh 1 5 struct_heavy walker2d 6 6

environment variables (all optional; see the comments at the top of this script):
  MAX_POPULATION_SIZE, MAX_SPECIES_SIZE, SPECIES_THRESHOLD, CIRCUIT_DISTANCE,
  W_ENCODER, W_CIRCUIT, W_DECODER,
  INTER_SPECIES_PARENT_RATE, EPISODES, IMPROVEMENT_CUTOFF, LOG_EVERY,
  NUMBER_GENOMES, EVAL_SEED, USE_ONLY, HEALTHY_REWARD, TIME_LIMIT, DRY_RUN,
  ARCHIVE_DIR, LOG_DIR, SLURM_ACCOUNT, SLURM_PARTITION
USAGE
    exit 2
}

die() {
    printf 'error: %s\n\n' "$*" >&2
    usage
}

# Progress goes to stderr so a dry-run's sbatch lines stay alone on stdout.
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

# A finite decimal: digits with at most one dot. Rejects signs and exponents
# so the value is safe in a directory name.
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

[ $# -eq 6 ] || usage

MIN_RUN=$1
MAX_RUN=$2
TAG=$3
ENVIRONMENT=$4
INPUT_QUBITS=$5
OUTPUT_QUBITS=$6

is_whole_number "$MIN_RUN" && [ "$MIN_RUN" -gt 0 ] ||
    die "min_run must be a positive integer, but found: $MIN_RUN"

is_whole_number "$MAX_RUN" && [ "$MAX_RUN" -gt 0 ] ||
    die "max_run must be a positive integer, but found: $MAX_RUN"

[ "$MAX_RUN" -ge "$MIN_RUN" ] ||
    die "max_run ($MAX_RUN) must be >= min_run ($MIN_RUN)"

is_tag "$TAG" ||
    die "tag must be non-empty and contain only letters, digits, '-' and '_', but found: $TAG"

contains_word "$ENVIRONMENTS" "$ENVIRONMENT" ||
    die "unknown environment: $ENVIRONMENT (choose one of: $ENVIRONMENTS)"

is_whole_number "$INPUT_QUBITS" && [ "$INPUT_QUBITS" -gt 0 ] ||
    die "input_qubits must be a positive integer, but found: $INPUT_QUBITS"

is_whole_number "$OUTPUT_QUBITS" && [ "$OUTPUT_QUBITS" -gt 0 ] ||
    die "output_qubits must be a positive integer, but found: $OUTPUT_QUBITS"

is_whole_number "$MAX_POPULATION_SIZE" && [ "$MAX_POPULATION_SIZE" -gt 0 ] ||
    die "MAX_POPULATION_SIZE must be a positive integer, but found: $MAX_POPULATION_SIZE"

is_whole_number "$MAX_SPECIES_SIZE" && [ "$MAX_SPECIES_SIZE" -gt 0 ] ||
    die "MAX_SPECIES_SIZE must be a positive integer, but found: $MAX_SPECIES_SIZE"

[ "$MAX_SPECIES_SIZE" -le "$MAX_POPULATION_SIZE" ] ||
    die "MAX_SPECIES_SIZE ($MAX_SPECIES_SIZE) must be <= MAX_POPULATION_SIZE ($MAX_POPULATION_SIZE)"

require_positive_decimal SPECIES_THRESHOLD "$SPECIES_THRESHOLD"
require_nonnegative_decimal W_ENCODER "$W_ENCODER"
require_nonnegative_decimal W_CIRCUIT "$W_CIRCUIT"
require_nonnegative_decimal W_DECODER "$W_DECODER"
require_unit_interval INTER_SPECIES_PARENT_RATE "$INTER_SPECIES_PARENT_RATE"

if [ -n "${EPISODES:-}" ]; then
    is_whole_number "$EPISODES" ||
        die "EPISODES must be a non-negative integer, but found: $EPISODES"
fi

if [ -n "${IMPROVEMENT_CUTOFF:-}" ]; then
    is_whole_number "$IMPROVEMENT_CUTOFF" ||
        die "IMPROVEMENT_CUTOFF must be a non-negative integer, but found: $IMPROVEMENT_CUTOFF"
fi

if [ -n "${LOG_EVERY:-}" ]; then
    is_whole_number "$LOG_EVERY" && [ "$LOG_EVERY" -gt 0 ] ||
        die "LOG_EVERY must be a positive integer, but found: $LOG_EVERY"
fi

if [ -n "${NUMBER_GENOMES:-}" ]; then
    is_whole_number "$NUMBER_GENOMES" && [ "$NUMBER_GENOMES" -gt 0 ] ||
        die "NUMBER_GENOMES must be a positive integer, but found: $NUMBER_GENOMES"
fi

if [ -n "${EVAL_SEED:-}" ]; then
    is_whole_number "$EVAL_SEED" ||
        die "EVAL_SEED must be a non-negative integer, but found: $EVAL_SEED"
fi

if [ -n "${USE_ONLY:-}" ]; then
    case "$USE_ONLY" in
        *[!a-z0-9\ ]*)
            die "USE_ONLY must be space-separated gate names (lowercase letters and digits), but found: $USE_ONLY"
            ;;
        *[a-z0-9]*) ;;
        *)
            die "USE_ONLY must name at least one gate, but found: '$USE_ONLY'"
            ;;
    esac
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
JOB_SCRIPT="$SCRIPT_DIR/exaqc_speciation_rl_job.sh"

[ -f "$JOB_SCRIPT" ] ||
    die "the job script is missing: $JOB_SCRIPT"

log "arguments ok: runs ${MIN_RUN}-${MAX_RUN} tag=${TAG} env=${ENVIRONMENT} qubits=${INPUT_QUBITS}/${OUTPUT_QUBITS}"
log "speciation: P=${MAX_POPULATION_SIZE} S=${MAX_SPECIES_SIZE} T=${SPECIES_THRESHOLD} circuit=${CIRCUIT_DISTANCE} w_encoder=${W_ENCODER} w_circuit=${W_CIRCUIT} w_decoder=${W_DECODER} inter=${INTER_SPECIES_PARENT_RATE}"
log "archives=${ARCHIVE_DIR} logs=${LOG_DIR} job=${JOB_SCRIPT}"

if [ -z "${DRY_RUN:-}" ]; then
    command -v sbatch >/dev/null 2>&1 ||
        die "sbatch is not available, so these jobs cannot be submitted from here"
    mkdir -p "$LOG_DIR"
    log "sbatch is available and ${LOG_DIR} is ready"
else
    log "dry-run: printing sbatch lines, not submitting"
fi

# Capacity, per-species size, threshold and weights are part of the name so a
# calibration cell cannot resume another.
RUN_TAG="speciation_p${MAX_POPULATION_SIZE}_ss${MAX_SPECIES_SIZE}_t${SPECIES_THRESHOLD}_${CIRCUIT_DISTANCE}_we${W_ENCODER}_wc${W_CIRCUIT}_wd${W_DECODER}"

run=$MIN_RUN
while [ "$run" -le "$MAX_RUN" ]; do
    name="exaqc_${TAG}_${RUN_TAG}_${ENVIRONMENT}_${run}"

    set -- sbatch \
        ${SLURM_ACCOUNT:+-A} ${SLURM_ACCOUNT:+"$SLURM_ACCOUNT"} \
        ${SLURM_PARTITION:+-p} ${SLURM_PARTITION:+"$SLURM_PARTITION"} \
        ${TIME_LIMIT:+-t} ${TIME_LIMIT:+"$TIME_LIMIT"} \
        -J "$name" \
        -o "${LOG_DIR}/${name}_%j.o" \
        -e "${LOG_DIR}/${name}_%j.e" \
        "$JOB_SCRIPT" \
        "$ENVIRONMENT" \
        "$INPUT_QUBITS" \
        "$OUTPUT_QUBITS" \
        "$name" \
        "$MAX_POPULATION_SIZE" \
        "$SPECIES_THRESHOLD" \
        "$W_ENCODER" \
        "$W_CIRCUIT" \
        "$W_DECODER" \
        "$CIRCUIT_DISTANCE" \
        "$INTER_SPECIES_PARENT_RATE"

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
