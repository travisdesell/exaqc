#!/bin/sh
#
# Submits one Slurm job per EXAQC reinforcement-learning steady-state run.
#
#   sh scripts/submit_exaqc_steady_state_rl_jobs.sh <min_run> <max_run> <tag> \
#       <env> <input_qubits> <output_qubits>
#
# for example:
#
#   sh scripts/submit_exaqc_steady_state_rl_jobs.sh 1 5 control cartpole 4 3
#
# Defaults: ungrouped population of 100 genomes, matching the speciation-study
# starting P. The trainer settings live in
# scripts/exaqc_steady_state_rl_job.sh.
#
# Environment variables:
#   MAX_POPULATION_SIZE       genomes retained (default 100)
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

MAX_POPULATION_SIZE=${MAX_POPULATION_SIZE:-100}
export MAX_POPULATION_SIZE

ENVIRONMENTS="cartpole acrobot mountaincar mountaincar_continuous frozenlake pendulum hopper walker2d halfcheetah ant humanoid"

usage() {
    cat >&2 <<'USAGE'
usage: sh scripts/submit_exaqc_steady_state_rl_jobs.sh <min_run> <max_run> <tag> <env> <input_qubits> <output_qubits>

  min_run        first run index to submit (inclusive)
  max_run        last run index to submit (inclusive); one job per index
  tag            short label for this cell (letters, digits, - and _)
  env            reinforcement-learning environment
  input_qubits   qubits the encoder feeds the circuit
  output_qubits  qubits the circuit hands the decoder

examples:
  sh scripts/submit_exaqc_steady_state_rl_jobs.sh 1 5 control cartpole 4 3
  MAX_POPULATION_SIZE=100 NUMBER_GENOMES=5000 \
      sh scripts/submit_exaqc_steady_state_rl_jobs.sh 1 10 f hopper 4 3

environment variables (all optional; see the comments at the top of this script):
  MAX_POPULATION_SIZE, EPISODES, IMPROVEMENT_CUTOFF, LOG_EVERY,
  NUMBER_GENOMES, EVAL_SEED, USE_ONLY, INITIALIZER, STARTUP_MUTATION_STRATEGY,
  HEALTHY_REWARD, TIME_LIMIT, DRY_RUN, ARCHIVE_DIR, LOG_DIR, SLURM_ACCOUNT,
  SLURM_PARTITION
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
JOB_SCRIPT="$SCRIPT_DIR/exaqc_steady_state_rl_job.sh"

[ -f "$JOB_SCRIPT" ] ||
    die "the job script is missing: $JOB_SCRIPT"

log "arguments ok: runs ${MIN_RUN}-${MAX_RUN} tag=${TAG} env=${ENVIRONMENT} qubits=${INPUT_QUBITS}/${OUTPUT_QUBITS}"
log "steady state: P=${MAX_POPULATION_SIZE}"
log "archives=${ARCHIVE_DIR} logs=${LOG_DIR} job=${JOB_SCRIPT}"

if [ -z "${DRY_RUN:-}" ]; then
    command -v sbatch >/dev/null 2>&1 ||
        die "sbatch is not available, so these jobs cannot be submitted from here"
    mkdir -p "$LOG_DIR"
    log "sbatch is available and ${LOG_DIR} is ready"
else
    log "dry-run: printing sbatch lines, not submitting"
fi

# Capacity is part of the name so two population sizes cannot resume each other.
RUN_TAG="steady_state_p${MAX_POPULATION_SIZE}"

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
