#!/bin/sh
#
# Submits the Walker2d inheritance-study Slurm jobs.
#
#   sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh <min_run> <max_run> [arm]
#
# The run range is inclusive. Each run index is one paired block. If <arm> is
# omitted, the script submits l0, b0 and l1 for every index in the range.
#
#   l0  Lamarckian inheritance, fresh Adam
#   b0  Baldwinian inheritance
#   l1  Lamarckian inheritance with inherited Adam state
#
# Examples:
#   sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh 1 5
#   sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh 1 5 l1
#   DRY_RUN=1 sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh 1 2
#
# Environment variables:
#   NUMBER_GENOMES  genomes each run evaluates (default 50000)
#   TIME_LIMIT      Slurm wall-time limit, passed to sbatch as -t
#   ARCHIVE_DIR     genome archives
#                   (default /home/os9660/exaqc/genome_archives);
#                   exported so the job writes the same place
#   LOG_DIR         Slurm stdout/stderr
#                   (default /home/os9660/exaqc/logs/exaqc_inheritance)
#   SLURM_ACCOUNT / SLURM_PARTITION
#                   override the job script's #SBATCH -A / -p
#   DRY_RUN         when set, print the sbatch commands instead of submitting

set -eu

LOG_DIR=${LOG_DIR:-/home/os9660/exaqc/logs/exaqc_inheritance}
ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}
export ARCHIVE_DIR

ARMS="l0 b0 l1"

usage() {
    cat >&2 <<'USAGE'
usage: sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh <min_run> <max_run> [arm]

  min_run  first run index to submit (inclusive)
  max_run  last run index to submit (inclusive); one job per index and arm
  arm      optional: l0, b0 or l1. Omit to submit all three arms.

examples:
  sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh 1 5
  sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh 1 5 b0
  NUMBER_GENOMES=1000 DRY_RUN=1 \
      sh scripts/submit_exaqc_inheritance_walker2d_jobs.sh 1 1 l0

environment variables (all optional):
  NUMBER_GENOMES, TIME_LIMIT, ARCHIVE_DIR, LOG_DIR,
  SLURM_ACCOUNT, SLURM_PARTITION, DRY_RUN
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

contains_word() {
    case " $1 " in
        *" $2 "*) return 0 ;;
    esac
    return 1
}

[ $# -ge 2 ] && [ $# -le 3 ] || usage

MIN_RUN=$1
MAX_RUN=$2
REQUESTED_ARM=${3:-}

is_whole_number "$MIN_RUN" && [ "$MIN_RUN" -gt 0 ] ||
    die "min_run must be a positive integer, but found: $MIN_RUN"

is_whole_number "$MAX_RUN" && [ "$MAX_RUN" -gt 0 ] ||
    die "max_run must be a positive integer, but found: $MAX_RUN"

[ "$MAX_RUN" -ge "$MIN_RUN" ] ||
    die "max_run ($MAX_RUN) must be >= min_run ($MIN_RUN)"

if [ -n "$REQUESTED_ARM" ]; then
    contains_word "$ARMS" "$REQUESTED_ARM" ||
        die "arm must be l0, b0 or l1, but found: $REQUESTED_ARM"
    SUBMIT_ARMS=$REQUESTED_ARM
else
    SUBMIT_ARMS=$ARMS
fi

if [ -n "${NUMBER_GENOMES:-}" ]; then
    is_whole_number "$NUMBER_GENOMES" && [ "$NUMBER_GENOMES" -gt 0 ] ||
        die "NUMBER_GENOMES must be a positive integer, but found: $NUMBER_GENOMES"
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
JOB_SCRIPT="$SCRIPT_DIR/exaqc_inheritance_walker2d_job.sh"

[ -f "$JOB_SCRIPT" ] ||
    die "the job script is missing: $JOB_SCRIPT"

log "arguments ok: runs ${MIN_RUN}-${MAX_RUN} arms=${SUBMIT_ARMS}"
log "archives=${ARCHIVE_DIR} logs=${LOG_DIR} job=${JOB_SCRIPT}"

if [ -z "${DRY_RUN:-}" ]; then
    command -v sbatch >/dev/null 2>&1 ||
        die "sbatch is not available, so these jobs cannot be submitted from here"
    mkdir -p "$LOG_DIR"
    log "sbatch is available and ${LOG_DIR} is ready"
else
    log "dry-run: printing sbatch lines, not submitting"
fi

# Each archive directory is the job name, so two arms or two run indices cannot
# resume one another. --restart defaults to auto.
run=$MIN_RUN
while [ "$run" -le "$MAX_RUN" ]; do
    for arm in $SUBMIT_ARMS; do
        name="exaqc_inherit_${arm}_walker2d_i20_${run}"

        set -- sbatch \
            ${SLURM_ACCOUNT:+-A} ${SLURM_ACCOUNT:+"$SLURM_ACCOUNT"} \
            ${SLURM_PARTITION:+-p} ${SLURM_PARTITION:+"$SLURM_PARTITION"} \
            ${TIME_LIMIT:+-t} ${TIME_LIMIT:+"$TIME_LIMIT"} \
            -J "$name" \
            -o "${LOG_DIR}/${name}_%j.o" \
            -e "${LOG_DIR}/${name}_%j.e" \
            "$JOB_SCRIPT" \
            "$arm" \
            "$name"

        if [ -n "${DRY_RUN:-}" ]; then
            log "dry-run run ${run} ${arm}: ${name}"
            printf '%s\n' "$*"
        else
            log "submitting run ${run} ${arm}: ${name}"
            "$@"
            log "submitted run ${run} ${arm}: ${name}"
        fi
    done
    run=$((run + 1))
done

log "finished runs ${MIN_RUN}-${MAX_RUN}"
