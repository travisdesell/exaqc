#!/bin/sh
#
# Submits the eight speciation-study pipeline pilots on Tigris.
#
#   sh scripts/submit_speciation_study_pilots.sh
#
# Dry-run first:
#
#   DRY_RUN=1 sh scripts/submit_speciation_study_pilots.sh
#
# The eight jobs are 500-evaluation wiring checks:
#   six empty-seed speciation pilots, one per task
#   CartPole graph-state seed
#   CartPole islands
#
# Shared study scale: P=100, S=10, cutoff 100, islands 20x5 on 2d_mesh 4 5,
# hybrid weights 1/3, T=3.3, wall time 02:00:00. Classification keeps its
# 3-epoch early-stopping cutoff. RL keeps the 5-iteration cutoff.
#
# Every fresh run needs a new tag. Reusing a tag continues the old archive.
# This script refuses to submit if any of the eight archive directories
# already exist.
#
# Environment variables:
#   DRY_RUN          when set, print the planned submissions and exit
#   TAG_PREFIX       archive/job tag prefix (default pilot_bd239d0)
#   ARCHIVE_DIR      genome archives
#                    (default /home/os9660/exaqc/genome_archives)
#   LOG_DIR          Slurm stdout/stderr
#                    (default /home/os9660/exaqc/logs/exaqc_test)
#   SKIP_DATA_PREP   when set, do not download MNIST or CIFAR-10 first
#   ALLOW_COMMIT     expected git commit (default bd239d0)

set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
REPO_DIR=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
cd "$REPO_DIR"

ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}
LOG_DIR=${LOG_DIR:-/home/os9660/exaqc/logs/exaqc_test}
TAG_PREFIX=${TAG_PREFIX:-pilot_bd239d0}
ALLOW_COMMIT=${ALLOW_COMMIT:-bd239d0}
VENV_PYTHON=${VENV_PYTHON:-/home/os9660/envs/exaqc/bin/python}
DATA_DIR=${DATA_DIR:-$REPO_DIR/data}

EMPTY_TAG="${TAG_PREFIX}_p100_b0500_empty"
ENTANGLED_TAG="${TAG_PREFIX}_p100_b0500_ent"
ISLAND_TAG="${TAG_PREFIX}_p100_b0500_isl5"

SPECIATION_RUN_TAG="speciation_p100_ss10_t3.3_both_we0.3333333333333333_wc0.3333333333333333_wd0.3333333333333333"
ISLAND_RUN_TAG="${ISLAND_TAG}_2d_mesh_4x5"

log() {
    printf 'pilots: %s\n' "$*" >&2
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 2
}

is_tag() {
    case "$1" in
        '' | *[!A-Za-z0-9_-]*) return 1 ;;
    esac
    return 0
}

require_file() {
    [ -f "$1" ] || die "missing $1"
}

archive_path() {
    printf '%s/%s\n' "$ARCHIVE_DIR" "$1"
}

refuse_existing_archive() {
    path=$(archive_path "$1")
    if [ -e "$path" ]; then
        die "archive already exists, so this tag would continue it: $path
choose a new TAG_PREFIX"
    fi
}

host_is_tigris() {
    host=$(hostname 2>/dev/null || true)
    case "$host" in
        tigris | tigris.* | *tigris*) return 0 ;;
    esac
    return 1
}

prepare_image_data() {
    if [ -n "${SKIP_DATA_PREP:-}" ]; then
        log "SKIP_DATA_PREP is set; leaving MNIST and CIFAR-10 as they are"
        return 0
    fi

    [ -x "$VENV_PYTHON" ] || die "cannot download datasets: $VENV_PYTHON is missing"

    mkdir -p "$DATA_DIR"
    log "preparing MNIST and CIFAR-10 under $DATA_DIR"
    "$VENV_PYTHON" - "$DATA_DIR" <<'PY'
import sys
from pathlib import Path

from torchvision import datasets

root = Path(sys.argv[1])
root.mkdir(parents=True, exist_ok=True)
datasets.MNIST(root=str(root), train=True, download=True)
datasets.MNIST(root=str(root), train=False, download=True)
datasets.CIFAR10(root=str(root), train=True, download=True)
datasets.CIFAR10(root=str(root), train=False, download=True)
print(f"datasets ready in {root}", file=sys.stderr)
PY
}

is_tag "$TAG_PREFIX" || die "TAG_PREFIX must contain only letters, digits, '-' and '_', but found: $TAG_PREFIX"

require_file "$SCRIPT_DIR/submit_exaqc_speciation_rl_jobs.sh"
require_file "$SCRIPT_DIR/submit_exaqc_rl_jobs.sh"
require_file "$SCRIPT_DIR/submit_exaqc_classification_jobs.sh"
require_file "$SCRIPT_DIR/exaqc_speciation_rl_job.sh"
require_file "$SCRIPT_DIR/exaqc_rl_job.sh"
require_file "$SCRIPT_DIR/exaqc_classification_job.sh"
require_file "$REPO_DIR/configs/mnist_cnn_2.json"

if command -v git >/dev/null 2>&1 && git -C "$REPO_DIR" rev-parse --short HEAD >/dev/null 2>&1; then
    commit=$(git -C "$REPO_DIR" rev-parse --short HEAD)
    dirty=$(git -C "$REPO_DIR" status --porcelain)
    log "repository $REPO_DIR at $commit"
    if [ "$commit" != "$ALLOW_COMMIT" ]; then
        die "expected commit $ALLOW_COMMIT, but found $commit
set ALLOW_COMMIT=$commit only if this is intentional"
    fi
    if [ -n "$dirty" ]; then
        log "warning: working tree is dirty; pilots will run the files on disk"
    fi
else
    log "git metadata unavailable; skipping commit check"
fi

# Refuse a resubmit that would silently continue an earlier archive.
refuse_existing_archive "exaqc_${EMPTY_TAG}_${SPECIATION_RUN_TAG}_cartpole_1"
refuse_existing_archive "exaqc_${ENTANGLED_TAG}_${SPECIATION_RUN_TAG}_cartpole_1"
refuse_existing_archive "exaqc_${ISLAND_RUN_TAG}_cartpole_i20_1"
refuse_existing_archive "exaqc_${EMPTY_TAG}_${SPECIATION_RUN_TAG}_hopper_1"
refuse_existing_archive "exaqc_${EMPTY_TAG}_${SPECIATION_RUN_TAG}_halfcheetah_1"
refuse_existing_archive "exaqc_${EMPTY_TAG}_${SPECIATION_RUN_TAG}_breast_cancer_1"
refuse_existing_archive "exaqc_${EMPTY_TAG}_${SPECIATION_RUN_TAG}_mnist_1"
refuse_existing_archive "exaqc_${EMPTY_TAG}_${SPECIATION_RUN_TAG}_cifar10_1"

if [ -z "${DRY_RUN:-}" ]; then
    host_is_tigris || die "submit these pilots from the Tigris login node, not $(hostname 2>/dev/null || echo unknown)"
    command -v sbatch >/dev/null 2>&1 || die "sbatch is not available"
    sinfo -p tigris >/dev/null 2>&1 || die "partition tigris is not visible from this host"
    mkdir -p "$ARCHIVE_DIR" "$LOG_DIR"
    prepare_image_data
else
    log "dry-run: printing submissions, not downloading data or calling sbatch"
fi

# Shared study settings. Classification and RL override NUMBER_GENOMES and
# IMPROVEMENT_CUTOFF below so the 5-iteration RL cutoff cannot leak into
# classification, whose protocol cutoff is 3 epochs.
export ARCHIVE_DIR
export MAX_POPULATION_SIZE=100
export MAX_SPECIES_SIZE=10
export POPULATION_CUTOFF=100
export N_ISLANDS=20
export MAX_ISLAND_SIZE=5
export NUMBER_GENOMES=500
export TIME_LIMIT=02:00:00
export STARTUP_MUTATION_STRATEGY='uniform 1 5'
export CIRCUIT_DISTANCE=both
export SPECIES_THRESHOLD=3.3
export INTER_SPECIES_PARENT_RATE=0.1
export W_ENCODER=0.3333333333333333
export W_CIRCUIT=0.3333333333333333
export W_DECODER=0.3333333333333333
export POPULATION=steady_state_speciation
export INITIALIZER=empty
export HEALTHY_REWARD=
export EPISODES=20
export LOG_EVERY=1
export EVAL_SEED=1000

log "scale P=100 S=10 cutoff=100 B=500 T=3.3 weights=1/3 wall=02:00:00"
log "archives=$ARCHIVE_DIR logs=$LOG_DIR tags=${EMPTY_TAG},${ENTANGLED_TAG},${ISLAND_TAG}"

submit_rl_speciation() {
    env_name=$1
    input_qubits=$2
    output_qubits=$3
    tag=$4
    initializer=$5

    log "RL speciation $env_name initializer=$initializer tag=$tag"
    INITIALIZER=$initializer IMPROVEMENT_CUTOFF=5 \
        sh "$SCRIPT_DIR/submit_exaqc_speciation_rl_jobs.sh" \
        1 1 "$tag" "$env_name" "$input_qubits" "$output_qubits"
}

submit_classification() {
    dataset=$1

    log "classification $dataset initializer=empty tag=$EMPTY_TAG"
    INITIALIZER=empty IMPROVEMENT_CUTOFF=3 \
        sh "$SCRIPT_DIR/submit_exaqc_classification_jobs.sh" \
        1 1 "$EMPTY_TAG" "$dataset"
}

# 1-3. CartPole is the first pipeline pilot and also checks the graph-state
# seed and the island launch path.
submit_rl_speciation cartpole 4 3 "$EMPTY_TAG" empty
submit_rl_speciation cartpole 4 3 "$ENTANGLED_TAG" entangled

log "RL islands cartpole tag=$ISLAND_TAG"
INITIALIZER=empty IMPROVEMENT_CUTOFF=5 \
    sh "$SCRIPT_DIR/submit_exaqc_rl_jobs.sh" \
    1 1 "$ISLAND_TAG" cartpole 4 3 2d_mesh 4 5

# 4-8. Remaining task pilots.
submit_rl_speciation hopper 4 3 "$EMPTY_TAG" empty
submit_rl_speciation halfcheetah 6 4 "$EMPTY_TAG" empty
submit_classification breast_cancer
submit_classification mnist
submit_classification cifar10

if [ -n "${DRY_RUN:-}" ]; then
    log "dry-run finished; eight pilot submissions were printed"
else
    log "submitted eight pilots"
    log "watch them with: squeue -u \$USER"
    log "after they finish, inspect archives under $ARCHIVE_DIR"
fi
