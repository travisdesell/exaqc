#!/bin/bash -l
#
# Runs one Walker2d inheritance-study search as a Slurm job.
#
#   sbatch scripts/exaqc_inheritance_walker2d_job.sh <arm> <run_name>
#
# <arm> is l0 (Lamarckian, fresh Adam), b0 (Baldwinian) or l1 (Lamarckian with
# inherited Adam state). <run_name> names both the Slurm job and its archive
# directory, and is built by the submitting script so the two cannot disagree.
#
# This is normally submitted by
# scripts/submit_exaqc_inheritance_walker2d_jobs.sh. One job is one run.
#
# The command line is the GECCO inheritance paper's Walker2d protocol: 20
# islands of 5 on a 4x5 mesh, 6 input and 6 output qubits, PPO with the
# archive trainer settings, 20 training episodes, evaluation on 30 greedy
# episodes from seed 1000, and beta = 0.
#
# This job belongs to os9660: account examm-rnn on tigris, archives and logs
# under /home/os9660/exaqc, and the virtualenv at /home/os9660/envs/exaqc.
# The submitting script overrides -J, -o and -e per run.
#
# Optional environment variables: NUMBER_GENOMES, ARCHIVE_DIR, and DRY_RUN.
# TIME_LIMIT is set by the submitting script.
#
#SBATCH -J exaqc_inherit_walker2d
#SBATCH -t 7-00:00:00
#SBATCH -A examm-rnn -p tigris
#SBATCH -o /home/os9660/exaqc/logs/exaqc_inheritance/output_%j.o
#SBATCH -e /home/os9660/exaqc/logs/exaqc_inheritance/error_%j.e
#SBATCH --nodes=1
#SBATCH --ntasks=144
#SBATCH --ntasks-per-node=144
#SBATCH --cpus-per-task=1
#SBATCH --mem=256GB

set -eu

# Progress goes to stderr. Slurm's -e file collects it; dry-run stdout stays
# the search command alone.
log() {
    printf 'job: %s\n' "$*" >&2
}

#: Where each run's genome archive is written. ARCHIVE_DIR overrides it.
ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}

#: Genomes the run evaluates. The historical Walker2d archives were configured
#: for 50,000; the paper has not frozen the confirmatory budget.
NUMBER_GENOMES=${NUMBER_GENOMES:-50000}

if [ $# -ne 2 ]; then
    echo "usage: $0 <l0|b0|l1> <run_name>" >&2
    exit 2
fi

ARM=$1
RUN_NAME=$2

case "$ARM" in
    l0)
        INHERITANCE_MODE=lamarckian
        OPTIMIZER_INHERITANCE=fresh
        ;;
    b0)
        INHERITANCE_MODE=baldwinian
        OPTIMIZER_INHERITANCE=fresh
        ;;
    l1)
        INHERITANCE_MODE=lamarckian
        OPTIMIZER_INHERITANCE=adam
        ;;
    *)
        echo "error: arm must be l0, b0 or l1, but found: $ARM" >&2
        exit 2
        ;;
esac

case "$NUMBER_GENOMES" in
    '' | *[!0-9]* | 0)
        echo "error: NUMBER_GENOMES must be a positive integer, but found: $NUMBER_GENOMES" >&2
        exit 2
        ;;
esac

case "$RUN_NAME" in
    '' | *[!A-Za-z0-9_-]*)
        echo "error: run_name must be non-empty and contain only letters, digits, '-' and '_', but found: $RUN_NAME" >&2
        exit 2
        ;;
esac

OUT_DIR="${ARCHIVE_DIR}/${RUN_NAME}"

log "received ${RUN_NAME}: arm=${ARM} inheritance=${INHERITANCE_MODE} optimizer=${OPTIMIZER_INHERITANCE} genomes=${NUMBER_GENOMES}"
log "archive ${OUT_DIR}"

# --topology takes any number of values, so the islands sub-command comes last.
# Running under `-m mpi4py` makes an uncaught exception on any rank abort the
# whole job.
COMMAND=(
    python3.12 -m mpi4py -m src.examples.reinforcement_learning
    --algo ppo
    --logging_level INFO
    --env walker2d
    --learning_rate 0.0005
    --entropy_coef 0.015
    --rollout_steps 2048
    --ppo_passes 4
    --ppo_minibatch 128
    --max_steps 1000
    --input_qubits 6
    --output_qubits 6
    --number_genomes "$NUMBER_GENOMES"
    --episodes 20
    --eval_episodes 30
    --eval_policy greedy
    --eval_seed 1000
    --train_vs_validation_bias 0
    --ema_alpha 0.1
    --log_every 1
    --improvement_cutoff 5
    --mutation_strategy uniform 1 3
    --parent_strategy uniform 2 5
    --binary_crossover_rate 0.0
    --n_ary_crossover_rate 0.2
    --exponential_crossover_rate 0.1
    --inheritance_mode "$INHERITANCE_MODE"
    --optimizer_inheritance "$OPTIMIZER_INHERITANCE"
    --optimizer_state_variant full
    -qim u3
    -qom probs
    --encoding linear
    --decoding linear
    --use_only rx ry rz p u crx cry crz cp rxx ryy rzz cx cy cz
    --out_dir "$OUT_DIR"
    --shared_file_system
    islands
    --n_islands 20
    --max_island_size 5
    --genomes_before_extinction 100
    --genomes_for_next_extinction 200
    --islands_to_extinct 1
    --topology 2d_mesh 4 5
)

if [ -n "${DRY_RUN:-}" ]; then
    log "dry-run: printing the search command, not launching"
    printf '%s\n' "${COMMAND[*]}"
    exit 0
fi

export PMIX_MCA_psec="^munge"

# Tigris CPU nodes: a CUDA build of torch still calls cuInit via autograd and
# can segfault when no GPU is usable. Hide devices from every rank before
# Python starts. Prefer a CPU torch wheel in ~/envs/exaqc (see TIGRIS.md).
export CUDA_VISIBLE_DEVICES=
export HIP_VISIBLE_DEVICES=
export NVIDIA_VISIBLE_DEVICES=

log "loading openmpi /ttqroyz"
# sbatch copies the submitter's environment, and #SBATCH uses bash -l, so
# openmpi may already be loaded (interactive spack load or a leftover module).
# spack refuses a second load; clear first, then pin /ttqroyz.
spack unload -a >/dev/null 2>&1 || true
spack load openmpi /ttqroyz
log "openmpi loaded"

log "activating /home/os9660/envs/exaqc"
source /home/os9660/envs/exaqc/bin/activate
log "virtualenv activated"

log "starting search (CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}')"
set +e
srun "${COMMAND[@]}"
status=$?
set -e
log "search exited ${status}"
exit "$status"
