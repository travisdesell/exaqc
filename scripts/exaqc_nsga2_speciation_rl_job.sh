#!/bin/bash -l
#
# Runs one EXAQC four-objective NSGA-II speciation reinforcement-learning
# search as a Slurm job.
#
#   sbatch scripts/exaqc_nsga2_speciation_rl_job.sh \
#       <env> <input_qubits> <output_qubits> <run_name> \
#       <max_population_size> <species_threshold> <c_s> <c_q> <c_c> \
#       [inter_species_parent_rate]
#
# <run_name> names both the Slurm job and its archive directory, and is built by
# the submitting script so the two cannot disagree.
#
# This is normally submitted by scripts/submit_exaqc_nsga2_speciation_rl_jobs.sh.
# One job is one run. It does not replace scripts/exaqc_speciation_rl_job.sh,
# which stays the PPO steady_state_speciation search.
#
# Trainer defaults match the Walker2d islands PPO runs
# (exaqc_eval30_param_gates_*walker2d* / the islands reference cell): PPO,
# learning rate 0.0005, rollout_steps 2048, max_steps 1000, 20 episodes,
# improvement cutoff 5, 30 eval episodes, log every episode, entropy 0.015,
# ema_alpha 0.1, train_vs_validation_bias 0.0, u3 / probs, mutation uniform
# 1 3, parents uniform 2 5, eval seed 1000. The genome budget default is
# 50000 (same as those islands runs). The population sub-command is
# nsga2_speciation with the four default objectives (maximize eval return,
# minimize its standard deviation, parameter count, and gate count).
#
# This job belongs to os9660: account examm-rnn on tigris, archives and logs
# under /home/os9660/exaqc, and the virtualenv at /home/os9660/envs/exaqc.
# Same placement as scripts/exaqc_speciation_rl_job.sh. The submitting script
# overrides -J, -o and -e per run.
#
# Optional search settings:
# HEALTHY_REWARD, EPISODES, EVAL_EPISODES, MAX_STEPS, IMPROVEMENT_CUTOFF,
# LOG_EVERY, NUMBER_GENOMES, EVAL_SEED, USE_ONLY, DRY_RUN, MAX_SPECIES_SIZE,
# POPULATION_CUTOFF.
#
#SBATCH -J exaqc_nsga2_speciation_rl
#SBATCH -t 1-00:00:00
#SBATCH -A examm-rnn -p tigris
#SBATCH -o /home/os9660/exaqc/logs/exaqc_test/output_%j.o
#SBATCH -e /home/os9660/exaqc/logs/exaqc_test/error_%j.e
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

#: Max genomes in any one species. Global capacity is the positional
#: max_population_size argument (submit default 10000).
MAX_SPECIES_SIZE=${MAX_SPECIES_SIZE:-30}

#: Genomes evaluated before crossover begins.
POPULATION_CUTOFF=${POPULATION_CUTOFF:-200}

#: The environments whose reward carries an "alive" bonus, and so accept
#: --healthy_reward. Mirrors
#: src.objectives.reinforcement_learning_objective.supported_env_knobs().
HEALTHY_REWARD_ENVIRONMENTS="hopper walker2d ant humanoid"

HEALTHY_REWARD=${HEALTHY_REWARD:-}
EPISODES=${EPISODES:-20}
EVAL_EPISODES=${EVAL_EPISODES:-30}
MAX_STEPS=${MAX_STEPS:-1000}
IMPROVEMENT_CUTOFF=${IMPROVEMENT_CUTOFF:-5}
LOG_EVERY=${LOG_EVERY:-1}
NUMBER_GENOMES=${NUMBER_GENOMES:-50000}
# ${VAR-default} so EVAL_SEED= still clears the pin.
EVAL_SEED=${EVAL_SEED-1000}
USE_ONLY=${USE_ONLY:-rx ry rz p u crx cry crz cp rxx ryy rzz cx cy cz}

if [ $# -lt 9 ] || [ $# -gt 10 ]; then
    echo "usage: $0 <env> <input_qubits> <output_qubits> <run_name> <max_population_size> <species_threshold> <c_s> <c_q> <c_c> [inter_species_parent_rate]" >&2
    exit 2
fi

ENVIRONMENT=$1
INPUT_QUBITS=$2
OUTPUT_QUBITS=$3
RUN_NAME=$4
MAX_POPULATION_SIZE=$5
SPECIES_THRESHOLD=$6
C_S=$7
C_Q=$8
C_C=$9
INTER_SPECIES_PARENT_RATE=${10:-0.1}

OUT_DIR="${ARCHIVE_DIR}/${RUN_NAME}"

case "$MAX_SPECIES_SIZE" in
    '' | *[!0-9]* | 0)
        echo "error: MAX_SPECIES_SIZE must be a positive integer, but found: $MAX_SPECIES_SIZE" >&2
        exit 2
        ;;
esac
if [ "$MAX_SPECIES_SIZE" -gt "$MAX_POPULATION_SIZE" ]; then
    echo "error: MAX_SPECIES_SIZE ($MAX_SPECIES_SIZE) must be <= max_population_size ($MAX_POPULATION_SIZE)" >&2
    exit 2
fi

case "$POPULATION_CUTOFF" in
    '' | *[!0-9]* | 0)
        echo "error: POPULATION_CUTOFF must be a positive integer, but found: $POPULATION_CUTOFF" >&2
        exit 2
        ;;
esac
if [ "$POPULATION_CUTOFF" -gt "$MAX_POPULATION_SIZE" ]; then
    echo "error: POPULATION_CUTOFF ($POPULATION_CUTOFF) must be <= max_population_size ($MAX_POPULATION_SIZE)" >&2
    exit 2
fi

log "received ${RUN_NAME}: env=${ENVIRONMENT} qubits=${INPUT_QUBITS}/${OUTPUT_QUBITS} P=${MAX_POPULATION_SIZE} S=${MAX_SPECIES_SIZE} cutoff=${POPULATION_CUTOFF} T=${SPECIES_THRESHOLD} c_s=${C_S} c_q=${C_Q} c_c=${C_C} inter=${INTER_SPECIES_PARENT_RATE}"
log "archive ${OUT_DIR}"

HEALTHY_REWARD_ARGUMENTS=()
if [ -n "$HEALTHY_REWARD" ]; then
    case "$HEALTHY_REWARD" in
        '' | *[!0-9.-]* | *.*.* | *-*-*)
            echo "error: HEALTHY_REWARD must be a number, but found: $HEALTHY_REWARD" >&2
            exit 2
            ;;
    esac

    case " ${HEALTHY_REWARD_ENVIRONMENTS} " in
        *" ${ENVIRONMENT} "*)
            HEALTHY_REWARD_ARGUMENTS=(--healthy_reward "$HEALTHY_REWARD")
            ;;
        *)
            echo "error: HEALTHY_REWARD=$HEALTHY_REWARD was given, but the $ENVIRONMENT environment has no healthy (alive) bonus; it applies to: $HEALTHY_REWARD_ENVIRONMENTS" >&2
            exit 2
            ;;
    esac
fi

case "$EPISODES" in
    '' | *[!0-9]*)
        echo "error: EPISODES must be a non-negative integer, but found: $EPISODES" >&2
        exit 2
        ;;
esac

case "$EVAL_EPISODES" in
    '' | *[!0-9]* | 0)
        echo "error: EVAL_EPISODES must be a positive integer, but found: $EVAL_EPISODES" >&2
        exit 2
        ;;
esac

case "$MAX_STEPS" in
    '' | *[!0-9]* | 0)
        echo "error: MAX_STEPS must be a positive integer, but found: $MAX_STEPS" >&2
        exit 2
        ;;
esac

case "$IMPROVEMENT_CUTOFF" in
    '' | *[!0-9]*)
        echo "error: IMPROVEMENT_CUTOFF must be a non-negative integer, but found: $IMPROVEMENT_CUTOFF" >&2
        exit 2
        ;;
esac

case "$LOG_EVERY" in
    '' | *[!0-9]* | 0)
        echo "error: LOG_EVERY must be a positive integer, but found: $LOG_EVERY" >&2
        exit 2
        ;;
esac

case "$NUMBER_GENOMES" in
    '' | *[!0-9]* | 0)
        echo "error: NUMBER_GENOMES must be a positive integer, but found: $NUMBER_GENOMES" >&2
        exit 2
        ;;
esac

EVAL_SEED_ARGUMENTS=()
if [ -n "$EVAL_SEED" ]; then
    case "$EVAL_SEED" in
        *[!0-9]*)
            echo "error: EVAL_SEED must be a non-negative integer, but found: $EVAL_SEED" >&2
            exit 2
            ;;
    esac
    EVAL_SEED_ARGUMENTS=(--eval_seed "$EVAL_SEED")
fi

case "$USE_ONLY" in
    *[!a-z0-9\ ]*)
        echo "error: USE_ONLY must be space-separated gate names (lowercase letters and digits), but found: $USE_ONLY" >&2
        exit 2
        ;;
    *[a-z0-9]*) ;;
    *)
        echo "error: USE_ONLY must name at least one gate, but found: '$USE_ONLY'" >&2
        exit 2
        ;;
esac
read -r -a USE_ONLY_GATES <<<"$USE_ONLY"

log "trainer settings accepted: algo=ppo episodes=${EPISODES} eval_episodes=${EVAL_EPISODES} max_steps=${MAX_STEPS} cutoff=${IMPROVEMENT_CUTOFF} log_every=${LOG_EVERY} genomes=${NUMBER_GENOMES} gates=${USE_ONLY}"

# The population sub-command comes last. --use_only takes any number of values,
# so another flag must follow it.
COMMAND=(
    python3.12 -m mpi4py -m src.examples.reinforcement_learning
    --algo ppo
    --logging_level INFO
    --env "$ENVIRONMENT"
    --learning_rate 0.0005
    --rollout_steps 2048
    --max_steps "$MAX_STEPS"
    --input_qubits "$INPUT_QUBITS"
    --output_qubits "$OUTPUT_QUBITS"
    --number_genomes "$NUMBER_GENOMES"
    --entropy_coef 0.015
    --episodes "$EPISODES"
    ${HEALTHY_REWARD_ARGUMENTS[@]+"${HEALTHY_REWARD_ARGUMENTS[@]}"}
    --eval_episodes "$EVAL_EPISODES"
    --train_vs_validation_bias 0.0
    ${EVAL_SEED_ARGUMENTS[@]+"${EVAL_SEED_ARGUMENTS[@]}"}
    --ema_alpha 0.1
    --log_every "$LOG_EVERY"
    --mutation_strategy uniform 1 8
    --parent_strategy uniform 2 5
    -qim u3
    -qom probs
    --encoding linear
    --decoding linear
    --use_only "${USE_ONLY_GATES[@]}"
    --out_dir "$OUT_DIR"
    --improvement_cutoff "$IMPROVEMENT_CUTOFF"
    --shared_file_system
    nsga2_speciation
    --max_population_size "$MAX_POPULATION_SIZE"
    --max_species_size "$MAX_SPECIES_SIZE"
    --population_cutoff "$POPULATION_CUTOFF"
    --species_threshold "$SPECIES_THRESHOLD"
    --c_s "$C_S"
    --c_q "$C_Q"
    --c_c "$C_C"
    --inter_species_parent_rate "$INTER_SPECIES_PARENT_RATE"
    --objectives eval_return_mean:-1 eval_return_std:1 n_parameters:1 n_gates:1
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
