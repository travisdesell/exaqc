#!/bin/bash -l
#
# Runs a single EXAQC reinforcement-learning speciation search as a Slurm job.
#
#   sbatch scripts/exaqc_speciation_rl_job.sh \
#       <env> <input_qubits> <output_qubits> <run_name> \
#       <max_population_size> <species_threshold> <c_s> <c_q> <c_c> \
#       [inter_species_parent_rate]
#
# <run_name> names both the Slurm job and its archive directory, and is built by
# the submitting script so the two cannot disagree.
#
# This is normally submitted by scripts/submit_exaqc_speciation_rl_jobs.sh.
# One job is one run.
#
# Trainer and circuit defaults follow the Walker2d runs whose Adam steps usually
# added nothing, artifacts/exaqc_eval30_param_gates_*walker2d* : PPO, learning
# rate 0.0005, 20 episodes, improvement cutoff 5, 30 eval episodes, log every
# episode, entropy 0.015, u3 / probs, mutation uniform 1 3, parents uniform 2 5,
# eval seed 1000, train_vs_validation_bias 0. The genome budget stays 10000.
# Crossover rates and --ppo_minibatch stay at the entry-point defaults (0, 0.2,
# 0.1, 128), which already match those runs.
#
# This job belongs to os9660: account examm-rnn on tigris, archives and logs
# under /home/os9660/exaqc, and the virtualenv at /home/os9660/envs/exaqc.
# The submitting script overrides -J, -o and -e per run.
#
# Optional search settings (same names as scripts/exaqc_rl_job.sh):
# HEALTHY_REWARD, EPISODES, IMPROVEMENT_CUTOFF, LOG_EVERY, NUMBER_GENOMES,
# EVAL_SEED, USE_ONLY, DRY_RUN.
#
#SBATCH -J exaqc_speciation_rl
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

#: The environments whose reward carries an "alive" bonus, and so accept
#: --healthy_reward. Mirrors
#: src.objectives.reinforcement_learning_objective.supported_env_knobs().
HEALTHY_REWARD_ENVIRONMENTS="hopper walker2d ant humanoid"

HEALTHY_REWARD=${HEALTHY_REWARD:-}
EPISODES=${EPISODES:-20}
IMPROVEMENT_CUTOFF=${IMPROVEMENT_CUTOFF:-5}
LOG_EVERY=${LOG_EVERY:-1}
NUMBER_GENOMES=${NUMBER_GENOMES:-10000}
# ${VAR-default} so EVAL_SEED= still clears the pin. Those Walker2d runs used 1000.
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

log "received ${RUN_NAME}: env=${ENVIRONMENT} qubits=${INPUT_QUBITS}/${OUTPUT_QUBITS} P=${MAX_POPULATION_SIZE} T=${SPECIES_THRESHOLD} c_s=${C_S} c_q=${C_Q} c_c=${C_C} inter=${INTER_SPECIES_PARENT_RATE}"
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

log "trainer settings accepted: episodes=${EPISODES} cutoff=${IMPROVEMENT_CUTOFF} log_every=${LOG_EVERY} genomes=${NUMBER_GENOMES} gates=${USE_ONLY}"

# --use_only takes any number of values, so another flag must follow it.
# The population sub-command comes last.
COMMAND=(
    python3.12 -m mpi4py -m src.examples.reinforcement_learning
    --algo ppo
    --logging_level INFO
    --env "$ENVIRONMENT"
    --learning_rate 0.0005
    --rollout_steps 2048
    --max_steps 1000
    --input_qubits "$INPUT_QUBITS"
    --output_qubits "$OUTPUT_QUBITS"
    --number_genomes "$NUMBER_GENOMES"
    --entropy_coef 0.015
    --episodes "$EPISODES"
    ${HEALTHY_REWARD_ARGUMENTS[@]+"${HEALTHY_REWARD_ARGUMENTS[@]}"}
    --eval_episodes 30
    --train_vs_validation_bias 0.0
    ${EVAL_SEED_ARGUMENTS[@]+"${EVAL_SEED_ARGUMENTS[@]}"}
    --ema_alpha 0.1
    --log_every "$LOG_EVERY"
    --mutation_strategy uniform 1 3
    --parent_strategy uniform 2 5
    -qim u3
    -qom probs
    --encoding linear
    --decoding linear
    --use_only "${USE_ONLY_GATES[@]}"
    --out_dir "$OUT_DIR"
    --improvement_cutoff "$IMPROVEMENT_CUTOFF"
    --shared_file_system
    steady_state_speciation
    --max_population_size "$MAX_POPULATION_SIZE"
    --species_threshold "$SPECIES_THRESHOLD"
    --c_s "$C_S"
    --c_q "$C_Q"
    --c_c "$C_C"
    --inter_species_parent_rate "$INTER_SPECIES_PARENT_RATE"
)

if [ -n "${DRY_RUN:-}" ]; then
    log "dry-run: printing the search command, not launching"
    printf '%s\n' "${COMMAND[*]}"
    exit 0
fi

export PMIX_MCA_psec="^munge"

log "loading openmpi /ttqroyz"
spack load openmpi /ttqroyz
log "openmpi loaded"

log "activating /home/os9660/envs/exaqc"
source /home/os9660/envs/exaqc/bin/activate
log "virtualenv activated"

log "starting search"
set +e
srun "${COMMAND[@]}"
status=$?
set -e
log "search exited ${status}"
exit "$status"
