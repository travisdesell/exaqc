#!/bin/bash -l
#
# Runs a single EXAQC reinforcement-learning search as a Slurm job.
#
#   sbatch scripts/exaqc_rl_job.sh <env> <input_qubits> <output_qubits> <run_name> \
#                                  <n_islands> <max_island_size> \
#                                  <topology> [topology arguments...]
#
# <run_name> names both the Slurm job and its archive directory, and is built by
# the submitting script so the two cannot disagree.
#
# This is normally submitted by scripts/submit_exaqc_rl_jobs.sh, which validates
# the arguments and sets the job name and log paths per run. One job is one run:
# the runs of an experiment are separate jobs rather than a loop inside one.
#
# The resource requests below are defaults for a single run; the submitting
# script overrides -J, -o and -e so each run is named and logged separately.
#
# Trainer and circuit defaults match scripts/exaqc_speciation_rl_job.sh so an
# island run and a speciation run can be compared under the same search budget:
# PPO, learning rate 0.0005, 20 episodes, improvement cutoff 5, 30 eval
# episodes, log every episode, entropy 0.015, u3 / probs, mutation uniform 1 5,
# parents uniform 2 5, eval seed 1000, train_vs_validation_bias 0. The genome
# budget stays 10000.
#
# This job uses the same cluster paths as the speciation job: account examm-rnn
# on tigris, archives and logs under /home/os9660/exaqc, and the virtualenv at
# /home/os9660/envs/exaqc. The submitting script overrides -J, -o and -e per run.
#
# Optional environment variables, normally set on the submitting command line
# (described where they are read below): HEALTHY_REWARD, EPISODES,
# IMPROVEMENT_CUTOFF, LOG_EVERY, NUMBER_GENOMES, EVAL_SEED, USE_ONLY and DRY_RUN.
#
#SBATCH -J exaqc_rl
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

#: Where each run's genome archive is written. ARCHIVE_DIR overrides it.
ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}

#: The environments whose reward carries an "alive" bonus, and so accept
#: --healthy_reward. Mirrors what
#: src.objectives.reinforcement_learning_objective.supported_env_knobs() reads off each
#: Gymnasium environment, and is checked against it by
#: tests/test_exaqc_rl_job_script.py so the two cannot drift apart. Note that
#: HalfCheetah is MuJoCo locomotion but cannot terminate, so it has no healthy
#: bonus at all. Kept space-delimited for an exact-token match below.
HEALTHY_REWARD_ENVIRONMENTS="hopper walker2d ant humanoid"

#: Per-step bonus for staying upright, for the environments that have one.
#: Unset by default, so --healthy_reward is not passed at all and each
#: environment's own Gymnasium value applies -- which keeps a run comparable
#: with the published baselines. Set HEALTHY_REWARD to override it:
#:
#:     HEALTHY_REWARD=0.2 sbatch scripts/exaqc_rl_job.sh ...
#:
#: Worth overriding because the Gymnasium default of 1.0 makes standing still
#: for a full --max_steps 1000 episode worth ~1000, which can swamp the
#: forward-progress reward and leave the search selecting policies that balance
#: rather than walk.
HEALTHY_REWARD=${HEALTHY_REWARD:-}

#: Training episodes per genome. 0 evaluates each genome's inherited weights
#: without training it.
EPISODES=${EPISODES:-20}

#: Episodes without an improved evaluation before a genome's training stops
#: early; 0 disables early stopping.
IMPROVEMENT_CUTOFF=${IMPROVEMENT_CUTOFF:-5}

#: Evaluate (and log) every this many training episodes; 1 evaluates after every
#: episode. The cutoff is counted in episodes, so it allows
#: IMPROVEMENT_CUTOFF / LOG_EVERY evaluations without improvement.
LOG_EVERY=${LOG_EVERY:-1}

#: Genomes the run evaluates.
NUMBER_GENOMES=${NUMBER_GENOMES:-10000}

#: Base seed for every genome's evaluation episodes and their action sampling.
#: Default 1000, matching the speciation job, so every genome is scored on the
#: same episodes. Set EVAL_SEED= to draw one seed per genome instead. Training
#: seeds stay random per genome either way (--training_seed is never passed).
EVAL_SEED=${EVAL_SEED-1000}

#: The gates the search may use, as space-separated gate method names passed to
#: --use_only. Set USE_ONLY to search a different gate set, quoting it so the
#: shell keeps the names together as one value:
#:
#:     USE_ONLY="rx ry rz cx" sbatch scripts/exaqc_rl_job.sh ...
USE_ONLY=${USE_ONLY:-rx ry rz p u crx cry crz cp rxx ryy rzz cx cy cz}

#: Startup circuit: empty or entangled.
INITIALIZER=${INITIALIZER:-empty}

#: Optional startup-only mutation strategy, as one quoted value such as
#: "uniform 2 5". Unset keeps --mutation_strategy during initialization.
STARTUP_MUTATION_STRATEGY=${STARTUP_MUTATION_STRATEGY:-}

if [ $# -lt 7 ]; then
    echo "usage: $0 <env> <input_qubits> <output_qubits> <run_name> <n_islands> <max_island_size> <topology> [topology arguments...]" >&2
    exit 2
fi

ENVIRONMENT=$1
INPUT_QUBITS=$2
OUTPUT_QUBITS=$3
RUN_NAME=$4
N_ISLANDS=$5
MAX_ISLAND_SIZE=$6
shift 6
# whatever is left is the topology and its own arguments

# The archive directory *is* the job name, so a job in the queue and the archive
# it writes carry the same label. The submitting script builds that name from
# everything that has to separate one experiment from another -- the run type,
# the topology and its arguments, the environment, the island count and the run
# index -- because --restart defaults to auto, and two experiments sharing a
# directory would silently resume one another.
OUT_DIR="${ARCHIVE_DIR}/${RUN_NAME}"

# --healthy_reward is passed only when HEALTHY_REWARD asks for it, so by
# default the environment's own value stands.
#
# Asking for it on an environment that has no alive bonus is an error rather
# than something to quietly drop: the run would otherwise be tagged as one
# reward setting while having been trained under another. This mirrors
# src.objectives.reinforcement_learning_objective.environment_knob_kwargs(), which raises
# instead of ignoring -- but catching it here costs an error message rather
# than a scheduled job that dies on startup.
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

# The submitting script validates these too; they are checked again here so a
# job submitted directly with sbatch fails with a message rather than an
# argparse error from every rank.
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

# --eval_seed is passed only when EVAL_SEED asks for it, so by default every
# genome draws its own evaluation seed.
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

# Gate names are lowercase letters and digits, so anything else (a comma, a
# shell character) is a malformed list rather than a gate. Checking the
# characters first also means the split below cannot glob.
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

case "$INITIALIZER" in
    empty | entangled) ;;
    *)
        echo "error: INITIALIZER must be empty or entangled, but found: $INITIALIZER" >&2
        exit 2
        ;;
esac

STARTUP_MUTATION_ARGUMENTS=()
if [ -n "$STARTUP_MUTATION_STRATEGY" ]; then
    read -r -a STARTUP_MUTATION_TOKENS <<<"$STARTUP_MUTATION_STRATEGY"
    STARTUP_MUTATION_ARGUMENTS=(
        --startup_mutation_strategy "${STARTUP_MUTATION_TOKENS[@]}"
    )
fi

# --topology takes any number of values, so it comes last: a flag after it would
# be read as another one of its arguments.
#
# Running under `-m mpi4py` makes an uncaught exception on any rank abort the
# whole job. Otherwise a crashed master leaves every worker waiting on it and
# the job sits idle until its time limit.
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
    # expands to nothing unless HEALTHY_REWARD asked for it; written this way
    # because `set -u` rejects a bare empty-array expansion on bash older than
    # 4.4, which the cluster may still be running
    ${HEALTHY_REWARD_ARGUMENTS[@]+"${HEALTHY_REWARD_ARGUMENTS[@]}"}
    --eval_episodes 30
    --train_vs_validation_bias 0.0
    # expands to nothing unless EVAL_SEED asked for it (written as above)
    ${EVAL_SEED_ARGUMENTS[@]+"${EVAL_SEED_ARGUMENTS[@]}"}
    --ema_alpha 0.1
    --log_every "$LOG_EVERY"
    --mutation_strategy uniform 1 5
    --initializer "$INITIALIZER"
    ${STARTUP_MUTATION_ARGUMENTS[@]+"${STARTUP_MUTATION_ARGUMENTS[@]}"}
    --parent_strategy uniform 2 5
    -qim u3
    -qom probs
    --encoding linear
    --decoding linear
    # --use_only takes any number of values, so another flag must follow it
    --use_only "${USE_ONLY_GATES[@]}"
    --out_dir "$OUT_DIR"
    --improvement_cutoff "$IMPROVEMENT_CUTOFF"
    --shared_file_system
    islands
    --n_islands "$N_ISLANDS"
    --max_island_size "$MAX_ISLAND_SIZE"
    --islands_to_extinct 1
    --genomes_before_extinction 100
    --genomes_for_next_extinction 200
    --intra_island_crossover_rate 0.5
    --primary_parent best
    --topology "$@"
)

# DRY_RUN prints the search that would be run, which is how the command line is
# checked without a cluster. It comes before the environment is set up, so the
# check works anywhere rather than only where spack and the venv exist.
if [ -n "${DRY_RUN:-}" ]; then
    printf '%s\n' "${COMMAND[*]}"
    exit 0
fi

export PMIX_MCA_psec="^munge"

# Tigris CPU nodes: a CUDA build of torch still calls cuInit via autograd and
# can segfault when no GPU is usable. Hide devices from every rank before
# Python starts.
export CUDA_VISIBLE_DEVICES=
export HIP_VISIBLE_DEVICES=
export NVIDIA_VISIBLE_DEVICES=

# sbatch copies the submitter's environment, and #SBATCH uses bash -l, so
# openmpi may already be loaded. spack refuses a second load; clear first.
spack unload -a >/dev/null 2>&1 || true
spack load openmpi /ttqroyz

source /home/os9660/envs/exaqc/bin/activate

srun "${COMMAND[@]}"
