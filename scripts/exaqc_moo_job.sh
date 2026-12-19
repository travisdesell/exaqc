#!/bin/bash -l
#
# Runs a single multi-objective (NSGA-II / NSGA-III) EXAQC search as a Slurm
# job, by default under Dr. Vogt's device-card noise (noise-aware evolution):
# classification on a dataset (src.examples.classification_moo), or
# reinforcement learning on an environment (cartpole, frozenlake,
# mountaincar_continuous or walker2d; src.examples.reinforcement_learning_moo).
#
#   sbatch scripts/exaqc_moo_job.sh <dataset_or_env> <input_qubits> <output_qubits> <run_name>
#
# <run_name> names both the Slurm job and its archive directory, and is built by
# the submitting script so the two cannot disagree. This is normally submitted
# by scripts/submit_exaqc_moo_jobs.sh, which validates the settings and sets the
# job name and log paths per run. One job is one run.
#
# Optional environment variables, normally set on the submitting command line
# (described where they are read below): DEVICE_CARD, NOISE_IDLE, NOISE_SCALE,
# NOISE_DEPOLARIZE, NOISE_CALIBRATION, NOISE_QUBITS, QUBIT_TOPOLOGY, OBJECTIVES,
# ALGORITHM, MAX_POPULATION_SIZE, NUMBER_GENOMES, EPOCHS, IMPROVEMENT_CUTOFF, BATCH_SIZE, QIM, QOM, ENCODING,
# DECODING, LEARNING_RATE, ENCODER_CONFIG, DATA_DIR, TRAINING_SAMPLES, VALIDATION_SAMPLES,
# TEST_FRACTION, VALIDATION_FRACTION, TEST_SAMPLES, DRY_RUN, ARCHIVE_DIR and VENV,
# and for the environments RL_ALGO, EPISODES, EVAL_EPISODES, ROLLOUT_STEPS,
# PPO_MINIBATCH and PPO_PASSES (the dataset-only
# settings are not used there).
#
#SBATCH -J exaqc_moo
#SBATCH -t 5-00:00:00
#SBATCH -A examm-rnn -p tigris
#SBATCH --nodes=1
#SBATCH --ntasks=144
#SBATCH --ntasks-per-node=144
#SBATCH --cpus-per-task=1
#SBATCH --mem=256GB

set -eu

# The image datasets (mnist, fashion_mnist, cifar10) take a CNN encoder and
# image-sized defaults below; the UCI ones keep the 2026 PPSN settings. The
# reinforcement-learning environments take the 2026 PPSN RL settings
# (scripts/run_ppsn2026_rl.sh).
IS_IMAGE=0
IS_RL=0
case "${1:-}" in
    mnist | fashion_mnist | cifar10) IS_IMAGE=1 ;;
    cartpole | frozenlake | mountaincar_continuous | walker2d) IS_RL=1 ;;
esac

#: Where each run's genome archive is written.
ARCHIVE_DIR=${ARCHIVE_DIR:-${HOME}/genome_archives}

#: The project virtual environment the job activates.
VENV=${VENV:-${HOME}/envs/exaqc}

#: The device card whose noise genomes are trained and scored under: a name
#: from device_cards/ or a card file's path. "none" runs noiselessly (a baseline
#: for the same search); the hardware objectives then cannot be used.
#: "calibration" builds the card from the IBM chip named by NOISE_CALIBRATION
#: and NOISE_QUBITS, for when no simulated card is available (medians over the
#: chosen qubits); "calibration_full" builds it from that chip's whole profile
#: (each qubit's and pair's own numbers, plus start-up and readout error).
DEVICE_CARD=${DEVICE_CARD:-transmon_detuned_lindblad_markov}

#: Whether waiting wires get the card's idle channel (1) or not (0).
NOISE_IDLE=${NOISE_IDLE:-1}

#: Factor on all of the card's error (--noise_scale; 1 keeps it), and whether
#: every gate's channel is made depolarizing with the same total error (1) or
#: kept (0) (--noise_depolarize). For noise-strength sweeps and ablations.
NOISE_SCALE=${NOISE_SCALE:-1}
NOISE_DEPOLARIZE=${NOISE_DEPOLARIZE:-0}

#: Optional chip wiring for the card: a stored IBM calibration (path or
#: <chip>:<date>) and the physical qubits the wires sit on. Only the chip's
#: coupling map is used; unset, every pair of wires counts as wired.
NOISE_CALIBRATION=${NOISE_CALIBRATION:-}
NOISE_QUBITS=${NOISE_QUBITS:-}

#: Which qubits mutations may join with a multi-qubit gate (--qubit_topology):
#: fully_connected, line, ring, grid:<rows>x<columns>, a list of connected wires
#: such as 0-1,1-2, or chip for the connections between NOISE_QUBITS (which
#: needs a device card, since only those runs pass the calibration on).
QUBIT_TOPOLOGY=${QUBIT_TOPOLOGY:-fully_connected}

#: The objectives, as space-separated NAME:SIGN (1 minimizes, -1 maximizes).
#: Defaults to the noisy loss against the card's predicted failure chance, or
#: to loss against enabled gates for a noiseless run.
if [ "$DEVICE_CARD" = "none" ]; then
    OBJECTIVES=${OBJECTIVES:-loss:1 n_enabled_gates:1}
else
    OBJECTIVES=${OBJECTIVES:-loss:1 p_fail:1}
fi

#: nsga2, or nsga3 (meant for three or more objectives).
ALGORITHM=${ALGORITHM:-nsga2}

#: Genomes the population keeps.
MAX_POPULATION_SIZE=${MAX_POPULATION_SIZE:-30}

#: Genomes the run evaluates (image datasets: 500).
#: Training epochs per genome (image datasets: 20), and epochs without an
#: improved validation loss before a genome's training stops early (0 disables
#: early stopping).
#: Training batch size (image datasets: 32).
#: The classical encoder: linear, or cnn for the image datasets.
#: Caps on the training and validation sets (unset uses all of them, for every
#: dataset). Noisy simulation is costly, so these are the main knob for a
#: quicker run.
#: Adam learning rate (--learning_rate). Image datasets: 0.001, since at the
#: parser's 0.005 the CNN encoder's tanh output saturates within an epoch and
#: stops learning; empty keeps the parser default (the UCI default).
#: Environments: genomes the run evaluates (default 1000, as in the 2026 PPSN
#: RL runs), the RL algorithm (--algo, default reinforce), training episodes
#: per genome (default 100; frozenlake 1000) and evaluation episodes (unset
#: keeps the parser's; frozenlake 100). LEARNING_RATE, when set, overrides the
#: environment's own. The cutoff is not passed unless IMPROVEMENT_CUTOFF is set.
#: PPO's batching (RL_ALGO=ppo): ROLLOUT_STEPS environment steps per rollout
#: (--rollout_steps; overrides walker2d's and mountaincar_continuous's own),
#: PPO_MINIBATCH transitions per update (--ppo_minibatch) and PPO_PASSES passes
#: over each rollout (--ppo_passes, PPO's "epochs"). Each is passed only when
#: set, so unset keeps the environment's or the parser's value.
if [ "$IS_RL" = 1 ]; then
    LEARNING_RATE=${LEARNING_RATE:-}
    NUMBER_GENOMES=${NUMBER_GENOMES:-1000}
    RL_ALGO=${RL_ALGO:-reinforce}
    ROLLOUT_STEPS=${ROLLOUT_STEPS:-}
    PPO_MINIBATCH=${PPO_MINIBATCH:-}
    PPO_PASSES=${PPO_PASSES:-}
    if [ "${1:-}" = frozenlake ]; then
        EPISODES=${EPISODES:-1000}
        EVAL_EPISODES=${EVAL_EPISODES:-100}
    else
        EPISODES=${EPISODES:-100}
        EVAL_EPISODES=${EVAL_EPISODES:-}
    fi
elif [ "$IS_IMAGE" = 1 ]; then
    LEARNING_RATE=${LEARNING_RATE-0.001}
    NUMBER_GENOMES=${NUMBER_GENOMES:-500}
    EPOCHS=${EPOCHS:-20}
    BATCH_SIZE=${BATCH_SIZE:-32}
    ENCODING=${ENCODING:-cnn}
    TRAINING_SAMPLES=${TRAINING_SAMPLES:-}
    VALIDATION_SAMPLES=${VALIDATION_SAMPLES:-}
else
    LEARNING_RATE=${LEARNING_RATE:-}
    NUMBER_GENOMES=${NUMBER_GENOMES:-2000}
    EPOCHS=${EPOCHS:-30}
    BATCH_SIZE=${BATCH_SIZE:-3}
    ENCODING=${ENCODING:-linear}
    TRAINING_SAMPLES=${TRAINING_SAMPLES:-}
    VALIDATION_SAMPLES=${VALIDATION_SAMPLES:-}
fi
#: How inputs enter (-qim) and outputs leave (-qom) the circuit, and the
#: classical encoder before and decoder after it. Environments default to the
#: 2026 PPSN RL settings (amplitude, probs, identity, clipped).
if [ "$IS_RL" = 1 ]; then
    IMPROVEMENT_CUTOFF=${IMPROVEMENT_CUTOFF:-}
    QIM=${QIM:-amplitude}
    ENCODING=${ENCODING:-identity}
    DECODING=${DECODING:-clipped}
else
    IMPROVEMENT_CUTOFF=${IMPROVEMENT_CUTOFF:-3}
    QIM=${QIM:-ry}
    DECODING=${DECODING:-linear}
fi
QOM=${QOM:-probs}

#: The CNN encoder's layout, passed to --encoder_config when ENCODING is cnn.
ENCODER_CONFIG=${ENCODER_CONFIG:-configs/mnist_cnn_1.json}

#: Image datasets: the directory holding them (--data_dir). The job never
#: downloads (every rank would race to), so fetch the dataset into it first.
DATA_DIR=${DATA_DIR:-data}

#: Held-out test set. UCI: the fraction of rows set aside before the search
#: (passed to --test_fraction, with --validation_fraction VALIDATION_FRACTION),
#: e.g. TEST_FRACTION=0.1 for an 80/10/10 split; unset, there is no test set.
#: Images: TEST_SAMPLES stratified samples of the official test split (passed
#: to --test_samples; 0, the default, for all of it, empty for no test set).
TEST_FRACTION=${TEST_FRACTION:-}
VALIDATION_FRACTION=${VALIDATION_FRACTION:-0.1}
TEST_SAMPLES=${TEST_SAMPLES-0}

if [ $# -ne 4 ]; then
    echo "usage: $0 <dataset_or_env> <input_qubits> <output_qubits> <run_name>" >&2
    exit 2
fi

DATASET=$1
INPUT_QUBITS=$2
OUTPUT_QUBITS=$3
RUN_NAME=$4

# The archive directory *is* the job name, so a job in the queue and the archive
# it writes carry the same label. --restart defaults to auto, so resubmitting a
# run continues its archive rather than starting over.
OUT_DIR="${ARCHIVE_DIR}/${RUN_NAME}"

# Checked again here (the submitting script checks them too) so a job submitted
# directly with sbatch fails with a message rather than an argparse error from
# every rank.
if [ "$IS_RL" = 1 ]; then
    REQUIRED_SETTINGS="MAX_POPULATION_SIZE NUMBER_GENOMES EPISODES"
    OPTIONAL_SETTINGS="IMPROVEMENT_CUTOFF EVAL_EPISODES ROLLOUT_STEPS PPO_MINIBATCH PPO_PASSES"
else
    REQUIRED_SETTINGS="MAX_POPULATION_SIZE NUMBER_GENOMES EPOCHS IMPROVEMENT_CUTOFF BATCH_SIZE"
    OPTIONAL_SETTINGS=""
fi
for setting in $REQUIRED_SETTINGS; do
    value=$(eval "printf '%s' \"\$$setting\"")
    case "$value" in
        '' | *[!0-9]*)
            echo "error: $setting must be a non-negative integer, but found: $value" >&2
            exit 2
            ;;
    esac
done
for setting in $OPTIONAL_SETTINGS; do
    value=$(eval "printf '%s' \"\$$setting\"")
    case "$value" in
        *[!0-9]*)
            echo "error: $setting must be a non-negative integer or empty, but found: $value" >&2
            exit 2
            ;;
    esac
done
if [ "$IS_RL" = 1 ]; then
    case "$RL_ALGO" in
        '' | *[!a-z_]*)
            echo "error: RL_ALGO must be an algorithm name, but found: $RL_ALGO" >&2
            exit 2
            ;;
    esac
fi

case "$ALGORITHM" in
    nsga2 | nsga3) ;;
    *)
        echo "error: ALGORITHM must be nsga2 or nsga3, but found: $ALGORITHM" >&2
        exit 2
        ;;
esac

case "$NOISE_IDLE" in
    1) IDLE_ARGUMENT=--noise_idle ;;
    0) IDLE_ARGUMENT=--no-noise_idle ;;
    *)
        echo "error: NOISE_IDLE must be 1 or 0, but found: $NOISE_IDLE" >&2
        exit 2
        ;;
esac

case "$NOISE_DEPOLARIZE" in
    1) DEPOLARIZE_ARGUMENT=--noise_depolarize ;;
    0) DEPOLARIZE_ARGUMENT=--no-noise_depolarize ;;
    *)
        echo "error: NOISE_DEPOLARIZE must be 1 or 0, but found: $NOISE_DEPOLARIZE" >&2
        exit 2
        ;;
esac

case "$NOISE_SCALE" in
    '' | *[!0-9.]* | *.*.*)
        echo "error: NOISE_SCALE must be a non-negative number, but found: $NOISE_SCALE" >&2
        exit 2
        ;;
esac

case "$QUBIT_TOPOLOGY" in
    chip)
        if [ "$DEVICE_CARD" = "none" ] || [ -z "$NOISE_CALIBRATION" ] || [ -z "$NOISE_QUBITS" ]; then
            echo "error: QUBIT_TOPOLOGY=chip needs a device card, NOISE_CALIBRATION and NOISE_QUBITS; without noise use line or a list of pairs" >&2
            exit 2
        fi
        ;;
    *[!A-Za-z0-9_:,-]*)
        echo "error: QUBIT_TOPOLOGY is not a topology: $QUBIT_TOPOLOGY" >&2
        exit 2
        ;;
esac

# Objective specifications are names, digits, colons and minus signs; checking
# the characters first also means the split below cannot glob.
case "$OBJECTIVES" in
    *[!A-Za-z0-9_:\ -]*)
        echo "error: OBJECTIVES must be space-separated NAME:SIGN entries, but found: $OBJECTIVES" >&2
        exit 2
        ;;
esac
read -r -a OBJECTIVE_LIST <<<"$OBJECTIVES"

NOISE_ARGUMENTS=()
if [ "$DEVICE_CARD" != "none" ]; then
    NOISE_ARGUMENTS+=(--noise_device_card "$DEVICE_CARD" "$IDLE_ARGUMENT"
        --noise_scale "$NOISE_SCALE" "$DEPOLARIZE_ARGUMENT")
    [ -z "$NOISE_CALIBRATION" ] || NOISE_ARGUMENTS+=(--noise_calibration "$NOISE_CALIBRATION")
    [ -z "$NOISE_QUBITS" ] || NOISE_ARGUMENTS+=(--noise_qubits "$NOISE_QUBITS")
fi

SAMPLE_ARGUMENTS=()
# the environments have no dataset, so none of the dataset settings apply
if [ "$IS_RL" = 0 ]; then
    [ -z "$TRAINING_SAMPLES" ] || SAMPLE_ARGUMENTS+=(--training_samples "$TRAINING_SAMPLES")
    [ -z "$VALIDATION_SAMPLES" ] || SAMPLE_ARGUMENTS+=(--validation_samples "$VALIDATION_SAMPLES")
fi
if [ "$IS_RL" = 0 ] && [ -n "$TEST_FRACTION" ]; then
    case "$TEST_FRACTION$VALIDATION_FRACTION" in
        *[!0-9.]* | *..*)
            echo "error: TEST_FRACTION and VALIDATION_FRACTION must be decimal fractions, but found: $TEST_FRACTION / $VALIDATION_FRACTION" >&2
            exit 2
            ;;
    esac
    SAMPLE_ARGUMENTS+=(--test_fraction "$TEST_FRACTION" --validation_fraction "$VALIDATION_FRACTION")
fi

DATA_ARGUMENTS=()
if [ -n "$LEARNING_RATE" ]; then
    case "$LEARNING_RATE" in
        *[!0-9.e-]*)
            echo "error: LEARNING_RATE must be a number, but found: $LEARNING_RATE" >&2
            exit 2
            ;;
    esac
    DATA_ARGUMENTS+=(--learning_rate "$LEARNING_RATE")
fi
if [ "$IS_IMAGE" = 1 ]; then
    if [ -n "$TEST_FRACTION" ]; then
        echo "error: TEST_FRACTION is for the UCI datasets; image datasets use TEST_SAMPLES (their official test split)" >&2
        exit 2
    fi
    for setting in TRAINING_SAMPLES VALIDATION_SAMPLES TEST_SAMPLES; do
        value=$(eval "printf '%s' \"\$$setting\"")
        case "$value" in
            *[!0-9]*)
                echo "error: $setting must be a non-negative integer or empty, but found: $value" >&2
                exit 2
                ;;
        esac
    done
    DATA_ARGUMENTS+=(--data_dir "$DATA_DIR" --no-download_dataset)
    [ -z "$TEST_SAMPLES" ] || DATA_ARGUMENTS+=(--test_samples "$TEST_SAMPLES")
fi
if [ "$IS_RL" = 0 ] && [ "$ENCODING" = cnn ]; then
    [ -f "$ENCODER_CONFIG" ] || {
        echo "error: ENCODER_CONFIG is not a file: $ENCODER_CONFIG" >&2
        exit 2
    }
    DATA_ARGUMENTS+=(--encoder_config "$ENCODER_CONFIG")
fi

# What the task is trained on: the dataset and its training loop, or the
# environment, the RL algorithm and the 2026 PPSN RL settings for it
# (scripts/run_ppsn2026_rl.sh), including its crossover rates.
if [ "$IS_RL" = 1 ]; then
    TASK_ARGUMENTS=(src.examples.reinforcement_learning_moo
        --env "$DATASET" --algo "$RL_ALGO" --episodes "$EPISODES"
        --binary_crossover_rate 0.1 --n_ary_crossover_rate 0.1
        --exponential_crossover_rate 0.1)
    case "$DATASET" in
        frozenlake) TASK_ARGUMENTS+=(--map_name 4x4 --is_slippery) ;;
        walker2d) TASK_ARGUMENTS+=(--learning_rate 3e-4 --rollout_steps 2048
            --max_steps 1000 --healthy_reward 0.1) ;;
        mountaincar_continuous) TASK_ARGUMENTS+=(--learning_rate 3e-4
            --rollout_steps 1024 --max_steps 1000) ;;
    esac
    [ -z "$EVAL_EPISODES" ] || TASK_ARGUMENTS+=(--eval_episodes "$EVAL_EPISODES")
    # after the environment's own --rollout_steps, so a set value wins
    [ -z "$ROLLOUT_STEPS" ] || TASK_ARGUMENTS+=(--rollout_steps "$ROLLOUT_STEPS")
    [ -z "$PPO_MINIBATCH" ] || TASK_ARGUMENTS+=(--ppo_minibatch "$PPO_MINIBATCH")
    [ -z "$PPO_PASSES" ] || TASK_ARGUMENTS+=(--ppo_passes "$PPO_PASSES")
    [ -z "$IMPROVEMENT_CUTOFF" ] || TASK_ARGUMENTS+=(--improvement_cutoff "$IMPROVEMENT_CUTOFF")
else
    TASK_ARGUMENTS=(src.examples.classification_moo
        --dataset "$DATASET" --epochs "$EPOCHS"
        --improvement_cutoff "$IMPROVEMENT_CUTOFF" --batch_size "$BATCH_SIZE")
fi

# --objectives, -ms and -ps take any number of values, so another flag always
# follows each of them, and the population sub-command comes last. A
# LEARNING_RATE (in DATA_ARGUMENTS) comes after the environment's own, so it
# wins.
#
# Running under `-m mpi4py` makes an uncaught exception on any rank abort the
# whole job. Otherwise a crashed master leaves every worker waiting on it and
# the job sits idle until its time limit.
COMMAND=(
    python3.12 -m mpi4py -m "${TASK_ARGUMENTS[@]}"
    --logging_level INFO
    --input_qubits "$INPUT_QUBITS"
    --output_qubits "$OUTPUT_QUBITS"
    --number_genomes "$NUMBER_GENOMES"
    --qubit_topology "$QUBIT_TOPOLOGY"
    --mutation_strategy uniform 1 5
    --parent_strategy uniform 2 5
    -qim "$QIM"
    -qom "$QOM"
    --encoding "$ENCODING"
    --decoding "$DECODING"
    # each expands to nothing when empty; written this way because `set -u`
    # rejects a bare empty-array expansion on bash older than 4.4
    ${NOISE_ARGUMENTS[@]+"${NOISE_ARGUMENTS[@]}"}
    ${SAMPLE_ARGUMENTS[@]+"${SAMPLE_ARGUMENTS[@]}"}
    ${DATA_ARGUMENTS[@]+"${DATA_ARGUMENTS[@]}"}
    --objectives "${OBJECTIVE_LIST[@]}"
    --out_dir "$OUT_DIR"
    --shared_file_system
    "$ALGORITHM"
    --max_population_size "$MAX_POPULATION_SIZE"
)

# DRY_RUN prints the search that would be run, which is how the command line is
# checked without a cluster. It comes before the environment is set up, so the
# check works anywhere rather than only where spack and the venv exist.
if [ -n "${DRY_RUN:-}" ]; then
    printf '%s\n' "${COMMAND[*]}"
    exit 0
fi

export PMIX_MCA_psec="^munge"

# One thread per rank: the node's cores are already shared out one per MPI
# rank, so PyTorch / BLAS starting a thread per core in every rank would
# oversubscribe the node many times over.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

spack load openmpi /ttqroyz

source ".exaqc/bin/activate"

srun "${COMMAND[@]}"
