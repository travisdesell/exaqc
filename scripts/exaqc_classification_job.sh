#!/bin/bash -l
#
# Runs a single EXAQC classification search as a Slurm job.
#
#   sbatch scripts/exaqc_classification_job.sh <dataset> <run_name>
#
# <run_name> names both the Slurm job and its archive directory, and is built by
# the submitting script so the two cannot disagree.
#
# This is normally submitted by scripts/submit_exaqc_classification_jobs.sh.
# One job is one run. POPULATION selects islands, steady_state, or
# steady_state_speciation.
#
# Dataset defaults match the speciation study profiles:
#   breast_cancer  8/1 qubits, linear/clipped, ry, 30 epochs, batch 3, lr 0.005
#   mnist          8/8 qubits, linear/linear, ry, 20 epochs, batch 64, lr 0.001,
#                  validation fraction 1/6
#   cifar10        8/8 qubits, cnn/linear, ry, 20 epochs, batch 64, lr 0.001,
#                  validation fraction 0.2, configs/mnist_cnn_2.json
#
# This job belongs to os9660: account examm-rnn on tigris, archives and logs
# under /home/os9660/exaqc, and the virtualenv at /home/os9660/envs/exaqc.
# The submitting script overrides -J, -o and -e per run.
#
#SBATCH -J exaqc_classification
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

log() {
    printf 'job: %s\n' "$*" >&2
}

ARCHIVE_DIR=${ARCHIVE_DIR:-/home/os9660/exaqc/genome_archives}

POPULATION=${POPULATION:-steady_state_speciation}
MAX_POPULATION_SIZE=${MAX_POPULATION_SIZE:-100}
MAX_SPECIES_SIZE=${MAX_SPECIES_SIZE:-10}
POPULATION_CUTOFF=${POPULATION_CUTOFF:-}
SPECIES_THRESHOLD=${SPECIES_THRESHOLD:-3.0}
CIRCUIT_DISTANCE=${CIRCUIT_DISTANCE:-both}
W_ENCODER=${W_ENCODER:-0.3333333333333333}
W_CIRCUIT=${W_CIRCUIT:-0.3333333333333333}
W_DECODER=${W_DECODER:-0.3333333333333333}
INTER_SPECIES_PARENT_RATE=${INTER_SPECIES_PARENT_RATE:-0.1}

N_ISLANDS=${N_ISLANDS:-20}
MAX_ISLAND_SIZE=${MAX_ISLAND_SIZE:-5}
TOPOLOGY=${TOPOLOGY:-2d_mesh 4 5}

NUMBER_GENOMES=${NUMBER_GENOMES:-5000}
IMPROVEMENT_CUTOFF=${IMPROVEMENT_CUTOFF:-3}
USE_ONLY=${USE_ONLY:-rx ry rz p u crx cry crz cp rxx ryy rzz cx cy cz}
INITIALIZER=${INITIALIZER:-empty}
STARTUP_MUTATION_STRATEGY=${STARTUP_MUTATION_STRATEGY:-uniform 1 5}
QIM=${QIM:-ry}
QOM=${QOM:-probs}
TRAINING_SAMPLES=${TRAINING_SAMPLES:-}
VALIDATION_SAMPLES=${VALIDATION_SAMPLES:-}
DATA_DIR=${DATA_DIR:-data}

if [ $# -ne 2 ]; then
    echo "usage: $0 <dataset> <run_name>" >&2
    exit 2
fi

DATASET=$1
RUN_NAME=$2
OUT_DIR="${ARCHIVE_DIR}/${RUN_NAME}"

case "$DATASET" in
    breast_cancer)
        INPUT_QUBITS=${INPUT_QUBITS:-8}
        OUTPUT_QUBITS=${OUTPUT_QUBITS:-1}
        ENCODING=${ENCODING:-linear}
        DECODING=${DECODING:-clipped}
        EPOCHS=${EPOCHS:-30}
        BATCH_SIZE=${BATCH_SIZE:-3}
        LEARNING_RATE=${LEARNING_RATE:-0.005}
        VALIDATION_FRACTION=${VALIDATION_FRACTION:-}
        ;;
    mnist)
        INPUT_QUBITS=${INPUT_QUBITS:-8}
        OUTPUT_QUBITS=${OUTPUT_QUBITS:-8}
        ENCODING=${ENCODING:-linear}
        DECODING=${DECODING:-linear}
        EPOCHS=${EPOCHS:-20}
        BATCH_SIZE=${BATCH_SIZE:-64}
        LEARNING_RATE=${LEARNING_RATE:-0.001}
        VALIDATION_FRACTION=${VALIDATION_FRACTION:-0.16666666666666666}
        ;;
    cifar10)
        INPUT_QUBITS=${INPUT_QUBITS:-8}
        OUTPUT_QUBITS=${OUTPUT_QUBITS:-8}
        ENCODING=${ENCODING:-cnn}
        DECODING=${DECODING:-linear}
        EPOCHS=${EPOCHS:-20}
        BATCH_SIZE=${BATCH_SIZE:-64}
        LEARNING_RATE=${LEARNING_RATE:-0.001}
        VALIDATION_FRACTION=${VALIDATION_FRACTION:-0.2}
        ENCODER_CONFIG=${ENCODER_CONFIG:-configs/mnist_cnn_2.json}
        CNN_CHANNELS=${CNN_CHANNELS:-16 32}
        CNN_POOLED_SIZE=${CNN_POOLED_SIZE:-4}
        CNN_DROPOUT=${CNN_DROPOUT:-0.3}
        ;;
    *)
        echo "error: DATASET must be breast_cancer, mnist, or cifar10, but found: $DATASET" >&2
        exit 2
        ;;
esac

case "$POPULATION" in
    islands | steady_state | steady_state_speciation) ;;
    *)
        echo "error: POPULATION must be islands, steady_state, or steady_state_speciation, but found: $POPULATION" >&2
        exit 2
        ;;
esac

case "$MAX_POPULATION_SIZE" in
    '' | *[!0-9]* | 0)
        echo "error: MAX_POPULATION_SIZE must be a positive integer, but found: $MAX_POPULATION_SIZE" >&2
        exit 2
        ;;
esac

case "$NUMBER_GENOMES" in
    '' | *[!0-9]* | 0)
        echo "error: NUMBER_GENOMES must be a positive integer, but found: $NUMBER_GENOMES" >&2
        exit 2
        ;;
esac

case "$EPOCHS" in
    '' | *[!0-9]* | 0)
        echo "error: EPOCHS must be a positive integer, but found: $EPOCHS" >&2
        exit 2
        ;;
esac

case "$BATCH_SIZE" in
    '' | *[!0-9]* | 0)
        echo "error: BATCH_SIZE must be a positive integer, but found: $BATCH_SIZE" >&2
        exit 2
        ;;
esac

case "$IMPROVEMENT_CUTOFF" in
    '' | *[!0-9]*)
        echo "error: IMPROVEMENT_CUTOFF must be a non-negative integer, but found: $IMPROVEMENT_CUTOFF" >&2
        exit 2
        ;;
esac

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

VALIDATION_FRACTION_ARGUMENTS=()
if [ -n "${VALIDATION_FRACTION:-}" ]; then
    VALIDATION_FRACTION_ARGUMENTS=(--validation_fraction "$VALIDATION_FRACTION")
fi

TRAINING_SAMPLE_ARGUMENTS=()
if [ -n "$TRAINING_SAMPLES" ]; then
    TRAINING_SAMPLE_ARGUMENTS=(--training_samples "$TRAINING_SAMPLES")
fi

VALIDATION_SAMPLE_ARGUMENTS=()
if [ -n "$VALIDATION_SAMPLES" ]; then
    VALIDATION_SAMPLE_ARGUMENTS=(--validation_samples "$VALIDATION_SAMPLES")
fi

CNN_ARGUMENTS=()
if [ "$ENCODING" = cnn ]; then
    ENCODER_CONFIG=${ENCODER_CONFIG:-configs/mnist_cnn_2.json}
    CNN_CHANNELS=${CNN_CHANNELS:-16 32}
    CNN_POOLED_SIZE=${CNN_POOLED_SIZE:-4}
    CNN_DROPOUT=${CNN_DROPOUT:-0.3}
    read -r -a CNN_CHANNEL_VALUES <<<"$CNN_CHANNELS"
    CNN_ARGUMENTS=(
        --encoder_config "$ENCODER_CONFIG"
        --cnn_channels "${CNN_CHANNEL_VALUES[@]}"
        --cnn_pooled_size "$CNN_POOLED_SIZE"
        --cnn_dropout "$CNN_DROPOUT"
    )
fi

POPULATION_CUTOFF_ARGUMENTS=()
if [ -n "$POPULATION_CUTOFF" ]; then
    POPULATION_CUTOFF_ARGUMENTS=(--population_cutoff "$POPULATION_CUTOFF")
fi

if [ "$POPULATION" = islands ]; then
    case "$N_ISLANDS" in
        '' | *[!0-9]* | 0)
            echo "error: N_ISLANDS must be a positive integer, but found: $N_ISLANDS" >&2
            exit 2
            ;;
    esac
    case "$MAX_ISLAND_SIZE" in
        '' | *[!0-9]* | 0)
            echo "error: MAX_ISLAND_SIZE must be a positive integer, but found: $MAX_ISLAND_SIZE" >&2
            exit 2
            ;;
    esac
    read -r -a TOPOLOGY_ARGUMENTS <<<"$TOPOLOGY"
    POPULATION_ARGUMENTS=(
        islands
        --n_islands "$N_ISLANDS"
        --max_island_size "$MAX_ISLAND_SIZE"
        --islands_to_extinct 1
        --genomes_before_extinction 100
        --genomes_for_next_extinction 200
        --intra_island_crossover_rate 0.5
        --primary_parent best
        --topology "${TOPOLOGY_ARGUMENTS[@]}"
    )
elif [ "$POPULATION" = steady_state_speciation ]; then
    case "$MAX_SPECIES_SIZE" in
        '' | *[!0-9]* | 0)
            echo "error: MAX_SPECIES_SIZE must be a positive integer, but found: $MAX_SPECIES_SIZE" >&2
            exit 2
            ;;
    esac
    if [ "$MAX_SPECIES_SIZE" -gt "$MAX_POPULATION_SIZE" ]; then
        echo "error: MAX_SPECIES_SIZE ($MAX_SPECIES_SIZE) must be <= MAX_POPULATION_SIZE ($MAX_POPULATION_SIZE)" >&2
        exit 2
    fi
    POPULATION_ARGUMENTS=(
        steady_state_speciation
        --max_population_size "$MAX_POPULATION_SIZE"
        --max_species_size "$MAX_SPECIES_SIZE"
        ${POPULATION_CUTOFF_ARGUMENTS[@]+"${POPULATION_CUTOFF_ARGUMENTS[@]}"}
        --species_threshold "$SPECIES_THRESHOLD"
        --circuit_distance "$CIRCUIT_DISTANCE"
        --w_encoder "$W_ENCODER"
        --w_circuit "$W_CIRCUIT"
        --w_decoder "$W_DECODER"
        --inter_species_parent_rate "$INTER_SPECIES_PARENT_RATE"
    )
else
    POPULATION_ARGUMENTS=(steady_state --max_population_size "$MAX_POPULATION_SIZE")
fi

log "received ${RUN_NAME}: dataset=${DATASET} population=${POPULATION} qubits=${INPUT_QUBITS}/${OUTPUT_QUBITS}"
log "archive ${OUT_DIR}"

COMMAND=(
    python3.12 -m mpi4py -m src.examples.classification
    --logging_level INFO
    --dataset "$DATASET"
    --input_qubits "$INPUT_QUBITS"
    --output_qubits "$OUTPUT_QUBITS"
    --number_genomes "$NUMBER_GENOMES"
    --epochs "$EPOCHS"
    --improvement_cutoff "$IMPROVEMENT_CUTOFF"
    --batch_size "$BATCH_SIZE"
    --learning_rate "$LEARNING_RATE"
    --mutation_strategy uniform 1 5
    --initializer "$INITIALIZER"
    ${STARTUP_MUTATION_ARGUMENTS[@]+"${STARTUP_MUTATION_ARGUMENTS[@]}"}
    --parent_strategy uniform 2 5
    --binary_crossover_rate 0.0
    --n_ary_crossover_rate 0.2
    --exponential_crossover_rate 0.1
    -qim "$QIM"
    -qom "$QOM"
    --encoding "$ENCODING"
    --decoding "$DECODING"
    ${CNN_ARGUMENTS[@]+"${CNN_ARGUMENTS[@]}"}
    ${VALIDATION_FRACTION_ARGUMENTS[@]+"${VALIDATION_FRACTION_ARGUMENTS[@]}"}
    ${TRAINING_SAMPLE_ARGUMENTS[@]+"${TRAINING_SAMPLE_ARGUMENTS[@]}"}
    ${VALIDATION_SAMPLE_ARGUMENTS[@]+"${VALIDATION_SAMPLE_ARGUMENTS[@]}"}
    --data_dir "$DATA_DIR"
    --use_only "${USE_ONLY_GATES[@]}"
    --out_dir "$OUT_DIR"
    --shared_file_system
    "${POPULATION_ARGUMENTS[@]}"
)

if [ -n "${DRY_RUN:-}" ]; then
    log "dry-run: printing the search command, not launching"
    printf '%s\n' "${COMMAND[*]}"
    exit 0
fi

export PMIX_MCA_psec="^munge"
export CUDA_VISIBLE_DEVICES=
export HIP_VISIBLE_DEVICES=
export NVIDIA_VISIBLE_DEVICES=

log "loading openmpi /ttqroyz"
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
