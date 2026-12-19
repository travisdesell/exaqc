#!/bin/bash -l
#
# Runs one EXAQC 10-class image search with a given quantum input encoding, for
# the encoding significance tests (Amplitude / RX / RY / U3, RIT Tigris).
#
#   sbatch exaqc_encoding_sig_job.sh <dataset> <input_mode> <run>
#
#   <dataset>     mnist | fashion_mnist | cifar10
#   <input_mode>  ry | rx | u3 | amplitude
#   <run>         run number; also the --seed
#
# Why this is dimension matched: classification.py sizes the encoder output as
# d_q = input_qubits for every mode except u3 (3 * input_qubits). Amplitude
# embedding normalises those d_q values and pads them with zeros to 2^n
# amplitudes. So at the same QUBITS, ry and amplitude get the same encoder, the
# same d_q and the same register; only the embedding differs.
#
# Defaults follow the Table 1 runs (read from their saved genomes): CNN encoder
# with no conv blocks and one 128-unit layer for MNIST/Fashion-MNIST (6 qubits,
# batch 32, 800 genomes), 3-conv-block CNN for CIFAR-10 (8 qubits, batch 64,
# 1,000 genomes), 20 epochs, lr 1e-3, probability readout, steady state.
# Settings (environment variables):
#   SETTING          same_qubits | same_dim                     [same_qubits]
#                    same_qubits: every mode gets QUBITS input qubits.
#                    same_dim: d_q ~ 8 -- ry/rx 8 qubits, amplitude 3 (2^3 = 8
#                    amplitudes), u3 3 (9 inputs); OUTPUT_QUBITS 3 for all.
#                    same_dim amplitude needs the 2^n-encoder-output patch
#                    (branch devroop/iclr_scripts, f724cea).
#   TEST_SAMPLES     stratified test-split samples scored per genome (0 = whole
#                    test split; "none" = no test set). Needs --test_samples
#                    (commit c13db7f, devroop/moo-noise).  [0]
#   QUBITS           input qubits                    [6; 8 for cifar10]
#   OUTPUT_QUBITS    measured qubits (decoder gets 2^n probs)  [QUBITS]
#   EXTRA_ARGS       extra classification flags, e.g. --amplitude_full  []
#   TAG              extra out-dir/job-name tag, e.g. dm  []
#   ENCODING         cnn | linear (linear = one Linear(784->d_q) layer; ENCODER_CONFIG ignored)  [cnn]
#   ENCODER_CONFIG   encoder config                  [configs/mnist_fc_table1.json; configs/cifar10_cnn.json]
#   BATCH_SIZE       [32; 64 for cifar10]   EPOCHS [20]   POP_SIZE [30]
#   NUMBER_GENOMES   [800; 1000 for cifar10]
#   MUTATIONS        min and max mutations per child [1 5]
#   PARENTS          min and max n-ary parents       [2 5]
#   REPO, VENV, PYTHON, DATA_DIR, OUT_ROOT, OPENMPI  cluster paths (defaults below)
#   DRY_RUN          1 = print the command instead of running it
#
#SBATCH -J exaqc_encoding
#SBATCH -t 5-00:00:00
#SBATCH -A examm-rnn -p tigris
#SBATCH -o /home/dk7405/logs/exaqc/output_%j.o
#SBATCH -e /home/dk7405/logs/exaqc/error_%j.e
#SBATCH --nodes=1
#SBATCH --ntasks=144
#SBATCH --ntasks-per-node=144
#SBATCH --cpus-per-task=1
#SBATCH --mem=256GB

set -eu

if [ $# -ne 3 ]; then
    echo "usage: $0 <dataset> <input_mode> <run>" >&2
    exit 2
fi
DATASET=$1
INPUT_MODE=$2
RUN=$3

case "$INPUT_MODE" in
    ry|rx|rz|u3|amplitude) ;;
    *) echo "error: unknown input mode: $INPUT_MODE" >&2; exit 2 ;;
esac

case "$DATASET" in
    mnist|fashion_mnist)
        DEFAULT_QUBITS=6; DEFAULT_BATCH=32; DEFAULT_GENOMES=800
        DEFAULT_ENCODER=configs/mnist_fc.json ;;
    cifar10)
        DEFAULT_QUBITS=8; DEFAULT_BATCH=64; DEFAULT_GENOMES=2000
        DEFAULT_ENCODER=configs/cifar10_cnn_3.json ;;
    *) echo "error: unknown image dataset: $DATASET" >&2; exit 2 ;;
esac

SETTING=${SETTING:-same_qubits}
case "$SETTING" in
    same_qubits)
        QUBITS=${QUBITS:-$DEFAULT_QUBITS}
        OUTPUT_QUBITS=${OUTPUT_QUBITS:-$QUBITS} ;;
    same_dim)
        case "$INPUT_MODE" in
            amplitude|u3) QUBITS=${QUBITS:-3} ;;
            *)            QUBITS=${QUBITS:-8} ;;
        esac
        OUTPUT_QUBITS=${OUTPUT_QUBITS:-3} ;;
    *) echo "error: unknown SETTING: $SETTING (same_qubits | same_dim)" >&2; exit 2 ;;
esac
TEST_SAMPLES=${TEST_SAMPLES:-0}
TEST_ARGS=()
[ "$TEST_SAMPLES" = none ] || TEST_ARGS=(--test_samples "$TEST_SAMPLES")
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"
TAG=${TAG:+${TAG}_}
BATCH_SIZE=${BATCH_SIZE:-$DEFAULT_BATCH}
NUMBER_GENOMES=${NUMBER_GENOMES:-$DEFAULT_GENOMES}
ENCODER_CONFIG=${ENCODER_CONFIG:-$DEFAULT_ENCODER}
EPOCHS=${EPOCHS:-20}
ENCODING=${ENCODING:-cnn}
POP_SIZE=${POP_SIZE:-30}
read -r -a MUTATIONS <<< "${MUTATIONS:-1 5}"
read -r -a PARENTS <<< "${PARENTS:-2 5}"

REPO=${REPO:-/home/dk7405/Quantum/exaqc}
VENV=${VENV:-.exaqc}
PYTHON=${PYTHON:-python3.12}
DATA_DIR=${DATA_DIR:-/home/dk7405/datasets}
OUT_ROOT=${OUT_ROOT:-/home/dk7405/genome_archives/encoding_sig_runs}
OPENMPI=${OPENMPI:-/ttqroyz}

OUT_DIR="$OUT_ROOT/${TAG}${SETTING}/${DATASET}/${INPUT_MODE}/q${QUBITS}o${OUTPUT_QUBITS}_pop${POP_SIZE}_seed${RUN}"

COMMAND=(
    "$PYTHON" -m mpi4py -m src.examples.classification
    --logging_level INFO
    --dataset "$DATASET"
    --data_dir "$DATA_DIR"
    --target pennylane
    --encoding "$ENCODING"
    --encoder_config "$ENCODER_CONFIG"
    --decoding linear
    --input_qubits "$QUBITS"
    --output_qubits "$OUTPUT_QUBITS"
    --quantum_input_mode "$INPUT_MODE"
    --quantum_output_mode probs
    --batch_size "$BATCH_SIZE"
    --validation_batch_size "$BATCH_SIZE"
    --epochs "$EPOCHS"
    --learning_rate 0.001
    --number_genomes "$NUMBER_GENOMES"
    --mutation_strategy uniform "${MUTATIONS[@]}"
    --parent_strategy uniform "${PARENTS[@]}"
    --seed "$RUN"
    --out_dir "$OUT_DIR"
    "${TEST_ARGS[@]}"
    "${EXTRA[@]}"
    --shared_file_system
    steady_state --max_population_size "$POP_SIZE"
)

if [ -n "${DRY_RUN:-}" ]; then
    printf '%s\n' "${COMMAND[*]}"
    exit 0
fi

set +u
export PMIX_MCA_psec="^munge"
spack load openmpi "$OPENMPI"
cd "$REPO"
source "$VENV/bin/activate"
set -u

mkdir -p "$(dirname "$OUT_DIR")"
srun "${COMMAND[@]}"
