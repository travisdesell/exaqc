#!/bin/bash
#
# Submits the noise-aware paper's experiments on the reinforcement-learning
# environments, through src.examples.reinforcement_learning_moo, on IBM Fez's
# 2026-12-13 calibration with the 2026 PPSN RL settings (REINFORCE, amplitude
# input, identity encoder, clipped decoder, 1000 genomes, 100 episodes).
#
# Noisy RL is costly (every environment step is a noisy circuit run), so by
# default this runs cartpole only, with the core comparison, the noise-model
# ladder and the noise-strength sweep: 13 jobs per environment per run index.
# Widen it with RL_ENVS and EXPERIMENTS once the timing is known. Run from the
# EXAQC repo root on the cluster login node, with run_noise_experiments.sh in
# the same folder as this script:
#
#   DRY_RUN=1 bash rc-scripts/noise-moo/run_rl_benchmarks.sh 1 1      # print, don't submit
#   bash rc-scripts/noise-moo/run_rl_benchmarks.sh 1 3
#   RL_ENVS="cartpole frozenlake" EXPERIMENTS="core" bash rc-scripts/noise-moo/run_rl_benchmarks.sh 1 3
#
# Settings (environment variables):
#   RL_ENVS       cartpole, frozenlake (4-qubit chains), walker2d (6) and
#                 mountaincar_continuous (2 qubits, the first two of the 4-qubit
#                 chains); default "cartpole"
#   EXPERIMENTS   any of core sweep objectives ladder components placement
#                 (default "core ladder sweep")
#   SCALES        the sweep points (default "0.5 2 5 10")
#   RL_ALGO, EPISODES, EVAL_EPISODES, NUMBER_GENOMES, TIME_LIMIT, ...
#                 passed through to the job script
#
# Needs the repo's reinforcement_learning_moo entry point (and the job script
# that accepts environments) and the calibration file
# data/calibration/ibm_fez/ibm_fez_2026-12-13.json.

set -euo pipefail

MIN_RUN=${1:-1}
MAX_RUN=${2:-3}
HERE=$(dirname "$0")

export CALIBRATION=ibm_fez:2026-12-13
# good and poor (90th percentile) chains on the 2026-12-13 calibration
export GOOD4=142,143,144,145
export BAD4=52,53,54,55
export GOOD6=142,143,144,145,146,147
export BAD6=86,87,88,89,90,91
RL_ENVS=${RL_ENVS:-cartpole}
export DATASETS=$RL_ENVS SWEEP_DATASETS=$RL_ENVS
EXPERIMENTS=${EXPERIMENTS:-core ladder sweep}

[ -f data/calibration/ibm_fez/ibm_fez_2026-12-13.json ] || [ -n "${DRY_RUN:-}" ] || {
    echo "error: data/calibration/ibm_fez/ibm_fez_2026-12-13.json is missing; copy it here first" >&2
    exit 2
}
[ -f src/examples/reinforcement_learning_moo.py ] || {
    echo "error: src/examples/reinforcement_learning_moo.py is missing; pull the branch with the RL multi-objective search first" >&2
    exit 2
}
for env in $RL_ENVS; do
    case "$env" in
        cartpole | frozenlake | walker2d | mountaincar_continuous) ;;
        *) echo "error: not a supported environment: $env" >&2; exit 2 ;;
    esac
done
for experiment in $EXPERIMENTS; do
    case "$experiment" in
        core | sweep | objectives | ladder | components | placement) ;;
        *)
            echo "error: $experiment is not an RL ablation; use core sweep objectives ladder components placement" >&2
            exit 2
            ;;
    esac
done

for experiment in $EXPERIMENTS; do
    bash "$HERE/run_noise_experiments.sh" "$experiment" "$MIN_RUN" "$MAX_RUN"
done
