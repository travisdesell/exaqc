"""Checks ``scripts/exaqc_moo_job.sh`` and its submit script against the entry points.

The job script builds a command line for :mod:`src.examples.classification_moo`
(datasets) or :mod:`src.examples.reinforcement_learning_moo` (environments);
a flag it gets wrong would only surface as a Slurm job that dies on startup,
hours after submission. These tests build the command with ``DRY_RUN`` and
parse it with the entry point's own parser.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

import pytest

from src.examples import reinforcement_learning_moo
from src.examples.classification_moo import build_parser, parse_objectives

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
JOB_SCRIPT = SCRIPTS / "exaqc_moo_job.sh"
SUBMIT_SCRIPT = SCRIPTS / "submit_exaqc_moo_jobs.sh"

#: Settings the scripts read from the environment; removed from the inherited
#: environment so a test only sees the ones it sets.
_SETTINGS: tuple[str, ...] = (
    "DEVICE_CARD",
    "NOISE_IDLE",
    "NOISE_SCALE",
    "QUBIT_TOPOLOGY",
    "NOISE_DEPOLARIZE",
    "NOISE_CALIBRATION",
    "NOISE_QUBITS",
    "OBJECTIVES",
    "ALGORITHM",
    "MAX_POPULATION_SIZE",
    "NUMBER_GENOMES",
    "EPOCHS",
    "IMPROVEMENT_CUTOFF",
    "BATCH_SIZE",
    "QIM",
    "QOM",
    "ENCODING",
    "DECODING",
    "TRAINING_SAMPLES",
    "VALIDATION_SAMPLES",
    "TEST_FRACTION",
    "VALIDATION_FRACTION",
    "TEST_SAMPLES",
    "LEARNING_RATE",
    "ENCODER_CONFIG",
    "DATA_DIR",
    "INPUT_QUBITS",
    "OUTPUT_QUBITS",
    "N_TASKS",
    "TIME_LIMIT",
    "ACCOUNT",
    "RL_ALGO",
    "EPISODES",
    "EVAL_EPISODES",
    "ROLLOUT_STEPS",
    "PPO_MINIBATCH",
    "PPO_PASSES",
)


def _environment(**settings: str) -> dict[str, str]:
    """The environment to run a script in: dry run, plus the given settings.

    Args:
        **settings: Setting variables to set.

    Returns:
        The environment.
    """

    environment = {k: v for k, v in os.environ.items() if k not in _SETTINGS}
    environment.update(DRY_RUN="1", ARCHIVE_DIR="/archives", LOG_DIR="/logs")
    environment.update(settings)
    return environment


def _job_command(
    dataset: str = "breast_cancer", **settings: str
) -> subprocess.CompletedProcess[str]:
    """Runs the job script in dry-run mode.

    Args:
        dataset: The dataset argument.
        **settings: Setting variables to set.

    Returns:
        The finished process; on success its stdout is the search command.
    """

    # run from the repository root, as the job is, so ENCODER_CONFIG resolves
    return subprocess.run(
        ["bash", str(JOB_SCRIPT), dataset, "8", "1", "run_name"],
        capture_output=True,
        text=True,
        env=_environment(**settings),
        cwd=SCRIPTS.parent,
        check=False,
    )


def _parsed(dataset: str = "breast_cancer", **settings: str) -> Any:
    """Parses the job script's command with the entry point's parser.

    Args:
        dataset: The dataset argument.
        **settings: Setting variables to set.

    Returns:
        The parsed arguments.
    """

    result = _job_command(dataset, **settings)
    assert result.returncode == 0, result.stderr
    words = shlex.split(result.stdout)
    module = words.index("src.examples.classification_moo")
    return build_parser().parse_args(words[module + 1 :])


def test_scripts_are_valid_shell() -> None:
    """Both scripts pass their shells' syntax checks."""

    subprocess.run(["bash", "-n", str(JOB_SCRIPT)], check=True)
    subprocess.run(["sh", "-n", str(SUBMIT_SCRIPT)], check=True)


def test_default_job_is_noise_aware() -> None:
    """By default the run trains under a device card and minimizes loss and p_fail."""

    args = _parsed()

    assert args.dataset == "breast_cancer"
    assert (args.input_qubits, args.output_qubits) == (8, 1)
    assert args.quantum_input_mode == "ry"
    assert args.encoding == "linear"
    assert args.noise_device_card == "transmon_detuned_lindblad_markov"
    assert args.noise_idle
    assert [o.name for o in parse_objectives(args.objectives)] == ["loss", "p_fail"]
    assert args.population_strategy == "nsga2"
    assert args.out_dir == "/archives/run_name"


def test_noiseless_baseline_and_settings_reach_the_command() -> None:
    """DEVICE_CARD=none drops the noise, and the other settings are passed on."""

    baseline = _parsed(DEVICE_CARD="none")
    assert baseline.noise_device_card is None
    assert baseline.objectives == ["loss:1", "n_enabled_gates:1"]

    args = _parsed(
        ALGORITHM="nsga3",
        OBJECTIVES="loss:1 p_fail:1 total_time_ns:1",
        NOISE_IDLE="0",
        EPOCHS="5",
        TRAINING_SAMPLES="100",
        MAX_POPULATION_SIZE="12",
    )
    assert args.population_strategy == "nsga3"
    assert args.objectives == ["loss:1", "p_fail:1", "total_time_ns:1"]
    assert not args.noise_idle
    assert args.epochs == 5
    assert args.training_samples == 100
    assert args.max_population_size == 12
    assert args.test_fraction == 0.0  # no test set unless TEST_FRACTION asks

    assert (args.noise_scale, args.noise_depolarize) == (1.0, False)
    scaled = _parsed(NOISE_SCALE="0.5", NOISE_DEPOLARIZE="1")
    assert (scaled.noise_scale, scaled.noise_depolarize) == (0.5, True)

    assert args.qubit_topology == "fully_connected"
    assert _parsed(QUBIT_TOPOLOGY="0-1,1-2").qubit_topology == "0-1,1-2"

    split = _parsed(TEST_FRACTION="0.1")
    assert (split.test_fraction, split.validation_fraction) == (0.1, 0.1)
    assert split.test_samples is None  # the image test set is never asked for here
    assert split.learning_rate == build_parser().get_default("learning_rate")


@pytest.mark.parametrize("dataset", ["mnist", "fashion_mnist", "cifar10"])
def test_image_jobs_get_a_cnn_sample_caps_and_the_official_test_set(
    dataset: str,
) -> None:
    """Image datasets get the CNN encoder, image defaults and no downloads.

    Args:
        dataset: The image dataset.
    """

    args = _parsed(dataset)
    assert args.dataset == dataset
    assert args.encoding == "cnn"
    assert args.encoder_config == "configs/mnist_cnn_1.json"
    # whole splits: no caps, and 0 asks for the entire official test split
    assert (args.training_samples, args.validation_samples, args.test_samples) == (
        None,
        None,
        0,
    )
    assert (args.batch_size, args.epochs, args.number_genomes) == (32, 20, 500)
    assert args.learning_rate == 0.001
    assert args.test_fraction == 0.0
    assert not args.download_dataset and args.data_dir == "data"

    changed = _parsed(
        dataset,
        TRAINING_SAMPLES="2000",
        VALIDATION_SAMPLES="500",
        TEST_SAMPLES="",
        LEARNING_RATE="0.0005",
        DATA_DIR="/datasets",
    )
    assert changed.training_samples == 2000
    assert changed.validation_samples == 500
    assert changed.test_samples is None
    assert changed.learning_rate == 0.0005
    assert changed.data_dir == "/datasets"


def _parsed_rl(
    environment: str, input_qubits: str, output_qubits: str, **settings: str
) -> Any:
    """Parses the job script's command for an environment with the RL entry point's parser.

    Args:
        environment: The environment argument.
        input_qubits: The input-qubits argument.
        output_qubits: The output-qubits argument.
        **settings: Setting variables to set.

    Returns:
        The parsed arguments.
    """

    result = subprocess.run(
        ["bash", str(JOB_SCRIPT), environment, input_qubits, output_qubits, "rl_run"],
        capture_output=True,
        text=True,
        env=_environment(**settings),
        cwd=SCRIPTS.parent,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    words = shlex.split(result.stdout)
    module = words.index("src.examples.reinforcement_learning_moo")
    return reinforcement_learning_moo.build_parser().parse_args(words[module + 1 :])


def test_environment_jobs_run_the_rl_search_with_the_ppsn_settings() -> None:
    """An environment runs the multi-objective RL search with its PPSN RL settings."""

    args = _parsed_rl(
        "cartpole",
        "4",
        "2",
        DEVICE_CARD="calibration_full",
        NOISE_CALIBRATION="ibm_fez:2026-12-13",
        NOISE_QUBITS="142,143,144,145",
        QUBIT_TOPOLOGY="chip",
        # dataset-only settings the driver exports for every run are ignored
        TEST_FRACTION="0.1",
        EPOCHS="5",
    )
    assert args.env == "cartpole"
    assert (args.algo, args.episodes, args.number_genomes) == ("reinforce", 100, 1000)
    assert (args.input_qubits, args.output_qubits) == (4, 2)
    assert (args.quantum_input_mode, args.encoding, args.decoding) == (
        "amplitude",
        "identity",
        "clipped",
    )
    assert args.binary_crossover_rate == 0.1
    assert args.noise_device_card == "calibration_full"
    assert args.noise_qubits == "142,143,144,145"
    assert args.qubit_topology == "chip"
    assert args.objectives == ["loss:1", "p_fail:1"]
    assert args.population_strategy == "nsga2"
    assert args.out_dir == "/archives/rl_run"
    defaults = reinforcement_learning_moo.build_parser()
    assert args.improvement_cutoff == defaults.get_default("improvement_cutoff")

    frozen = _parsed_rl("frozenlake", "4", "4", RL_ALGO="ppo", EVAL_EPISODES="50")
    assert (frozen.map_name, frozen.is_slippery) == ("4x4", True)
    assert (frozen.algo, frozen.episodes, frozen.eval_episodes) == ("ppo", 1000, 50)

    walker = _parsed_rl("walker2d", "6", "6", LEARNING_RATE="0.001", EPISODES="10")
    assert (walker.healthy_reward, walker.rollout_steps) == (0.1, 2048)
    assert walker.learning_rate == 0.001  # LEARNING_RATE wins over the env's own
    assert walker.episodes == 10

    # PPO batching is passed only when set, and a set rollout wins over the env's
    assert (args.rollout_steps, args.ppo_minibatch, args.ppo_passes) == (
        defaults.get_default("rollout_steps"),
        defaults.get_default("ppo_minibatch"),
        defaults.get_default("ppo_passes"),
    )
    ppo = _parsed_rl(
        "walker2d",
        "6",
        "6",
        RL_ALGO="ppo",
        ROLLOUT_STEPS="4096",
        PPO_MINIBATCH="64",
        PPO_PASSES="10",
    )
    assert (ppo.algo, ppo.rollout_steps, ppo.ppo_minibatch, ppo.ppo_passes) == (
        "ppo",
        4096,
        64,
        10,
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"ALGORITHM": "nsga4"},
        {"NOISE_IDLE": "yes"},
        {"NOISE_SCALE": "-2"},
        {"QUBIT_TOPOLOGY": "line; ls"},
        {"QUBIT_TOPOLOGY": "chip"},
        {"NOISE_DEPOLARIZE": "yes"},
        {"EPOCHS": "-1"},
        {"OBJECTIVES": "loss;rm"},
        {"LEARNING_RATE": "fast"},
        {"DATASET": "mnist", "TEST_FRACTION": "0.1"},
        {"DATASET": "mnist", "TEST_SAMPLES": "-5"},
        {"DATASET": "mnist", "ENCODER_CONFIG": "configs/missing.json"},
        {"DATASET": "cartpole", "EPISODES": "many"},
        {"DATASET": "cartpole", "EVAL_EPISODES": "-1"},
        {"DATASET": "cartpole", "RL_ALGO": "ppo; ls"},
        {"DATASET": "cartpole", "PPO_MINIBATCH": "big"},
    ],
)
def test_bad_settings_are_rejected(settings: dict[str, str]) -> None:
    """Malformed settings stop the job script with a message.

    Args:
        settings: The bad setting, plus ``DATASET`` to run it on (the job's
            dataset argument, not an environment variable).
    """

    settings = dict(settings)
    dataset = settings.pop("DATASET", "breast_cancer")
    result = _job_command(dataset, **settings)
    assert result.returncode != 0
    assert "error:" in result.stderr


def test_submit_names_jobs_and_archives_by_card_and_algorithm() -> None:
    """Each run gets one name for its job, logs and archive, with PPSN qubits."""

    result = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "2", "card", "wine"],
        capture_output=True,
        text=True,
        env=_environment(DEVICE_CARD="transmon_detuned_mixed"),
        check=True,
    )
    lines = result.stdout.splitlines()

    assert len(lines) == 2
    words = shlex.split(lines[0])
    name = "exaqc_moo_card_wine_transmon_detuned_mixed_nsga2_1"
    assert words[words.index("-J") + 1] == name
    assert words[-4:] == ["wine", "4", "2", name]

    chip = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "ibm", "iris"],
        capture_output=True,
        text=True,
        env=_environment(
            DEVICE_CARD="calibration",
            NOISE_CALIBRATION="ibm_fez:2026-11-06",
            NOISE_QUBITS="0,1,2,3",
        ),
        check=True,
    )
    assert "exaqc_moo_ibm_iris_calibration_ibm_fez_2026-11-06_nsga2_1" in chip.stdout

    full = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "ibm", "iris"],
        capture_output=True,
        text=True,
        env=_environment(
            DEVICE_CARD="calibration_full",
            NOISE_CALIBRATION="ibm_fez:2026-11-06",
            NOISE_QUBITS="0,1,2,3",
        ),
        check=True,
    )
    assert (
        "exaqc_moo_ibm_iris_calibration_full_ibm_fez_2026-11-06_nsga2_1" in full.stdout
    )

    swept = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "sweep", "iris"],
        capture_output=True,
        text=True,
        env=_environment(
            DEVICE_CARD="calibration",
            NOISE_CALIBRATION="ibm_fez:2026-11-06",
            NOISE_QUBITS="0,1,2,3",
            NOISE_SCALE="0.5",
            NOISE_DEPOLARIZE="1",
            QUBIT_TOPOLOGY="chip",
        ),
        check=True,
    )
    assert (
        "exaqc_moo_sweep_iris_calibration_ibm_fez_2026-11-06_x0p5_depol_topo_chip_nsga2_1"
        in swept.stdout
    )

    no_chip = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "ibm", "iris"],
        capture_output=True,
        text=True,
        env=_environment(DEVICE_CARD="calibration"),
        check=False,
    )
    assert no_chip.returncode != 0

    bad = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "card", "cifar100"],
        capture_output=True,
        text=True,
        env=_environment(),
        check=False,
    )
    assert bad.returncode != 0

    image = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "img", "fashion_mnist"],
        capture_output=True,
        text=True,
        env=_environment(),
        check=True,
    )
    name = "exaqc_moo_img_fashion_mnist_transmon_detuned_lindblad_markov_nsga2_1"
    assert shlex.split(image.stdout)[-4:] == ["fashion_mnist", "4", "4", name]

    for environment, qubits in [
        ("cartpole", ["4", "2"]),
        ("frozenlake", ["4", "4"]),
        ("mountaincar_continuous", ["2", "2"]),
        ("walker2d", ["6", "6"]),
    ]:
        rl = subprocess.run(
            ["sh", str(SUBMIT_SCRIPT), "1", "1", "rl", environment],
            capture_output=True,
            text=True,
            env=_environment(DEVICE_CARD="none"),
            check=True,
        )
        name = f"exaqc_moo_rl_{environment}_none_nsga2_1"
        assert shlex.split(rl.stdout)[-4:] == [environment, *qubits, name]
