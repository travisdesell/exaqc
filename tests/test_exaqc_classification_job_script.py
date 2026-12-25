"""Checks the classification Slurm scripts against the classification entry point.

``scripts/exaqc_classification_job.sh`` builds a command line for
:mod:`src.examples.classification`. These tests keep that command parseable for
each study dataset and population strategy, and keep the distance weights in
the archive name the submitter builds.
"""

from __future__ import annotations

import contextlib
import io
import os
import shlex
import subprocess
import sys

from pathlib import Path

import pytest

from src.examples.classification import build_parser

JOB_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "exaqc_classification_job.sh"
)
SUBMIT_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "submit_exaqc_classification_jobs.sh"
)

_DATASETS: tuple[str, ...] = ("breast_cancer", "mnist", "cifar10")
_POPULATIONS: tuple[str, ...] = (
    "steady_state_speciation",
    "islands",
    "steady_state",
)

_SETTING_VARIABLES: tuple[str, ...] = (
    "POPULATION",
    "MAX_POPULATION_SIZE",
    "MAX_SPECIES_SIZE",
    "POPULATION_CUTOFF",
    "SPECIES_THRESHOLD",
    "CIRCUIT_DISTANCE",
    "W_ENCODER",
    "W_CIRCUIT",
    "W_DECODER",
    "INTER_SPECIES_PARENT_RATE",
    "N_ISLANDS",
    "MAX_ISLAND_SIZE",
    "TOPOLOGY",
    "NUMBER_GENOMES",
    "EPOCHS",
    "BATCH_SIZE",
    "LEARNING_RATE",
    "IMPROVEMENT_CUTOFF",
    "INPUT_QUBITS",
    "OUTPUT_QUBITS",
    "VALIDATION_FRACTION",
    "TRAINING_SAMPLES",
    "VALIDATION_SAMPLES",
    "INITIALIZER",
    "STARTUP_MUTATION_STRATEGY",
    "USE_ONLY",
    "TIME_LIMIT",
    "SLURM_ACCOUNT",
    "SLURM_PARTITION",
    "ARCHIVE_DIR",
    "LOG_DIR",
)


def _script_environment(**settings: str) -> dict[str, str]:
    """Builds a dry-run environment holding only the given script settings.

    Args:
        **settings: Setting variables to set, e.g. ``POPULATION="islands"``.

    Returns:
        The current environment without inherited setting variables, plus
        ``DRY_RUN`` and ``settings``.
    """

    inherited = {
        name: value
        for name, value in os.environ.items()
        if name not in _SETTING_VARIABLES
    }
    return {**inherited, "DRY_RUN": "1", **settings}


def _job_command(dataset: str, population: str, **settings: str) -> list[str]:
    """Runs the job script in dry-run mode and returns its search arguments.

    Args:
        dataset: The ``--dataset`` value to build the command for.
        population: The population strategy to launch.
        **settings: Further setting variables.

    Returns:
        Arguments after the module name.

    Raises:
        AssertionError: If the script exits non-zero.
    """

    result = subprocess.run(
        ["bash", str(JOB_SCRIPT), dataset, f"exaqc_test_{dataset}_1"],
        capture_output=True,
        text=True,
        env=_script_environment(POPULATION=population, **settings),
    )
    assert result.returncode == 0, result.stderr

    argv = shlex.split(result.stdout)
    return argv[argv.index("src.examples.classification") + 1 :]


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the job script needs a POSIX shell"
)
@pytest.mark.parametrize("dataset", _DATASETS)
@pytest.mark.parametrize("population", _POPULATIONS)
def test_job_command_parses(dataset: str, population: str) -> None:
    """The command the job builds parses as a classification search.

    Args:
        dataset: The ``--dataset`` the command is built for.
        population: The population strategy the command is built for.
    """

    argv = _job_command(dataset, population)
    assert "" not in argv
    assert population in argv

    with contextlib.redirect_stderr(io.StringIO()):
        args = build_parser().parse_args(argv)

    assert args.dataset == dataset
    assert args.population_strategy == population
    assert args.quantum_input_mode == "ry"
    assert args.quantum_output_mode == "probs"
    if dataset == "breast_cancer":
        assert args.input_qubits == 8
        assert args.output_qubits == 1
        assert args.encoding == "linear"
        assert args.decoding == "clipped"
        assert args.epochs == 30
        assert args.batch_size == 3
        assert args.learning_rate == pytest.approx(0.005)
    elif dataset == "mnist":
        assert args.input_qubits == 8
        assert args.output_qubits == 8
        assert args.encoding == "linear"
        assert args.decoding == "linear"
        assert args.validation_fraction == pytest.approx(1 / 6)
    else:
        assert args.encoding == "cnn"
        assert args.decoding == "linear"
        assert args.encoder_config == "configs/mnist_cnn_2.json"
        assert args.cnn_channels == [16, 32]
        assert args.cnn_pooled_size == 4
        assert args.cnn_dropout == pytest.approx(0.3)
        assert args.validation_fraction == pytest.approx(0.2)

    if population == "steady_state_speciation":
        assert args.max_population_size == 100
        assert args.max_species_size == 10
        assert args.w_encoder == pytest.approx(1 / 3)
        assert args.w_circuit == pytest.approx(1 / 3)
        assert args.w_decoder == pytest.approx(1 / 3)
    elif population == "islands":
        assert args.n_islands == 20
        assert args.max_island_size == 5
    else:
        assert args.max_population_size == 100


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the job script needs a POSIX shell"
)
def test_coefficients_reach_the_command() -> None:
    """A speciation cell's circuit weights are the flags the job runs."""

    argv = _job_command(
        "mnist",
        "steady_state_speciation",
        W_ENCODER="0",
        W_CIRCUIT="0",
        W_DECODER="1",
        CIRCUIT_DISTANCE="weights",
    )
    with contextlib.redirect_stderr(io.StringIO()):
        parsed = build_parser().parse_args(argv)

    assert parsed.w_encoder == 0.0
    assert parsed.w_circuit == 0.0
    assert parsed.w_decoder == 1.0
    assert parsed.circuit_distance == "weights"


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the submit script needs a POSIX shell"
)
def test_submit_names_encode_coefficients() -> None:
    """Each submitted job name carries population, threshold, and the weights."""

    submitted = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "2", "cal", "mnist"],
        capture_output=True,
        text=True,
        env=_script_environment(W_ENCODER="0", W_CIRCUIT="0", W_DECODER="1"),
    )
    assert submitted.returncode == 0, submitted.stderr

    lines = submitted.stdout.strip().splitlines()
    assert len(lines) == 2
    assert "we0_wc0_wd1" in lines[0]
    assert "mnist_1" in lines[0]
    assert "mnist_2" in lines[1]


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the job script needs a POSIX shell"
)
def test_scripts_are_valid_shell() -> None:
    """Both scripts parse as shell."""

    for script, shell in (
        (JOB_SCRIPT, "bash"),
        (SUBMIT_SCRIPT, "sh"),
    ):
        result = subprocess.run(
            [shell, "-n", str(script)], capture_output=True, text=True
        )
        assert result.returncode == 0, result.stderr
