"""Checks the steady-state RL Slurm scripts against the RL entry point.

``scripts/exaqc_steady_state_rl_job.sh`` builds a command line for
:mod:`src.examples.reinforcement_learning`. These tests keep that command
parseable and keep the population capacity in the archive name the submitter
builds.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import shlex
import subprocess
import sys

from pathlib import Path

import pytest

from src.circuits.gate_specifications import GateSpecifications
from src.examples.reinforcement_learning import build_parser
from src.objectives.reinforcement_learning_objective import (
    ENV_CHOICES,
    ENV_IDS,
    environment_knob_kwargs,
    supported_env_knobs,
)

JOB_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "exaqc_steady_state_rl_job.sh"
)
SUBMIT_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "submit_exaqc_steady_state_rl_jobs.sh"
)

_SAMPLE_ENVIRONMENTS: tuple[str, ...] = (
    "walker2d",
    "hopper",
    "halfcheetah",
    "cartpole",
)

_SETTING_VARIABLES: tuple[str, ...] = (
    "HEALTHY_REWARD",
    "EPISODES",
    "IMPROVEMENT_CUTOFF",
    "LOG_EVERY",
    "NUMBER_GENOMES",
    "EVAL_SEED",
    "USE_ONLY",
    "INITIALIZER",
    "STARTUP_MUTATION_STRATEGY",
    "MAX_POPULATION_SIZE",
    "TIME_LIMIT",
    "SLURM_ACCOUNT",
    "SLURM_PARTITION",
    "ARCHIVE_DIR",
    "LOG_DIR",
)

_DEFAULT_USE_ONLY: list[str] = (
    "rx ry rz p u crx cry crz cp rxx ryy rzz cx cy cz".split()
)


def _script_environment(**settings: str) -> dict[str, str]:
    """Builds a dry-run environment holding only the given script settings.

    Args:
        **settings: Setting variables to set, e.g. ``MAX_POPULATION_SIZE="100"``.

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


def _job_command(
    environment: str,
    healthy_reward: str | None = None,
    settings: dict[str, str] | None = None,
) -> list[str]:
    """Runs the job script in dry-run mode and returns its search arguments.

    Args:
        environment: The ``--env`` value to build the command for.
        healthy_reward: Value for ``HEALTHY_REWARD``, or None to leave it unset.
        settings: Further setting variables, or None.

    Returns:
        Arguments after the module name.

    Raises:
        AssertionError: If the script exits non-zero.
    """

    result = subprocess.run(
        [
            "bash",
            str(JOB_SCRIPT),
            environment,
            "4" if environment == "cartpole" else "6",
            "3" if environment in {"cartpole", "hopper"} else "4",
            f"exaqc_control_steady_state_p100_{environment}_1",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(
            **({} if healthy_reward is None else {"HEALTHY_REWARD": healthy_reward}),
            **(settings or {}),
        ),
    )
    assert result.returncode == 0, result.stderr

    argv = shlex.split(result.stdout)
    return argv[argv.index("src.examples.reinforcement_learning") + 1 :]


def test_healthy_reward_environment_list_matches_the_entry_point() -> None:
    """The script's environment list matches what Gymnasium actually accepts."""

    text = JOB_SCRIPT.read_text()
    match = re.search(r'^HEALTHY_REWARD_ENVIRONMENTS="([^"]*)"', text, re.M)
    assert match, "the job script no longer defines HEALTHY_REWARD_ENVIRONMENTS"

    listed = set(match.group(1).split())
    accepted = {
        name
        for name in ENV_CHOICES
        if "healthy_reward" in supported_env_knobs(ENV_IDS[name])
    }

    assert listed == accepted


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the job script needs a POSIX shell"
)
@pytest.mark.parametrize("environment", _SAMPLE_ENVIRONMENTS)
def test_job_command_parses(environment: str) -> None:
    """The command the job builds parses as a steady-state search.

    Args:
        environment: The ``--env`` the command is built for.
    """

    argv = _job_command(environment)
    assert "" not in argv
    assert "steady_state" in argv

    with contextlib.redirect_stderr(io.StringIO()):
        args = build_parser().parse_args(argv)

    assert args.env == environment
    assert args.population_strategy == "steady_state"
    assert args.max_population_size == 100
    assert args.learning_rate == 0.0005
    assert args.entropy_coef == 0.015
    assert args.episodes == 20
    assert args.improvement_cutoff == 5
    assert args.log_every == 1
    assert args.eval_episodes == 30
    assert args.eval_seed == 1000
    assert args.train_vs_validation_bias == 0.0
    assert args.number_genomes == 10000
    assert args.quantum_input_mode == "u3"
    assert args.quantum_output_mode == "probs"
    assert args.mutation_strategy == ["uniform", "1", "5"]
    assert args.parent_strategy == ["uniform", "2", "5"]
    assert args.binary_crossover_rate == 0.0
    assert args.n_ary_crossover_rate == pytest.approx(0.2)
    assert args.exponential_crossover_rate == pytest.approx(0.1)
    assert args.ppo_minibatch == 128
    if environment == "cartpole":
        assert args.input_qubits == 4
        assert args.output_qubits == 3
    elif environment == "hopper":
        assert args.input_qubits == 6
        assert args.output_qubits == 3
    assert environment_knob_kwargs(args, environment) == {}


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


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the job script needs a POSIX shell"
)
def test_default_gate_set_names_only_real_gates() -> None:
    """Every default gate is one the backend has."""

    arguments = _job_command("walker2d")
    with contextlib.redirect_stderr(io.StringIO()):
        parsed = build_parser().parse_args(arguments)
    specifications = GateSpecifications.from_args(parsed)

    assert sorted(specifications.specifications) == sorted(_DEFAULT_USE_ONLY)


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the submit script needs a POSIX shell"
)
def test_submit_names_encode_population_size() -> None:
    """Each submitted job name carries the ungrouped population capacity.

    ``--restart`` defaults to ``auto``, so two capacities must not share an
    archive directory.
    """

    submitted = subprocess.run(
        [
            "sh",
            str(SUBMIT_SCRIPT),
            "1",
            "2",
            "control",
            "cartpole",
            "4",
            "3",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(MAX_POPULATION_SIZE="100"),
    )
    assert submitted.returncode == 0, submitted.stderr

    lines = submitted.stdout.strip().splitlines()
    assert len(lines) == 2
    assert "steady_state_p100" in lines[0]
    assert "cartpole_1" in lines[0]
    assert "cartpole_2" in lines[1]


@pytest.mark.skipif(
    sys.platform.startswith("win"), reason="the job script needs a POSIX shell"
)
def test_healthy_reward_is_rejected_for_halfcheetah() -> None:
    """HalfCheetah has no alive bonus, so HEALTHY_REWARD is an error."""

    result = subprocess.run(
        [
            "bash",
            str(JOB_SCRIPT),
            "halfcheetah",
            "6",
            "4",
            "exaqc_control_steady_state_p100_halfcheetah_1",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(HEALTHY_REWARD="0.2"),
    )
    assert result.returncode != 0
    assert "no healthy" in result.stderr
