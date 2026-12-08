"""Checks the speciation Slurm scripts against the RL entry point.

``scripts/exaqc_speciation_rl_job.sh`` builds a command line for
:mod:`src.examples.reinforcement_learning`. These tests keep that command
parseable and keep ``c_q`` / ``c_c`` in the archive name the submitter builds.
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
from typing import Any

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
    Path(__file__).resolve().parents[1] / "scripts" / "exaqc_speciation_rl_job.sh"
)
SUBMIT_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "submit_exaqc_speciation_rl_jobs.sh"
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
    "MAX_POPULATION_SIZE",
    "MAX_SPECIES_SIZE",
    "SPECIES_THRESHOLD",
    "C_S",
    "C_Q",
    "C_C",
    "INTER_SPECIES_PARENT_RATE",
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
        **settings: Setting variables to set, e.g. ``C_Q="0"``.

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
    c_q: str = "0",
    c_c: str = "0",
) -> list[str]:
    """Runs the job script in dry-run mode and returns its search arguments.

    Args:
        environment: The ``--env`` value to build the command for.
        healthy_reward: Value for ``HEALTHY_REWARD``, or None to leave it unset.
        settings: Further setting variables, or None.
        c_q: Quantum-distance coefficient passed as a job argument.
        c_c: Classical-distance coefficient passed as a job argument.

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
            "6",
            "6",
            f"exaqc_all_speciation_p500_ss30_t3.0_cs1_cq{c_q}_cc{c_c}_{environment}_1",
            "500",
            "3.0",
            "1",
            c_q,
            c_c,
            "0.1",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(
            MAX_SPECIES_SIZE="30",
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


@pytest.mark.parametrize("environment", _SAMPLE_ENVIRONMENTS)
def test_job_command_parses(environment: str) -> None:
    """The command the job builds parses as a speciation search.

    Args:
        environment: The ``--env`` the command is built for.
    """

    argv = _job_command(environment)
    assert "" not in argv
    assert "steady_state_speciation" in argv

    with contextlib.redirect_stderr(io.StringIO()):
        args = build_parser().parse_args(argv)

    assert args.env == environment
    assert args.population_strategy == "steady_state_speciation"
    assert args.max_population_size == 500
    assert args.max_species_size == 30
    assert args.species_threshold == 3.0
    assert args.c_s == 1.0
    assert args.c_q == 0.0
    assert args.c_c == 0.0
    assert args.inter_species_parent_rate == 0.1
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
    assert args.mutation_strategy == ["uniform", "1", "3"]
    assert args.parent_strategy == ["uniform", "2", "5"]
    assert args.ppo_minibatch == 128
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


def test_default_gate_set_names_only_real_gates() -> None:
    """Every default gate is one the backend has."""

    arguments = _job_command("walker2d")
    with contextlib.redirect_stderr(io.StringIO()):
        parsed = build_parser().parse_args(arguments)
    specifications = GateSpecifications.from_args(parsed)

    assert sorted(specifications.specifications) == sorted(_DEFAULT_USE_ONLY)


def test_coefficients_reach_the_command() -> None:
    """A calibration cell's ``c_q`` and ``c_c`` are the flags the job runs."""

    arguments = _job_command("walker2d", c_q="0", c_c="1")
    with contextlib.redirect_stderr(io.StringIO()):
        parsed = build_parser().parse_args(arguments)

    assert parsed.c_q == 0.0
    assert parsed.c_c == 1.0
    assert parsed.c_s == 1.0


def test_submit_names_encode_coefficients() -> None:
    """Each submitted job name carries population, threshold, and the weights.

    ``--restart`` defaults to ``auto``, so two ``(c_q, c_c)`` cells must not
    share an archive directory.
    """

    submitted = subprocess.run(
        [
            "sh",
            str(SUBMIT_SCRIPT),
            "1",
            "2",
            "cq0cc1",
            "walker2d",
            "6",
            "6",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(C_Q="0", C_C="1"),
    )
    assert submitted.returncode == 0, submitted.stderr

    lines = submitted.stdout.strip().splitlines()
    assert len(lines) == 2

    seen: set[str] = set()
    for line in lines:
        argv = shlex.split(line)
        name = argv[argv.index("-J") + 1]
        assert "speciation_p500_ss30_t3.0_cs1_cq0_cc1_walker2d" in name
        position = next(
            index
            for index, value in enumerate(argv)
            if value.endswith("exaqc_speciation_rl_job.sh")
        )
        built = subprocess.run(
            ["bash", str(JOB_SCRIPT), *argv[position + 1 :]],
            capture_output=True,
            text=True,
            env=_script_environment(C_Q="0", C_C="1", MAX_SPECIES_SIZE="30"),
        )
        assert built.returncode == 0, built.stderr
        command = shlex.split(built.stdout)
        out_dir = command[command.index("--out_dir") + 1]
        assert out_dir.rsplit("/", 1)[-1] == name
        with contextlib.redirect_stderr(io.StringIO()):
            parsed = build_parser().parse_args(
                command[command.index("src.examples.reinforcement_learning") + 1 :]
            )
        assert parsed.c_q == 0.0
        assert parsed.c_c == 1.0
        assert parsed.species_threshold == 3.0
        assert parsed.max_population_size == 500
        assert parsed.max_species_size == 30
        seen.add(name)

    assert len(seen) == 2


def test_healthy_reward_is_rejected_when_it_cannot_apply() -> None:
    """A ``HEALTHY_REWARD`` on an environment without an alive bonus fails."""

    result = subprocess.run(
        [
            "bash",
            str(JOB_SCRIPT),
            "cartpole",
            "6",
            "6",
            "exaqc_t_speciation_p30_t1.3_cs1_cq1_cc1_cartpole_1",
            "30",
            "1.3",
            "1",
            "1",
            "1",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(HEALTHY_REWARD="0.2"),
    )

    assert result.returncode != 0
    assert "no healthy (alive) bonus" in result.stderr


@pytest.mark.parametrize(
    "variable,value",
    [
        ("C_Q", "-1"),
        ("C_C", "abc"),
        ("SPECIES_THRESHOLD", "0"),
        ("MAX_POPULATION_SIZE", "0"),
        ("EPISODES", "ten"),
        ("USE_ONLY", "RX RY"),
    ],
)
def test_bad_settings_are_rejected(variable: str, value: str) -> None:
    """A malformed setting fails before submission.

    Args:
        variable: The setting variable to give a bad value.
        value: The bad value.
    """

    submitted = subprocess.run(
        [
            "sh",
            str(SUBMIT_SCRIPT),
            "1",
            "1",
            "bad",
            "walker2d",
            "6",
            "6",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(**{variable: value}),
    )
    assert submitted.returncode != 0
    assert variable in submitted.stderr
    assert submitted.stdout == ""


def _parsed_job_command(settings: dict[str, str] | None = None) -> Any:
    """Builds a walker2d job command and parses it.

    Args:
        settings: Setting variables for the job script, or None.

    Returns:
        The parsed arguments.
    """

    arguments = _job_command("walker2d", settings=settings)
    with contextlib.redirect_stderr(io.StringIO()):
        return build_parser().parse_args(arguments)


def test_search_settings_reach_the_command_when_set() -> None:
    """``EPISODES``, ``NUMBER_GENOMES`` and ``USE_ONLY`` set their flags."""

    parsed = _parsed_job_command(
        {"EPISODES": "0", "NUMBER_GENOMES": "200", "USE_ONLY": "rx ry rz cx"}
    )

    assert parsed.episodes == 0
    assert parsed.number_genomes == 200
    assert parsed.use_only == ["rx", "ry", "rz", "cx"]
