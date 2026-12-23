"""Checks the NSGA-II speciation Slurm scripts against the RL entry point.

``scripts/exaqc_nsga2_speciation_rl_job.sh`` builds a command line for
:mod:`src.examples.reinforcement_learning`. These tests keep that command
parseable and keep the Slurm account and partition on the job script.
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
    DEFAULT_RL_OBJECTIVES,
    ENV_CHOICES,
    ENV_IDS,
    supported_env_knobs,
)

JOB_SCRIPT = (
    Path(__file__).resolve().parents[1] / "scripts" / "exaqc_nsga2_speciation_rl_job.sh"
)
SUBMIT_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "submit_exaqc_nsga2_speciation_rl_jobs.sh"
)

_SETTING_VARIABLES: tuple[str, ...] = (
    "HEALTHY_REWARD",
    "EPISODES",
    "EVAL_EPISODES",
    "MAX_STEPS",
    "IMPROVEMENT_CUTOFF",
    "LOG_EVERY",
    "NUMBER_GENOMES",
    "EVAL_SEED",
    "USE_ONLY",
    "MAX_POPULATION_SIZE",
    "MAX_SPECIES_SIZE",
    "POPULATION_CUTOFF",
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
        **settings: Setting variables to set, e.g. ``MAX_STEPS="250"``.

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


def _job_command(environment: str = "walker2d") -> list[str]:
    """Runs the job script in dry-run mode and returns its search arguments.

    Args:
        environment: The ``--env`` value to build the command for.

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
            "4",
            "3",
            f"exaqc_walker_nsga2_{environment}_1",
            "10000",
            "3.0",
            "1",
            "1",
            "1",
            "0.1",
        ],
        capture_output=True,
        text=True,
        env=_script_environment(),
        check=False,
    )
    assert result.returncode == 0, result.stderr

    argv = shlex.split(result.stdout)
    return argv[argv.index("src.examples.reinforcement_learning") + 1 :]


def test_job_requests_examm_rnn_on_tigris() -> None:
    """The job script's own Slurm header is account examm-rnn, partition tigris."""

    text = JOB_SCRIPT.read_text()
    assert "#SBATCH -A examm-rnn -p tigris" in text
    assert "/home/os9660/exaqc/genome_archives" in text
    assert "/home/os9660/envs/exaqc" in text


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


def test_default_command_is_the_four_objective_search() -> None:
    """The dry-run command is PPO NSGA-II speciation matched to islands Walker2d."""

    argv = _job_command()
    assert "" not in argv
    assert "nsga2_speciation" in argv
    assert "steady_state_speciation" not in argv

    with contextlib.redirect_stderr(io.StringIO()):
        args = build_parser().parse_args(argv)

    assert args.env == "walker2d"
    assert args.algo == "ppo"
    assert args.population_strategy == "nsga2_speciation"
    assert args.episodes == 20
    assert args.eval_episodes == 30
    assert args.max_steps == 1000
    assert args.improvement_cutoff == 5
    assert args.learning_rate == 0.0005
    assert args.rollout_steps == 2048
    assert args.entropy_coef == 0.015
    assert args.ema_alpha == 0.1
    assert args.train_vs_validation_bias == 0.0
    assert args.number_genomes == 50000
    assert args.input_qubits == 4
    assert args.output_qubits == 3
    assert args.quantum_input_mode == "u3"
    assert args.quantum_output_mode == "probs"
    assert args.mutation_strategy == ["uniform", "1", "8"]
    assert args.parent_strategy == ["uniform", "2", "5"]
    assert args.max_population_size == 10000
    assert args.max_species_size == 30
    assert args.population_cutoff == 200
    assert args.species_threshold == 3.0
    assert args.c_s == 1.0
    assert args.c_q == 1.0
    assert args.c_c == 1.0
    assert args.inter_species_parent_rate == 0.1
    assert args.objectives == list(DEFAULT_RL_OBJECTIVES)
    assert args.eval_seed == 1000

    with contextlib.redirect_stderr(io.StringIO()):
        specifications = GateSpecifications.from_args(args)
    assert sorted(specifications.specifications) == sorted(_DEFAULT_USE_ONLY)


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
            [shell, "-n", str(script)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_submit_dry_run_names_the_nsga2_job() -> None:
    """A dry-run prints one sbatch line for the new job, on the default account."""

    submitted = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "walker", "walker2d", "4", "3"],
        capture_output=True,
        text=True,
        env=_script_environment(),
        check=False,
    )
    assert submitted.returncode == 0, submitted.stderr

    lines = submitted.stdout.strip().splitlines()
    assert len(lines) == 1
    argv = shlex.split(lines[0])
    assert "-A" not in argv
    assert "-p" not in argv
    assert any(value.endswith("exaqc_nsga2_speciation_rl_job.sh") for value in argv)
    name = argv[argv.index("-J") + 1]
    assert name == "exaqc_walker_nsga2_p10000_ss30_cut200_t3.0_cs1_cq1_cc1_walker2d_1"


def test_submit_can_override_account_and_partition() -> None:
    """SLURM_ACCOUNT and SLURM_PARTITION are passed to sbatch as -A and -p."""

    submitted = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "1", "walker", "walker2d", "4", "3"],
        capture_output=True,
        text=True,
        env=_script_environment(SLURM_ACCOUNT="examm-rnn", SLURM_PARTITION="tigris"),
        check=False,
    )
    assert submitted.returncode == 0, submitted.stderr
    argv = shlex.split(submitted.stdout.strip())
    assert argv[argv.index("-A") + 1] == "examm-rnn"
    assert argv[argv.index("-p") + 1] == "tigris"
