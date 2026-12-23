"""Checks the Walker2d inheritance Slurm scripts against the RL entry point."""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

from src.examples.reinforcement_learning import build_parser

JOB_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "exaqc_inheritance_walker2d_job.sh"
)
SUBMIT_SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "submit_exaqc_inheritance_walker2d_jobs.sh"
)


def _dry_env(**settings: str) -> dict[str, str]:
    """Returns a dry-run environment with only the given script settings.

    Args:
        **settings: Setting variables to set, e.g. ``NUMBER_GENOMES="1000"``.

    Returns:
        The current environment plus ``DRY_RUN`` and ``settings``.
    """

    inherited = {
        name: value
        for name, value in os.environ.items()
        if name
        not in {
            "NUMBER_GENOMES",
            "TIME_LIMIT",
            "DRY_RUN",
            "ARCHIVE_DIR",
            "LOG_DIR",
            "SLURM_ACCOUNT",
            "SLURM_PARTITION",
        }
    }
    return {**inherited, "DRY_RUN": "1", **settings}


def _job_arguments(arm: str) -> list[str]:
    """Returns the search arguments the job script builds for ``arm``.

    Args:
        arm: ``l0``, ``b0`` or ``l1``.

    Returns:
        The arguments after the module name.
    """

    result = subprocess.run(
        ["bash", str(JOB_SCRIPT), arm, f"exaqc_inherit_{arm}_walker2d_i20_1"],
        capture_output=True,
        text=True,
        env=_dry_env(),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    words = shlex.split(result.stdout)
    module_index = words.index("src.examples.reinforcement_learning")
    return words[module_index + 1 :]


def test_walker2d_job_command_parses_for_each_arm() -> None:
    """Each arm's dry-run command is accepted by the RL parser."""

    expected = {
        "l0": ("lamarckian", "fresh"),
        "b0": ("baldwinian", "fresh"),
        "l1": ("lamarckian", "adam"),
    }
    parser = build_parser()
    for arm, (inheritance_mode, optimizer_inheritance) in expected.items():
        args = parser.parse_args(_job_arguments(arm))
        assert args.env == "walker2d"
        assert args.algo == "ppo"
        assert args.input_qubits == 6
        assert args.output_qubits == 6
        assert args.learning_rate == 0.0005
        assert args.entropy_coef == 0.015
        assert args.rollout_steps == 2048
        assert args.ppo_passes == 4
        assert args.ppo_minibatch == 128
        assert args.episodes == 20
        assert args.eval_episodes == 30
        assert args.eval_seed == 1000
        assert args.max_steps == 1000
        assert args.train_vs_validation_bias == 0
        assert args.log_every == 1
        assert args.improvement_cutoff == 5
        assert args.number_genomes == 50000
        assert args.inheritance_mode == inheritance_mode
        assert args.optimizer_inheritance == optimizer_inheritance
        assert args.n_islands == 20
        assert args.max_island_size == 5
        assert args.topology == ["2d_mesh", "4", "5"]


def test_submit_script_dry_run_names_each_arm_and_run() -> None:
    """A dry-run submission names one job per arm and run index."""

    result = subprocess.run(
        ["sh", str(SUBMIT_SCRIPT), "1", "2"],
        capture_output=True,
        text=True,
        env=_dry_env(),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    lines = [line for line in result.stdout.splitlines() if line]
    assert len(lines) == 6
    assert "exaqc_inherit_l0_walker2d_i20_1" in lines[0]
    assert "exaqc_inherit_b0_walker2d_i20_1" in lines[1]
    assert "exaqc_inherit_l1_walker2d_i20_1" in lines[2]
    assert "exaqc_inherit_l0_walker2d_i20_2" in lines[3]
    assert "/home/os9660/exaqc/logs/exaqc_inheritance/" in lines[0]


def test_job_script_writes_archives_under_the_os9660_account() -> None:
    """The dry-run search command stores archives under the os9660 tree."""

    arguments = _job_arguments("l0")
    out_dir = arguments[arguments.index("--out_dir") + 1]
    assert out_dir == (
        "/home/os9660/exaqc/genome_archives/exaqc_inherit_l0_walker2d_i20_1"
    )
