"""Checks the speciation-study pilot launcher's dry-run submissions.

The launcher is operational rather than a paper artifact. These tests keep its
eight jobs on the study scale and keep the classification early-stopping
cutoff from inheriting the RL value.
"""

from __future__ import annotations

import os
import shlex
import subprocess

from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "submit_speciation_study_pilots.sh"
)
REPO = SCRIPT.parents[1]
SPECIATION_JOB = REPO / "scripts" / "exaqc_speciation_rl_job.sh"
ISLAND_JOB = REPO / "scripts" / "exaqc_rl_job.sh"
CLASSIFICATION_JOB = REPO / "scripts" / "exaqc_classification_job.sh"

_WEIGHT = "0.3333333333333333"
_SPECIATION = (
    "speciation_p100_ss10_t3.3_both_"
    f"we{_WEIGHT}_wc{_WEIGHT}_wd{_WEIGHT}"
)


def _dry_run(tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Runs the pilot launcher in dry-run mode.

    Args:
        tmp_path: Temporary archive and log directory.

    Returns:
        The completed dry-run process.
    """
    environment = os.environ.copy()
    environment.update(
        {
            "DRY_RUN": "1",
            "ARCHIVE_DIR": str(tmp_path / "archives"),
            "LOG_DIR": str(tmp_path / "logs"),
            "TAG_PREFIX": "pilot_bd239d0",
            "ALLOW_COMMIT": subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=SCRIPT.parents[1],
                text=True,
            ).strip(),
        }
    )
    return subprocess.run(
        ["sh", str(SCRIPT)],
        cwd=SCRIPT.parents[1],
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )


def test_dry_run_prints_the_eight_study_pilots(tmp_path: Path) -> None:
    """The dry-run names every pilot and keeps the study population scale."""
    result = _dry_run(tmp_path)
    assert result.returncode == 0, result.stderr
    output = result.stdout
    expected = [
        f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_cartpole_1",
        f"exaqc_pilot_bd239d0_p100_b0500_ent_{_SPECIATION}_cartpole_1",
        "exaqc_pilot_bd239d0_p100_b0500_isl5_2d_mesh_4x5_cartpole_i20_1",
        f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_hopper_1",
        f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_halfcheetah_1",
        f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_breast_cancer_1",
        f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_mnist_1",
        f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_cifar10_1",
    ]
    for name in expected:
        assert name in output
    assert output.count("sbatch") == 8
    assert "-t 02:00:00" in output
    assert "steady_state_speciation" not in output


def _job_dry_run(
    job_script: Path,
    arguments: list[str],
    **settings: str,
) -> list[str]:
    """Prints one job script's search command without launching it.

    Args:
        job_script: Cluster job script to dry-run.
        arguments: Positional arguments after the script path.
        **settings: Environment overrides for that job.

    Returns:
        The printed search command, split into tokens.
    """
    environment = os.environ.copy()
    environment.update(
        {
            "DRY_RUN": "1",
            "MAX_POPULATION_SIZE": "100",
            "MAX_SPECIES_SIZE": "10",
            "POPULATION_CUTOFF": "100",
            "N_ISLANDS": "20",
            "MAX_ISLAND_SIZE": "5",
            "NUMBER_GENOMES": "500",
            "STARTUP_MUTATION_STRATEGY": "uniform 1 5",
            "CIRCUIT_DISTANCE": "both",
            "SPECIES_THRESHOLD": "3.3",
            "INTER_SPECIES_PARENT_RATE": "0.1",
            "W_ENCODER": _WEIGHT,
            "W_CIRCUIT": _WEIGHT,
            "W_DECODER": _WEIGHT,
            "POPULATION": "steady_state_speciation",
            "INITIALIZER": "empty",
            "HEALTHY_REWARD": "",
            "EPISODES": "20",
            "LOG_EVERY": "1",
            "EVAL_SEED": "1000",
        }
    )
    environment.update(settings)
    result = subprocess.run(
        ["bash", str(job_script), *arguments],
        cwd=REPO,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    return shlex.split(result.stdout.strip().splitlines()[-1])


def test_job_dry_runs_keep_study_trainer_and_scale_flags() -> None:
    """RL and classification jobs keep the protocol flags the launcher exports."""
    rl = _job_dry_run(
        SPECIATION_JOB,
        [
            "cartpole",
            "4",
            "3",
            "pilot_cartpole",
            "100",
            "3.3",
            _WEIGHT,
            _WEIGHT,
            _WEIGHT,
            "both",
            "0.1",
        ],
        IMPROVEMENT_CUTOFF="5",
    )
    assert rl[rl.index("--number_genomes") + 1] == "500"
    assert rl[rl.index("--improvement_cutoff") + 1] == "5"
    assert rl[rl.index("--initializer") + 1] == "empty"
    assert rl[rl.index("--max_population_size") + 1] == "100"
    assert rl[rl.index("--max_species_size") + 1] == "10"
    assert rl[rl.index("--population_cutoff") + 1] == "100"
    assert rl[rl.index("--species_threshold") + 1] == "3.3"
    assert rl[rl.index("--eval_episodes") + 1] == "30"
    assert "--healthy_reward" not in rl

    islands = _job_dry_run(
        ISLAND_JOB,
        ["cartpole", "4", "3", "pilot_islands", "20", "5", "2d_mesh", "4", "5"],
        IMPROVEMENT_CUTOFF="5",
    )
    assert islands[islands.index("--n_islands") + 1] == "20"
    assert islands[islands.index("--max_island_size") + 1] == "5"
    assert islands[islands.index("--number_genomes") + 1] == "500"

    classification = _job_dry_run(
        CLASSIFICATION_JOB,
        ["cifar10", "pilot_cifar"],
        IMPROVEMENT_CUTOFF="3",
    )
    assert classification[classification.index("--improvement_cutoff") + 1] == "3"
    assert classification[classification.index("--epochs") + 1] == "20"
    assert classification[classification.index("--encoder_config") + 1] == (
        "configs/mnist_cnn_2.json"
    )
    assert classification[classification.index("--cnn_dropout") + 1] == "0.3"
    assert classification[classification.index("--validation_fraction") + 1] == "0.2"


def test_dry_run_refuses_an_existing_archive(tmp_path: Path) -> None:
    """A reused tag would continue the old archive, so the launcher stops."""
    archive = (
        tmp_path
        / "archives"
        / f"exaqc_pilot_bd239d0_p100_b0500_empty_{_SPECIATION}_cartpole_1"
    )
    archive.mkdir(parents=True)
    result = _dry_run(tmp_path)
    assert result.returncode != 0
    assert "archive already exists" in result.stderr
