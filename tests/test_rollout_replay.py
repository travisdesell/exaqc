"""Tests for the offline parts of ``scripts/rollout_on_ibm_hardware.py``.

The hardware rollout does not render while it runs: it records each action and
renders the GIF afterwards (or later, from the CSV with ``--replay_csv``) by
replaying those actions from the same reset seed. These tests check that the
replay really reproduces the recorded episode -- actions survive the CSV round
trip exactly, a replay from the same seed gives the same rewards, and a wrong
seed is caught -- and that the per-job metrics CSV is computed correctly from a
job's server timestamps. None of them touch IBM services or MuJoCo.
"""

from __future__ import annotations

import csv
import importlib.util
import os
from pathlib import Path
from types import ModuleType
from typing import Any, Iterator

import gymnasium as gym
import numpy as np
import pytest
import torch

from src.trainer.reinforcement_trainer import RLEnvironment

#: The script under test; it lives in ``scripts/``, which is not a package.
SCRIPT_PATH = (
    Path(__file__).resolve().parents[1] / "scripts" / "rollout_on_ibm_hardware.py"
)

#: Reset seed used for the recorded episodes.
SEED = 7

#: Steps in each recorded episode.
N_STEPS = 40


@pytest.fixture(scope="module")
def rollout() -> Iterator[ModuleType]:
    """Imports the rollout script as a module.

    The script sets ``MUJOCO_GL`` when imported; the previous value is restored
    afterwards so other tests see the environment they started with.

    Yields:
        The imported ``rollout_on_ibm_hardware`` module.
    """

    previous = os.environ.get("MUJOCO_GL")
    spec = importlib.util.spec_from_file_location(
        "rollout_on_ibm_hardware", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    if previous is None:
        os.environ.pop("MUJOCO_GL", None)
    else:
        os.environ["MUJOCO_GL"] = previous


def pendulum_environment() -> RLEnvironment:
    """Builds a continuous environment whose reward depends on the state.

    Pendulum's reward changes every step with the pendulum's angle and speed,
    so a replay that drifts from the recorded episode shows up in its rewards
    (unlike the constant-reward test environments).

    Returns:
        An :class:`RLEnvironment` for ``Pendulum-v1``.
    """

    return RLEnvironment(
        env_id="Pendulum-v1",
        n_actions=1,
        n_observation_features=3,
        obs_encoder=lambda observation: torch.as_tensor(observation),
        continuous=True,
        action_low=np.array([-2.0], dtype=np.float32),
        action_high=np.array([2.0], dtype=np.float32),
    )


def cartpole_environment() -> RLEnvironment:
    """Builds a discrete environment.

    Returns:
        An :class:`RLEnvironment` for ``CartPole-v1``.
    """

    return RLEnvironment(
        env_id="CartPole-v1",
        n_actions=2,
        n_observation_features=4,
        obs_encoder=lambda observation: torch.as_tensor(observation),
    )


def record_episode(
    environment: RLEnvironment, seed: int, n_steps: int
) -> tuple[list[Any], list[float]]:
    """Plays random actions and records them with their rewards.

    Args:
        environment: The environment to play in.
        seed: Reset seed (also seeds the random actions).
        n_steps: Maximum number of steps.

    Returns:
        A tuple ``(actions, rewards)``, in the format ``env.step`` takes.
    """

    rng = np.random.default_rng(seed)
    gym_env = gym.make(environment.env_id)
    gym_env.reset(seed=seed)
    actions: list[Any] = []
    rewards: list[float] = []
    for _ in range(n_steps):
        if environment.continuous:
            action: Any = rng.uniform(-2.0, 2.0, size=1).astype(np.float32)
        else:
            action = int(rng.integers(environment.n_actions))
        _, reward, terminated, truncated, _ = gym_env.step(action)
        actions.append(action)
        rewards.append(float(reward))
        if terminated or truncated:
            break
    gym_env.close()
    return actions, rewards


def write_trajectory(
    path: Path,
    columns: list[str],
    actions: list[Any],
    rewards: list[float],
    rollout: ModuleType,
) -> None:
    """Writes a trajectory CSV the way the rollout does.

    Only the columns the replay reads are filled in; any other column is left
    empty.

    Args:
        path: Destination CSV.
        columns: Header row (the current or the legacy column list).
        actions: Actions to write.
        rewards: Their rewards.
        rollout: The imported rollout script.

    Returns:
        None. Writes ``path``.
    """

    with open(path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for step, (action, reward) in enumerate(zip(actions, rewards)):
            row = {column: "" for column in columns}
            row.update(
                step=step,
                reward=f"{reward:.4f}",
                action=rollout.action_to_str(action),
            )
            writer.writerow(row)


def test_continuous_action_round_trips_exactly(rollout: ModuleType) -> None:
    """A float32 action written to the CSV parses back bit-for-bit.

    Args:
        rollout: The imported rollout script.
    """

    action = np.array([0.123456789, -1.98765432, 1e-7], dtype=np.float32)
    environment = pendulum_environment()
    parsed = rollout.parse_action(rollout.action_to_str(action), environment)
    assert parsed.dtype == np.float32
    np.testing.assert_array_equal(parsed, action)


def test_discrete_action_round_trips(rollout: ModuleType) -> None:
    """A discrete action parses back to the same int.

    Args:
        rollout: The imported rollout script.
    """

    environment = cartpole_environment()
    assert rollout.parse_action(rollout.action_to_str(1), environment) == 1
    assert rollout.parse_action("0.000000", environment) == 0


@pytest.mark.parametrize("text", ["", "1 0", "left"])
def test_bad_discrete_action_is_rejected(rollout: ModuleType, text: str) -> None:
    """Empty, multi-valued and non-numeric discrete action cells raise.

    Args:
        rollout: The imported rollout script.
        text: The malformed action cell.
    """

    with pytest.raises(ValueError):
        rollout.parse_action(text, cartpole_environment())


@pytest.mark.parametrize(
    "make_environment", [pendulum_environment, cartpole_environment]
)
def test_replay_from_csv_reproduces_rewards(
    rollout: ModuleType, tmp_path: Path, make_environment: Any
) -> None:
    """Replaying a written trajectory from the same seed gives the same rewards.

    Args:
        rollout: The imported rollout script.
        tmp_path: Pytest temporary directory.
        make_environment: Builds the environment to record in.
    """

    environment = make_environment()
    actions, rewards = record_episode(environment, SEED, N_STEPS)
    path = tmp_path / "trajectory.csv"
    write_trajectory(path, rollout.TRAJECTORY_COLUMNS, actions, rewards, rollout)

    read_actions, read_rewards = rollout.read_trajectory_csv(str(path), environment)
    _, replayed = rollout.replay_actions(environment, SEED, read_actions, render=False)
    assert rollout.first_reward_divergence(read_rewards, replayed) is None
    assert rollout.first_reward_divergence(rewards, replayed) is None


def test_legacy_csv_replays(rollout: ModuleType, tmp_path: Path) -> None:
    """A CSV with only the original five columns still replays.

    Args:
        rollout: The imported rollout script.
        tmp_path: Pytest temporary directory.
    """

    environment = pendulum_environment()
    actions, rewards = record_episode(environment, SEED, N_STEPS)
    path = tmp_path / "legacy.csv"
    legacy_columns = ["step", "reward", "return", "qpu_seconds_est", "action"]
    write_trajectory(path, legacy_columns, actions, rewards, rollout)

    read_actions, read_rewards = rollout.read_trajectory_csv(str(path), environment)
    assert len(read_actions) == len(actions)
    _, replayed = rollout.replay_actions(environment, SEED, read_actions, render=False)
    assert rollout.first_reward_divergence(read_rewards, replayed) is None


def test_csv_without_actions_is_rejected(rollout: ModuleType, tmp_path: Path) -> None:
    """A CSV missing the ``action`` column raises a clear error.

    Args:
        rollout: The imported rollout script.
        tmp_path: Pytest temporary directory.
    """

    path = tmp_path / "no_actions.csv"
    path.write_text("step,reward\n0,1.0\n")
    with pytest.raises(ValueError, match="action"):
        rollout.read_trajectory_csv(str(path), pendulum_environment())


def test_replay_with_wrong_seed_diverges(rollout: ModuleType) -> None:
    """Replaying from a different seed is reported as a divergence.

    Args:
        rollout: The imported rollout script.
    """

    environment = pendulum_environment()
    actions, rewards = record_episode(environment, SEED, N_STEPS)
    _, replayed = rollout.replay_actions(environment, SEED + 1, actions, render=False)
    assert rollout.first_reward_divergence(rewards, replayed) == 0


def test_first_reward_divergence(rollout: ModuleType) -> None:
    """Divergence finds the first differing step, or a length mismatch.

    Args:
        rollout: The imported rollout script.
    """

    assert rollout.first_reward_divergence([1.0, 2.0], [1.0, 2.00005]) is None
    assert rollout.first_reward_divergence([1.0, 2.0, 3.0], [1.0, 2.5, 3.0]) == 1
    assert rollout.first_reward_divergence([1.0, 2.0, 3.0], [1.0, 2.0]) == 2


def test_jobs_csv_path(rollout: ModuleType) -> None:
    """The job metrics CSV sits beside the trajectory CSV.

    Args:
        rollout: The imported rollout script.
    """

    assert rollout.jobs_csv_path("outputs/run.csv") == "outputs/run_jobs.csv"
    assert rollout.jobs_csv_path("run") == "run_jobs.csv"


class FakeJob:
    """A stand-in for a Runtime job that returns fixed metrics."""

    def __init__(self, job_id: str, metrics: dict[str, Any] | None) -> None:
        """Stores the job's ID and the metrics it will report.

        Args:
            job_id: The job ID to report.
            metrics: The metrics to return, or ``None`` to raise instead.
        """

        self._job_id = job_id
        self._metrics = metrics

    def job_id(self) -> str:
        """Returns the job's ID.

        Returns:
            The ID given at construction.
        """

        return self._job_id

    def metrics(self) -> dict[str, Any]:
        """Returns the job's metrics.

        Returns:
            The metrics given at construction.

        Raises:
            RuntimeError: If the job was built without metrics.
        """

        if self._metrics is None:
            raise RuntimeError("metrics unavailable")
        return self._metrics


def test_write_job_metrics(rollout: ModuleType, tmp_path: Path) -> None:
    """Server queue/run times and quantum seconds come from each job's metrics.

    A job whose metrics cannot be fetched still gets a row, with empty cells.

    Args:
        rollout: The imported rollout script.
        tmp_path: Pytest temporary directory.
    """

    jobs = [
        (
            0,
            FakeJob(
                "job-a",
                {
                    "timestamps": {
                        "created": "2026-12-17T10:00:00.000Z",
                        "running": "2026-12-17T10:00:01.500Z",
                        "finished": "2026-12-17T10:00:03.000Z",
                    },
                    "usage": {"quantum_seconds": 2},
                },
            ),
            6.0,
        ),
        (1, FakeJob("job-b", None), 5.0),
    ]
    path = tmp_path / "run_jobs.csv"
    rollout.write_job_metrics(jobs, str(path))

    with open(path, newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert list(rows[0]) == rollout.JOB_METRICS_COLUMNS
    assert rows[0]["job_id"] == "job-a"
    assert float(rows[0]["server_queue_s"]) == pytest.approx(1.5)
    assert float(rows[0]["server_run_s"]) == pytest.approx(1.5)
    assert float(rows[0]["quantum_seconds"]) == pytest.approx(2.0)
    assert float(rows[0]["client_step_s"]) == pytest.approx(6.0)
    assert rows[1]["job_id"] == "job-b"
    assert rows[1]["server_queue_s"] == ""
    assert rows[1]["quantum_seconds"] == ""
