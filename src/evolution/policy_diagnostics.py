"""Policy distances, disruption scores, and frozen observation sets.

The inheritance study compares mean actions on a frozen development set and
records sampled-policy KL separately, because a change in action variance need
not change the mean.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from src.circuits.circuit import CircuitGenome
from src.trainer.reinforcement_trainer import (
    RLEnvironment,
    action_distribution,
    greedy_action,
    policy_output,
)


def collect_frozen_observations(
    environment: RLEnvironment, n_observations: int = 32, seed: int = 0
) -> list[list[float]]:
    """Collects a deterministic observation set from random environment steps.

    Args:
        environment: The task environment.
        n_observations: How many observations to keep.
        seed: Reset seed of the first episode.

    Returns:
        Encoded observations as nested Python lists, so they can be stored in
        ``run_info``.
    """

    observations: list[list[float]] = []
    env = environment.make()
    observation, _ = env.reset(seed=seed)
    episode = 0
    while len(observations) < n_observations:
        observations.append(
            [float(value) for value in np.asarray(observation).reshape(-1)]
        )
        action = env.action_space.sample()
        observation, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            episode += 1
            observation, _ = env.reset(seed=seed + episode)
    env.close()
    return observations


def mean_actions(
    genome: CircuitGenome,
    environment: RLEnvironment,
    observations: list[list[float]],
) -> np.ndarray:
    """Returns the greedy action of ``genome`` on each frozen observation.

    Args:
        genome: An initialized policy.
        environment: The task environment.
        observations: Encoded observations.

    Returns:
        An array of shape ``(n_observations, n_action_dims)``.
    """

    rows: list[np.ndarray] = []
    for observation in observations:
        action = greedy_action(genome, environment, observation)
        rows.append(np.asarray(action, dtype=np.float64).reshape(-1))
    if not rows:
        return np.zeros((0, 1), dtype=np.float64)
    return np.stack(rows, axis=0)


def disruption_score(
    parent_actions: np.ndarray, child_actions: np.ndarray
) -> float:
    """Returns the RMS difference of two mean-action arrays.

    Args:
        parent_actions: Parent greedy actions.
        child_actions: Child greedy actions on the same observations.

    Returns:
        The root-mean-square difference. ``0`` when either array is empty.
    """

    if parent_actions.size == 0 or child_actions.size == 0:
        return 0.0
    delta = child_actions.reshape(parent_actions.shape) - parent_actions
    return float(np.sqrt(np.mean(np.square(delta))))


def sampled_policy_kl(
    parent: CircuitGenome,
    child: CircuitGenome,
    environment: RLEnvironment,
    observations: list[list[float]],
) -> float:
    """Returns the mean KL from the parent policy to the child policy.

    Args:
        parent: The parent policy.
        child: The child policy.
        environment: The task environment.
        observations: Encoded observations.

    Returns:
        The average ``KL(parent || child)`` over the frozen set.
    """

    if not observations:
        return 0.0
    total = 0.0
    for observation in observations:
        parent_dist = action_distribution(
            policy_output(parent, environment, observation), environment
        )
        child_dist = action_distribution(
            policy_output(child, environment, observation), environment
        )
        total += float(
            torch.distributions.kl_divergence(parent_dist, child_dist).sum().item()
        )
    return total / len(observations)


def pairwise_mean_action_distance(action_sets: list[np.ndarray]) -> float:
    """Returns the mean pairwise RMS distance among policies.

    Args:
        action_sets: One mean-action array per policy.

    Returns:
        The average disruption score over unordered pairs, or ``0`` when fewer
        than two policies are given.
    """

    if len(action_sets) < 2:
        return 0.0
    total = 0.0
    count = 0
    for i, left in enumerate(action_sets):
        for right in action_sets[i + 1 :]:
            total += disruption_score(left, right)
            count += 1
    return total / count if count else 0.0


def circuit_fingerprint(genome_dict: dict[str, Any]) -> tuple[Any, ...]:
    """Returns a fingerprint of a genome's enabled gates.

    Args:
        genome_dict: A serialized genome.

    Returns:
        A tuple of enabled gate identities in depth order.
    """

    gates = []
    for gate in genome_dict.get("gates") or []:
        if not gate.get("enabled", True):
            continue
        gates.append(
            (
                gate.get("method_name"),
                tuple(tuple(qubit) for qubit in gate.get("qubits") or []),
                round(float(gate.get("depth", 0.0)), 6),
            )
        )
    return tuple(gates)


def classical_tensor_fingerprint(genome_dict: dict[str, Any]) -> tuple[Any, ...]:
    """Returns a fingerprint of a genome's encoder and decoder tensors.

    Args:
        genome_dict: A serialized genome.

    Returns:
        A nested tuple of classical parameter values.
    """

    parts: list[Any] = []
    for stage_name in ("encoder", "decoder"):
        stage = genome_dict.get(stage_name) or {}
        parts.append(_freeze(stage))
    return tuple(parts)


def _freeze(value: Any) -> Any:
    """Converts nested lists and dicts into a hashable fingerprint.

    Args:
        value: A JSON-like value.

    Returns:
        Tuples and primitives suitable for use in a set.
    """

    if isinstance(value, dict):
        return tuple((key, _freeze(value[key])) for key in sorted(value))
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, float):
        return round(value, 8)
    return value
