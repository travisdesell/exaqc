"""A nonfinite reinforcement-learning state must not become the kept weights.

The checks patch ``evaluate`` and ``run_update`` so the result does not depend
on an environment return.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.circuits.circuit import CircuitGenome
from src.circuits.decoder import ClippedDecoder
from src.circuits.encoder import IdentityEncoder
from src.circuits.registers import expand_registers
from src.trainer.reinforce_trainer import ReinforceTrainer
from src.trainer.reinforcement_trainer import RLEnvironment


def _genome() -> CircuitGenome:
    """Returns a one-qubit PennyLane genome ready for ``train``.

    Returns:
        A genome with one ``rx`` gate and the hyperparameters a one-episode
        run needs.
    """

    genome = CircuitGenome(
        genome_number=1,
        target="pennylane",
        input_qubits=expand_registers({"q": 1}),
        metadata={},
    )
    genome.hyperparameters = {
        "episodes": 1,
        "log_every": 1,
        "eval_episodes": 1,
        "training_seed": 1,
        "eval_seed": 100,
        "improvement_cutoff": 0,
        "learning_rate": 1e-2,
        "quantum_input_mode": "rx",
        "quantum_output_mode": "probs",
        "eval_policy": "greedy",
    }
    genome.add_gate(
        depth=0.5,
        method_name="rx",
        qubits=[("q", 0)],
        parameters={"phi": 0.3},
    )
    n_inputs = genome.n_quantum_inputs()
    genome.encoder = IdentityEncoder(n_inputs=n_inputs, n_outputs=n_inputs)
    genome.decoder = ClippedDecoder(n_inputs=genome.n_quantum_outputs(), n_outputs=2)
    return genome


def _environment() -> RLEnvironment:
    """Returns a discrete environment description that ``train`` does not roll.

    Returns:
        An environment whose ``make`` is never called because evaluation and
        the weight update are patched.
    """

    return RLEnvironment(
        env_id="unused",
        n_actions=2,
        n_observation_features=1,
        obs_encoder=lambda observation: torch.zeros(1),
        continuous=False,
    )


def _patch_training(monkeypatch: pytest.MonkeyPatch, fill: float | None) -> None:
    """Patches evaluation and the weight update used by ``train``.

    The inherited evaluation reports return 1. The later evaluation reports
    return 50. When ``fill`` is set, the update writes that value into every
    trainable parameter before the later evaluation.

    Args:
        monkeypatch: Pytest fixture that replaces the trainer methods.
        fill: Value written into the parameters, or ``None`` to leave them.
    """

    def evaluate(
        self: ReinforceTrainer,
        genome: CircuitGenome,
        environment: RLEnvironment,
        hp: object,
    ) -> dict[str, float]:
        del self, genome, environment, hp
        mean = 50.0 if evaluate.calls else 1.0
        evaluate.calls += 1
        return {
            "return_mean": mean,
            "return_std": 0.0,
            "best_episode_return": mean,
        }

    evaluate.calls = 0

    def run_update(
        self: ReinforceTrainer,
        genome: CircuitGenome,
        environment: RLEnvironment,
        optimizer: torch.optim.Optimizer,
        episode_index: int,
        hp: object,
    ) -> tuple[float, dict[str, float]]:
        del self, environment, optimizer, episode_index, hp
        if fill is not None:
            for parameter in genome.parameters():
                parameter.data.fill_(fill)
        return 1.0, {}

    monkeypatch.setattr(ReinforceTrainer, "evaluate", evaluate)
    monkeypatch.setattr(ReinforceTrainer, "run_update", run_update)


@pytest.mark.parametrize("fill", [float("nan"), float("inf")])
def test_nonfinite_state_does_not_replace_a_valid_best(
    monkeypatch: pytest.MonkeyPatch, fill: float
) -> None:
    """A higher return does not keep NaN or infinite weights.

    The inherited finite weights and their episode-0 metrics stay in place.

    Args:
        monkeypatch: Pytest fixture that replaces the trainer methods.
        fill: ``nan`` or ``inf``.
    """

    genome = _genome()
    _patch_training(monkeypatch, fill)
    ReinforceTrainer().train(genome, _environment())

    assert genome.metadata["best_episode"] == 0
    assert genome.metadata["best_validation_metrics"]["return_mean"] == pytest.approx(
        1.0
    )
    assert genome.get_parameters_as_list() == pytest.approx([0.3])
    assert all(math.isfinite(value) for value in genome.get_parameters_as_list())


def test_finite_improved_return_is_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finite parameter and a higher return become the restored weights.

    Args:
        monkeypatch: Pytest fixture that replaces the trainer methods.
    """

    genome = _genome()
    _patch_training(monkeypatch, 0.7)
    ReinforceTrainer().train(genome, _environment())

    assert genome.metadata["best_episode"] == 1
    assert genome.metadata["best_validation_metrics"]["return_mean"] == pytest.approx(
        50.0
    )
    assert genome.get_parameters_as_list() == pytest.approx([0.7])
