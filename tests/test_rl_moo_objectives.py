"""Reinforcement-learning objectives for NSGA-II speciation."""

from __future__ import annotations

import pytest

from src.examples.reinforcement_learning import build_parser
from src.objectives.reinforcement_learning_objective import (
    DEFAULT_RL_OBJECTIVES,
    parse_rl_objectives,
    structural_objective_values,
)


class _Gate:
    """Enabled-gate stub with a parameter mapping.

    Args:
        enabled: Whether the gate counts.
        parameters: Parameter names mapped to values.
    """

    def __init__(self, enabled: bool, parameters: dict[str, float]) -> None:
        """Store the enabled flag and parameters."""

        self.enabled = enabled
        self.parameters = parameters


class _Genome:
    """Circuit stub whose gates are the only field the counter reads.

    Args:
        gates: The gates to count.
    """

    def __init__(self, gates: list[_Gate]) -> None:
        """Store the gates."""

        self.gates = gates


def test_default_objectives_conflict() -> None:
    """The default four maximize return and minimize variance and circuit size."""

    objectives = parse_rl_objectives(DEFAULT_RL_OBJECTIVES)
    by_name = {objective.name: objective.sign for objective in objectives}
    assert by_name == {
        "eval_return_mean": -1.0,
        "eval_return_std": 1.0,
        "n_parameters": 1.0,
        "n_gates": 1.0,
    }


def test_structural_counts_use_enabled_gates_only() -> None:
    """Disabled gates do not add to the gate or parameter counts."""

    genome = _Genome(
        [
            _Gate(True, {"theta": 0.1}),
            _Gate(False, {"theta": 0.2, "phi": 0.3}),
            _Gate(True, {}),
        ]
    )
    assert structural_objective_values(genome) == {"n_gates": 2.0, "n_parameters": 1.0}


def test_unknown_objective_is_rejected() -> None:
    """A name the fitness dictionary cannot supply is an error."""

    with pytest.raises(ValueError, match="Unknown objective"):
        parse_rl_objectives(["eval_return_mean:-1", "depth:1"])


def test_nsga2_speciation_parser_defaults_to_the_four_objectives() -> None:
    """The RL entry point accepts NSGA-II speciation and the four objectives."""

    args = build_parser().parse_args(
        [
            "--env",
            "cartpole",
            "--algo",
            "reinforce",
            "--input_qubits",
            "4",
            "--output_qubits",
            "2",
            "--number_genomes",
            "10000",
            "-ms",
            "uniform",
            "1",
            "1",
            "-ps",
            "uniform",
            "2",
            "2",
            "--out_dir",
            "/tmp/exaqc_rl_parser",
            "nsga2_speciation",
            "--max_population_size",
            "10000",
        ]
    )
    assert args.population_strategy == "nsga2_speciation"
    assert args.max_population_size == 10000
    assert args.objectives == list(DEFAULT_RL_OBJECTIVES)
