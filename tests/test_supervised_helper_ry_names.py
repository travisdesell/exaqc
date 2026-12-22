"""PennyLane RY in the supervised helper uses the backend parameter name.

Period lookup used to fail on those genomes because the helper always stored
the Qiskit name ``theta``.
"""

from __future__ import annotations

import math

import pytest

from src.evolution.mutation import mutate_some_weights
from tests.supervised_trainer_test_utils import build_classification_genome


@pytest.mark.parametrize("target", ["qiskit", "pennylane"])
@pytest.mark.parametrize("complexity", ["shallow", "deep"])
def test_helper_ry_name_has_a_period(target: str, complexity: str) -> None:
    """Each ``ry`` name matches the gate spec and can be wrapped and mutated.

    Args:
        target: ``qiskit`` or ``pennylane``.
        complexity: ``shallow`` or ``deep``.
    """

    genome, _raw_features = build_classification_genome(
        genome_number=1,
        target=target,
        complexity=complexity,
        encoder_name="identity",
        decoder_name="clipped",
    )
    expected = "theta" if target == "qiskit" else "phi"
    ry_gates = [gate for gate in genome.gates if gate.method_name == "ry"]
    assert ry_gates
    for gate in ry_gates:
        assert list(gate.parameters) == [expected]
        assert expected in gate.specs.parameters
        period = gate.specs.get_parameter_period(expected)
        assert period == pytest.approx(2.0 * math.pi)
        wrapped = gate.specs.wrap_parameter(expected, gate.parameters[expected])
        assert math.isfinite(wrapped)

    assert mutate_some_weights(genome, percentage=1.0) is True
