"""Tests for moving a genome between the pennylane and qiskit backends.

The evolutionary search runs on pennylane, but running an evolved circuit on
IBM hardware needs the qiskit backend. :meth:`CircuitGenome.retarget` makes that
switch without retraining: it renames gate parameters to the target's naming
(``phi`` -> ``theta``, ``delta`` -> ``lam``, ...) and reverses the output-qubit
order to reconcile the two backends' opposite ``probs`` bit orderings.

These tests check that the switch is lossless (a round trip restores the genome
exactly), that the rebuilt model computes the same outputs as the original, and
that qiskit only sizes its weight vector over the gates actually placed in the
circuit (see :meth:`CircuitGenome.get_active_parameters_as_list`).
"""

from __future__ import annotations

import pytest
import torch

from src.circuits.circuit import CircuitGenome
from tests.supervised_trainer_test_utils import build_classification_genome

#: Every target a genome can be built for.
_TARGETS = ["pennylane", "qiskit"]

#: Complexity levels used here: "deep" has three output qubits (so a wrong bit
#: order is visible) and "multi_param" has three-parameter ``u`` gates (so the
#: positional ``delta`` <-> ``lam`` rename is exercised).
_COMPLEXITIES = ["deep", "multi_param"]


def _other(target: str) -> str:
    """Returns the backend that is not ``target``.

    Args:
        target: ``"pennylane"`` or ``"qiskit"``.

    Returns:
        The other backend's name.
    """

    return "qiskit" if target == "pennylane" else "pennylane"


def _build_genome(target: str, complexity: str) -> tuple[CircuitGenome, int]:
    """Builds an uninitialized classification genome with a linear encoder/decoder.

    Args:
        target: ``"pennylane"`` or ``"qiskit"``.
        complexity: A complexity level from ``supervised_trainer_test_utils``.

    Returns:
        A tuple of the genome and its raw input feature count.
    """

    return build_classification_genome(
        genome_number=1,
        target=target,
        complexity=complexity,
        encoder_name="linear",
        decoder_name="linear",
        include_parametric=True,
        n_classes=3,
    )


def _disable_first_parameterized_gate(genome: CircuitGenome) -> None:
    """Disables the genome's first gate that has trainable parameters.

    Evolved genomes almost always carry disabled gates, which is what exposed
    the qiskit weight-count bug, so the equivalence tests include one.

    Args:
        genome: The genome to modify.

    Returns:
        None. Sets ``enabled = False`` on the first parameterized gate.
    """

    next(gate for gate in genome.gates if gate.parameters).enabled = False


@pytest.mark.parametrize("complexity", _COMPLEXITIES)
@pytest.mark.parametrize("target", _TARGETS)
def test_round_trip_restores_the_genome(target: str, complexity: str) -> None:
    """Retargeting there and back again reproduces the serialized genome exactly.

    Args:
        target: The backend the genome starts on.
        complexity: The complexity level of the genome under test.
    """

    genome, _ = _build_genome(target, complexity)
    original = genome.to_dict()

    genome.retarget(_other(target))
    assert genome.target == _other(target)
    assert genome.to_dict() != original

    genome.retarget(target)
    assert genome.to_dict() == original


@pytest.mark.parametrize("complexity", _COMPLEXITIES)
@pytest.mark.parametrize("target", _TARGETS)
def test_retarget_renames_keys_and_keeps_values(target: str, complexity: str) -> None:
    """Gate parameters get the target's names; their values and order are unchanged.

    Args:
        target: The backend the genome starts on.
        complexity: The complexity level of the genome under test.
    """

    genome, _ = _build_genome(target, complexity)
    values_before = [list(gate.parameters.values()) for gate in genome.gates]

    genome.retarget(_other(target))

    for gate, values in zip(genome.gates, values_before):
        assert gate.target == _other(target)
        assert list(gate.parameters.keys()) == list(gate.specs.parameters)
        assert list(gate.parameters.values()) == values


@pytest.mark.parametrize("target", _TARGETS)
def test_retarget_reverses_output_qubits(target: str) -> None:
    """Crossing backends reverses the output-qubit order.

    Args:
        target: The backend the genome starts on.
    """

    genome, _ = _build_genome(target, "deep")
    output_qubits = list(genome.output_qubits)

    genome.retarget(_other(target))

    assert genome.output_qubits == list(reversed(output_qubits))


@pytest.mark.parametrize("target", _TARGETS)
def test_retarget_to_same_target_is_a_no_op(target: str) -> None:
    """Retargeting to the genome's own backend changes nothing.

    Args:
        target: The backend the genome is on.
    """

    genome, _ = _build_genome(target, "deep")
    original = genome.to_dict()

    genome.retarget(target)

    assert genome.to_dict() == original


def test_retarget_rejects_unknown_target() -> None:
    """An unknown backend name raises ``ValueError``."""

    genome, _ = _build_genome("pennylane", "deep")

    with pytest.raises(ValueError):
        genome.retarget("cirq")


@pytest.mark.parametrize("complexity", _COMPLEXITIES)
@pytest.mark.parametrize("target", _TARGETS)
def test_retargeted_model_computes_the_same_outputs(
    target: str, complexity: str
) -> None:
    """A retargeted genome, rebuilt on the other backend, gives the same outputs.

    The genome carries a disabled parameterized gate and its encoder/decoder
    weights travel through ``to_dict``/``from_dict``, mirroring how
    ``visualize_rl --target`` loads a saved genome. As a sensitivity check, the
    same rebuild *without* the output-qubit reversal must disagree, so the test
    would catch a broken bit-order reconciliation.

    Args:
        target: The backend the genome starts on.
        complexity: The complexity level of the genome under test.
    """

    torch.manual_seed(0)
    genome, n_features = _build_genome(target, complexity)
    _disable_first_parameterized_gate(genome)
    genome.initialize_model()

    inputs = torch.rand(6, n_features, dtype=torch.float32)
    with torch.no_grad():
        expected = genome.forward(inputs)

    serialized = genome.to_dict()

    retargeted = CircuitGenome.from_dict(serialized)
    retargeted.retarget(_other(target))
    retargeted.initialize_model()
    with torch.no_grad():
        actual = retargeted.forward(inputs)

    assert torch.allclose(actual, expected, atol=1e-5)

    unreversed = CircuitGenome.from_dict(serialized)
    unreversed.retarget(_other(target))
    unreversed.output_qubits = list(reversed(unreversed.output_qubits))
    unreversed.output_indexes = list(reversed(unreversed.output_indexes))
    unreversed.initialize_model()
    with torch.no_grad():
        wrong_order = unreversed.forward(inputs)

    assert not torch.allclose(wrong_order, expected, atol=1e-5)


def test_active_parameters_skip_disabled_gates() -> None:
    """Only enabled gates' parameters are returned and written back with ``active_only``."""

    genome, _ = _build_genome("qiskit", "multi_param")
    _disable_first_parameterized_gate(genome)
    disabled = next(gate for gate in genome.gates if not gate.enabled)
    disabled_values = dict(disabled.parameters)

    active = genome.get_active_parameters_as_list()
    every = genome.get_parameters_as_list()
    assert len(active) == len(every) - len(disabled.parameters)

    new_values = [float(index) for index in range(len(active))]
    genome.set_parameters_from_list(new_values, active_only=True)

    assert genome.get_active_parameters_as_list() == new_values
    assert disabled.parameters == disabled_values


def test_qiskit_weights_match_active_parameters() -> None:
    """The qiskit quantum layer has exactly one weight per active gate parameter."""

    genome, _ = _build_genome("qiskit", "multi_param")
    _disable_first_parameterized_gate(genome)
    genome.initialize_model()

    quantum_weights = sum(
        parameter.numel()
        for name, parameter in genome.hybrid_model.named_parameters()
        if not name.startswith(("encoder", "decoder"))
    )

    assert quantum_weights == len(genome.get_active_parameters_as_list())
