"""Unit tests for the Euclidean speciation distance."""

from __future__ import annotations

import math

import pytest
import torch

from src.circuits.circuit import CircuitGenome, Gate
from src.circuits.decoder import LinearDecoder
from src.circuits.encoder import IdentityEncoder, LinearEncoder
from src.circuits.registers import expand_registers
from src.evolution.compatibility_distance import (
    euclidean_distance,
    classical_parameter_distance,
)


def test_classical_distance_is_euclidean_and_empty_is_zero() -> None:
    """Aligned classical weights use an ordinary Euclidean length."""

    assert classical_parameter_distance([], []) == 0.0
    assert classical_parameter_distance([0.0, 3.0], [0.0, 0.0]) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="classical parameter counts"):
        classical_parameter_distance([1.0], [1.0, 2.0])


def _ry(innovation_number: int, enabled: bool, depth: float, phi: float) -> Gate:
    """Builds a pennylane ``ry`` gate.

    Args:
        innovation_number: Historical marking to stamp on the gate.
        enabled: Whether the gate is enabled.
        depth: Circuit depth in ``(0, 1)``.
        phi: The gate's angle, in radians.

    Returns:
        A single-parameter ``ry`` gate on wire ``('i', 0)``.
    """

    return Gate(
        depth=depth,
        method_name="ry",
        qubits=[("i", 0)],
        parameters={"phi": phi},
        innovation_number=innovation_number,
        target="pennylane",
        enabled=enabled,
    )


def _circuit(*gates: Gate) -> CircuitGenome:
    """Returns a pennylane genome containing ``gates`` and no classical stage.

    Args:
        gates: Gate records to insert.

    Returns:
        A genome with those gates.
    """

    genome = CircuitGenome(
        genome_number=1,
        input_qubits=expand_registers({"i": 2}),
        output_qubits=expand_registers({"i": 2}),
        target="pennylane",
    )
    for gate in gates:
        genome.add_existing_gate(gate)
    return genome


def _zeroed_linear(n_inputs: int, n_outputs: int, kind: str) -> torch.nn.Module:
    """Returns a linear encoder or decoder with every parameter set to zero.

    Args:
        n_inputs: Input width of the linear layer.
        n_outputs: Output width of the linear layer.
        kind: ``"encoder"`` or ``"decoder"``.

    Returns:
        The zeroed module.
    """

    module: torch.nn.Module
    if kind == "encoder":
        module = LinearEncoder(n_inputs, n_outputs)
    else:
        module = LinearDecoder(n_inputs, n_outputs)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.zero_()
    return module


def test_circuit_genome_distance_uses_enabled_angles_and_classical_weights() -> None:
    """A real genome ignores disabled gates and reads trained classical weights."""

    left_encoder = _zeroed_linear(2, 2, "encoder")
    right_encoder = _zeroed_linear(2, 2, "encoder")
    left_decoder = _zeroed_linear(2, 1, "decoder")
    right_decoder = _zeroed_linear(2, 1, "decoder")
    with torch.no_grad():
        right_decoder.layer.bias[0] = 1.0

    left = _circuit(_ry(1, True, 0.2, 0.0), _ry(9, False, 0.8, 1.25))
    right = _circuit(_ry(1, True, 0.3, math.pi))
    left.encoder = left_encoder
    left.decoder = left_decoder
    right.encoder = right_encoder
    right.decoder = right_decoder

    distance = euclidean_distance(
        left, right, "weights", w_encoder=0.0, w_circuit=0.5, w_decoder=0.5
    )
    # angle gap π, decoder bias gap 1, encoder identical
    assert distance == pytest.approx(0.5 * math.pi + 0.5)

    left.gates[1].parameters["phi"] = 9.0
    assert euclidean_distance(
        left, right, "weights", w_encoder=0.0, w_circuit=0.5, w_decoder=0.5
    ) == pytest.approx(distance)

    bare = _circuit(_ry(1, True, 0.2, 0.0))
    bare.encoder = IdentityEncoder(2, 2)
    bare.decoder = None
    assert bare.encoder_parameters() == []
    assert bare.decoder_parameters() == []
    assert euclidean_distance(bare, bare) == 0.0


def test_repeated_enabled_innovation_uses_the_shallowest_gate() -> None:
    """Parameter comparison keeps the enabled record of smallest depth."""

    genome = _circuit(
        _ry(3, True, 0.4, 1.5),
        _ry(3, True, 0.2, 0.25),
        _ry(3, False, 0.1, 9.0),
    )
    assert genome.enabled_circuit_coordinates() == {3: [("phi", 0.25, 2.0 * math.pi)]}


def test_different_gate_parameter_names_raise() -> None:
    """The same innovation with different parameter names is rejected."""

    other = CircuitGenome(
        genome_number=2,
        input_qubits=expand_registers({"i": 2}),
        output_qubits=expand_registers({"i": 2}),
        target="pennylane",
    )
    other.add_existing_gate(
        Gate(
            depth=0.3,
            method_name="u",
            qubits=[("i", 0)],
            parameters={"theta": 0.0, "phi": 0.0, "delta": 0.0},
            innovation_number=1,
            target="pennylane",
            enabled=True,
        )
    )
    left = _circuit(_ry(1, True, 0.2, 0.0))
    with pytest.raises(ValueError, match="parameters on one genome"):
        euclidean_distance(left, other, "weights", 0.0, 1.0, 0.0)


def _pennylane_gate(
    method_name: str,
    innovation_number: int,
    parameters: dict[str, float],
    depth: float,
) -> Gate:
    """Builds one pennylane gate on the ``i`` register.

    Args:
        method_name: Gate method name.
        innovation_number: Historical marking.
        parameters: Parameter values. Empty for a parameter-free gate.
        depth: Circuit depth in ``(0, 1)``.

    Returns:
        The gate, enabled.
    """

    qubits = [("i", 0)] if method_name in ("rx", "ry", "rz") else [("i", 0), ("i", 1)]
    return Gate(
        depth=depth,
        method_name=method_name,
        qubits=qubits,
        parameters=parameters,
        innovation_number=innovation_number,
        target="pennylane",
        enabled=True,
    )


def test_euclidean_example_counts_a_cnot_only_in_structure() -> None:
    """A one-sided CNOT counts in structure and both, and not in weights."""

    left = _circuit(
        _pennylane_gate("rx", 1, {"phi": 0.2}, 0.2),
        _pennylane_gate("cx", 4, {}, 0.5),
    )
    right = _circuit(_pennylane_gate("rx", 1, {"phi": 0.5}, 0.2))
    assert euclidean_distance(left, right, "structure") == pytest.approx(1.0)
    assert euclidean_distance(
        left, right, "weights", w_encoder=0.0, w_circuit=1.0, w_decoder=0.0
    ) == pytest.approx(0.3)
    assert euclidean_distance(
        left, right, "both", w_encoder=0.0, w_circuit=1.0, w_decoder=0.0
    ) == pytest.approx(math.sqrt(1.0 + 0.3**2))


def test_weights_mode_ignores_a_one_sided_parameter_free_gate() -> None:
    """Weights-only gives circuit distance 0 when only a CX differs."""

    left = _circuit(_pennylane_gate("cx", 4, {}, 0.5))
    right = _circuit()
    assert euclidean_distance(
        left, right, "weights", w_encoder=0.0, w_circuit=1.0, w_decoder=0.0
    ) == pytest.approx(0.0)
    assert euclidean_distance(left, right, "structure") == pytest.approx(1.0)
    assert euclidean_distance(
        left, right, "both", w_encoder=0.0, w_circuit=1.0, w_decoder=0.0
    ) == pytest.approx(1.0)


def test_euclidean_angle_gap_uses_each_parameters_period() -> None:
    """A 2π shift is zero for RX and 2π for CRX."""

    rx_zero = _circuit(_pennylane_gate("rx", 1, {"phi": 0.0}, 0.2))
    rx_turn = _circuit(_pennylane_gate("rx", 1, {"phi": 2.0 * math.pi}, 0.2))
    assert euclidean_distance(
        rx_zero, rx_turn, "weights", w_encoder=0.0, w_circuit=1.0, w_decoder=0.0
    ) == pytest.approx(0.0)

    crx_zero = _circuit(_pennylane_gate("crx", 7, {"phi": 0.0}, 0.2))
    crx_turn = _circuit(_pennylane_gate("crx", 7, {"phi": 2.0 * math.pi}, 0.2))
    assert euclidean_distance(
        crx_zero, crx_turn, "weights", w_encoder=0.0, w_circuit=1.0, w_decoder=0.0
    ) == pytest.approx(2.0 * math.pi)


def test_structure_mode_ignores_encoder_and_decoder() -> None:
    """Structure-only returns the presence distance and drops classical weights."""

    left = _circuit(_pennylane_gate("cx", 4, {}, 0.2))
    right = _circuit()
    left.encoder = _zeroed_linear(2, 2, "encoder")
    right.encoder = _zeroed_linear(2, 2, "encoder")
    with torch.no_grad():
        right.encoder.layer.bias[0] = 4.0
    assert euclidean_distance(
        left, right, "structure", w_encoder=1.0, w_circuit=0.0, w_decoder=0.0
    ) == pytest.approx(1.0)


def test_euclidean_weights_must_sum_to_one() -> None:
    """Weights and both reject a triple that does not sum to 1."""

    genome = _circuit()
    with pytest.raises(ValueError, match="sum to 1"):
        euclidean_distance(genome, genome, "both", 1.0, 1.0, 1.0)
    with pytest.raises(ValueError, match="circuit distance"):
        euclidean_distance(genome, genome, "jaccard")  # type: ignore[arg-type]
