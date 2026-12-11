"""Tests for period-aware weight initialization and Gaussian mutation.

``np.random.normal`` is patched rather than seeded. The global NumPy generator
is shared with later tests.
"""

from __future__ import annotations

import math

import pytest

from src.circuits.circuit import CircuitGenome
from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications
from src.circuits.registers import expand_registers
from src.evolution.mutation import add_gate, mutate_all_weights, mutate_some_weights

_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi


def _genome(
    method_name: str,
    values: list[float],
    enabled: bool = True,
) -> CircuitGenome:
    """Returns a Qiskit genome containing one gate with ``values``.

    Args:
        method_name: Qiskit gate method name.
        values: Parameter values in specification order.
        enabled: Whether the inserted gate is enabled.

    Returns:
        A genome whose only gate is ``method_name``.
    """

    specification = qiskit_gate_specifications[method_name]
    qubits = [("q", index) for index in range(specification.n_qubits)]
    parameters = {name: value for name, value in zip(specification.parameters, values)}
    genome = CircuitGenome(
        genome_number=1,
        target="qiskit",
        input_qubits=expand_registers({"q": specification.n_qubits}),
        metadata={},
    )
    genome.add_gate(
        depth=0.5,
        method_name=method_name,
        qubits=qubits,
        parameters=parameters,
    )
    genome.gates[0].enabled = enabled
    return genome


def _in_domain(value: float, period: float) -> bool:
    """Returns whether ``value`` lies in ``[-period/2, period/2)``.

    Args:
        value: A sampled angle.
        period: The parameter's period.

    Returns:
        ``True`` when ``value`` is inside the half-open fundamental domain.
    """

    half = period / 2.0
    return -half <= value < half


def test_add_gate_samples_each_parameter_in_its_domain() -> None:
    """Initialization uses ``4π`` for controlled rotations and ``2π`` for the rest.

    ``cu`` is the mixed case: ``theta`` is wider than ``phi``.
    """

    draws = 30
    for _ in range(draws):
        crx = CircuitGenome(
            genome_number=1,
            target="qiskit",
            input_qubits=expand_registers({"q": 2}),
            metadata={},
        )
        assert add_gate(qiskit_gate_specifications["crx"], crx) is True
        assert _in_domain(crx.gates[0].parameters["theta"], _FOUR_PI)

        rx = CircuitGenome(
            genome_number=1,
            target="qiskit",
            input_qubits=expand_registers({"q": 1}),
            metadata={},
        )
        assert add_gate(qiskit_gate_specifications["rx"], rx) is True
        assert _in_domain(rx.gates[0].parameters["theta"], _TWO_PI)

        cu = CircuitGenome(
            genome_number=1,
            target="qiskit",
            input_qubits=expand_registers({"q": 2}),
            metadata={},
        )
        assert add_gate(qiskit_gate_specifications["cu"], cu) is True
        assert _in_domain(cu.gates[0].parameters["theta"], _FOUR_PI)
        assert _in_domain(cu.gates[0].parameters["phi"], _TWO_PI)


def test_mutate_some_weights_resamples_inside_the_parameter_domain() -> None:
    """Replacing a ``CRX`` angle stays inside ``[-2π, 2π)``."""

    genome = _genome("crx", [0.2])
    assert mutate_some_weights(genome, percentage=1.0) is True
    assert _in_domain(genome.gates[0].parameters["theta"], _FOUR_PI)


def test_small_step_across_pi_does_not_fold_a_controlled_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``π - 0.01`` plus ``0.02`` stays ``π + 0.01`` for ``CRX``.

    The old ``2π`` fold stored ``-π + 0.01``, which is a different controlled
    rotation.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.02)
    genome = _genome("crx", [math.pi - 0.01])
    assert mutate_all_weights(genome) is True
    assert genome.gates[0].parameters["theta"] == pytest.approx(math.pi + 0.01)


def test_small_step_across_pi_wraps_a_single_qubit_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same step on ``RX`` lands on the ``2π`` representative ``-π + 0.01``.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.02)
    genome = _genome("rx", [math.pi - 0.01])
    assert mutate_all_weights(genome) is True
    assert genome.gates[0].parameters["theta"] == pytest.approx(-math.pi + 0.01)


def test_a_step_larger_than_one_period_lands_in_the_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One subtraction of ``2π`` is not enough when the noise exceeds one period.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
    """

    monkeypatch.setattr(
        "src.evolution.mutation.np.random.normal",
        lambda scale: 10.0 * math.pi + 0.4,
    )
    crx = _genome("crx", [0.0])
    assert mutate_all_weights(crx) is True
    assert _in_domain(crx.gates[0].parameters["theta"], _FOUR_PI)
    assert crx.gates[0].parameters["theta"] == pytest.approx(-_FOUR_PI / 2.0 + 0.4)

    rx = _genome("rx", [0.0])
    assert mutate_all_weights(rx) is True
    assert _in_domain(rx.gates[0].parameters["theta"], _TWO_PI)
    assert rx.gates[0].parameters["theta"] == pytest.approx(0.4)


def test_mutate_all_weights_updates_a_disabled_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabled gates are still perturbed, and they stay disabled.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.1)
    genome = _genome("rx", [0.2], enabled=False)
    assert mutate_all_weights(genome) is True
    assert genome.gates[0].enabled is False
    assert genome.gates[0].parameters["theta"] == pytest.approx(0.3)
