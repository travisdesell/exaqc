"""Tests for period-aware weight initialization and Gaussian mutation.

``np.random.normal`` and ``random.uniform`` are patched rather than seeded.
The global generators are shared with later tests.
"""

from __future__ import annotations

import math

import pytest

from src.circuits.circuit import CircuitGenome
from src.circuits.gate_specifications import GateSpecification, GateSpecifications
from src.circuits.pennylane_gate_specifications import pennylane_gate_specifications
from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications
from src.circuits.registers import expand_registers
from src.evolution.mutation import add_gate, mutate_all_weights, mutate_some_weights

_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi
_TARGETS = ("qiskit", "pennylane")
_REGISTRIES: dict[str, GateSpecifications] = {
    "qiskit": qiskit_gate_specifications,
    "pennylane": pennylane_gate_specifications,
}


def _registry(target: str) -> GateSpecifications:
    """Returns the gate registry for ``target``.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.

    Returns:
        That backend's gate specifications.
    """

    return _REGISTRIES[target]


def _specification(target: str, method_name: str) -> GateSpecification:
    """Returns one gate specification.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
        method_name: Gate method name.

    Returns:
        The specification for that gate.
    """

    return _registry(target)[method_name]


def _genome(
    target: str,
    method_name: str,
    values: list[float],
    enabled: bool = True,
    depth: float = 0.5,
) -> CircuitGenome:
    """Returns a genome containing one gate with ``values``.

    Args:
        target: ``"qiskit"`` or ``"pennylane"``.
        method_name: Gate method name.
        values: Parameter values in specification order.
        enabled: Whether the inserted gate is enabled.
        depth: Depth of the inserted gate.

    Returns:
        A genome whose only gate is ``method_name``.
    """

    specification = _specification(target, method_name)
    qubits = [("q", index) for index in range(specification.n_qubits)]
    parameters = {name: value for name, value in zip(specification.parameters, values)}
    genome = CircuitGenome(
        genome_number=1,
        target=target,
        input_qubits=expand_registers({"q": max(specification.n_qubits, 2)}),
        metadata={},
    )
    genome.add_gate(
        depth=depth,
        method_name=method_name,
        qubits=qubits,
        parameters=parameters,
    )
    genome.gates[-1].enabled = enabled
    return genome


def _angle(genome: CircuitGenome, method_name: str) -> str:
    """Returns the first parameter name of ``method_name`` on ``genome``.

    Args:
        genome: A genome that contains the gate.
        method_name: Gate method name.

    Returns:
        The parameter name.
    """

    gate = next(gate for gate in genome.gates if gate.method_name == method_name)
    return next(iter(gate.parameters))


def _value(genome: CircuitGenome, method_name: str) -> float:
    """Returns the first parameter value of ``method_name``.

    Args:
        genome: A genome that contains the gate.
        method_name: Gate method name.

    Returns:
        That parameter's value.
    """

    gate = next(gate for gate in genome.gates if gate.method_name == method_name)
    return float(gate.parameters[_angle(genome, method_name)])


def _record_uniform(
    monkeypatch: pytest.MonkeyPatch, drawn: float
) -> list[tuple[float, float]]:
    """Patches angle sampling to return ``drawn`` and record its bounds.

    Args:
        monkeypatch: Pytest fixture that replaces ``random.uniform``.
        drawn: The value every draw returns.

    Returns:
        The ``(low, high)`` pairs passed to ``random.uniform``, in call order.
    """

    calls: list[tuple[float, float]] = []

    def fake_uniform(low: float, high: float) -> float:
        calls.append((low, high))
        return drawn

    monkeypatch.setattr("src.circuits.gate_specifications.random.uniform", fake_uniform)
    return calls


@pytest.mark.parametrize("target", _TARGETS)
def test_add_gate_keeps_a_controlled_rotation_outside_the_old_interval(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A ``CRX`` sample of ``1.5π`` is kept, and the draw uses ``[-2π, 2π)``.

    Every value from the old ``[-π, π]`` draw is also inside ``[-2π, 2π)``, so
    a range check alone would not catch that bug.

    Args:
        monkeypatch: Pytest fixture that replaces ``random.uniform``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    drawn = 1.5 * math.pi
    calls = _record_uniform(monkeypatch, drawn)
    specification = _specification(target, "crx")
    genome = CircuitGenome(
        genome_number=1,
        target=target,
        input_qubits=expand_registers({"q": specification.n_qubits}),
        metadata={},
    )
    assert add_gate(specification, genome, depth=0.5) is True
    name = specification.parameters[0]
    assert calls == [(-_FOUR_PI / 2.0, _FOUR_PI / 2.0)]
    assert genome.gates[0].parameters[name] == pytest.approx(drawn)
    assert abs(float(genome.gates[0].parameters[name])) > math.pi


@pytest.mark.parametrize("target", _TARGETS)
def test_add_gate_samples_a_single_qubit_rotation_on_a_two_pi_interval(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """``RX`` asks ``random.uniform`` for ``[-π, π)``, not the ``4π`` interval.

    Args:
        monkeypatch: Pytest fixture that replaces ``random.uniform``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    calls = _record_uniform(monkeypatch, 0.4)
    specification = _specification(target, "rx")
    genome = CircuitGenome(
        genome_number=1,
        target=target,
        input_qubits=expand_registers({"q": specification.n_qubits}),
        metadata={},
    )
    assert add_gate(specification, genome, depth=0.5) is True
    assert calls == [(-_TWO_PI / 2.0, _TWO_PI / 2.0)]
    assert genome.gates[0].parameters[specification.parameters[0]] == pytest.approx(0.4)


def test_add_gate_uses_each_controlled_u_parameter_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Qiskit ``cu`` samples ``theta`` on ``4π`` and the other angles on ``2π``.

    A forced draw of ``1.5π`` stays on ``theta`` and is folded on ``phi``.

    Args:
        monkeypatch: Pytest fixture that replaces ``random.uniform``.
    """

    drawn = 1.5 * math.pi
    calls = _record_uniform(monkeypatch, drawn)
    specification = qiskit_gate_specifications["cu"]
    genome = CircuitGenome(
        genome_number=1,
        target="qiskit",
        input_qubits=expand_registers({"q": specification.n_qubits}),
        metadata={},
    )
    assert add_gate(specification, genome, depth=0.5) is True
    assert calls == [
        (-_FOUR_PI / 2.0, _FOUR_PI / 2.0),
        (-math.pi, math.pi),
        (-math.pi, math.pi),
        (-math.pi, math.pi),
    ]
    parameters = genome.gates[0].parameters
    assert parameters["theta"] == pytest.approx(drawn)
    assert parameters["phi"] == pytest.approx(drawn - _TWO_PI)


@pytest.mark.parametrize("target", _TARGETS)
def test_mutate_some_weights_keeps_a_sample_outside_the_old_interval(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """Replacing a ``CRX`` angle can store ``1.5π``, outside ``[-π, π]``.

    Args:
        monkeypatch: Pytest fixture that replaces ``random.uniform``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    drawn = 1.5 * math.pi
    calls = _record_uniform(monkeypatch, drawn)
    genome = _genome(target, "crx", [0.2])
    assert mutate_some_weights(genome, percentage=1.0) is True
    assert calls == [(-_FOUR_PI / 2.0, _FOUR_PI / 2.0)]
    assert _value(genome, "crx") == pytest.approx(drawn)


@pytest.mark.parametrize("target", _TARGETS)
def test_small_step_across_pi_does_not_fold_a_controlled_rotation(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """``π - 0.01`` plus ``0.02`` stays ``π + 0.01`` for ``CRX``.

    The old ``2π`` fold stored ``-π + 0.01``, which is a different controlled
    rotation.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.02)
    genome = _genome(target, "crx", [math.pi - 0.01])
    assert mutate_all_weights(genome) is True
    assert _value(genome, "crx") == pytest.approx(math.pi + 0.01)


@pytest.mark.parametrize("target", _TARGETS)
def test_small_step_across_pi_wraps_a_single_qubit_rotation(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """The same step on ``RX`` lands on the ``2π`` representative ``-π + 0.01``.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.02)
    genome = _genome(target, "rx", [math.pi - 0.01])
    assert mutate_all_weights(genome) is True
    assert _value(genome, "rx") == pytest.approx(-math.pi + 0.01)


@pytest.mark.parametrize("target", _TARGETS)
def test_a_step_larger_than_one_period_lands_in_the_domain(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """One subtraction of ``2π`` is not enough when the noise exceeds one period.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    monkeypatch.setattr(
        "src.evolution.mutation.np.random.normal",
        lambda scale: 10.0 * math.pi + 0.4,
    )
    crx = _genome(target, "crx", [0.0])
    assert mutate_all_weights(crx) is True
    assert _value(crx, "crx") == pytest.approx(-_FOUR_PI / 2.0 + 0.4)

    rx = _genome(target, "rx", [0.0])
    assert mutate_all_weights(rx) is True
    assert _value(rx, "rx") == pytest.approx(0.4)


@pytest.mark.parametrize("target", _TARGETS)
def test_mutate_all_weights_updates_a_disabled_gate(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """Disabled gates are still perturbed, and they stay disabled.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.1)
    genome = _genome(target, "rx", [0.2], enabled=False)
    gate = genome.gates[0]
    assert mutate_all_weights(genome) is True
    assert gate.enabled is False
    assert _value(genome, "rx") == pytest.approx(0.3)


def test_controlled_u_mutation_uses_each_parameter_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same noise leaves ``cu`` ``theta`` unfolded and folds the other angles.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.02)
    start = math.pi - 0.01
    genome = _genome("qiskit", "cu", [start, start, start, start])
    assert mutate_all_weights(genome) is True
    parameters = genome.gates[0].parameters
    assert parameters["theta"] == pytest.approx(math.pi + 0.01)
    for name in ("phi", "lam", "gamma"):
        assert parameters[name] == pytest.approx(-math.pi + 0.01)


@pytest.mark.parametrize("target", _TARGETS)
def test_unsupported_parameters_are_rejected_before_any_change(
    monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A rotation vector does not leave the earlier angles half-updated.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
        target: ``"qiskit"`` or ``"pennylane"``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.5)
    rx = _genome(target, "rx", [0.2], depth=0.3)
    rv = _genome(target, "rv", [0.1, 0.2, 0.3], depth=0.7)
    rx.add_existing_gate(rv.gates[0])
    with pytest.raises(ValueError, match="no angular period"):
        mutate_all_weights(rx)
    assert _value(rx, "rx") == pytest.approx(0.2)
    with pytest.raises(ValueError, match="no angular period"):
        mutate_some_weights(rx, percentage=1.0)
    assert _value(rx, "rx") == pytest.approx(0.2)


def test_a_pauli_string_is_rejected_before_it_is_added_to_noise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A string parameter raises ``ValueError`` and does not change an earlier angle.

    Adding the noise to a Pauli string would raise ``TypeError`` instead.

    Args:
        monkeypatch: Pytest fixture that replaces ``np.random.normal``.
    """

    monkeypatch.setattr("src.evolution.mutation.np.random.normal", lambda scale: 0.5)
    genome = _genome("qiskit", "rx", [0.2], depth=0.3)
    specification = qiskit_gate_specifications["pauli"]
    genome.add_gate(
        depth=0.7,
        method_name="pauli",
        qubits=[("q", 0)],
        parameters={"pauli_string": "XYZ"},
    )
    assert specification.get_parameter_period("pauli_string") is None
    with pytest.raises(ValueError, match="no angular period"):
        mutate_all_weights(genome)
    assert _value(genome, "rx") == pytest.approx(0.2)
