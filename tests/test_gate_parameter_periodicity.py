"""Period arithmetic and one-gate unitary equivalence.

Unitaries are built by :meth:`src.circuits.gate.Gate.add_to_qiskit_circuit` and
:meth:`src.circuits.gate.Gate.add_to_pennylane_circuit`. A genome QNode is not
used: PennyLane circuit generation prepends the input encoding, so that unitary
is not the gate.
"""

from __future__ import annotations

import math

import numpy as np
import pennylane as qml
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Operator

from src.circuits.gate import Gate
from src.circuits.gate_specifications import GateSpecification
from src.circuits.pennylane_gate_specifications import pennylane_gate_specifications
from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications

_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi
_ABS = 1e-8


def _rotation(period: float) -> GateSpecification:
    """Returns a one-parameter specification with ``period``.

    Args:
        period: Angular period in radians.

    Returns:
        A specification named ``"rotation"`` with parameter ``theta``.
    """

    return GateSpecification(
        name="rotation",
        qubits=["qubit"],
        parameters=["theta"],
        parameter_periods={"theta": period},
    )


def _similarity(left: np.ndarray, right: np.ndarray) -> float:
    """Returns the normalized absolute trace overlap of two unitaries.

    Args:
        left: A square unitary.
        right: A unitary of the same shape.

    Returns:
        ``|Tr(left† right)| / dimension``. This is 1 when the unitaries differ
        by a global phase.
    """

    return float(abs(np.trace(left.conj().T @ right)) / left.shape[0])


def _qiskit_unitary(method_name: str, values: list[float]) -> np.ndarray:
    """Builds one Qiskit gate through EXAQC's binder and returns its matrix.

    Args:
        method_name: Qiskit gate method name.
        values: Parameter values in ``specs.parameters`` order.

    Returns:
        The complex matrix of that gate alone.
    """

    spec = qiskit_gate_specifications[method_name]
    qubits = [("q", index) for index in range(spec.n_qubits)]
    parameters = {name: float(value) for name, value in zip(spec.parameters, values)}
    gate = Gate(
        depth=0.5,
        method_name=method_name,
        qubits=qubits,
        parameters=parameters,
        target="qiskit",
    )
    registers = [
        QuantumRegister(1, name=f"q-{index}") for index in range(spec.n_qubits)
    ]
    circuit = QuantumCircuit(*registers)
    weights = ParameterVector("weights", len(values))
    gate.add_to_qiskit_circuit(
        {qubits[index]: registers[index] for index in range(spec.n_qubits)},
        circuit,
        weights,
        0,
    )
    bound = circuit.assign_parameters(
        {weights[index]: float(values[index]) for index in range(len(values))}
    )
    return np.asarray(Operator(bound).data, dtype=complex)


def _pennylane_unitary(method_name: str, values: list[float]) -> np.ndarray:
    """Builds one PennyLane gate through EXAQC's binder and returns its matrix.

    Args:
        method_name: PennyLane gate method name.
        values: Parameter values in ``specs.parameters`` order.

    Returns:
        The complex matrix of that gate alone.
    """

    spec = pennylane_gate_specifications[method_name]
    qubits = [("q", index) for index in range(spec.n_qubits)]
    parameters = {name: float(value) for name, value in zip(spec.parameters, values)}
    gate = Gate(
        depth=0.5,
        method_name=method_name,
        qubits=qubits,
        parameters=parameters,
        target="pennylane",
    )
    with qml.tape.QuantumTape() as tape:
        gate.add_to_pennylane_circuit(qubits, [float(value) for value in values], 0)
    return np.asarray(
        qml.matrix(tape, wire_order=list(range(spec.n_qubits))), dtype=complex
    )


def test_wrap_is_half_open_and_idempotent() -> None:
    """Wrapping lands in ``[-T/2, T/2)`` and does not move a value already there."""

    spec = _rotation(_TWO_PI)
    assert spec.wrap_parameter("theta", _TWO_PI / 2.0) == pytest.approx(-_TWO_PI / 2.0)
    assert spec.wrap_parameter("theta", _TWO_PI) == pytest.approx(0.0)
    assert spec.wrap_parameter("theta", -3.0 * math.pi) == pytest.approx(-math.pi)
    assert spec.wrap_parameter("theta", 3.0 * math.pi) == pytest.approx(-math.pi)
    inside = 1.25
    wrapped = spec.wrap_parameter("theta", inside)
    assert wrapped == pytest.approx(inside)
    assert spec.wrap_parameter("theta", wrapped) == pytest.approx(wrapped)
    assert -math.pi <= wrapped < math.pi


def test_four_pi_wrap_keeps_a_shift_of_two_pi() -> None:
    """A controlled-rotation period does not identify an angle with that angle plus ``2π``."""

    spec = _rotation(_FOUR_PI)
    angle = math.pi + 0.01
    assert spec.wrap_parameter("theta", angle) == pytest.approx(angle)
    assert spec.wrap_parameter("theta", angle + _FOUR_PI) == pytest.approx(angle)
    assert spec.wrap_parameter("theta", angle - _TWO_PI) == pytest.approx(
        angle - _TWO_PI
    )


def test_displacement_is_the_signed_short_step() -> None:
    """Half a period picks the negative direction, and a full period is distance zero."""

    spec = _rotation(_TWO_PI)
    assert spec.parameter_displacement("theta", 0.0, math.pi) == pytest.approx(-math.pi)
    assert spec.parameter_displacement("theta", 0.3, 0.3 + _TWO_PI) == pytest.approx(
        0.0
    )
    assert spec.parameter_displacement(
        "theta", math.pi - 0.1, -math.pi + 0.1
    ) == pytest.approx(0.2)


def test_sample_parameter_stays_in_the_fundamental_domain() -> None:
    """Sampling uses ``random`` and returns a wrapped value."""

    spec = _rotation(_FOUR_PI)
    for _ in range(200):
        sample = spec.sample_parameter("theta")
        assert -_FOUR_PI / 2.0 <= sample < _FOUR_PI / 2.0


def test_missing_period_is_rejected() -> None:
    """A parameterized gate cannot omit its period map, and ``None`` cannot be wrapped."""

    with pytest.raises(ValueError, match="must match parameters"):
        GateSpecification(name="bare", qubits=["qubit"], parameters=["theta"])
    with pytest.raises(ValueError, match="must match parameters"):
        GateSpecification(
            name="extra",
            qubits=["qubit"],
            parameters=["theta"],
            parameter_periods={"theta": _TWO_PI, "phi": _TWO_PI},
        )
    with pytest.raises(ValueError, match="positive finite"):
        GateSpecification(
            name="bad",
            qubits=["qubit"],
            parameters=["theta"],
            parameter_periods={"theta": 0.0},
        )
    with pytest.raises(ValueError, match="must match parameters"):
        GateSpecification(
            name="idle",
            qubits=["qubit"],
            parameter_periods={"theta": _TWO_PI},
        )
    spec = GateSpecification(
        name="vector",
        qubits=["qubit"],
        parameters=["vx"],
        parameter_periods={"vx": None},
    )
    assert spec.get_parameter_period("vx") is None
    with pytest.raises(ValueError, match="no angular period"):
        spec.wrap_parameter("vx", 0.2)
    with pytest.raises(ValueError, match="no angular period"):
        spec.sample_parameter("vx")
    with pytest.raises(ValueError, match="no parameter"):
        spec.get_parameter_period("theta")


@pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
@pytest.mark.parametrize("method_name", ["crx", "cry", "crz"])
def test_controlled_rotation_period_is_four_pi(backend: str, method_name: str) -> None:
    """A controlled rotation shifted by ``2π`` is a different gate, and by ``4π`` is not.

    Args:
        backend: ``"qiskit"`` or ``"pennylane"``.
        method_name: Controlled-rotation method name.
    """

    build = _qiskit_unitary if backend == "qiskit" else _pennylane_unitary
    base = build(method_name, [0.3])
    assert _similarity(base, build(method_name, [0.3 + _TWO_PI])) == pytest.approx(
        0.0, abs=1e-6
    )
    assert _similarity(base, build(method_name, [0.3 + _FOUR_PI])) == pytest.approx(
        1.0, abs=_ABS
    )


@pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
@pytest.mark.parametrize("method_name", ["rx", "cp"])
def test_two_pi_gates_match_after_one_turn(backend: str, method_name: str) -> None:
    """``RX`` and controlled phase agree up to global phase after a shift of ``2π``.

    Args:
        backend: ``"qiskit"`` or ``"pennylane"``.
        method_name: ``"rx"`` or ``"cp"``.
    """

    build = _qiskit_unitary if backend == "qiskit" else _pennylane_unitary
    base = build(method_name, [0.3])
    assert _similarity(base, build(method_name, [0.3 + _TWO_PI])) == pytest.approx(
        1.0, abs=_ABS
    )


def test_qiskit_controlled_u_periods_differ_by_parameter() -> None:
    """Qiskit ``cu`` uses ``4π`` for ``theta`` and ``2π`` for the other three angles."""

    base = [0.3, 0.2, 0.4, 0.7]
    original = _qiskit_unitary("cu", base)
    theta = base.copy()
    theta[0] += _TWO_PI
    assert _similarity(original, _qiskit_unitary("cu", theta)) < 0.5
    theta[0] += _TWO_PI
    assert _similarity(original, _qiskit_unitary("cu", theta)) == pytest.approx(
        1.0, abs=_ABS
    )
    for index in (1, 2, 3):
        shifted = base.copy()
        shifted[index] += _TWO_PI
        assert _similarity(original, _qiskit_unitary("cu", shifted)) == pytest.approx(
            1.0, abs=_ABS
        )
