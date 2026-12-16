"""Period arithmetic and one-gate unitary equivalence.

Unitaries are built by :meth:`src.circuits.gate.Gate.add_to_qiskit_circuit` and
:meth:`src.circuits.gate.Gate.add_to_pennylane_circuit`. A genome QNode is not
used: PennyLane circuit generation prepends the input encoding, so that unitary
is not the gate.
"""

from __future__ import annotations

import math
import random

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


@pytest.mark.parametrize(
    ("origin", "other", "expected"),
    [
        pytest.param(0.0, 1.5 * math.pi, 1.5 * math.pi, id="inside-half-period"),
        pytest.param(0.0, -1.5 * math.pi, -1.5 * math.pi, id="inside-negative"),
        pytest.param(0.0, 2.5 * math.pi, -1.5 * math.pi, id="past-half-period"),
        pytest.param(0.0, _TWO_PI + 0.3, -_TWO_PI + 0.3, id="two-pi-is-not-zero"),
        pytest.param(1.0, 1.0 + _TWO_PI - 0.3, _TWO_PI - 0.3, id="offset-origin"),
        pytest.param(6.0 * math.pi + 0.2, 0.0, _TWO_PI - 0.2, id="raw-origin"),
        pytest.param(0.0, _TWO_PI, -_TWO_PI, id="exact-half-period-tie"),
    ],
)
def test_four_pi_displacement_is_the_signed_short_step(
    origin: float, other: float, expected: float
) -> None:
    """A ``4π`` displacement differs from a ``2π`` one wherever the two can disagree.

    Every case is chosen so that wrapping the difference at ``2π`` instead of
    ``4π`` gives a different answer: for example ``D(0, 1.5π)`` is ``+1.5π`` on a
    ``4π`` period but ``-0.5π`` on a ``2π`` one, and ``D(0, 2π)`` is the
    half-period tie ``-2π`` rather than ``0``. The ``raw-origin`` case starts
    outside the fundamental domain, as an unwrapped trained value can.

    Args:
        origin: Reference angle.
        other: Angle to reach.
        expected: Signed shortest step on a ``4π`` period.
    """

    two_pi_answer = _rotation(_TWO_PI).parameter_displacement("theta", origin, other)
    assert not math.isclose(two_pi_answer, expected, abs_tol=1e-6)
    displacement = _rotation(_FOUR_PI).parameter_displacement("theta", origin, other)
    assert displacement == pytest.approx(expected, abs=1e-9)


def _displacement_cases() -> list[pytest.ParameterSet]:
    """Returns the specifications the displacement properties are checked on.

    Returns:
        Pytest parameters ``(spec, name)``: hand-built ``2π`` and ``4π``
        rotations, and the registered controlled rotations of both backends, so
        a registry entry that loses its ``4π`` period is caught here too.
    """

    return [
        pytest.param(_rotation(_TWO_PI), "theta", id="two-pi"),
        pytest.param(_rotation(_FOUR_PI), "theta", id="four-pi"),
        pytest.param(qiskit_gate_specifications["crx"], "theta", id="qiskit-crx"),
        pytest.param(pennylane_gate_specifications["crx"], "phi", id="pennylane-crx"),
    ]


@pytest.mark.parametrize(("spec", "name"), _displacement_cases())
def test_displacement_is_the_shortest_congruent_step(
    spec: GateSpecification, name: str
) -> None:
    """Random pairs give a step in ``[-T/2, T/2)`` that reaches the other angle.

    Angles are drawn up to ten periods from zero, because trained values are
    never wrapped. A value in ``[-T/2, T/2)`` that is congruent to
    ``other - origin`` modulo ``T`` is the shortest such step. Away from the
    half-period tie, swapping the angles negates the step.

    Args:
        spec: Specification whose period is used.
        name: Parameter name on ``spec``.
    """

    period = spec.get_parameter_period(name)
    assert period is not None
    half = period / 2.0
    rng = random.Random(1029)
    for _ in range(2000):
        origin = rng.uniform(-10.0 * period, 10.0 * period)
        other = rng.uniform(-10.0 * period, 10.0 * period)
        displacement = spec.parameter_displacement(name, origin, other)
        assert -half <= displacement < half
        turns = (origin + displacement - other) / period
        assert turns == pytest.approx(round(turns), abs=1e-9)
        if abs(abs(displacement) - half) > 1e-9:
            reverse = spec.parameter_displacement(name, other, origin)
            assert reverse == pytest.approx(-displacement, abs=1e-9)


def test_registered_controlled_rotations_use_a_four_pi_displacement() -> None:
    """The registry's controlled rotations measure distance on ``4π``, not ``2π``.

    ``D(0, 1.5π)`` is ``+1.5π`` on ``4π`` and ``-0.5π`` on ``2π``. Uncontrolled
    rotations keep the ``2π`` answer.
    """

    other = 1.5 * math.pi
    for registry, name in (
        (qiskit_gate_specifications, "theta"),
        (pennylane_gate_specifications, "phi"),
    ):
        for method_name in ("crx", "cry", "crz"):
            displacement = registry[method_name].parameter_displacement(
                name, 0.0, other
            )
            assert displacement == pytest.approx(1.5 * math.pi)
        rx_name = registry["rx"].parameters[0]
        assert registry["rx"].parameter_displacement(
            rx_name, 0.0, other
        ) == pytest.approx(-0.5 * math.pi)
    cu = qiskit_gate_specifications["cu"]
    assert cu.parameter_displacement("theta", 0.0, other) == pytest.approx(other)
    for name in ("phi", "lam", "gamma"):
        assert cu.parameter_displacement(name, 0.0, other) == pytest.approx(
            -0.5 * math.pi
        )


def test_values_just_inside_the_boundary_are_not_snapped() -> None:
    """A tolerance must not fold an angle that is still inside the interval.

    ``π - 5e-10`` is inside ``[-π, π)``. Treating it as the endpoint ``+π``
    stores ``-π`` and reverses a shortest step that is still shorter than
    half a period.
    """

    spec = _rotation(_TWO_PI)
    just_below = math.pi - 5.0e-10
    assert spec.wrap_parameter("theta", just_below) == pytest.approx(just_below)
    assert spec.wrap_parameter("theta", just_below) > 0.0
    just_above_lower = -math.pi + 5.0e-10
    assert spec.wrap_parameter("theta", just_above_lower) == pytest.approx(
        just_above_lower
    )
    just_outside_lower = -math.pi - 5.0e-10
    assert spec.wrap_parameter("theta", just_outside_lower) == pytest.approx(
        math.pi - 5.0e-10
    )

    wide = _rotation(_FOUR_PI)
    just_below_four = _FOUR_PI / 2.0 - 5.0e-10
    assert wide.wrap_parameter("theta", just_below_four) == pytest.approx(
        just_below_four
    )


def test_displacement_near_the_antipode_keeps_its_sign() -> None:
    """A step just shorter than half a period stays positive."""

    spec = _rotation(_TWO_PI)
    other = math.pi - 5.0e-10
    displacement = spec.parameter_displacement("theta", 0.0, other)
    assert displacement == pytest.approx(other)
    assert displacement > 0.0


def test_sample_parameter_draws_from_the_full_period(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sampling asks ``random.uniform`` for the whole fundamental domain.

    A draw inside ``[-2π, 2π)`` but outside ``[-π, π]`` must be kept. The old
    initialization range is a subset of the ``4π`` domain, so a bounds check
    alone would still pass if sampling never left ``[-π, π]``.
    """

    spec = _rotation(_FOUR_PI)
    outside_old_range = _FOUR_PI / 2.0 - 0.5
    seen: list[tuple[float, float]] = []

    def fake_uniform(low: float, high: float) -> float:
        seen.append((low, high))
        return outside_old_range

    monkeypatch.setattr("src.circuits.gate_specifications.random.uniform", fake_uniform)
    sample = spec.sample_parameter("theta")
    assert seen == [(-_FOUR_PI / 2.0, _FOUR_PI / 2.0)]
    assert sample == pytest.approx(outside_old_range)
    assert abs(sample) > math.pi


def test_sample_parameter_folds_the_exact_upper_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``random.uniform`` can return ``+T/2``, which is stored as ``-T/2``."""

    spec = _rotation(_TWO_PI)
    monkeypatch.setattr(
        "src.circuits.gate_specifications.random.uniform",
        lambda low, high: _TWO_PI / 2.0,
    )
    assert spec.sample_parameter("theta") == pytest.approx(-_TWO_PI / 2.0)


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
    for bad_period in (0.0, -1.0, math.inf, math.nan, True):
        with pytest.raises(ValueError, match="positive finite"):
            GateSpecification(
                name="bad",
                qubits=["qubit"],
                parameters=["theta"],
                parameter_periods={"theta": bad_period},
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
    rotation = _rotation(_TWO_PI)
    for bad_angle in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="not a finite real number"):
            rotation.wrap_parameter("theta", bad_angle)


def _active_parameter_cases() -> list[pytest.ParameterSet]:
    """Returns one case for every active parameterized coordinate.

    Returns:
        Pytest parameters ``(backend, method_name, index, period)``. Excluded
        gates are omitted: their periods are recorded, but their backends are
        not part of the search.
    """

    registries = {
        "qiskit": qiskit_gate_specifications,
        "pennylane": pennylane_gate_specifications,
    }
    cases: list[pytest.ParameterSet] = []
    for backend, registry in registries.items():
        for method_name, spec in registry.items():
            if spec.needs_validation or not spec.parameters:
                continue
            for index, name in enumerate(spec.parameters):
                period = spec.get_parameter_period(name)
                if period is None:
                    continue
                cases.append(
                    pytest.param(
                        backend,
                        method_name,
                        index,
                        period,
                        id=f"{backend}-{method_name}-{name}",
                    )
                )
    return cases


_BASE_ANGLES = (0.3, -0.4, 0.5, 0.2)


@pytest.mark.parametrize(
    ("backend", "method_name", "index", "period"), _active_parameter_cases()
)
def test_active_parameter_shift_matches_its_period(
    backend: str, method_name: str, index: int, period: float
) -> None:
    """Shifting one active parameter by its period preserves the gate up to phase.

    Other parameters stay fixed. A ``4π`` coordinate is also shifted by ``2π``,
    which must not be the same gate.

    Args:
        backend: ``"qiskit"`` or ``"pennylane"``.
        method_name: Gate method name.
        index: Position of the parameter in ``specs.parameters``.
        period: Declared period of that parameter.
    """

    registry = (
        qiskit_gate_specifications
        if backend == "qiskit"
        else pennylane_gate_specifications
    )
    build = _qiskit_unitary if backend == "qiskit" else _pennylane_unitary
    count = len(registry[method_name].parameters)
    base = list(_BASE_ANGLES[:count])
    original = build(method_name, base)
    shifted = base.copy()
    shifted[index] += period
    assert _similarity(original, build(method_name, shifted)) == pytest.approx(
        1.0, abs=_ABS
    )
    if math.isclose(period, _FOUR_PI):
        half_shift = base.copy()
        half_shift[index] += _TWO_PI
        assert _similarity(original, build(method_name, half_shift)) < 0.99
