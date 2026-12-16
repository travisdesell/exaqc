import inspect
import math

import pytest
import warnings

from qiskit import QuantumCircuit, QuantumRegister

from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications

_TWO_PI = 2.0 * math.pi
_FOUR_PI = 4.0 * math.pi

#: Period of every parameterized Qiskit gate, including gates excluded from search.
_EXPECTED_PERIODS: dict[str, dict[str, float | None]] = {
    "cp": {"theta": _TWO_PI},
    "crx": {"theta": _FOUR_PI},
    "cry": {"theta": _FOUR_PI},
    "crz": {"theta": _FOUR_PI},
    "cu": {"theta": _FOUR_PI, "phi": _TWO_PI, "lam": _TWO_PI, "gamma": _TWO_PI},
    "mcp": {"lam": _TWO_PI},
    "mcrx": {"theta": _FOUR_PI},
    "mcry": {"theta": _FOUR_PI},
    "mcrz": {"theta": _FOUR_PI},
    "mcx": {"theta": None},
    "ms": {"theta": _TWO_PI},
    "p": {"theta": _TWO_PI},
    "pauli": {"pauli_string": None},
    "r": {"theta": _TWO_PI, "phi": _TWO_PI},
    "rv": {"vx": None, "vy": None, "vz": None},
    "rx": {"theta": _TWO_PI},
    "rxx": {"theta": _TWO_PI},
    "ry": {"theta": _TWO_PI},
    "ryy": {"theta": _TWO_PI},
    "rz": {"phi": _TWO_PI},
    "rzx": {"theta": _TWO_PI},
    "rzz": {"theta": _TWO_PI},
    "u": {"theta": _TWO_PI, "phi": _TWO_PI, "lam": _TWO_PI},
}


@pytest.mark.parametrize("gate_method_name", qiskit_gate_specifications.keys())
def test_gate_specification(gate_method_name: str):
    """
    This uses python reflection to ensure that the gate specfications provided
    (gate method names, qubit and parameter arguments) are correct.

    Args:
        gate_method_name: is the qiskit gate method name that can be applied
            to the QuantumCircuit object.
    """
    print(f"testing gate: {gate_method_name}, type: {type(gate_method_name)}")

    specification = qiskit_gate_specifications[gate_method_name]

    print(f"gate specification: {specification}")

    if specification.needs_validation:
        # skip these for now
        warnings.warn(
            f"skipping gate {gate_method_name} ({specification.name}) that needs validation"
        )
        return

    # get the parameter args (if any) otherwise set to an empty list
    parameter_args = specification.parameters

    # create a register large enough for the gates input and
    # output qubits
    qubit_args = specification.qubits
    n_qubits = len(qubit_args)
    register = QuantumRegister(n_qubits, name="test")

    # create a quantum circuit with that register
    circuit = QuantumCircuit(register)

    gate_method = getattr(circuit, gate_method_name)

    # determine what the required argument names are. these should be the
    # names of any non-qubit parameters (if there are any) and the qubit
    # parameter names
    signature = inspect.getfullargspec(gate_method)

    print(f"method args: {signature.args}")
    print(f"method defaults: {signature.defaults}")

    required_args = []
    if signature.defaults is not None:
        n_defaults = len(signature.defaults)
        # remove the self arg, and any defaults at the end
        required_args = signature.args[1:-n_defaults]
    else:
        required_args = signature.args[1:]

    print(f"method required args: {required_args}")
    print(f"spec qubit args: {qubit_args}")
    print(f"spec param args: {parameter_args}")

    spec_args = parameter_args + qubit_args
    print(f"spec args: {spec_args}")

    # make sure the specification arguments match the required
    # method arguments for number of qubits and other parameters
    assert required_args == spec_args

    print()


def test_parameter_periods_cover_every_qiskit_parameter() -> None:
    """Every Qiskit parameter has the period from the registry audit.

    This includes gates with ``needs_validation=True``. The reflection test
    above skips those and also calls the backend method, which ``mcx``, ``rv``,
    and ``pauli`` cannot satisfy. A missing period must not default to ``2π``.
    """

    parameterized = {
        method_name
        for method_name, spec in qiskit_gate_specifications.items()
        if spec.parameters
    }
    assert parameterized == set(_EXPECTED_PERIODS)
    for method_name, spec in qiskit_gate_specifications.items():
        if not spec.parameters:
            assert spec.parameter_periods == {}
            continue
        assert spec.parameter_periods == _EXPECTED_PERIODS[method_name]
