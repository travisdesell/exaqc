import math

from src.circuits.gate_specifications import GateSpecification, GateSpecifications

#: Measurement period of an angle whose shift by one turn is a global phase or exact.
_TWO_PI = 2.0 * math.pi
#: Measurement period of a controlled rotation, whose shift by one turn is a relative phase.
_FOUR_PI = 4.0 * math.pi

pennylane_gate_specifications = GateSpecifications(target="pennylane")

# ======================================================
# Multi-controlled / controlled gates (native PL)
# ======================================================
pennylane_gate_specifications["ccx"] = GateSpecification(
    name="Toffoli",
    qubits=["control_qubit1", "control_qubit2", "target_qubit"],
    pennylane_op="Toffoli",
)

pennylane_gate_specifications["ccz"] = GateSpecification(
    name="CCZ",
    qubits=["control_qubit1", "control_qubit2", "target_qubit"],
    pennylane_op="CCZ",
)

pennylane_gate_specifications["ch"] = GateSpecification(
    name="Controlled Hadamard",
    qubits=["control_qubit", "target_qubit"],
    pennylane_op="CH",
)

pennylane_gate_specifications["cx"] = GateSpecification(
    cnot_count=1,
    rot_count=0,
    name="Controlled X",
    qubits=["control_qubit", "target_qubit"],
    pennylane_op="CNOT",
)

pennylane_gate_specifications["cy"] = GateSpecification(
    cnot_count=1,
    rot_count=0,
    name="Controlled Y",
    qubits=["control_qubit", "target_qubit"],
    pennylane_op="CY",
)

pennylane_gate_specifications["cz"] = GateSpecification(
    cnot_count=1,
    rot_count=0,
    name="Controlled Z",
    qubits=["control_qubit", "target_qubit"],
    pennylane_op="CZ",
)

pennylane_gate_specifications["cswap"] = GateSpecification(
    name="Controlled SWAP (Fredkin)",
    qubits=["control_qubit", "target_qubit1", "target_qubit2"],
    pennylane_op="CSWAP",
)

# ======================================================
# Controlled parametric gates (native PL)
# ======================================================
pennylane_gate_specifications["cp"] = GateSpecification(
    cnot_count=2,
    rot_count=3,
    name="Controlled Phase",
    qubits=["control_qubit", "target_qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="ControlledPhaseShift",
)

pennylane_gate_specifications["crx"] = GateSpecification(
    cnot_count=2,
    rot_count=2,
    name="Controlled RX",
    qubits=["control_qubit", "target_qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _FOUR_PI},
    pennylane_op="CRX",
)

pennylane_gate_specifications["cry"] = GateSpecification(
    cnot_count=2,
    rot_count=2,
    name="Controlled RY",
    qubits=["control_qubit", "target_qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _FOUR_PI},
    pennylane_op="CRY",
)

pennylane_gate_specifications["crz"] = GateSpecification(
    cnot_count=2,
    rot_count=2,
    name="Controlled RZ",
    qubits=["control_qubit", "target_qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _FOUR_PI},
    pennylane_op="CRZ",
)

# ======================================================
# Controlled / single-qubit decompositions (needs_validation)
# ======================================================
pennylane_gate_specifications["cs"] = GateSpecification(
    cnot_count=2,
    rot_count=3,
    name="Controlled S",
    qubits=["control_qubit", "target_qubit"],
    needs_validation=True,
)

pennylane_gate_specifications["csdg"] = GateSpecification(
    cnot_count=2,
    rot_count=3,
    name="Controlled S^dagger",
    qubits=["control_qubit", "target_qubit"],
    needs_validation=True,
)

pennylane_gate_specifications["csx"] = GateSpecification(
    name="Controlled sqrt X",
    qubits=["control_qubit", "target_qubit"],
    needs_validation=True,
)

pennylane_gate_specifications["cu"] = GateSpecification(
    cnot_count=2,
    rot_count=6,
    name="Controlled U",
    qubits=["control_qubit", "target_qubit"],
    parameters=["theta", "phi", "lam", "gamma"],
    parameter_periods={
        "theta": _FOUR_PI,
        "phi": _TWO_PI,
        "lam": _TWO_PI,
        "gamma": _TWO_PI,
    },
    needs_validation=True,
)

pennylane_gate_specifications["dcx"] = GateSpecification(
    cnot_count=2,
    rot_count=0,
    name="Double CNOT",
    qubits=["qubit1", "qubit2"],
    needs_validation=True,
)

pennylane_gate_specifications["ecr"] = GateSpecification(
    cnot_count=4,
    rot_count=2,
    name="Echoed Cross-Resonance",
    qubits=["qubit1", "qubit2"],
    needs_validation=True,
)

pennylane_gate_specifications["rccx"] = GateSpecification(
    cnot_count=3,
    rot_count=0,
    name="Simplified Toffoli (Margolus)",
    qubits=["control_qubit1", "control_qubit2", "target_qubit"],
    needs_validation=True,
)

pennylane_gate_specifications["rcccx"] = GateSpecification(
    cnot_count=8,
    rot_count=0,
    name="Simplified 3-Controlled Toffoli",
    qubits=["control_qubit1", "control_qubit2", "control_qubit3", "target_qubit"],
    needs_validation=True,
)

# ======================================================
# Multi-controlled gates
# ======================================================
pennylane_gate_specifications["mcx"] = GateSpecification(
    name="Multi-Controlled X",
    qubits=["control_qubits...", "target_qubit"],
    pennylane_op="MultiControlledX",
)

pennylane_gate_specifications["mcp"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="Multi-Controlled Phase",
    qubits=["control_qubits...", "target_qubit"],
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    needs_validation=True,
)

pennylane_gate_specifications["mcrx"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="Multi-Controlled X Rotation",
    qubits=["control_qubits...", "target_qubit"],
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    needs_validation=True,
)

pennylane_gate_specifications["mcry"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="Multi-Controlled Y Rotation",
    qubits=["control_qubits...", "target_qubit"],
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    needs_validation=True,
)

pennylane_gate_specifications["mcrz"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="Multi-Controlled Z Rotation",
    qubits=["control_qubits...", "target_qubit"],
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    needs_validation=True,
)

# ======================================================
# Single-qubit standard gates
# ======================================================
pennylane_gate_specifications["h"] = GateSpecification(
    name="Hadamard",
    qubits=["qubit"],
    pennylane_op="Hadamard",
)

pennylane_gate_specifications["id"] = GateSpecification(
    name="Identity",
    qubits=["qubit"],
    pennylane_op="Identity",
    needs_validation=True,  # doesn't need validaiton but also doesn't make sense to use
)

pennylane_gate_specifications["x"] = GateSpecification(
    name="X",
    qubits=["qubit"],
    pennylane_op="PauliX",
)

pennylane_gate_specifications["y"] = GateSpecification(
    name="Y",
    qubits=["qubit"],
    pennylane_op="PauliY",
)

pennylane_gate_specifications["z"] = GateSpecification(
    name="Z",
    qubits=["qubit"],
    pennylane_op="PauliZ",
)

pennylane_gate_specifications["s"] = GateSpecification(
    name="S",
    qubits=["qubit"],
    pennylane_op="S",
)

pennylane_gate_specifications["sdg"] = GateSpecification(
    name="S-adjoint",
    qubits=["qubit"],
    needs_validation=True,  # use decomposition
)

pennylane_gate_specifications["t"] = GateSpecification(
    name="T",
    qubits=["qubit"],
    pennylane_op="T",
)

pennylane_gate_specifications["tdg"] = GateSpecification(
    name="T-adjoint",
    qubits=["qubit"],
    needs_validation=True,  # use decomposition
)

pennylane_gate_specifications["sx"] = GateSpecification(
    name="sqrt X",
    qubits=["qubit"],
    pennylane_op="SX",
)

pennylane_gate_specifications["sxdg"] = GateSpecification(
    name="inverse sqrt X",
    qubits=["qubit"],
    needs_validation=True,
)

# ======================================================
# Parametric single-qubit rotations
# ======================================================
pennylane_gate_specifications["rx"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RX",
    qubits=["qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="RX",
)

pennylane_gate_specifications["ry"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RY",
    qubits=["qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="RY",
)

pennylane_gate_specifications["rz"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RZ",
    qubits=["qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="RZ",
)

pennylane_gate_specifications["r"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="R",
    qubits=["qubit"],
    parameters=["theta", "phi"],
    parameter_periods={"theta": _TWO_PI, "phi": _TWO_PI},
    needs_validation=True,
)

pennylane_gate_specifications["rv"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RV",
    qubits=["qubit"],
    parameters=["vx", "vy", "vz"],
    parameter_periods={"vx": None, "vy": None, "vz": None},
    needs_validation=True,
)

# ======================================================
# Two-qubit parametric gates
# ======================================================
pennylane_gate_specifications["rxx"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RXX",
    qubits=["qubit1", "qubit2"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="IsingXX",
)

pennylane_gate_specifications["ryy"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RYY",
    qubits=["qubit1", "qubit2"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="IsingYY",
)

pennylane_gate_specifications["rzz"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RZZ",
    qubits=["qubit1", "qubit2"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="IsingZZ",
)

pennylane_gate_specifications["rzx"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RZX",
    qubits=["qubit1", "qubit2"],
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    needs_validation=True,
)

# ======================================================
# iSWAP and SWAP
# ======================================================
pennylane_gate_specifications["iswap"] = GateSpecification(
    name="iSWAP",
    qubits=["qubit1", "qubit2"],
    pennylane_op="ISWAP",
)

pennylane_gate_specifications["swap"] = GateSpecification(
    cnot_count=3,
    rot_count=0,
    name="SWAP",
    qubits=["qubit1", "qubit2"],
    pennylane_op="SWAP",
)

# ======================================================
# Phase / U family
# ======================================================
pennylane_gate_specifications["p"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="Phase",
    qubits=["qubit"],
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    pennylane_op="PhaseShift",
)

pennylane_gate_specifications["u"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="U",
    qubits=["qubit"],
    parameters=["theta", "phi", "delta"],
    parameter_periods={"theta": _TWO_PI, "phi": _TWO_PI, "delta": _TWO_PI},
    pennylane_op="U3",
)
