import math

from src.circuits.gate_specifications import GateSpecification, GateSpecifications

#: Measurement period of an angle whose shift by one turn is a global phase or exact.
_TWO_PI = 2.0 * math.pi
#: Measurement period of a controlled rotation, whose shift by one turn is a relative phase.
_FOUR_PI = 4.0 * math.pi

qiskit_gate_specifications = GateSpecifications(target="qiskit")
qiskit_gate_specifications["ccx"] = GateSpecification(
    name="Toffoli", qubits=["control_qubit1", "control_qubit2", "target_qubit"]
)

qiskit_gate_specifications["ccz"] = GateSpecification(
    name="Symmetric",
    qubits=["control_qubit1", "control_qubit2", "target_qubit"],
)

qiskit_gate_specifications["ch"] = GateSpecification(
    name="Controlled Hadamard",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cp"] = GateSpecification(
    cnot_count=2,
    rot_count=3,
    name="Controlled Phase",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["crx"] = GateSpecification(
    cnot_count=2,
    rot_count=2,
    name="Controlled RX",
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cry"] = GateSpecification(
    cnot_count=2,
    rot_count=2,
    name="Controlled RY",
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["crz"] = GateSpecification(
    cnot_count=2,
    rot_count=2,
    name="Controlled RZ",
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cs"] = GateSpecification(
    cnot_count=2,
    rot_count=3,
    name="Controlled S",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["csdg"] = GateSpecification(
    cnot_count=2,
    rot_count=3,
    name="Controlled S^dagger",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cswap"] = GateSpecification(
    name="Controlled SWAP (Fredkin)",
    qubits=["control_qubit", "target_qubit1", "target_qubit2"],
)

qiskit_gate_specifications["csx"] = GateSpecification(
    name="Controlled sqrt X",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cu"] = GateSpecification(
    cnot_count=2,
    rot_count=6,
    name="Controlled U",
    parameters=["theta", "phi", "lam", "gamma"],
    parameter_periods={
        "theta": _FOUR_PI,
        "phi": _TWO_PI,
        "lam": _TWO_PI,
        "gamma": _TWO_PI,
    },
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cx"] = GateSpecification(
    cnot_count=1,
    rot_count=0,
    name="Controlled X",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cy"] = GateSpecification(
    cnot_count=1,
    rot_count=0,
    name="Controlled Y",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["cz"] = GateSpecification(
    cnot_count=1,
    rot_count=0,
    name="Controlled Z",
    qubits=["control_qubit", "target_qubit"],
)

qiskit_gate_specifications["dcx"] = GateSpecification(
    cnot_count=2,
    rot_count=0,
    name="Double CNOT",
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["ecr"] = GateSpecification(
    cnot_count=4,
    rot_count=2,
    name="Echoed Cross-Resonance",
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["h"] = GateSpecification(
    name="Hadamard",
    qubits=["qubit"],
)

qiskit_gate_specifications["id"] = GateSpecification(
    name="Identity",
    qubits=["qubit"],
    needs_validation=True,  # doesn't need validation but doesnt make sense to use
)

qiskit_gate_specifications["iswap"] = GateSpecification(
    name="iSWAP",
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["mcp"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    needs_validation=True,
    name="Multi-Controlled Phase",
    parameters=["lam"],
    parameter_periods={"lam": _TWO_PI},
    qubits=["control_qubits...", "target_qubit"],
)

qiskit_gate_specifications["mcrx"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    needs_validation=True,
    name="Multi-Controlled X Rotation",
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    qubits=["q_controls...", "q_target"],
)

qiskit_gate_specifications["mcry"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    needs_validation=True,
    name="Multi-Controlled Y Rotation",
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    qubits=["q_controls...", "q_target"],
)

qiskit_gate_specifications["mcrz"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    needs_validation=True,
    name="Multi-Controlled Z Rotation",
    parameters=["theta"],
    parameter_periods={"theta": _FOUR_PI},
    qubits=["q_controls...", "q_target"],
)

qiskit_gate_specifications["mcx"] = GateSpecification(
    needs_validation=True,
    name="Multi-Controlled X",
    parameters=["theta"],
    parameter_periods={"theta": None},
    qubits=["control_qubits...", "target_qubit"],
)

qiskit_gate_specifications["ms"] = GateSpecification(
    cnot_count=2,
    rot_count=5,
    needs_validation=True,
    name="Mølmer–Sørensen",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubits..."],
)

qiskit_gate_specifications["p"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="Phase",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit"],
)

qiskit_gate_specifications["pauli"] = GateSpecification(
    needs_validation=True,
    name="Pauli",
    parameters=["pauli_string"],
    parameter_periods={"pauli_string": None},
    qubits=["qubits..."],
)

qiskit_gate_specifications["r"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="R",
    parameters=["theta", "phi"],
    parameter_periods={"theta": _TWO_PI, "phi": _TWO_PI},
    qubits=["qubit"],
)

qiskit_gate_specifications["rcccx"] = GateSpecification(
    cnot_count=8,
    rot_count=0,
    name="Simplified 3-Controlled Toffoli",
    qubits=["control_qubit1", "control_qubit2", "control_qubit3", "target_qubit"],
)

qiskit_gate_specifications["rccx"] = GateSpecification(
    cnot_count=3,
    rot_count=0,
    name="Simplified Toffoli (Margolus)",
    qubits=["control_qubit1", "control_qubit2", "target_qubit"],
)

qiskit_gate_specifications["rv"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RV",
    parameters=["vx", "vy", "vz"],
    parameter_periods={"vx": None, "vy": None, "vz": None},
    qubits=["qubit"],
    # qiskit's RVGate cannot be decomposed/transpiled while its parameters are
    # symbolic (unbound). Because this framework represents every trainable
    # gate parameter as an unbound ParameterVector weight, the parameter-shift
    # gradient during training fails with "The rv gate cannot be decomposed
    # with unbound parameters". Mark it as needing validation so it is excluded
    # from the usable gate set (matching the pennylane rv specification).
    needs_validation=True,
)

qiskit_gate_specifications["rx"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RX",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit"],
)

qiskit_gate_specifications["rxx"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RXX",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["ry"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RY",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit"],
)

qiskit_gate_specifications["ryy"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RYY",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["rz"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="RZ",
    parameters=["phi"],
    parameter_periods={"phi": _TWO_PI},
    qubits=["qubit"],
)

qiskit_gate_specifications["rzx"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RZX",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["rzz"] = GateSpecification(
    cnot_count=2,
    rot_count=1,
    name="RZZ",
    parameters=["theta"],
    parameter_periods={"theta": _TWO_PI},
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["s"] = GateSpecification(
    name="S",
    qubits=["qubit"],
)

qiskit_gate_specifications["sdg"] = GateSpecification(
    name="S-adjoint",
    qubits=["qubit"],
)

qiskit_gate_specifications["swap"] = GateSpecification(
    cnot_count=3,
    rot_count=0,
    name="SWAP",
    qubits=["qubit1", "qubit2"],
)

qiskit_gate_specifications["sx"] = GateSpecification(
    name="sqrt X",
    qubits=["qubit"],
)

qiskit_gate_specifications["sxdg"] = GateSpecification(
    name="inverse sqrt X",
    qubits=["qubit"],
)

qiskit_gate_specifications["t"] = GateSpecification(
    name="T",
    qubits=["qubit"],
)

qiskit_gate_specifications["tdg"] = GateSpecification(
    name="T-adjoint",
    qubits=["qubit"],
)

qiskit_gate_specifications["u"] = GateSpecification(
    cnot_count=0,
    rot_count=1,
    name="U",
    parameters=["theta", "phi", "lam"],
    parameter_periods={"theta": _TWO_PI, "phi": _TWO_PI, "lam": _TWO_PI},
    qubits=["qubit"],
)

qiskit_gate_specifications["x"] = GateSpecification(
    name="X",
    qubits=["qubit"],
)

qiskit_gate_specifications["y"] = GateSpecification(
    name="Y",
    qubits=["qubit"],
)

qiskit_gate_specifications["z"] = GateSpecification(
    name="z",
    qubits=["qubit"],
)


"""
print("\\begin{table}[h!]")
print("\\begin{tabular}{llll}")
print("\\hline")
print("\\textbf{Gate} & \\textbf{Method} & \\textbf{Qubits} & \\textbf{Parameters} \\\\")
print("\\hline")

for method_name, gate in sorted(qiskit_gate_specifications.items()):
    if not gate.needs_validation:
        name = gate.name.replace('^dagger', '\\textsuperscript{\\textdagger}')
        params = ''
        if gate.parameters is not None:
            params = ', '.join(gate.parameters)

        qubits = ', '.join(gate.qubits)
        qubits = qubits.replace('_', '\\_')

        print(f"{name} & {method_name} & {qubits} & {params} \\\\")
        print("\\hline")

print("\\hline")
print("\\end{tabular}")
print("\\caption{Available Qiskit gates, their qubits and parameters (if parameterized).}")
print("\\label{tab:qiskit_gates}")
print("\\end{table}")
"""
