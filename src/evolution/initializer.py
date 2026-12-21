"""Startup circuit initializers for EXAQC.

The default search still mutates one empty seed. The entangled initializer
builds a graph-state circuit on every configured wire: ``RY(π/2)`` on each
wire, then ``CZ`` along a random spanning tree. Homologous seed gates share
innovation IDs across candidates, and unused reserved IDs stay unavailable to
later mutations.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import numpy as np
import pennylane as qml

from src.circuits.circuit import CircuitGenome
from src.circuits.gate import Gate
from src.circuits.gate_specifications import GateSpecifications
from src.circuits.pennylane_gate_specifications import (
    pennylane_gate_specifications,
)
from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications
from src.evolution.innovation import innovation_number_generator

#: Depth of the preparation rotations. Must lie in ``(0, 1)``.
_RY_DEPTH = 0.25
#: Depth of the entangling ``CZ`` gates, after the preparation layer.
_CZ_DEPTH = 0.75
#: ``RY(π/2)|0⟩`` prepares ``|+⟩``.
_PREPARATION_ANGLE = math.pi / 2.0


def circuit_wires(
    input_qubits: Sequence[tuple[str, int]],
    output_qubits: Sequence[tuple[str, int]],
) -> list[tuple[str, int]]:
    """Returns the sorted union of input and output wires.

    Args:
        input_qubits: Input wire identifiers.
        output_qubits: Output wire identifiers.

    Returns:
        Every distinct configured wire, in the same order ``CircuitGenome``
        uses.
    """

    wires = list(input_qubits)
    for qubit in output_qubits:
        if qubit not in wires:
            wires.append(qubit)
    wires.sort()
    return wires


def reserved_innovation_map(
    wires: Sequence[tuple[str, int]],
) -> dict[str, int]:
    """Assigns stable innovation IDs to every possible seed gate.

    Preparation IDs are keyed ``ry:<wire-index>``. Entangling IDs are keyed
    ``cz:<low>-<high>`` on the unordered wire pair, so ``CZ(a, b)`` and
    ``CZ(b, a)`` share one identifier.

    Args:
        wires: Sorted circuit wires.

    Returns:
        Mapping from gate key to innovation number, starting at 1.
    """

    mapping: dict[str, int] = {}
    next_id = 1
    for index in range(len(wires)):
        mapping[f"ry:{index}"] = next_id
        next_id += 1
    for left in range(len(wires)):
        for right in range(left + 1, len(wires)):
            mapping[f"cz:{left}-{right}"] = next_id
            next_id += 1
    return mapping


def reserved_innovation_max(mapping: dict[str, int]) -> int:
    """Returns the highest reserved innovation ID, or 0 if none are reserved.

    Args:
        mapping: Innovation map from :func:`reserved_innovation_map`.

    Returns:
        The largest reserved ID.
    """

    if not mapping:
        return 0
    return max(mapping.values())


def reserve_innovations(mapping: dict[str, int]) -> int:
    """Advances the shared innovation generator past every reserved ID.

    Args:
        mapping: Innovation map from :func:`reserved_innovation_map`.

    Returns:
        The reserved maximum, also stored on the generator.
    """

    reserved_max = reserved_innovation_max(mapping)
    innovation_number_generator.current_innovation_number = max(
        innovation_number_generator.current_innovation_number,
        reserved_max,
    )
    return reserved_max


def ry_parameter_name(target: str) -> str:
    """Returns the RY angle name used by ``target``.

    PennyLane stores the angle as ``phi``. Qiskit stores it as ``theta``.
    The entangled seed has to use the active backend's name, because gate
    construction only checks the parameter count.

    Args:
        target: Quantum backend, ``pennylane`` or ``qiskit``.

    Returns:
        The single RY parameter name from that backend's specification.

    Raises:
        ValueError: If ``target`` is unknown, or RY does not declare exactly
            one parameter.
    """

    if target == "pennylane":
        specifications = pennylane_gate_specifications
    elif target == "qiskit":
        specifications = qiskit_gate_specifications
    else:
        raise ValueError(
            f"unknown quantum target '{target}'; expected 'pennylane' or 'qiskit'"
        )

    parameters = list(specifications["ry"].parameters)
    if len(parameters) != 1:
        raise ValueError(
            f"{target} RY must declare exactly one parameter, found {parameters}"
        )
    return parameters[0]


def require_entangled_gates(gate_specifications: GateSpecifications) -> None:
    """Checks that the entangled initializer's gates are allowed.

    Args:
        gate_specifications: Gates the search may use.

    Returns:
        None.

    Raises:
        ValueError: If ``ry`` or ``cz`` is missing from the allowed set.
    """

    missing = [name for name in ("ry", "cz") if name not in gate_specifications.keys()]
    if missing:
        raise ValueError(
            "the entangled initializer requires gates "
            + ", ".join(missing)
            + " in the allowed gate set"
        )


def random_spanning_tree(
    n_wires: int, rng: random.Random | None = None
) -> list[tuple[int, int]]:
    """Draws a uniform random spanning tree on ``n_wires`` labeled wires.

    Args:
        n_wires: Number of wires. Must be at least 2.
        rng: Random source. ``None`` uses the module ``random`` generator.

    Returns:
        Unordered edges ``(low, high)`` with ``low < high``.

    Raises:
        ValueError: If ``n_wires`` is less than 2.
    """

    if n_wires < 2:
        raise ValueError("an entangled seed needs at least 2 wires")
    source = random if rng is None else rng
    if n_wires == 2:
        return [(0, 1)]

    prufer = [source.randrange(n_wires) for _ in range(n_wires - 2)]
    degree = [1] * n_wires
    for node in prufer:
        degree[node] += 1

    edges: list[tuple[int, int]] = []
    for node in prufer:
        leaf = min(index for index, value in enumerate(degree) if value == 1)
        left, right = (leaf, node) if leaf < node else (node, leaf)
        edges.append((left, right))
        degree[leaf] -= 1
        degree[node] -= 1
    leftover = [index for index, value in enumerate(degree) if value == 1]
    left, right = leftover[0], leftover[1]
    if left > right:
        left, right = right, left
    edges.append((left, right))
    return edges


def _reduced_purity(state: np.ndarray, n_wires: int, wire: int) -> float:
    """Returns the purity of one wire's reduced state.

    Args:
        state: Statevector of length ``2 ** n_wires``.
        n_wires: Number of wires.
        wire: Wire whose reduced state is formed.

    Returns:
        ``Tr(ρ^2)`` for that wire.
    """

    tensor = state.reshape([2] * n_wires)
    axes = [wire] + [index for index in range(n_wires) if index != wire]
    matrix = np.transpose(tensor, axes).reshape(2, -1)
    reduced = matrix @ matrix.conj().T
    return float(np.real(np.trace(reduced @ reduced)))


def seed_is_entangled(n_wires: int, edges: Sequence[tuple[int, int]]) -> bool:
    """Checks that the reference graph state is entangled on every wire.

    The reference input is the all-zero computational basis, before any data
    encoding. A connected tree of ``CZ`` gates after ``RY(π/2)`` should leave
    every single-wire reduced state mixed.

    Args:
        n_wires: Number of wires.
        edges: Tree edges on those wires.

    Returns:
        ``True`` when every wire's reduced state has purity below 1.
    """

    device = qml.device("default.qubit", wires=n_wires)

    @qml.qnode(device)
    def state() -> np.ndarray:
        """Prepares the reference graph state.

        Returns:
            The statevector.
        """

        for wire in range(n_wires):
            qml.RY(_PREPARATION_ANGLE, wires=wire)
        for left, right in edges:
            qml.CZ(wires=[left, right])
        return qml.state()

    vector = np.asarray(state())
    return all(
        _reduced_purity(vector, n_wires, wire) < 1.0 - 1e-8 for wire in range(n_wires)
    )


def build_entangled_seed(
    *,
    genome_number: int | None,
    target: str,
    input_qubits: Sequence[tuple[str, int]],
    output_qubits: Sequence[tuple[str, int]],
    innovation_map: dict[str, int],
    rng: random.Random | None = None,
) -> CircuitGenome:
    """Builds one entangled graph-state seed.

    Args:
        genome_number: Genome number to stamp, or ``None`` for an unnumbered
            child.
        target: Quantum backend, ``pennylane`` or ``qiskit``.
        input_qubits: Input wires.
        output_qubits: Output wires.
        innovation_map: Shared seed-gate IDs from
            :func:`reserved_innovation_map`.
        rng: Random source for the spanning tree. ``None`` uses ``random``.

    Returns:
        A genome holding the preparation and entangling gates.

    Raises:
        ValueError: If there are fewer than 2 wires, the reference state
            is not entangled, or ``target`` is not a known backend.
    """

    wires = circuit_wires(input_qubits, output_qubits)
    edges = random_spanning_tree(len(wires), rng)
    if not seed_is_entangled(len(wires), edges):
        raise ValueError("entangled initializer produced a non-entangled seed")

    ry_angle_name = ry_parameter_name(target)
    genome = CircuitGenome(
        genome_number=genome_number,
        target=target,
        input_qubits=list(input_qubits),
        output_qubits=list(output_qubits),
    )
    for index, wire in enumerate(wires):
        genome.add_existing_gate(
            Gate(
                depth=_RY_DEPTH,
                method_name="ry",
                qubits=[wire],
                parameters={ry_angle_name: _PREPARATION_ANGLE},
                innovation_number=innovation_map[f"ry:{index}"],
                target=target,
            )
        )
    for left, right in edges:
        genome.add_existing_gate(
            Gate(
                depth=_CZ_DEPTH,
                method_name="cz",
                qubits=[wires[left], wires[right]],
                parameters={},
                innovation_number=innovation_map[f"cz:{left}-{right}"],
                target=target,
            )
        )
    genome.metadata["initializer"] = "entangled"
    genome.metadata["seed_edges"] = [[left, right] for left, right in edges]
    genome.metadata["seed_wires"] = len(wires)
    return genome
