"""Tests for evolving circuits on a restricted qubit topology (``--qubit_topology``)."""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from src.circuits.circuit import CircuitGenome
from src.circuits.pennylane_gate_specifications import pennylane_gate_specifications
from src.circuits.registers import expand_registers
from src.evolution.exaqc import EXAQC
from src.evolution.mutation import add_gate, qubit_swap
from src.evolution.qubit_topology import (
    QubitTopology,
    build_qubit_topology,
    qubit_topology_from_args,
)
from src.evolution.steady_state_population import SteadyStatePopulation


def _search(topology: QubitTopology | None, archive: Any = None) -> EXAQC:
    """Builds a purely quantum search on 4 input and 2 output qubits.

    Args:
        topology: The qubit topology, or None for the default.
        archive: The archive (or mock) the search records itself in.

    Returns:
        The search.
    """

    return EXAQC(
        gate_specifications=pennylane_gate_specifications,
        population=SteadyStatePopulation(
            max_population_size=4,
            compare=lambda a, b: a.fitness["loss"] - b.fitness["loss"],
        ),
        objective=lambda genome: None,
        initial_encoder=None,
        initial_decoder=None,
        hyperparameters={},
        mutation_strategy=["uniform", "1", "3"],
        parent_strategy=["uniform", "2", "3"],
        input_registers={"input": 4},
        output_registers={"input": 2},
        archive=archive,
        qubit_topology=topology,
    )


def _gate_groups(genome: CircuitGenome) -> list[tuple[int, ...]]:
    """Lists the qubits of each multi-qubit gate, enabled or not.

    Args:
        genome: The genome.

    Returns:
        The qubit positions each such gate acts on.
    """

    return [
        tuple(genome.qubits.index(qubit) for qubit in gate.qubits)
        for gate in genome.gates
        if len(gate.qubits) > 1
    ]


@pytest.mark.parametrize(
    "spec, n_qubits, pairs",
    [
        ("fully_connected", 3, [(0, 1), (0, 2), (1, 2)]),
        ("line", 4, [(0, 1), (1, 2), (2, 3)]),
        ("ring", 4, [(0, 1), (0, 3), (1, 2), (2, 3)]),
        ("ring", 2, [(0, 1)]),
        (
            "grid:2x3",
            6,
            [(0, 1), (0, 3), (1, 2), (1, 4), (2, 5), (3, 4), (4, 5)],
        ),
        ("1-0,1-2,1-3,0-1", 4, [(0, 1), (1, 2), (1, 3)]),
        ("line", 1, []),
    ],
)
def test_named_topologies_connect_the_expected_pairs(
    spec: str, n_qubits: int, pairs: list[tuple[int, int]]
) -> None:
    """Every form gives its sorted, unrepeated pairs.

    Args:
        spec: The ``--qubit_topology`` value.
        n_qubits: The circuit's qubit count.
        pairs: The expected pairs.
    """

    assert list(build_qubit_topology(spec, n_qubits).pairs) == pairs


@pytest.mark.parametrize(
    "spec, message",
    [
        ("star", "must be"),
        ("grid:2x3", "holds 6 qubits"),
        ("grid:4", "must look like"),
        ("0-1,1-4", "not a pair"),
        ("1-1", "not a pair"),
        ("0-1,2-3", "unconnected"),
        ("chip", "--noise_calibration"),
    ],
)
def test_unusable_topologies_are_rejected(spec: str, message: str) -> None:
    """A topology that cannot be built, or leaves qubits out, raises.

    Args:
        spec: The ``--qubit_topology`` value, for 4 qubits.
        message: Part of the expected error.
    """

    with pytest.raises(ValueError, match=message):
        build_qubit_topology(spec, 4)


def test_groups_are_connected_only_without_leaving_the_group() -> None:
    """Three qubits of a line count when adjacent, not when one is skipped."""

    line = build_qubit_topology("line", 4)
    assert line.connects([0]) and line.connects([2, 0, 1])
    assert not line.connects([0, 2]) and not line.connects([0, 1, 3])


@pytest.mark.parametrize("spec", ["line", "0-1,1-2,1-3"])
def test_mutation_only_joins_connected_qubits(spec: str) -> None:
    """However long a lineage is mutated, every multi-qubit gate stays connected.

    Args:
        spec: The ``--qubit_topology`` value.
    """

    random.seed(1)
    topology = build_qubit_topology(spec, 4)
    search = _search(topology)
    groups = []
    for _ in range(20):
        genome = search.initial_genome
        for _ in range(10):
            genome = search.mutate(genome, metadata={}, n_mutations=3)
        groups.extend(_gate_groups(genome))
    assert {len(group) for group in groups} >= {2, 3}
    assert all(topology.connects(group) for group in groups)
    # nothing the topology allows is lost
    assert {tuple(sorted(g)) for g in groups if len(g) == 2} == set(topology.pairs)


def test_disjoint_inputs_and_outputs_grow_across_a_line() -> None:
    """Teacher-style circuits place their first gate on the bridging pair."""

    line = build_qubit_topology("line", 4)
    genome = CircuitGenome(
        genome_number=1,
        target="pennylane",
        input_qubits=[("input", 0), ("input", 1)],
        output_qubits=[("input", 2), ("input", 3)],
    )
    cx = pennylane_gate_specifications["cx"]
    assert add_gate(cx, genome, topology=line)
    assert _gate_groups(genome) == [(1, 2)]


def test_a_gate_with_no_connected_swap_is_left_alone() -> None:
    """When no swap keeps a gate connected, nothing is added or disabled."""

    genome = CircuitGenome(
        genome_number=1,
        target="pennylane",
        input_qubits=expand_registers({"input": 3}),
    )
    genome.add_gate(
        depth=0.5, method_name="ccz", qubits=[("input", 0), ("input", 1), ("input", 2)]
    )
    assert not qubit_swap(genome, topology=build_qubit_topology("line", 3))
    assert len(genome.gates) == 1 and genome.gates[0].enabled


def test_the_default_draws_the_same_circuits_as_an_explicit_full_topology() -> None:
    """Connecting every pair changes nothing about a seeded search."""

    def circuits(topology: QubitTopology | None) -> list[list[tuple[str, list[Any]]]]:
        """Mutates a seeded lineage.

        Args:
            topology: The qubit topology, or None for the default.

        Returns:
            Each genome's gates, as method names and qubits.
        """
        random.seed(7)
        search = _search(topology)
        genome, drawn = search.initial_genome, []
        for _ in range(15):
            genome = search.mutate(genome, metadata={}, n_mutations=2)
            drawn.append([(g.method_name, list(g.qubits)) for g in genome.gates])
        return drawn

    assert circuits(None) == circuits(build_qubit_topology("fully_connected", 4))


def test_the_search_checks_and_records_its_topology() -> None:
    """The archive learns the pairs; a topology that cannot work is refused."""

    archive = MagicMock()
    _search(build_qubit_topology("line", 4), archive=archive)
    assert archive.set_run_info.call_args.kwargs["qubit_topology"] == {
        "name": "line",
        "pairs": [[0, 1], [1, 2], [2, 3]],
    }

    with pytest.raises(ValueError, match="describes 3 qubits"):
        _search(build_qubit_topology("line", 3))
    # wires 0 and 1 only meet through wire 2, which is neither input nor output
    with pytest.raises(ValueError, match="connects no input qubit"):
        build_qubit_topology("0-2,1-2", 3).validate_circuit(3, [0], [1])


def test_chip_topology_reads_the_chosen_qubits_connections(tmp_path: Path) -> None:
    """``chip`` connects the wires whose chip qubits are connected.

    Args:
        tmp_path: Where the fake chip's calibration is saved.
    """

    fake_provider = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from src.noise.calibration.backends import (
        fetch_raw_calibration,
        save_raw_calibration,
    )

    raw = fetch_raw_calibration(fake_provider.FakeTorino())
    calibration = str(save_raw_calibration(raw, tmp_path / "calibration"))
    args = argparse.Namespace(
        qubit_topology="chip", noise_calibration=calibration, noise_qubits="1,0,2"
    )
    # Torino connects 0-1 and 1-2; wire 0 sits on chip qubit 1
    assert qubit_topology_from_args(args, 3).pairs == ((0, 1), (0, 2))
