"""Which qubits of an evolved circuit are connected, and so may share a gate.

By default every pair of qubits is connected and the search may put a multi-qubit
gate on any of them. Given a sparser topology (``--qubit_topology``), the
mutations that choose a gate's qubits only choose groups the topology connects,
so the search never proposes a two-qubit gate a chip would have to route with
SWAPs. Crossover copies whole gates from parents, so it needs no change.

This is the connectivity between *qubits*; how an island search's *islands* are
connected is :mod:`src.evolution.topology`.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable
from dataclasses import dataclass

#: The default topology: every pair of qubits is connected.
FULLY_CONNECTED = "fully_connected"

#: The topology read from the chip in ``--noise_calibration`` / ``--noise_qubits``.
CHIP = "chip"

#: The forms ``--qubit_topology`` accepts, for help and error messages.
QUBIT_TOPOLOGY_FORMS = (
    "'fully_connected', 'line', 'ring', 'grid:<rows>x<columns>', 'chip' or a "
    "list of connected wires such as '0-1,1-2,1-3'"
)


@dataclass(frozen=True)
class QubitTopology:
    """The pairs of circuit qubits that may share a gate.

    Attributes:
        name: The ``--qubit_topology`` value it was built from.
        n_qubits: How many qubits the circuit has.
        pairs: The connected qubits, as ``(i, j)`` positions in the circuit's
            qubit list with ``i < j``, sorted and without repeats.
    """

    name: str
    n_qubits: int
    pairs: tuple[tuple[int, int], ...]

    @property
    def is_fully_connected(self) -> bool:
        """Reports whether every pair of qubits is connected.

        Returns:
            True if the topology restricts nothing.
        """

        return len(self.pairs) == self.n_qubits * (self.n_qubits - 1) // 2

    def connects(self, indexes: Iterable[int]) -> bool:
        """Reports whether a group of qubits is joined up by connected pairs.

        A gate on two qubits needs them connected directly. A gate on more
        needs each reachable from the others without leaving the group, e.g.
        qubits 0, 1 and 2 of a line.

        Args:
            indexes: The qubits, as positions in the circuit's qubit list.

        Returns:
            True if the group is connected; a single qubit always is.
        """

        remaining = set(indexes)
        if not remaining:
            return True
        frontier = [remaining.pop()]
        while frontier:
            qubit = frontier.pop()
            reached = {
                b if a == qubit else a
                for a, b in self.pairs
                if qubit in (a, b) and (b if a == qubit else a) in remaining
            }
            remaining -= reached
            frontier.extend(reached)
        return not remaining

    def validate_circuit(
        self, n_qubits: int, input_indexes: Iterable[int], output_indexes: Iterable[int]
    ) -> None:
        """Checks that a search can grow circuits on this topology.

        Gates are only added where they carry input information towards an
        output, so some input qubit must be an output qubit or be connected to
        one; otherwise no first gate could ever be placed.

        Args:
            n_qubits: How many qubits the search's circuits have.
            input_indexes: The input qubits, as positions in the qubit list.
            output_indexes: The output qubits, as positions in the qubit list.

        Returns:
            None.

        Raises:
            ValueError: If the circuits have a different number of qubits, or no
                input qubit is an output qubit or connected to one.
        """

        if n_qubits != self.n_qubits:
            raise ValueError(
                f"--qubit_topology {self.name} describes {self.n_qubits} qubits, but "
                f"each circuit has {n_qubits}."
            )
        inputs, outputs = set(input_indexes), set(output_indexes)
        if inputs & outputs:
            return
        if not any(
            (a in inputs and b in outputs) or (b in inputs and a in outputs)
            for a, b in self.pairs
        ):
            raise ValueError(
                f"--qubit_topology {self.name} connects no input qubit to an output "
                "qubit, so no gate could carry the input to the output."
            )


def _grid_pairs(spec: str, n_qubits: int) -> list[tuple[int, int]]:
    """Lists the connected pairs of a ``grid:<rows>x<columns>`` topology.

    Args:
        spec: The topology, e.g. ``grid:2x3``; wires fill it row by row.
        n_qubits: How many qubits the circuit has.

    Returns:
        Each qubit paired with its right and lower neighbours.

    Raises:
        ValueError: If the form is wrong or the grid does not hold exactly
            ``n_qubits`` qubits.
    """

    match = re.fullmatch(r"grid:(\d+)x(\d+)", spec)
    if match is None:
        raise ValueError(
            f"--qubit_topology grid must look like grid:2x3, got {spec!r}."
        )
    rows, columns = int(match.group(1)), int(match.group(2))
    if rows * columns != n_qubits:
        raise ValueError(
            f"--qubit_topology {spec} holds {rows * columns} qubits, but each circuit "
            f"has {n_qubits}."
        )
    pairs = []
    for wire in range(n_qubits):
        if (wire + 1) % columns != 0:
            pairs.append((wire, wire + 1))
        if wire + columns < n_qubits:
            pairs.append((wire, wire + columns))
    return pairs


def build_qubit_topology(
    spec: str, n_qubits: int, chip_pairs: Iterable[Iterable[int]] | None = None
) -> QubitTopology:
    """Builds the topology a ``--qubit_topology`` value names.

    Args:
        spec: One of the forms in :data:`QUBIT_TOPOLOGY_FORMS`.
        n_qubits: How many qubits each circuit has.
        chip_pairs: The wires the chosen chip qubits connect, for ``chip``.

    Returns:
        The topology.

    Raises:
        ValueError: If the form is not recognized, a pair names a missing qubit
            or the same one twice, ``chip`` is given without ``chip_pairs``, or
            some qubits cannot be reached from the others.
    """

    if spec == FULLY_CONNECTED:
        raw = [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    elif spec == "line":
        raw = [(i, i + 1) for i in range(n_qubits - 1)]
    elif spec == "ring":
        raw = [(i, (i + 1) % n_qubits) for i in range(n_qubits) if n_qubits > 1]
    elif spec.startswith("grid"):
        raw = _grid_pairs(spec, n_qubits)
    elif spec == CHIP:
        if chip_pairs is None:
            raise ValueError(
                "--qubit_topology chip reads the chip's connections, so it needs "
                "--noise_calibration and --noise_qubits."
            )
        raw = [tuple(pair) for pair in chip_pairs]
    elif re.fullmatch(r"\d+-\d+(,\d+-\d+)*", spec):
        raw = [tuple(int(q) for q in pair.split("-")) for pair in spec.split(",")]
    else:
        raise ValueError(
            f"--qubit_topology must be {QUBIT_TOPOLOGY_FORMS}, got {spec!r}."
        )

    for a, b in raw:
        if a == b or not (0 <= a < n_qubits and 0 <= b < n_qubits):
            raise ValueError(
                f"--qubit_topology {spec}: {a}-{b} is not a pair of different wires "
                f"between 0 and {n_qubits - 1}."
            )

    topology = QubitTopology(
        name=spec,
        n_qubits=n_qubits,
        pairs=tuple(sorted({(min(a, b), max(a, b)) for a, b in raw})),
    )
    if not topology.connects(range(n_qubits)):
        raise ValueError(
            f"--qubit_topology {spec} leaves some of the {n_qubits} qubits "
            f"unconnected from the rest (it connects {list(topology.pairs)})."
        )
    return topology


def qubit_topology_from_args(args: argparse.Namespace, n_qubits: int) -> QubitTopology:
    """Builds the topology requested on the command line.

    Entry points call this early in ``main``, on every rank, so a bad topology
    stops the run before any work.

    Args:
        args: The parsed arguments: ``qubit_topology`` (added by
            ``EXAQC.initialize_parser``) and, where the entry point has noise
            flags, ``noise_calibration`` and ``noise_qubits``, which ``chip``
            reads.
        n_qubits: How many qubits each circuit has.

    Returns:
        The topology.

    Raises:
        ValueError: If the topology cannot be built (see
            :func:`build_qubit_topology`) or the calibration cannot be read.
    """

    spec = args.qubit_topology
    chip_pairs = None
    calibration = getattr(args, "noise_calibration", None)
    chip_qubits = getattr(args, "noise_qubits", None)
    if spec == CHIP and calibration is not None and chip_qubits is not None:
        # imported here so other topologies never load the calibration code
        from src.noise.calibration.backends import load_raw_calibration
        from src.noise.chip_noise import resolve_calibration
        from src.noise.device_card import wired_slot_pairs

        chip_pairs = wired_slot_pairs(
            load_raw_calibration(resolve_calibration(calibration)),
            [int(qubit) for qubit in chip_qubits.split(",")],
        )
    return build_qubit_topology(spec, n_qubits, chip_pairs)
