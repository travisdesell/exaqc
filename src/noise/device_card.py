"""Device cards: per-gate noise from optimal control (Dr. Vogt's method).

A *device card* is a JSON file written by the optimal-control side of the
project (outside this repository, see ``arch_aware/README.md`` on the
``DrVogt/noise-model`` branch). For each gate of a small universal set it
records the duration of the gate's optimised control pulse (``T_ns``) and the
Pauli-twirled error channel that pulse leaves behind (``pauli_error``), under
one open-system model of one modelled device (a transmon pair). It also
records the channel a qubit suffers while it waits, at a grid of idle
durations (``idle``).

Device-card noise charges a genome for the card gates it really becomes:

1. Each genome gate is translated into the card's native gates
   (:data:`CARD_NATIVE_GATES`: ``h``, ``x``, ``cx`` and a virtual ``rz``) with
   :func:`src.noise.compiled_schedule.compile_genome`, the same translator chip
   noise uses, so ``rx`` becomes ``h rz h`` and pays for two ``h`` errors.
2. Each card gate gets its own Pauli channel from the card, on the wires it
   acts on.
3. An as-soon-as-possible timeline of those card gates (:func:`card_timeline`)
   says how long each wire waits before each gate and before measurement; the
   card's idle channel for that long is applied there, on the waiting wire.

A card normally describes one qubit's gates and one coupled pair's ``cx``;
every qubit and every wired pair of the circuit gets those same numbers (a
device built from identical copies). Which pairs are wired is either all of
them, or the pairs an IBM calibration's coupling map wires among the chosen
physical qubits (``--noise_calibration`` with ``--noise_qubits``).

A *per-qubit* card (``card["per_slot"]``, built by
``--noise_device_card calibration_full``) instead gives every chosen chip
qubit its own gates and idle channel, every wired pair its own ``cx`` in each
direction, and every qubit its start-up and readout error, looked up by the
slot (position in ``--noise_qubits``) a translated gate runs on. Every lookup
here takes the slots and falls back to the shared numbers for an ordinary card.

The same timeline also gives three simulation-free objectives
(:func:`hardware_metrics`): ``p_fail``, ``total_time_ns`` and
``n_entanglers``.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from itertools import combinations, product
from pathlib import Path
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from src.noise.compiled_schedule import ChipGate, CompiledSchedule

#: Where the device cards live: ``device_cards/`` at the repository root
#: (copied unchanged from ``arch_aware/device_cards`` on ``DrVogt/noise-model``).
DEVICE_CARD_DIR = Path(__file__).resolve().parents[2] / "device_cards"

#: The ``--noise_device_card`` value that builds the card from the chip named
#: by ``--noise_calibration`` and ``--noise_qubits`` instead of reading a card
#: file (see :mod:`src.noise.calibration_card`).
CALIBRATION_CARD = "calibration"

#: The ``--noise_device_card`` value that builds a *per-qubit* card from the
#: chip's calibration: each chosen qubit's and wired pair's own numbers, plus
#: start-up and readout error (see :mod:`src.noise.calibration_card`).
CALIBRATION_FULL_CARD = "calibration_full"

#: The ``--noise_device_card`` values built from a calibration, not read from a file.
CALIBRATION_CARDS: tuple[str, ...] = (CALIBRATION_CARD, CALIBRATION_FULL_CARD)

#: The gates genomes are translated into for device-card noise. ``rz`` is a
#: virtual frame change (no pulse, no error, no time), as on real transmon
#: hardware; the card's driven ``z``/``s``/``t`` entries are therefore never
#: used, since every phase gate becomes an ``rz``.
CARD_NATIVE_GATES: list[str] = ["h", "x", "cx", "rz"]

#: The card gates :data:`CARD_NATIVE_GATES` needs a channel for.
REQUIRED_CARD_GATES: tuple[str, ...] = ("h", "x", "cx")

#: The fitness keys :func:`hardware_metrics` produces.
HARDWARE_OBJECTIVES: tuple[str, ...] = ("p_fail", "total_time_ns", "n_entanglers")

_PAULI_MATRICES = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def resolve_device_card(spec: str) -> Path:
    """Finds a device card from a name or a path.

    Args:
        spec: A card name such as ``transmon_detuned_mixed`` (looked up as
            ``device_cards/device_card_<name>.json``), a file name
            in that folder, or a path to a card file.

    Returns:
        The card file's path.

    Raises:
        ValueError: If no such card exists; the message lists the cards
            available.
    """

    candidates = [
        Path(spec),
        DEVICE_CARD_DIR / spec,
        DEVICE_CARD_DIR / f"device_card_{spec}.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    available = sorted(
        path.stem.removeprefix("device_card_")
        for path in DEVICE_CARD_DIR.glob("device_card_*.json")
    )
    raise ValueError(
        f"no device card {spec!r}; give a path or one of: {', '.join(available) or 'none found'}."
    )


def load_device_card(spec: str) -> dict[str, Any]:
    """Reads a device card into the compact form genomes carry.

    Only what the noise model and the objectives use is kept: for each gate
    its duration, its Pauli error probabilities and how many wires it acts on,
    and for each idle duration the idle channel's Pauli transfer diagonal.
    The run ids and solver settings stay in the card file, which is recorded
    by name.

    Args:
        spec: The card, as for :func:`resolve_device_card`.

    Returns:
        ``name``, ``file``, ``architecture``, ``model``, ``gates`` (gate ->
        ``T_ns``, ``wires``, ``pauli_error``) and ``idle`` (duration in ns,
        as text -> ``ptm_error_diag``), plus ``wired_pairs`` set to ``None``
        (every pair wired; see :func:`wired_slot_pairs`).

    Raises:
        ValueError: If the card cannot be found, or lacks a gate in
            :data:`REQUIRED_CARD_GATES`.
    """

    path = resolve_device_card(spec)
    with path.open(encoding="utf-8") as file:
        raw = json.load(file)
    gates = raw.get("gates", {})
    missing = [gate for gate in REQUIRED_CARD_GATES if gate not in gates]
    if missing:
        raise ValueError(
            f"device card {path} has no entry for {', '.join(missing)}; it needs "
            f"{', '.join(REQUIRED_CARD_GATES)}."
        )
    return {
        "name": path.stem.removeprefix("device_card_"),
        "file": str(path),
        "architecture": raw.get("architecture"),
        "model": raw.get("model"),
        "gates": {
            name: {
                "T_ns": float(entry["T_ns"]),
                "wires": int(entry.get("wires", 1)),
                "pauli_error": {k: float(v) for k, v in entry["pauli_error"].items()},
            }
            for name, entry in gates.items()
        },
        "idle": {
            str(float(duration)): {
                k: float(v) for k, v in entry["ptm_error_diag"].items()
            }
            for duration, entry in raw.get("idle", {}).items()
        },
        "wired_pairs": None,
    }


def _scaled_gate_entry(
    entry: dict[str, Any], scale: float, depolarize: bool
) -> dict[str, Any]:
    """One gate's card entry with its error scaled and, optionally, depolarized.

    Args:
        entry: The gate's entry (``T_ns``, ``wires``, ``pauli_error``).
        scale: Factor applied to every non-identity Pauli probability.
        depolarize: Spread the (scaled) total error evenly over every
            non-identity Pauli instead of keeping the card's mix.

    Returns:
        A new entry; the identity probability becomes one minus the error.

    Raises:
        ValueError: If the scaled error reaches 1.
    """

    identity = "I" * int(entry.get("wires", 1))
    errors = {k: float(v) for k, v in entry["pauli_error"].items() if k != identity}
    total = scale * sum(errors.values())
    if total >= 1.0:
        raise ValueError(
            f"--noise_scale {scale:g} gives a gate an error of {total:.3f}; it must stay below 1."
        )
    if depolarize:
        labels = ["".join(p) for p in product("IXYZ", repeat=len(identity))]
        labels.remove(identity)
        errors = {label: total / len(labels) for label in labels}
    else:
        errors = {k: scale * v for k, v in errors.items()}
    return dict(entry, pauli_error={identity: 1.0 - total, **errors})


def _scaled_idle_grid(
    grid: dict[str, dict[str, float]], scale: float
) -> dict[str, dict[str, float]]:
    """An idle grid with each decay (distance from the identity) scaled.

    Args:
        grid: Duration in ns, as text -> Pauli transfer diagonal.
        scale: Factor applied to each diagonal entry's ``1 - value``.

    Returns:
        The scaled grid, each entry clipped to 0..1.
    """

    return {
        duration: {
            k: min(1.0, max(0.0, 1.0 - scale * (1.0 - float(v))))
            for k, v in diag.items()
        }
        for duration, diag in grid.items()
    }


def scale_device_card(
    card: dict[str, Any], scale: float = 1.0, depolarize: bool = False
) -> dict[str, Any]:
    """A copy of a card with all of its error scaled, or its gates depolarized.

    Used for noise-strength sweeps and noise-model ablations
    (``--noise_scale`` / ``--noise_depolarize``) so they need no card files:
    the card a run builds or loads is transformed in place of a hand-made one.
    Every gate's non-identity Pauli probabilities, every idle decay, and for a
    per-qubit card every start-up and readout error are multiplied by
    ``scale``; durations are unchanged. ``depolarize`` keeps each gate's total
    error but spreads it evenly over all its non-identity Paulis (a
    depolarizing channel); it leaves idle, start-up and readout error alone
    (turn idle noise off with ``--no-noise_idle``).

    Args:
        card: The card, in the form :func:`load_device_card` or
            :func:`src.noise.calibration_card.card_from_chip` returns.
        scale: Error scale; ``1`` keeps the card's own error.
        depolarize: Make every gate's channel depolarizing.

    Returns:
        The transformed card. Unchanged settings return an equal copy; other
        settings add ``noise_scale`` and ``depolarized`` to it and suffix its
        ``name`` with ``_x<scale>`` and/or ``_depol``.

    Raises:
        ValueError: If ``scale`` is negative, or a scaled gate error reaches 1.
    """

    if scale < 0:
        raise ValueError(f"--noise_scale must be non-negative, got {scale:g}.")
    result = json.loads(json.dumps(card))
    if scale == 1.0 and not depolarize:
        return result
    result["gates"] = {
        gate: _scaled_gate_entry(entry, scale, depolarize)
        for gate, entry in card["gates"].items()
    }
    result["idle"] = _scaled_idle_grid(card["idle"], scale)
    per_slot = card.get("per_slot")
    if per_slot is not None:
        gates = per_slot["gates"]
        result["per_slot"] = {
            "gates": {
                "h": [_scaled_gate_entry(e, scale, depolarize) for e in gates["h"]],
                "x": [_scaled_gate_entry(e, scale, depolarize) for e in gates["x"]],
                "cx": {
                    pair: _scaled_gate_entry(e, scale, depolarize)
                    for pair, e in gates["cx"].items()
                },
            },
            "idle": [_scaled_idle_grid(grid, scale) for grid in per_slot["idle"]],
            "init_error": [min(1.0, scale * float(p)) for p in per_slot["init_error"]],
            "readout": [
                [min(1.0, scale * float(p10)), min(1.0, scale * float(p01))]
                for p10, p01 in per_slot["readout"]
            ],
        }
    suffix = (f"_x{scale:g}" if scale != 1.0 else "") + ("_depol" if depolarize else "")
    result["name"] = f"{card.get('name')}{suffix}"
    result["noise_scale"] = float(scale)
    result["depolarized"] = bool(depolarize)
    return result


def wired_slot_pairs(
    raw_calibration: dict[str, Any], physical_qubits: list[int]
) -> list[list[int]]:
    """Lists which circuit wires an IBM chip wires together.

    Only the chip's coupling map is used, never its error rates: device-card
    noise takes every rate and duration from the card.

    Args:
        raw_calibration: A stored calibration file's contents (it records the
            backend's ``coupling_map``).
        physical_qubits: The chip qubits wires 0, 1, ... sit on.

    Returns:
        Each wired pair as ``[i, j]`` wire positions with ``i < j``, sorted.

    Raises:
        ValueError: If the file records no coupling map, or a qubit is not on
            the chip.
    """

    backend = raw_calibration.get("backend", {})
    coupling = backend.get("coupling_map")
    if not coupling:
        raise ValueError("the calibration file records no coupling_map.")
    n_qubits = int(backend.get("n_qubits", 0))
    for qubit in physical_qubits:
        if not 0 <= qubit < n_qubits:
            raise ValueError(
                f"qubit {qubit} is not on {backend.get('name')} (0..{n_qubits - 1})."
            )
    position = {qubit: i for i, qubit in enumerate(physical_qubits)}
    pairs = {
        tuple(sorted((position[a], position[b])))
        for a, b in coupling
        if a in position and b in position
    }
    return [list(pair) for pair in sorted(pairs)]


def all_pairs(n_wires: int) -> list[tuple[int, int]]:
    """Lists every pair of wires, for a device with every pair wired.

    Args:
        n_wires: The number of circuit wires.

    Returns:
        Every ``(i, j)`` with ``i < j``.
    """

    return list(combinations(range(n_wires), 2))


def pauli_matrix(label: str) -> np.ndarray:
    """Builds the matrix of a multi-qubit Pauli string.

    Args:
        label: The Pauli string, first wire first, e.g. ``"XZ"``.

    Returns:
        The tensor product of the single-qubit Paulis, ``2**n`` square.
    """

    matrix = np.array([[1.0 + 0.0j]])
    for letter in label:
        matrix = np.kron(matrix, _PAULI_MATRICES[letter])
    return matrix


def kraus_from_pauli_probabilities(probabilities: dict[str, float]) -> list[np.ndarray]:
    """Kraus operators ``sqrt(p_P) P`` of a Pauli channel.

    The card's twirled probabilities sum to ``1 - trace_loss`` rather than 1
    (leakage out of the computational subspace is missing from them), and
    channels that are not Pauli-dominated can have small negative entries.
    Negative entries are clipped and the rest renormalised, so the channel is
    trace preserving (as Dr. Vogt's ``DeviceCardNoiseModel`` does).

    Args:
        probabilities: Pauli string -> probability, e.g. ``{"I": 0.999, ...}``.

    Returns:
        The Kraus operators, one per Pauli with positive probability; just the
        identity when every probability is clipped to zero.
    """

    labels = list(probabilities)
    weights = np.array([max(float(probabilities[label]), 0.0) for label in labels])
    total = weights.sum()
    if total <= 0.0:
        return [pauli_matrix("I" * len(labels[0]))]
    weights = weights / total
    return [
        math.sqrt(weight) * pauli_matrix(label)
        for label, weight in zip(labels, weights)
        if weight > 0.0
    ]


def gate_entry(
    card: dict[str, Any], gate: str, slots: Sequence[int] | None = None
) -> dict[str, Any]:
    """The card entry (duration and Pauli channel) for one gate where it runs.

    Args:
        card: A card from :func:`load_device_card` or
            :func:`src.noise.calibration_card.card_from_chip`.
        gate: The card gate, e.g. ``"h"`` or ``"cx"`` (not the virtual ``rz``).
        slots: The chip qubits it runs on, as positions in ``--noise_qubits``
            (control first for ``cx``). Used only by a per-qubit card;
            ``None`` takes the card's shared entry.

    Returns:
        ``{"T_ns", "wires", "pauli_error"}`` for that gate on those qubits.

    Raises:
        KeyError: If the card has no such gate, or a per-qubit card has none
            on those qubits (for ``cx``: they are not wired together).
    """

    per_slot = card.get("per_slot")
    if per_slot is None or slots is None:
        return card["gates"][gate]
    if len(slots) == 1:
        return per_slot["gates"][gate][int(slots[0])]
    key = "-".join(str(int(s)) for s in slots)
    try:
        return per_slot["gates"][gate][key]
    except KeyError:
        raise KeyError(
            f"the per-qubit card has no {gate} on slots {key}; they are not wired together."
        ) from None


def gate_error_probability(
    card: dict[str, Any], gate: str, slots: Sequence[int] | None = None
) -> float:
    """The chance a card gate suffers any Pauli error.

    Args:
        card: A card from :func:`load_device_card`.
        gate: The card gate, e.g. ``"h"`` or ``"cx"``; ``"rz"`` is virtual.
        slots: Where it runs, for a per-qubit card (see :func:`gate_entry`).

    Returns:
        ``1 - p_identity``, at least 0; 0 for ``rz``.

    Raises:
        KeyError: If the card has no such gate (see :func:`gate_entry`).
    """

    if gate == "rz":
        return 0.0
    entry = gate_entry(card, gate, slots)
    identity = "I" * int(entry["wires"])
    return max(0.0, 1.0 - float(entry["pauli_error"][identity]))


def gate_duration_ns(
    card: dict[str, Any], gate: str, slots: Sequence[int] | None = None
) -> float:
    """How long a card gate's pulse takes.

    Args:
        card: A card from :func:`load_device_card`.
        gate: The card gate; ``"rz"`` is virtual and takes no time.
        slots: Where it runs, for a per-qubit card (see :func:`gate_entry`).

    Returns:
        The duration in nanoseconds.

    Raises:
        KeyError: If the card has no such gate (see :func:`gate_entry`).
    """

    return 0.0 if gate == "rz" else float(gate_entry(card, gate, slots)["T_ns"])


def start_up_error_probability(card: dict[str, Any], slot: int) -> float:
    """The chance a chip qubit starts in 1 instead of 0.

    Args:
        card: A card; only a per-qubit card records start-up error.
        slot: The qubit, as a position in ``--noise_qubits``.

    Returns:
        IBM's ``init_error`` for that qubit, or 0 for any other card.
    """

    per_slot = card.get("per_slot")
    return 0.0 if per_slot is None else float(per_slot["init_error"][int(slot)])


def readout_error_probabilities(card: dict[str, Any], slot: int) -> tuple[float, float]:
    """A chip qubit's readout error in each direction.

    Args:
        card: A card; only a per-qubit card records readout error.
        slot: The qubit read out, as a position in ``--noise_qubits``.

    Returns:
        ``(prob_meas1_prep0, prob_meas0_prep1)``: reading 1 when it was 0, and
        0 when it was 1; ``(0, 0)`` for any other card.
    """

    per_slot = card.get("per_slot")
    if per_slot is None:
        return 0.0, 0.0
    p10, p01 = per_slot["readout"][int(slot)]
    return float(p10), float(p01)


def readout_kraus(prob_meas1_prep0: float, prob_meas0_prep1: float) -> list[np.ndarray]:
    """Kraus operators of an asymmetric readout error, applied just before measuring.

    Flips a 0 to 1 with the first chance and a 1 to 0 with the second, as
    Qiskit Aer and chip noise do. It also erases superpositions, which is
    harmless because a measurement in the 0/1 basis follows at once.

    Args:
        prob_meas1_prep0: The chance of reading 1 when the qubit is 0.
        prob_meas0_prep1: The chance of reading 0 when the qubit is 1.

    Returns:
        The four 2x2 Kraus operators.
    """

    a = min(max(prob_meas1_prep0, 0.0), 1.0)
    b = min(max(prob_meas0_prep1, 0.0), 1.0)
    return [
        np.array([[math.sqrt(1.0 - a), 0.0], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [math.sqrt(a), 0.0]]),
        np.array([[0.0, math.sqrt(b)], [0.0, 0.0]]),
        np.array([[0.0, 0.0], [0.0, math.sqrt(1.0 - b)]]),
    ]


def _idle_grid(card: dict[str, Any], slot: int | None) -> dict[str, dict[str, float]]:
    """The idle grid (duration -> Pauli transfer diagonal) for one wire.

    Args:
        card: A card from :func:`load_device_card`.
        slot: The chip qubit the wire waits on, for a per-qubit card; ``None``
            takes the card's shared grid.

    Returns:
        The grid; empty when the card has no idle data.
    """

    per_slot = card.get("per_slot")
    if per_slot is None or slot is None:
        return card["idle"]
    return per_slot["idle"][int(slot)]


def idle_ptm_diagonal(
    card: dict[str, Any], duration_ns: float, slot: int | None = None
) -> dict[str, float] | None:
    """The idle channel's Pauli transfer diagonal for one wait.

    Within the card's grid of idle durations the diagonal is interpolated
    log-linearly (it decays multiplicatively); outside it, the nearest grid
    point is raised to the power ``duration / grid_duration``, which is exact
    only for a Markovian channel. This follows Dr. Vogt's
    ``DeviceCard.idle_ptm_diagonal``.

    Args:
        card: A card from :func:`load_device_card`.
        duration_ns: How long the wire waits.
        slot: The chip qubit it waits on, for a per-qubit card; ``None`` takes
            the card's shared idle channel.

    Returns:
        Pauli label -> diagonal entry, or ``None`` when the wait is not
        positive or the card has no idle data (the naive cards).
    """

    idle = _idle_grid(card, slot)
    if duration_ns <= 0.0 or not idle:
        return None
    grid = sorted((float(key), value) for key, value in idle.items())
    for grid_duration, diagonal in grid:
        if math.isclose(grid_duration, duration_ns):
            return {k: max(v, 0.0) for k, v in diagonal.items()}
    lower = [(t, d) for t, d in grid if t < duration_ns]
    upper = [(t, d) for t, d in grid if t > duration_ns]
    if lower and upper:
        (a, da), (b, db) = lower[-1], upper[0]
        w = (duration_ns - a) / (b - a)
        return {
            k: float(
                math.exp(
                    (1.0 - w) * math.log(max(da[k], 1e-300))
                    + w * math.log(max(db[k], 1e-300))
                )
            )
            for k in da
        }
    base_duration, diagonal = lower[-1] if lower else upper[0]
    power = duration_ns / base_duration
    return {k: max(v, 0.0) ** power for k, v in diagonal.items()}


def idle_pauli_probabilities(
    card: dict[str, Any], duration_ns: float, slot: int | None = None
) -> dict[str, float] | None:
    """The idle channel for one wait, as Pauli error probabilities.

    Inverts the single-qubit twirl, ``p_P = (1/4) sum_Q chi(P, Q) R_QQ``.

    Args:
        card: A card from :func:`load_device_card`.
        duration_ns: How long the wire waits.
        slot: The chip qubit it waits on, for a per-qubit card.

    Returns:
        ``{"I": ..., "X": ..., "Y": ..., "Z": ...}``, or ``None`` when there
        is no idle noise (see :func:`idle_ptm_diagonal`).
    """

    diagonal = idle_ptm_diagonal(card, duration_ns, slot)
    if diagonal is None:
        return None
    labels = ["I", "X", "Y", "Z"]
    chi = np.array(
        [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], dtype=float
    )
    probabilities = chi @ np.array([diagonal[label] for label in labels]) / 4.0
    return dict(zip(labels, (float(p) for p in probabilities)))


def idle_error_probability(
    card: dict[str, Any], duration_ns: float, slot: int | None = None
) -> float:
    """The chance a wire waiting ``duration_ns`` suffers any Pauli error.

    Args:
        card: A card from :func:`load_device_card`.
        duration_ns: How long the wire waits.
        slot: The chip qubit it waits on, for a per-qubit card.

    Returns:
        ``1 - p_identity`` of the idle channel, at least 0; 0 without idle
        data.
    """

    probabilities = idle_pauli_probabilities(card, duration_ns, slot)
    if probabilities is None:
        return 0.0
    return max(0.0, 1.0 - probabilities["I"])


@dataclass
class CardTimeline:
    """When each translated card gate runs, and how long each wire waits.

    Built by :func:`card_timeline` from a genome's translation. A gate starts
    as soon as every wire it acts on is free (as soon as possible), in the
    genome's gate order.

    Attributes:
        idle_before: For each enabled genome gate (keyed by ``id(gate)``), how
            long each of its card gates' wires waited before them, summed per
            wire: the idle noise added just before that genome gate.
        idle_slot_before: For the same waits, the chip qubit (slot) each
            waiting wire's state sat on, which a per-qubit card's idle
            channel is looked up by.
        idle_at_end: For each wire, how long it waits between its last gate
            and the end of the circuit (measurement).
        final_slot: For each wire, the slot its state ends on: where it idles
            at the end and is read out.
        makespan_ns: When the last gate finishes.
        gates: Every card gate in the translation, encoding first.
    """

    idle_before: dict[int, dict[int, float]] = field(default_factory=dict)
    idle_slot_before: dict[int, dict[int, int]] = field(default_factory=dict)
    idle_at_end: list[float] = field(default_factory=list)
    final_slot: list[int] = field(default_factory=list)
    makespan_ns: float = 0.0
    gates: list[ChipGate] = field(default_factory=list)


def card_timeline(
    schedule: CompiledSchedule, card: dict[str, Any], n_wires: int
) -> CardTimeline:
    """Schedules a genome's card gates as soon as possible.

    Waits inside one genome gate's own decomposition (for example between the
    two ``cx`` of a ``crx``) are charged before that genome gate, together
    with the wait before its first card gate: the noise model can only add
    channels between genome gates.

    Args:
        schedule: The genome's translation into card gates.
        card: A card from :func:`load_device_card`.
        n_wires: The number of circuit wires.

    Returns:
        The timeline.
    """

    free_at = [0.0] * n_wires
    timeline = CardTimeline()

    def place(chip_gate: ChipGate) -> dict[int, tuple[float, int]]:
        """Starts one card gate as soon as its wires are free.

        Args:
            chip_gate: The card gate.

        Returns:
            For each of its wires that waited for it, how long, and the slot
            the wire's state waited on (the slot the gate then runs on).
        """
        start = max(free_at[w] for w in chip_gate.wires)
        end = start + gate_duration_ns(card, chip_gate.name, chip_gate.slots)
        waits = {}
        for w, slot in zip(chip_gate.wires, chip_gate.slots):
            if start - free_at[w] > 1e-9:
                waits[w] = (start - free_at[w], slot)
            free_at[w] = end
        timeline.gates.append(chip_gate)
        return waits

    for chip_gate in schedule.encoding or []:
        place(chip_gate)
    for gate_key, chip_gates in schedule.per_gate.items():
        waits: dict[int, float] = {}
        slots: dict[int, int] = {}
        for chip_gate in chip_gates:
            for wire, (wait, slot) in place(chip_gate).items():
                waits[wire] = waits.get(wire, 0.0) + wait
                # a wire that waits twice inside one genome gate is charged on
                # the qubit it first waited on (states only move by routing)
                slots.setdefault(wire, slot)
        timeline.idle_before[gate_key] = waits
        timeline.idle_slot_before[gate_key] = slots

    timeline.makespan_ns = max(free_at, default=0.0)
    timeline.idle_at_end = [timeline.makespan_ns - t for t in free_at]
    timeline.final_slot = (
        list(schedule.final_slot) if schedule.final_slot else list(range(n_wires))
    )
    return timeline


def hardware_metrics(
    timeline: CardTimeline,
    card: dict[str, Any],
    measured_wires: Sequence[int] | None = None,
) -> dict[str, float]:
    """Simulation-free hardware objectives for a translated genome.

    ``p_fail`` is the chance that at least one card gate or one idle period
    errs, assuming independent errors: one minus the product of every gate's
    and every wire's idle success probability (each wire idles for its total
    waiting time). ``1 / (1 - p_fail)`` is the expected number of shots per
    error-free run. This follows Dr. Vogt's ``hardware_metrics``, counted over
    the translated card gates (routing moves and data loading included).

    A per-qubit card charges each gate and wait the numbers of the chip qubits
    it happens on (a wire's waits on different qubits counted separately), and
    adds every qubit's chance of starting in 1 and every measured qubit's
    chance of being misread (the mean of its two readout directions).

    Args:
        timeline: The genome's card timeline (:func:`card_timeline`).
        card: A card from :func:`load_device_card`.
        measured_wires: The wires read out at the end, whose readout error a
            per-qubit card adds; ``None`` means every wire.

    Returns:
        ``p_fail``, ``total_time_ns`` (the makespan, i.e. depth in
        nanoseconds) and ``n_entanglers`` (the number of ``cx``).
    """

    per_qubit = card.get("per_slot") is not None
    log_success = 0.0
    n_entanglers = 0
    for chip_gate in timeline.gates:
        if len(chip_gate.wires) >= 2:
            n_entanglers += 1
        log_success += _log_one_minus(
            gate_error_probability(card, chip_gate.name, chip_gate.slots)
        )

    # Each wire's waiting time, summed per qubit it waited on (one qubit for
    # an ordinary card, whose idle channel is the same everywhere).
    n_wires = len(timeline.idle_at_end)
    final_slot = timeline.final_slot or list(range(n_wires))
    waiting: dict[tuple[int, int | None], float] = {}

    def add_wait(wire: int, slot: int, wait: float) -> None:
        """Adds one wait to its wire's (and, per qubit, its qubit's) total.

        Args:
            wire: The waiting wire.
            slot: The chip qubit its state waited on.
            wait: How long, in nanoseconds.

        Returns:
            None. Updates ``waiting``.
        """
        key = (wire, slot if per_qubit else None)
        waiting[key] = waiting.get(key, 0.0) + wait

    for gate_key, waits in timeline.idle_before.items():
        slots = timeline.idle_slot_before.get(gate_key, {})
        for wire, wait in waits.items():
            add_wait(wire, slots.get(wire, wire), wait)
    for wire, wait in enumerate(timeline.idle_at_end):
        add_wait(wire, final_slot[wire], wait)
    for (wire, slot), wait in sorted(
        waiting.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0)
    ):
        log_success += _log_one_minus(idle_error_probability(card, wait, slot))

    if per_qubit:
        for wire in range(n_wires):
            # every wire starts on its own slot
            log_success += _log_one_minus(start_up_error_probability(card, wire))
        measured = range(n_wires) if measured_wires is None else measured_wires
        for wire in measured:
            p10, p01 = readout_error_probabilities(card, final_slot[int(wire)])
            log_success += _log_one_minus(0.5 * (p10 + p01))

    return {
        "p_fail": 1.0 - math.exp(log_success),
        "total_time_ns": float(timeline.makespan_ns),
        "n_entanglers": float(n_entanglers),
    }


def _log_one_minus(p: float) -> float:
    """``log(1 - p)``, with ``p`` clamped so the result stays finite.

    Args:
        p: A probability.

    Returns:
        ``log1p(-p)`` for ``p`` clamped to ``[0, 1 - 1e-16]``.
    """

    return math.log1p(-min(max(p, 0.0), 1.0 - 1e-16))
