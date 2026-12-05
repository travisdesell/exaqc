"""Device-card noise: insert a card's gate and idle channels into a circuit.

The card and the translation are explained in :mod:`src.noise.device_card`.
:class:`DeviceCardChannels` is the noise-model half that turns them into
PennyLane channels; :class:`src.noise.pennylane_noise_model.PennyLaneNoiseModel`
inherits it and calls it from its hooks, and the Qiskit noise model captures
the same channels as Aer errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pennylane as qml

from src.noise.base_noise_model import BaseNoiseModel
from src.noise.device_card import (
    CARD_NATIVE_GATES,
    CardTimeline,
    all_pairs,
    card_timeline,
    gate_entry,
    hardware_metrics,
    idle_pauli_probabilities,
    kraus_from_pauli_probabilities,
    readout_error_probabilities,
    readout_kraus,
    start_up_error_probability,
)

if TYPE_CHECKING:
    from src.circuits.circuit import CircuitGenome
    from src.noise.compiled_schedule import ChipGate, CompiledSchedule


class DeviceCardChannels(BaseNoiseModel):
    """The device-card half of the noise model (``noise_type="device_card"``).

    Not used on its own: :class:`src.noise.pennylane_noise_model.PennyLaneNoiseModel`
    inherits it, and the circuit builder calls its hooks.
    """

    def _translate_for_card(
        self, genome: CircuitGenome
    ) -> tuple[CompiledSchedule, CardTimeline]:
        """Translates a genome into card gates and schedules them.

        Args:
            genome: The genome whose circuit is being built.

        Returns:
            The translation (:func:`src.noise.compiled_schedule.compile_genome`
            onto :data:`~src.noise.device_card.CARD_NATIVE_GATES`) and its
            as-soon-as-possible timeline.

        Raises:
            ValueError: If no card is loaded.
        """
        from src.noise.compiled_schedule import compile_genome

        card = self._card()
        n_wires = len(genome.qubits)
        wired = card.get("wired_pairs")
        pairs = all_pairs(n_wires) if wired is None else [tuple(p) for p in wired]
        schedule = compile_genome(
            genome,
            pairs,
            CARD_NATIVE_GATES,
            level=self.transpile_level,
            seed=self.transpile_seed,
        )
        return schedule, card_timeline(schedule, card, n_wires)

    def hardware_metrics(self, genome: CircuitGenome) -> dict[str, float]:
        """The card's simulation-free objectives for a genome.

        Args:
            genome: The genome to measure.

        Returns:
            ``p_fail``, ``total_time_ns`` and ``n_entanglers`` (see
            :func:`src.noise.device_card.hardware_metrics`), from the same
            translation and timeline the noise is added from, with the
            genome's output wires as the ones read out.

        Raises:
            ValueError: If no card is loaded.
        """
        _, timeline = self._translate_for_card(genome)
        measured = getattr(genome, "output_indexes", None)
        return hardware_metrics(timeline, self._card(), measured)

    def _card(self) -> dict:
        """Returns the loaded card, or stops clearly.

        Returns:
            The card, as built by :func:`src.noise.device_card.load_device_card`.

        Raises:
            ValueError: If no card is loaded, e.g. a genome whose saved
                settings lost it.
        """
        if self.device_card is None:
            raise ValueError(
                "noise_type 'device_card' has no card loaded; build the model with "
                "--noise_device_card."
            )
        return self.device_card

    def _apply_card_gate(self, chip_gate: ChipGate) -> None:
        """Adds the card's error channel for one translated card gate.

        ``rz`` is virtual and adds nothing; ``h``, ``x`` and ``cx`` add their
        own Pauli channel from the card on the genome wires whose states sit
        on the gate's qubits (for a per-qubit card, the channel of those
        qubits, ``chip_gate.slots``).

        Args:
            chip_gate: One gate of the translation.

        Returns:
            None. Inserts the channel into the circuit being built, or
            nothing for ``rz`` or a perfect gate.

        Raises:
            KeyError: If the card has no entry for the gate (see
                :func:`src.noise.device_card.gate_entry`).
        """
        if chip_gate.name == "rz":
            return
        entry = gate_entry(self._card(), chip_gate.name, chip_gate.slots)
        kraus = kraus_from_pauli_probabilities(entry["pauli_error"])
        if len(kraus) > 1:
            qml.QubitChannel(kraus, wires=list(chip_gate.wires))

    def _apply_card_gate_named(self, name: str, wire: int) -> None:
        """Adds one card gate's channel on one wire, without a translation.

        Used for data loading whose gates change with each sample
        (``basis``, ``amplitude``), which cannot be translated once. Data
        loading comes first, so the wire's state is still on its own qubit.

        Args:
            name: The one-qubit card gate, e.g. ``"h"``.
            wire: The wire.

        Returns:
            None. Inserts the channel, or nothing for a perfect gate.
        """
        entry = gate_entry(self._card(), name, [wire])
        kraus = kraus_from_pauli_probabilities(entry["pauli_error"])
        if len(kraus) > 1:
            qml.QubitChannel(kraus, wires=[wire])

    def _apply_idle(
        self, wire: int, duration_ns: float, slot: int | None = None
    ) -> None:
        """Adds the card's idle channel to a wire that waited.

        Args:
            wire: The waiting wire.
            duration_ns: How long it waited.
            slot: The chip qubit its state waited on, whose idle channel a
                per-qubit card uses; ``None`` means the wire's own position.

        Returns:
            None. Inserts the idle channel, or nothing when idle noise is off,
            the wait is not positive, or the card has no idle data.
        """
        if not self.apply_idle:
            return
        where = wire if slot is None else slot
        probabilities = idle_pauli_probabilities(self._card(), duration_ns, where)
        if probabilities is None:
            return
        kraus = kraus_from_pauli_probabilities(probabilities)
        if len(kraus) > 1:
            qml.QubitChannel([np.asarray(k) for k in kraus], wires=[wire])

    def _apply_card_start_up(self, wires: Sequence[int]) -> None:
        """Adds each qubit's chance of starting in 1 (per-qubit cards only).

        Args:
            wires: The circuit's wires; each starts on its own qubit.

        Returns:
            None. Inserts one bit flip per wire whose qubit has a start-up
            error, or nothing for an ordinary card.
        """
        card = self._card()
        for wire in wires:
            p = start_up_error_probability(card, wire)
            if p > 0.0:
                qml.BitFlip(p, wires=wire)

    def _apply_card_readout(
        self, measurement_wires: Sequence[int], slots: Sequence[int]
    ) -> None:
        """Adds each measured qubit's readout error (per-qubit cards only).

        Args:
            measurement_wires: The wires being measured.
            slots: For each, the qubit its state ends on, whose readout error
                applies.

        Returns:
            None. Inserts one readout channel per measured wire, or nothing
            for an ordinary card.
        """
        card = self._card()
        if card.get("per_slot") is None:
            return
        for wire, slot in zip(measurement_wires, slots):
            p10, p01 = readout_error_probabilities(card, slot)
            if p10 > 0.0 or p01 > 0.0:
                qml.QubitChannel(readout_kraus(p10, p01), wires=[wire])
