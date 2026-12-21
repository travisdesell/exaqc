from __future__ import annotations

import argparse
import bisect
import math
import os
import json

from typing import Any, Iterator
import matplotlib.pyplot as plt
import pennylane as qml
import torch

from matplotlib.figure import Figure

from loguru import logger

from torch import Tensor

from qiskit import QuantumCircuit
from qiskit import QuantumRegister, ClassicalRegister
from qiskit.circuit import ParameterVector
from qiskit_machine_learning.neural_networks import SamplerQNN
from qiskit_machine_learning.connectors import TorchConnector

from src.circuits.gate import Gate
from src.circuits.decoder import DECODING_OPTIONS, Decoder
from src.circuits.encoder import ENCODING_OPTIONS, Encoder
from src.utils.draw_hybrid_model import draw_hybrid_model
from src.utils import training_plots
from src.dropout.quantum_dropout import apply_qubit_readout_dropout

QUANTUM_INPUT_MODES = ["u3", "rx", "ry", "rz", "basis", "amplitude"]

#: Readout modes a genome can be built with.
#:
#: A full-statevector (``"state"``) readout was removed: pennylane's
#: ``TorchLayer`` casts the complex amplitudes to real and silently discards the
#: imaginary part, so any circuit with complex amplitudes came back as an
#: invalid, non-unit-norm vector. It was never usable in practice -- sizing it
#: raised -- so nothing depended on it.
QUANTUM_OUTPUT_MODES = ["probs", "expval"]

#: Name given to the classical (measurement) register of a generated qiskit
#: circuit.
#:
#: This is not cosmetic. ``qiskit_machine_learning``'s ``SamplerQNN`` unpacks a
#: batched sampler result by looking for per-sample counts on a result data
#: field named ``"meas"``; when it cannot find one it falls back to counts
#: aggregated over the entire batch, which silently gives every sample in the
#: batch an identical output (and therefore wrong losses and gradients). Naming
#: the register to match keeps the supported per-sample path.
QISKIT_CLASSICAL_REGISTER_NAME = "meas"


def _gate_parameter_float(value: object) -> float:
    """Returns a stored gate parameter as a finite float.

    Args:
        value: A gate parameter, a real number or a scalar tensor.

    Returns:
        ``value`` as a finite float.

    Raises:
        ValueError: If ``value`` is not a finite real number.
    """

    if isinstance(value, bool):
        raise ValueError(f"gate parameter {value!r} is not a real number")
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        detach = getattr(value, "detach", None)
        if not callable(detach):
            raise ValueError(f"gate parameter {value!r} is not a real number")
        tensor = detach()
        numel = getattr(tensor, "numel", None)
        if not callable(numel) or numel() != 1:
            raise ValueError(f"gate parameter {value!r} is not a real number")
        number = float(tensor.reshape(-1)[0].item())
    if not math.isfinite(number):
        raise ValueError(f"gate parameter {value!r} is not a finite real number")
    return number


def _trainable_parameter_values(stage: object) -> list[float]:
    """Flattens a stage's trainable parameters in module order.

    Args:
        stage: An encoder or decoder. ``None`` and non-modules contribute
            nothing.

    Returns:
        The stage's ``requires_grad`` parameters as a flat list of floats,
        weights and biases included and buffers excluded.
    """

    if not isinstance(stage, torch.nn.Module):
        return []
    values: list[float] = []
    for parameter in stage.parameters():
        if not bool(parameter.requires_grad):
            continue
        flat = parameter.detach().reshape(-1)
        values.extend(float(item) for item in flat.tolist())
    return values


class CircuitGenome:

    @staticmethod
    def initialize_parser(
        parser: argparse.ArgumentParser,
        *,
        include_encoding_decoding: bool = True,
        quantum_input_mode_choices: list[str] | tuple[str, ...] = tuple(
            QUANTUM_INPUT_MODES
        ),
        quantum_input_mode_default: str = "u3",
    ) -> None:
        """Adds the circuit-genome command-line arguments to a parser.

        Every entry point that evolves circuit genomes exposes the same qubit
        layout, quantum input/output modes and quantum-dropout flags; this
        registers them once (mirroring
        :meth:`~src.evolution.exaqc.EXAQC.initialize_parser`) so the scripts
        stay in sync. Each argument corresponds to a genome/hyperparameter
        setting the entry point later reads off the parsed namespace. The qubit
        counts are always required -- every entry point must state the circuit's
        input and output width explicitly.

        The pieces that legitimately differ between entry points are exposed as
        keyword arguments so each keeps its own interface: a purely-quantum
        search (the teacher) omits the encoder/decoder flags and restricts the
        input mode to single-axis rotations.

        Args:
            parser: The parser (or sub-parser) to add the arguments to.
            include_encoding_decoding: When True, add ``--encoding`` and
                ``--decoding``. Set False for a purely-quantum search (the
                teacher) that seeds no encoder or decoder.
            quantum_input_mode_choices: Allowed values for
                ``--quantum_input_mode``.
            quantum_input_mode_default: Default for ``--quantum_input_mode``.

        Returns:
            None. Mutates ``parser`` by adding the required ``--input_qubits``
            and ``--output_qubits``, plus ``--quantum_input_mode``/``-qim``,
            ``--quantum_output_mode``/``-qom``, ``--quantum_dropout``,
            ``--quantum_dropout_type``/``-qdt``,
            ``--quantum_dropout_rate``/``-qdr`` and, when
            ``include_encoding_decoding`` is True, ``--encoding`` and
            ``--decoding``.
        """

        parser.add_argument(
            "--input_qubits",
            type=int,
            required=True,
            help="Number of input (data-encoding) qubits in each evolved circuit.",
        )

        parser.add_argument(
            "--output_qubits",
            type=int,
            required=True,
            help="Number of output (readout) qubits measured in each evolved circuit.",
        )

        parser.add_argument(
            "--quantum_input_mode",
            "-qim",
            type=str,
            choices=list(quantum_input_mode_choices),
            default=quantum_input_mode_default,
            help="Initial gate types whose parameters are set from the encoded inputs.",
        )

        parser.add_argument(
            "--quantum_output_mode",
            "-qom",
            type=str,
            choices=list(QUANTUM_OUTPUT_MODES),
            default="probs",
            help="Choose the output mode from the quantum circuit.",
        )

        if include_encoding_decoding:
            parser.add_argument(
                "--encoding",
                type=str,
                choices=list(ENCODING_OPTIONS),
                default="linear",
                help="How classical inputs are embedded into the circuit.",
            )

            parser.add_argument(
                "--decoding",
                type=str,
                choices=list(DECODING_OPTIONS),
                default="linear",
                help="How circuit outputs are mapped to the task's outputs.",
            )

        parser.add_argument(
            "--quantum_dropout",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Master switch for quantum dropout during training. Disabled by "
                "default; when enabled, dropout is applied using "
                "--quantum_dropout_type and --quantum_dropout_rate."
            ),
        )

        parser.add_argument(
            "--quantum_dropout_type",
            "-qdt",
            type=str,
            default="none",
            choices=["gate", "rotation", "entangling", "qubit", "innovation"],
            help="Dropout type for quantum gates (used only when --quantum_dropout is set).",
        )

        parser.add_argument(
            "--quantum_dropout_rate",
            "-qdr",
            type=float,
            default=0.0,
            help="Dropout rate for quantum gates (used only when --quantum_dropout is set).",
        )

    def __init__(
        self,
        genome_number: int,
        target: str,
        input_qubits: list[tuple[str, int]],
        output_qubits: list[tuple[str, int]] | None = None,
        metadata: dict[str, Any] = {},
        task: str | None = None,
        task_target: str | None = None,
    ) -> None:
        """
        Initializes an empty quantum circuit.

        Args:
            genome_number: a unique identifier for this evolved circuit, which also represents the ordering
                that genomes have been generated, e.g., 0 is the first genome created, 1 is the next, etc.
            target: specifies if the circuit is for qiskit or pennylane
            input_qubits: a list of qubit names and indexes (e.g., (a, 0)).
            output_qubits: a list of qubit names and indexes (e.g., (a, 0)), if None then output_qubits are
                the same as the input qubits.
            metadata: is metadata about the genome used by things like the population strategy, etc. or to
                track other information about the genome.
            task: which kind of problem this genome was evolved for -- one of
                ``"classification"``, ``"teacher"`` or ``"reinforcement_learning"``.
                Assigned by EXAQC to every genome it generates, so a saved genome
                says what it was trained on without anyone having to guess.
            task_target: what the task was run against -- the dataset name, the
                teacher circuit name, or the environment name. Named
                ``task_target`` rather than ``target`` because ``target`` already
                names the quantum framework (pennylane or qiskit).
        """
        self.genome_number = genome_number
        self.metadata = metadata
        self.task = task
        self.task_target = task_target

        # these should be specified by EXAQC

        # create a list of input qubits (which are tuples of register names and indexes)
        # so we can easily select random qubits to use for gate mutations
        self.qubits: list[tuple[str, int]] = []

        self.input_qubits: list[tuple[str, int]] = input_qubits
        for qubit in self.input_qubits:
            self.qubits.append(qubit)

        if output_qubits is None:
            output_qubits = input_qubits.copy()
        self.output_qubits: list[tuple[str, int]] = output_qubits
        for qubit in self.output_qubits:
            if qubit not in self.qubits:
                self.qubits.append(qubit)

        # make sure they are all sorted
        self.input_qubits.sort()
        self.output_qubits.sort()
        self.qubits.sort()

        # get indexes for input and output qubits in the full qubit list
        self.input_indexes = []
        for qubit in self.input_qubits:
            self.input_indexes.append(self.qubits.index(qubit))

        self.output_indexes = []
        for qubit in self.output_qubits:
            self.output_indexes.append(self.qubits.index(qubit))

        # a list of Gates sorted by depth represnting the gates in the quantum
        # circuit
        self.gates: list[Gate] = []

        self.target = target
        self.quantum_weight_key = (
            "quantum_layer.weights"
            if self.target == "pennylane"
            else "quantum_layer.weight"
        )

        # if a genome has not yet been evaluated, its fitness is None
        self.fitness = None

        # the torch parameters used for training  and the circuit for
        # training are initially set to None and initialized if the
        # genome is used for training or validation
        self.torch_model = None
        self.torch_parameters = None

        # Temporary training-only quantum dropout mask.
        # Gate innovation numbers in this set are skipped during the forward pass.
        self.dropout_gate_innovations: set[int] = set()
        self.dropout_qubits: set[tuple[str, int]] = set()

        # Classical stages are attached later (mutation / crossover / from_dict).
        # Always present so serialization and distance can treat a pure quantum
        # or unevaluated seed genome as encoder=decoder=None.
        self.encoder = None
        self.decoder = None

    def n_quantum_inputs(self) -> int:
        """
        Used to specify how many values the quantum circuit expects so
        encoders can be properly generated.

        Returns:
            The number of inputs (the expected tensor size) for the quantum
            circuit specified by this genome.
        """

        input_mode = self.hyperparameters["quantum_input_mode"]

        if input_mode == "u3":
            return len(self.input_indexes) * 3
        elif input_mode in ["rx", "ry", "rz"]:
            return len(self.input_indexes)
        elif input_mode == "amplitude":
            return 2 ** len(self.input_indexes)
        else:
            raise ValueError(f"unknown quantum_input_mode={input_mode}")

    def n_quantum_outputs(self) -> int:
        """
        Used to specify how many values the quantum circuit will return
        so decoders can be properly generated.

        Returns:
            The number of outputs (the expected tensor size) for the quantum
            circuit specified by this genome.
        """

        output_mode = self.hyperparameters["quantum_output_mode"]

        if output_mode == "probs":
            return 2 ** len(self.output_indexes)

        elif output_mode == "expval":
            return len(self.output_indexes)

        else:
            raise ValueError(f"unknown quantum_output_mode={output_mode}")

    def is_valid(self) -> bool:
        """
        Returns:
            True if there is at least a path from the input qubits to the
            output qubits through the gates (i.e., the inputs can effect
            the outputs).  False, otherwise.
        """

        # determine which qubits this gate can be applied to so it will effect the output qubits
        self.sort_gates()

        reached_indexes = set(self.input_indexes)
        logger.debug(f"inital reached indexes now: {reached_indexes}")

        for gate in self.gates:
            if not gate.enabled:
                continue

            output_circuit_indexes = gate.get_output_circuit_indexes(self)
            input_circuit_indexes = gate.get_input_circuit_indexes(self)

            # if any of the input indexes for the gate are in the reached
            # qubit indexes, then this gate is effected by the input and we can add
            # its outputs as additional possible inputs

            if not set(input_circuit_indexes).isdisjoint(reached_indexes):
                reached_indexes.update(output_circuit_indexes)

            logger.debug(f"\treached indexes now: {reached_indexes}")

        valid = not reached_indexes.isdisjoint(self.output_indexes)
        logger.debug(
            f"output indexes are: {self.output_indexes}, circuit valid? {valid}"
        )

        return valid

    def dominates(self, other: CircuitGenome, loss: str = "loss") -> bool:
        """
        Determines if this genome dominates another genome. This method is needed because
        in the multi-objective case we can't just compare a single fitness value to determine
        if one genome is better than another.

        Args:
            other: is the other genome to compare to.

        Returns:
            True if this genome dominates another genome.
        """

        # TODO: update for multi objectives, but for now just use the given
        # loss key
        return self.fitness[loss] < other.fitness[loss]

    def get_gate_innovations(self) -> list[int]:
        """
        Returns:
            A sorted list of all the enabled gate innovation numbers in this
            genome.
        """
        gates = [gate.innovation_number for gate in self.gates if gate.enabled]
        gates.sort()
        return gates

    def get_historical_gate_innovations(self) -> list[int]:
        """Returns sorted unique innovation IDs of enabled gates.

        Speciation distance uses this set, so disabled gates are left out.
        Population duplicate identity uses :meth:`has_same_gates` (enabled
        innovation IDs only), matching steady state, islands, and speciation.

        Returns:
            Sorted unique innovation numbers over enabled gates in ``self.gates``.
        """

        return sorted({gate.innovation_number for gate in self.gates if gate.enabled})

    def get_historical_gate_signature(self) -> frozenset[tuple[int, bool]]:
        """Returns ``(innovation_number, enabled)`` pairs for every gate record.

        Kept for analysis of full gene history. Population strategies do not
        use this for duplicate identity; they use :meth:`has_same_gates`. If
        the same innovation appears enabled and disabled, both pairs are kept.

        Returns:
            A frozenset of innovation/enable pairs over ``self.gates``.
        """

        return frozenset((gate.innovation_number, gate.enabled) for gate in self.gates)

    def _shallowest_enabled_gates(self) -> dict[int, Gate]:
        """Returns the shallowest enabled gate for each innovation number.

        Returns:
            A mapping from innovation number to the enabled gate of smallest
            depth. Equal depths keep the earlier gate in ``self.gates``.
        """

        shallowest: dict[int, Gate] = {}
        for gate in self.gates:
            if not gate.enabled:
                continue
            current = shallowest.get(gate.innovation_number)
            if current is None or gate.depth < current.depth:
                shallowest[gate.innovation_number] = gate
        return shallowest

    def encoder_parameters(self) -> list[float]:
        """Returns the trainable encoder parameters in module order.

        A missing encoder, or one that is not a ``torch.nn.Module``,
        contributes nothing. Buffers are excluded.

        Returns:
            A flat list of finite floats. Empty when the encoder is not trainable.
        """

        return _trainable_parameter_values(getattr(self, "encoder", None))

    def decoder_parameters(self) -> list[float]:
        """Returns the trainable decoder parameters in module order.

        A missing decoder, or one that is not a ``torch.nn.Module``,
        contributes nothing. Buffers are excluded.

        Returns:
            A flat list of finite floats. Empty when the decoder is not trainable.
        """

        return _trainable_parameter_values(getattr(self, "decoder", None))

    def enabled_circuit_coordinates(
        self,
    ) -> dict[int, list[tuple[str, float, float]] | None]:
        """Returns enabled innovations as angle records or a presence marker.

        Disabled gates are omitted. When several enabled gates share an
        innovation number, the shallowest is kept. A gate with no parameters
        is ``None``: the structure distance treats it as a single presence bit.
        A parameterized gate is ``(name, value, period)`` in specification order.

        Returns:
            A mapping from innovation number to that gate's coordinates.

        Raises:
            ValueError: If a stored parameter is not a finite real number, or
                a parameter has no angular period.
        """

        coordinates: dict[int, list[tuple[str, float, float]] | None] = {}
        for innovation, gate in self._shallowest_enabled_gates().items():
            if len(gate.parameters) == 0:
                coordinates[innovation] = None
                continue
            angles: list[tuple[str, float, float]] = []
            for name, value in gate.parameters.items():
                period = gate.specs.get_parameter_period(name)
                if period is None:
                    raise ValueError(
                        f"'{gate.method_name}' parameter '{name}' has no angular period"
                    )
                angles.append((name, _gate_parameter_float(value), float(period)))
            coordinates[innovation] = angles
        return coordinates

    def has_same_gates(self, other: CircuitGenome) -> bool:
        """
        This checks to see if this genome has the exact same enabled
        gates as the other genome.

        Returns:
            True if both genomes have the same enabled gates innovation nubmers (but
            gates can potentially have different trained parameters).
        """

        self_gates = self.get_gate_innovations()
        other_gates = other.get_gate_innovations()

        logger.debug(
            f"comparing self gates {self_gates} to other gates {other_gates}, equal? {self_gates == other_gates}"
        )

        return self.get_gate_innovations() == other.get_gate_innovations()

    def copy(self, genome_number: int | None = None) -> CircuitGenome:
        """
        Creates a deep copy of this CircuitGenome, with potentially a new
        genome_number if it will be used as a child genome, e.g. for crossover
        or mutation.

        Args:
            genome_number: if this is specified, the copy will use this new genome
                number. This also means the fitness should be set to None as it will
                be modified via crossover or mutation.

        Returns:
            A copy of this genome, with potentially modified genome number and fitness.
        """

        fitness = self.fitness

        if genome_number is None:
            genome_number = self.genome_number
            fitness = None

        new_genome = CircuitGenome(
            genome_number=genome_number,
            target=self.target,
            input_qubits=self.input_qubits.copy(),
            output_qubits=self.output_qubits.copy(),
        )
        new_genome.metadata = self.metadata.copy()
        new_genome.fitness = fitness
        new_genome.hyperparameters = self.hyperparameters.copy()

        for gate in self.gates:
            new_genome.add_existing_gate(gate.copy())

        return new_genome

    def to_dict(self) -> dict[str, Any]:
        """
        Creates a dict representation of the circuit genome that can be converted to JSON
        or used for MPI serialization. This won't contain any of the qiskit or pennylane
        internals which will need to be recreated when it is loaded back with the
        CircuitGenome.from_dict method.

        Returns:
            A simple dict representation of this CircuitGenome.
        """

        serialized = {}
        serialized["fitness"] = self.fitness
        serialized["genome_number"] = self.genome_number
        # what this genome was evolved for, so a saved genome can be reloaded
        # and refined without anyone having to say what it was trained on
        serialized["task"] = self.task
        serialized["task_target"] = self.task_target
        serialized["metadata"] = self.metadata
        serialized["target"] = self.target
        serialized["input_qubits"] = self.input_qubits.copy()
        serialized["output_qubits"] = self.output_qubits.copy()
        serialized["hyperparameters"] = self.hyperparameters.copy()
        serialized["gates"] = []

        # A purely quantum genome has no classical stages; serialize those as
        # null so from_dict restores them as None.
        serialized["encoder"] = self.encoder.to_dict() if self.encoder else None
        serialized["decoder"] = self.decoder.to_dict() if self.decoder else None

        for gate in self.gates:
            serialized["gates"].append(gate.to_dict())

        return serialized

    @classmethod
    def from_dict(cls, serialized: dict[str, Any]) -> CircuitGenome:
        """
        Reconstructs a CircuitGenome from its ``to_dict`` representation.

        This rebuilds the genome's structure (qubits, gates, encoder, decoder,
        hyperparameters, fitness and metadata) but not the qiskit/pennylane
        model internals, which are recreated lazily by ``initialize_model``.

        Args:
            serialized: is a serialized version of a CircuitGenome created
                by the to_dict method.

        Returns:
            A circuit genome created from a serialized dict of a circuit genome.
        """

        # Qubits are (name, index) tuples in memory, but JSON serialization
        # turns them into lists. Restore them to tuples so they can be used as
        # dict keys (e.g., in generate_qiskit_circuit); lists would raise
        # "unhashable type: 'list'". tuple() is idempotent for already-tuple
        # qubits, so this is safe for non-JSON round-trips too.
        input_qubits = [tuple(qubit) for qubit in serialized["input_qubits"]]
        output_qubits = [tuple(qubit) for qubit in serialized["output_qubits"]]

        new_genome = CircuitGenome(
            genome_number=serialized["genome_number"],
            target=serialized["target"],
            input_qubits=input_qubits,
            output_qubits=output_qubits,
            metadata=serialized["metadata"],
            # absent in genomes written before these were recorded
            task=serialized.get("task"),
            task_target=serialized.get("task_target"),
        )
        new_genome.fitness = serialized["fitness"]
        new_genome.hyperparameters = serialized["hyperparameters"]

        # A null encoder/decoder round-trips as None (a purely quantum genome).
        serialized_encoder = serialized.get("encoder")
        serialized_decoder = serialized.get("decoder")

        new_genome.encoder = (
            Encoder.from_dict(serialized_encoder) if serialized_encoder else None
        )
        new_genome.decoder = (
            Decoder.from_dict(serialized_decoder) if serialized_decoder else None
        )

        for serialized_gate in serialized["gates"]:
            gate = Gate.from_dict(
                {
                    **serialized_gate,
                    "qubits": [tuple(qubit) for qubit in serialized_gate["qubits"]],
                }
            )
            new_genome.add_existing_gate(gate)

        return new_genome

    def retarget(self, target: str) -> None:
        """Switches this genome and all its gates to a different backend.

        Renames every gate's parameter keys to ``target``'s naming convention
        (see :meth:`Gate.retarget`) and updates ``self.target`` so the next
        :meth:`initialize_model` builds the circuit on that backend. This makes
        it possible to run a genome evolved on one backend (e.g. the pennylane
        search) on the other (e.g. qiskit, toward real hardware).

        Call this **before** :meth:`initialize_model`; it only re-labels the
        genome and does not rebuild an already-built ``hybrid_model``.

        Note:
            The trained gate angles and the classical encoder/decoder are
            untouched, so the rebuilt model is numerically equivalent. The two
            backends index the ``probs`` readout in opposite bit orders
            (pennylane big-endian, qiskit little-endian -- a backend-native
            convention the teacher circuits depend on, so it is not changed in
            :meth:`generate_qiskit_circuit`). Crossing backends therefore
            reverses the genome's output-qubit order, which flips the readout
            index between the two conventions so the decoder sees the same
            probability vector it was trained against. Reversal is its own
            inverse, so a round trip restores the original order.

        Args:
            target: The backend to switch to -- ``"qiskit"`` or ``"pennylane"``.

        Returns:
            None. Mutates the genome and its gates in place. A no-op if the
            genome is already on ``target``.

        Raises:
            ValueError: If ``target`` is neither ``"qiskit"`` nor
                ``"pennylane"``.
        """

        if target not in ("qiskit", "pennylane"):
            raise ValueError(
                f"Unknown target {target!r}; expected 'qiskit' or 'pennylane'."
            )

        if target == self.target:
            return

        for gate in self.gates:
            gate.retarget(target)

        # Reconcile the opposite probs bit-ordering of the two backends by
        # reversing the output-qubit order (see this method's Note). Both the
        # serialized qubit list and the cached circuit indexes are reversed so
        # the next initialize_model measures in the matching order.
        self.output_qubits = list(reversed(self.output_qubits))
        self.output_indexes = list(reversed(self.output_indexes))

        self.target = target

    def add_existing_gate(self, gate: Gate) -> None:
        """
        Adds a new already created gate to this quantum circuit, keeping the
        gates in order sorted first by depth and then by innovation number to
        handle any gates with the same depth (which shouldn't usually happen).

        Args:
            gate: is the gate to add.
        """

        bisect.insort(self.gates, gate, key=lambda g: (g.depth, g.innovation_number))

    def add_gate(
        self,
        depth: float,
        method_name: str,
        qubits: list[tuple[str, int]] = [],
        parameters: dict[str, float] = {},
        innovation_number: int | None = None,
    ) -> None:
        """
        Creates a new gate and adds it to this quantum circuit, keeping the
        gates in order sorted first by depth and then by innovation number to
        handle any gates with the same depth (which shouldn't usually happen).

        Args:
            depth: a number between 0 and 1 representing the depth of the gate in the circuit.
            method_name: the name of the method to invoke this gate on a qiskit QuantumCircuit
            qubits: a list of qubits to form the arguments to the gate method name, each is a tuple
                with a string for the input register name and then the index.
            parameters: a dict where the key is the parameter name and the value is the parameter value
            innovation_number: an optional innovation number for the new gate.
                Currently unused -- the created gate always assigns its own
                innovation number -- but accepted for call-site compatibility.
        """

        gate = Gate(
            depth=depth,
            method_name=method_name,
            qubits=qubits,
            parameters=parameters,
            target=self.target,
        )
        # make sure to add the gate in sorted order
        bisect.insort(self.gates, gate, key=lambda g: (g.depth, g.innovation_number))

    def sort_gates(self) -> None:
        """
        Sorts the gates in the circuit by their depth (useful if new gates are
        added or the circuit is mutated).

        Sort the gates first by depth then by innovation number (in case two gates
        somehow had the same depth).
        """
        self.gates.sort(key=lambda g: (g.depth, g.innovation_number))

    def get_possible_input_qubits(self, depth: float) -> list[int]:
        """
        Traces back the gates from the input to a given depth to determine which input
        qubits will effect any of the final output gates that are being measured.

        Args:
            depth: the depth a new gate will be added at, the results of this method will be
                used to determine which qubits can be used as input (control) parameters for
                the gate.

        Returns:
            A list of potential qubit indexes in this circuit that will effect the output
            qubits.
        """
        # determine which qubits this gate can be applied to so it will effect the output qubits
        self.sort_gates()

        possible_input_indexes = set(self.input_indexes)

        for gate in self.gates:
            if not gate.enabled:
                continue

            output_circuit_indexes = gate.get_output_circuit_indexes(self)
            input_circuit_indexes = gate.get_input_circuit_indexes(self)

            # if any of the input indexes for the gate are in the possible input
            # qubit indexes, then this gate is effected by the input and we can add
            # its outputs as additional possible inputs

            if not set(input_circuit_indexes).isdisjoint(possible_input_indexes):
                possible_input_indexes.update(output_circuit_indexes)

            if gate.depth >= depth:
                # we've gone through all gates ahead of the insertion
                # depth for this new gate.
                break

            if len(possible_input_indexes) == len(self.qubits):
                # all gates are possible so we can quit checking
                break

        return sorted(possible_input_indexes)

    def get_possible_output_qubits(self, depth: float) -> list[int]:
        """
        Traces back the gates from the output to a given depth to determine which output
        qubits will effect any of the final output gates that are being measured.

        Args:
            depth: the depth a new gate will be added at, the results of this method will be
                used to determine which qubits can be used as output (target) parameters for
                the gate.

        Returns:
            A list of potential qubit indexes in this circuit that will effect the output
            qubits.
        """
        # determine which qubits this gate can be applied to so it will effect the output qubits
        reverse_gates = sorted(
            self.gates, key=lambda g: (g.depth, g.innovation_number), reverse=True
        )

        possible_output_indexes = set(self.output_indexes)

        for gate in reverse_gates:
            if not gate.enabled:
                continue

            output_circuit_indexes = gate.get_output_circuit_indexes(self)
            input_circuit_indexes = gate.get_input_circuit_indexes(self)

            # if any of the output indexes for the gate are in the possible output
            # qubit indexes, then this gate effects the output and we can add its
            # inputs as effecting the output
            if not set(output_circuit_indexes).isdisjoint(possible_output_indexes):
                possible_output_indexes.update(input_circuit_indexes)

            if gate.depth <= depth:
                # we've gone through all gates ahead of the insertion
                # depth for this new gate.
                break

            if len(possible_output_indexes) == len(self.qubits):
                # all gates are possible so we can quit checking
                break

        return sorted(possible_output_indexes)

    def get_parameters_as_list(self) -> list[float]:
        """
        This is used to get the all the gate parameters as a list (in order
        of the sorted gates) so that they can be tracked by the qiskit
        and pennylane models.

        Returns:
            All the parameter values in this quantum circuit as a list of
            float values.
        """
        parameter_list = []

        for gate in self.gates:
            # set each gate and its parameters using the weight vector
            for parameter_name, value in gate.parameters.items():
                parameter_list.append(value)

        return parameter_list

    def get_active_parameters_as_list(self) -> list[float]:
        """Gets the parameter values of only the gates added to the circuit.

        A gate is "active" when it is enabled and not currently dropped -- i.e.
        exactly the gates :meth:`generate_qiskit_circuit` places into the
        circuit. The qiskit backend sizes its weight ``ParameterVector`` to
        these gates alone (qiskit's ``SamplerQNN`` requires the declared weight
        parameters to match the circuit's free parameters exactly), so the
        values copied into the trained weights must line up with them one for
        one. Disabled/dropped gates are skipped here, unlike
        :meth:`get_parameters_as_list`, which returns every gate's parameters.

        Returns:
            The active gates' parameter values, in gate order, as a list of
            floats.
        """

        return [
            value
            for gate in self.gates
            if gate.enabled and not self.is_gate_dropped(gate)
            for value in gate.parameters.values()
        ]

    def set_parameters_from_list(
        self, parameter_list: list[float | Tensor], active_only: bool = False
    ) -> list[float | Tensor]:
        """
        This takes a list of parameters and sets the float values of the gate
        parameters from them, in the same order as the matching getter.

        Args:
            parameter_list: is a list of floating point or tensor values which
                will be used to set the gate parameter values. When
                ``active_only`` is False it must line up with
                :meth:`get_parameters_as_list` (every gate); when True it must
                line up with :meth:`get_active_parameters_as_list` (only the
                enabled, non-dropped gates).
            active_only: if True, only the active gates (enabled and not dropped)
                are written, matching the qiskit weight vector; if False, every
                gate is written, matching the pennylane weight vector. This must
                agree with how the list being passed in was produced.

        Returns:
            The same ``parameter_list`` that was passed in (for convenience
            when chaining calls).
        """

        offset = 0
        for gate in self.gates:
            is_active = gate.enabled and not self.is_gate_dropped(gate)
            if active_only and not is_active:
                # Skip gates that were left out of the (qiskit) weight vector, so
                # their stored parameters are preserved rather than being read
                # from the wrong position in a shorter list.
                continue
            # set each gate and its parameters using the weight vector
            for parameter_name, value in gate.parameters.items():
                gate.parameters[parameter_name] = parameter_list[offset]
                offset += 1

        return parameter_list

    def set_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        """
        Restores the genome's hybrid-model weights from a state-dict snapshot.

        Copies every tensor from ``state_dict`` into the live hybrid model (so
        the encoder and decoder weights are restored in place), then reads the
        quantum-layer weight tensor back out and writes it into the genome's
        gate parameters via :meth:`set_parameters_from_list`, so the gate
        representation stays consistent with the trained weights. Typically
        called with a snapshot from :meth:`clone_state_dict` captured at the
        best validation epoch.

        Requires :meth:`initialize_model` to have already been called.

        Args:
            state_dict: A hybrid-model state dict (as produced by
                :meth:`clone_state_dict` or ``hybrid_model.state_dict()``)
                whose tensors should be copied into this genome.
        """

        with torch.no_grad():
            # copy all tensors from the saved state dict to the current
            # state dict (this will handle encoders/decoders)
            current_state_dict = self.hybrid_model.state_dict()

            for name, tensor in state_dict.items():
                current_state_dict[name].copy_(tensor)

            # get the quantum parameter list so we can use this to set
            # the CircuitGenome gate parameters

            # of course pennylane and qiskit use a slightly different name for
            # weights -- and a different length. PennyLane's weight tensor covers
            # every gate (disabled ones included, just unused), while qiskit's
            # covers only the active gates added to the circuit (see
            # generate_qiskit_circuit), so each is written back with the matching
            # gate set.
            if self.target == "pennylane":
                quantum_parameter_list = current_state_dict[
                    "quantum_layer.weights"
                ].tolist()
                self.set_parameters_from_list(quantum_parameter_list)
            else:
                quantum_parameter_list = current_state_dict[
                    "quantum_layer.weight"
                ].tolist()
                self.set_parameters_from_list(quantum_parameter_list, active_only=True)

    def parameters(self) -> Iterator[torch.nn.Parameter]:
        """Returns the trainable parameters of the genome's hybrid model.

        Mirrors ``torch.nn.Module.parameters`` so a trainer can treat a
        ``CircuitGenome`` like a standard PyTorch module -- e.g. building an
        optimizer over ``genome.parameters()`` -- without reaching into
        ``genome.hybrid_model`` directly.

        Requires :meth:`initialize_model` to have already been called.

        Returns:
            An iterator over the hybrid model's parameters (encoder, quantum
            layer, and decoder).
        """

        return self.hybrid_model.parameters()

    def count_trainable_parameters(self) -> int:
        """Counts the parameters training actually updates.

        What training updates is the encoder's and decoder's trainable weights
        plus the parameters of the enabled gates; disabled gates are skipped in
        the forward pass, so their parameters are never connected to the loss. A
        genome whose count is zero has nothing connected to the loss, so trainers
        evaluate it rather than train it (``backward()`` would fail with "element
        0 of tensors does not require grad").

        This is computed backend-independently -- the classical (non-quantum)
        trainable weights plus one count per enabled gate parameter -- so it does
        not depend on how long each backend's quantum weight vector is. (They
        differ: pennylane's holds a slot for every gate, qiskit's only for the
        gates actually added to the circuit.)

        Requires :meth:`initialize_model` to have already been called.

        Returns:
            The number of parameters training updates.
        """

        classical_parameters = sum(
            parameter.numel()
            for name, parameter in self.hybrid_model.named_parameters()
            if parameter.requires_grad and not name.startswith("quantum_layer")
        )
        enabled_gate_parameters = sum(
            len(gate.parameters) for gate in self.gates if gate.enabled
        )
        return classical_parameters + enabled_gate_parameters

    def clone_state_dict(self) -> dict[str, Tensor]:
        """Returns a detached, cloned snapshot of the hybrid model's state.

        The returned mapping is a deep copy of ``hybrid_model.state_dict()``
        (every tensor detached and cloned), so it is safe to hold onto while
        the live model keeps training and later restore via
        :meth:`set_state_dict`. Trainers use this to snapshot the
        best-performing weights during a run.

        Requires :meth:`initialize_model` to have already been called.

        Returns:
            A mapping from parameter name to a detached clone of its tensor,
            suitable to pass to :meth:`set_state_dict`.
        """

        with torch.no_grad():
            return {
                name: tensor.detach().clone()
                for name, tensor in self.hybrid_model.state_dict().items()
            }

    def initialize_model(self) -> None:
        """
        Will generate an appropriate pennylane or qiskit circuit for this
        circuit genome, given specified hyperparameters (which should be
        initialized with the genome). After this is completed, self.torch_model
        should be set to the model, which can take a tensor of input and
        calculate the outputs (which is wrapped in the forward method of
        CircuitGenome).

        This is idempotent: calling it again rebuilds the model from the
        genome's current gates and leaves it in the same state as a single
        call, on both targets. Callers therefore do not have to track whether a
        genome was already initialized -- ``SupervisedTrainer.train`` and
        ``save_circuit`` both call it unconditionally.

        Because the rebuild reads the gate parameter values stored on the
        genome, any weights learned into ``hybrid_model`` but not written back
        to the gates are discarded -- re-initializing resets the model to the
        genome's own parameters.

        Raises:
            ValueError: If ``self.target`` is neither ``"pennylane"`` nor
                ``"qiskit"``.
        """

        if self.target == "pennylane":
            self.generate_pennylane_circuit()
        elif self.target == "qiskit":
            self.generate_qiskit_circuit()
        else:
            raise ValueError(
                f"Unknown target {self.target} for circuit genome model generation."
            )

        n_quantum_inputs = self.n_quantum_inputs()
        n_quantum_outputs = self.n_quantum_outputs()
        quantum_input_mode = self.hyperparameters["quantum_input_mode"]
        n_qubits = len(self.qubits)

        class HybridModel(torch.nn.Module):
            """A torch module chaining encoder -> quantum layer -> decoder.

            Wraps the genome's three stages into a single ``torch.nn.Module``
            so its parameters can be optimized, snapshotted, and serialized
            together.

            Either classical stage may be ``None``, which drops it from the
            forward pass. A genome with both set to ``None`` is a purely
            quantum model: its inputs are fed straight into the quantum layer
            and its outputs are the raw circuit readout. This is what
            quantum-teacher imitation uses, where there is nothing classical to
            learn and the search is over the circuit alone.

            Args:
                encoder: The classical encoder mapping inputs to quantum-circuit
                    inputs, or ``None`` to feed inputs straight to the circuit.
                quantum_layer: The quantum layer (a qiskit ``TorchConnector`` or
                    a pennylane ``TorchLayer``).
                decoder: The classical decoder mapping quantum outputs to the
                    model outputs, or ``None`` to return the raw circuit
                    readout.
            """

            def __init__(
                self,
                encoder: Encoder | None,
                quantum_layer: TorchConnector | qml.qnn.TorchLayer,
                decoder: Decoder | None,
            ) -> None:
                super().__init__()
                self.encoder = encoder
                self.quantum_layer = quantum_layer
                self.decoder = decoder

            def forward(self, x: Tensor) -> Tensor:
                """Runs a forward pass through encoder, quantum layer, decoder.

                The encoder and decoder are each skipped when ``None``, so a
                purely quantum genome passes its inputs straight into the
                circuit and returns the raw readout.

                Args:
                    x: The input tensor (a single sample of shape
                        ``[n_inputs]`` or a batch of shape
                        ``[batch_size, n_inputs]``).

                Returns:
                    The decoded output tensor, or the raw quantum readout when
                    there is no decoder.
                """

                if self.encoder is not None:
                    x = self.encoder(x, self)

                # Expected shapes:
                #   single sample: [n_quantum_inputs]
                #   batch:         [batch_size, n_quantum_inputs]
                if quantum_input_mode == "amplitude":
                    assert n_qubits <= x.shape[-1] <= n_quantum_inputs, (
                        f"Amplitude encoding supports at most "
                        f"{n_quantum_inputs} inputs, and at least "
                        f"{n_qubits} inputs, "
                        f"but received {x.shape[-1]}."
                    )
                else:
                    assert x.shape[-1] == n_quantum_inputs, (
                        f"Expected {self.n_quantum_inputs} quantum inputs, "
                        f"but received {x.shape[-1]}."
                    )

                x = self.quantum_layer(x)

                # TODO: Need to implement masking dropped qubits and remove qubit protection
                dropout_qubits = getattr(
                    self,
                    "dropout_qubits",
                    set(),
                )
                output_qubits = getattr(
                    self,
                    "output_qubits",
                    [],
                )
                output_mode = getattr(
                    self,
                    "quantum_output_mode",
                    "expval",
                )
                if dropout_qubits:
                    x = apply_qubit_readout_dropout(
                        quantum_output=x,
                        output_qubits=output_qubits,
                        dropped_qubits=dropout_qubits,
                        output_mode=output_mode,
                    )

                # PennyLane may return [batch_size] for one quantum output.
                if n_quantum_outputs == 1:
                    if x.ndim == 1:
                        x = x.unsqueeze(-1)

                # Expected shapes:
                #   single sample: [n_quantum_outputs]
                #   batch:         [batch_size, n_quantum_outputs]
                assert x.shape[-1] == n_quantum_outputs

                if self.decoder is not None:
                    x = self.decoder(x, self)

                return x

        self.hybrid_model = HybridModel(self.encoder, self.torch_model, self.decoder)

        with torch.no_grad():
            # initialize the torch parameters
            # and of course the weight name is different
            if self.target == "pennylane":
                # PennyLane's TorchLayer is sized to every gate's parameters and
                # simply never reads the slots of disabled/dropped gates, so it
                # takes the full list.
                self.hybrid_model.quantum_layer.weights.copy_(
                    torch.tensor(self.get_parameters_as_list())
                )
            else:
                # The qiskit weight vector only covers the gates actually added
                # to the circuit (see generate_qiskit_circuit), so copy the
                # matching active parameters -- using the full list here would
                # mismatch the (shorter) weight tensor for any genome with a
                # disabled or dropped gate.
                self.hybrid_model.quantum_layer.weight.copy_(
                    torch.tensor(self.get_active_parameters_as_list())
                )

    def forward(
        self,
        x: Tensor,
    ) -> Tensor:
        """
        Does a forward pass through the ``hybrid_model`` built by the
        :meth:`initialize_model` method.

        Args:
            x: is the input sample batch to pass through the model.

        Returns:
            The model output tensor (encoder -> quantum layer -> decoder,
            skipping whichever classical stages are ``None``).
        """

        def describe_stage(stage: Encoder | Decoder | None) -> str:
            """Summarizes a classical stage's input/output sizes for logging.

            Args:
                stage: The encoder or decoder to describe, or ``None`` when the
                    genome has no such stage (a purely quantum model).

            Returns:
                ``"<n_inputs> -> <n_outputs>"``, or ``"none"`` when the stage is
                absent.
            """

            if stage is None:
                return "none"
            return f"{stage.n_inputs} -> {stage.n_outputs}"

        # lazy=True keeps this off the forward-pass hot path unless DEBUG is on.
        logger.opt(lazy=True).debug(
            "doing forward pass, encoder: {}, quantum_inputs: {}, "
            "quantum_outputs: {}, decoder: {}",
            lambda: describe_stage(self.encoder),
            self.n_quantum_inputs,
            self.n_quantum_outputs,
            lambda: describe_stage(self.decoder),
        )

        return self.hybrid_model(x)

    def generate_pennylane_circuit(
        self,
        device_name: str = "default.qubit",
    ) -> None:
        """
        Converts this genome into a PennyLane QNode-backed torch layer.

        Builds the PennyLane device and QNode implementing this circuit genome
        and stores the resulting ``qml.qnn.TorchLayer`` on ``self.torch_model``
        (this method has no return value).

        Args:
            device_name: Name of the PennyLane device to use.
        """
        # Create wire registers via qml.registers
        self.total_qubits = len(self.qubits)

        logger.info(
            f"input indexes: {self.input_indexes}, output_indexes: {self.output_indexes}"
        )

        # Instantiate PennyLane device
        dev = qml.device(
            device_name,
            wires=self.total_qubits,
        )

        output_mode = self.hyperparameters["quantum_output_mode"]
        logger.info(f"output mode is: {output_mode}")

        # Define the QNode function
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def qnode_fn(
            inputs: Tensor,
            weights: Tensor,
        ):

            # initialize the qubits given the specified input mode
            input_mode = self.hyperparameters["quantum_input_mode"]

            if input_mode == "u3":
                for i, w in enumerate(self.input_indexes):
                    start = i * 3
                    qml.U3(
                        inputs[..., start],
                        inputs[..., start + 1],
                        inputs[..., start + 2],
                        w,
                    )

            elif input_mode == "rx":
                for i, w in enumerate(self.input_indexes):
                    qml.RX(inputs[..., i], w)

            elif input_mode == "ry":
                for i, w in enumerate(self.input_indexes):
                    qml.RY(inputs[..., i], w)

            elif input_mode == "rz":
                for i, w in enumerate(self.input_indexes):
                    qml.RZ(inputs[..., i], w)

            elif input_mode == "basis":
                qml.BasisState(inputs, wires=self.input_indexes)

            elif input_mode == "amplitude":
                qml.AmplitudeEmbedding(
                    features=inputs,
                    wires=self.input_indexes,
                    normalize=True,
                    pad_with=0.0,
                )

            else:
                raise ValueError(f"Unknown quantum_input_mode={input_mode}")

            # Apply all gates in depth order
            self.sort_gates()
            offset = 0
            for gate in self.gates:

                # Structural enable/disable is controlled by evolution.
                # Dropout is temporary and only affects this forward pass.
                if gate.enabled and not self.is_gate_dropped(gate):
                    gate.add_to_pennylane_circuit(
                        self.qubits, weights=weights, offset=offset
                    )
                offset += len(gate.parameters)

            if output_mode == "probs":
                return qml.probs(wires=self.output_indexes)

            elif output_mode == "expval":
                expvals = [
                    qml.expval(qml.PauliZ(w))
                    for w in self.output_indexes  # self.register_map["output"]
                ]
                return expvals

            else:
                raise ValueError(f"Unknown quantum_output_mode={output_mode}")

        # set up the qiskit weights ParameterVector
        parameter_list = self.get_parameters_as_list()

        weight_shapes = {"weights": (len(parameter_list),)}

        self.torch_model = qml.qnn.TorchLayer(qnode_fn, weight_shapes)

    def generate_qiskit_circuit(self) -> None:
        """
        Converts this genome into a usable qiskit instantiation.

        Builds the qiskit ``QuantumCircuit`` (and its input/weight parameter
        vectors and ``SamplerQNN``) for this genome and stores the resulting
        ``TorchConnector`` on ``self.torch_model``; the circuit and parameter
        vectors are stored on ``self.qiskit_circuit`` / ``self.weight_vector``
        / ``self.qiskit_input_vector`` (this method has no return value).

        Of the readout modes in :data:`QUANTUM_OUTPUT_MODES`, this backend
        implements only ``"probs"``. The pennylane backend additionally
        implements ``"expval"``.

        Raises:
            NotImplementedError: If ``quantum_output_mode`` is a recognized mode
                that the qiskit backend does not implement.
            ValueError: If ``quantum_output_mode`` is not a recognized mode.
        """
        quantum_registers = []
        register_dict = {}
        for qubit_name, qubit_index in self.qubits:
            quantum_register = QuantumRegister(1, name=f"{qubit_name}-{qubit_index}")
            quantum_registers.append(quantum_register)
            register_dict[(qubit_name, qubit_index)] = quantum_register

        # unfortunately to get the correct number of output probs we need to use a
        # single output classical register
        #
        # The name matters and must stay QISKIT_CLASSICAL_REGISTER_NAME: when
        # unpacking a batched result, qiskit-machine-learning's SamplerQNN looks
        # for per-sample counts on a data field with that specific name. Under
        # any other name it silently falls back to counts aggregated over the
        # whole batch, which hands every sample in the batch the same output
        # (see test_qiskit_batched_forward.py).
        classical_register = ClassicalRegister(
            len(self.output_qubits), name=QISKIT_CLASSICAL_REGISTER_NAME
        )
        circuit = QuantumCircuit(*quantum_registers, classical_register)

        # initialize the qubits given the specified input mode
        input_mode = self.hyperparameters["quantum_input_mode"]
        inputs = ParameterVector("x", length=self.n_quantum_inputs())

        # keep a reference to the input ParameterVector so the circuit can be
        # drawn with the inputs bound to concrete values (see save_circuit).
        self.qiskit_input_vector = inputs

        if input_mode == "u3":
            for i, w in enumerate(self.input_indexes):
                start = i * 3
                circuit.u(inputs[start], inputs[start + 1], inputs[start + 2], w)

        elif input_mode == "rx":
            for i, w in enumerate(self.input_indexes):
                circuit.rx(inputs[i], w)

        elif input_mode == "ry":
            for i, w in enumerate(self.input_indexes):
                circuit.ry(inputs[i], w)

        elif input_mode == "rz":
            for i, w in enumerate(self.input_indexes):
                circuit.rz(inputs[i], w)

        else:
            raise ValueError(f"Unknown quantum_input_mode={input_mode}")

        # make sure we apply the gates in the correct ordering by depth
        self.sort_gates()

        # Only the gates actually added to the circuit get a trainable weight.
        # qiskit's SamplerQNN requires the declared weight parameters to match
        # the circuit's free parameters exactly, so disabled/dropped gates --
        # which are never added below -- must NOT reserve slots in the weight
        # vector. (PennyLane tolerates unused weight slots; qiskit raises
        # "Number of circuit parameters (N) does not match ...". Sizing over
        # self.gates here crashed every genome with a disabled parametric gate,
        # which is nearly all evolved genomes.) Structural enable/disable is
        # controlled by evolution; dropout is temporary and only affects this
        # forward pass.
        active_gates = [
            gate
            for gate in self.gates
            if gate.enabled and not self.is_gate_dropped(gate)
        ]

        # set up the weight vector used for tracking and training qiskit
        # gate weights -- one slot per active gate parameter, contiguous.
        n_weights = sum(len(gate.parameters) for gate in active_gates)
        self.weight_vector = ParameterVector("weights", length=n_weights)

        offset = 0
        for gate in active_gates:
            gate.add_to_qiskit_circuit(
                register_dict, circuit, self.weight_vector, offset
            )
            offset += len(gate.parameters)

        # qiskit indexes the probability vector little-endian (classical bit 0 is
        # the least-significant bit), the opposite of pennylane's big-endian
        # qml.probs. This is a deliberate, backend-native convention that the
        # teacher circuits rely on (see test_teacher_circuits), so it is kept
        # as-is here. CircuitGenome.retarget reconciles the two orderings when a
        # genome is moved between backends, by reversing its output-qubit order.
        for output_index, input_index in enumerate(self.output_indexes):
            circuit.measure(
                quantum_registers[input_index], classical_register[output_index]
            )

        # keep a reference to the assembled QuantumCircuit so it can be drawn
        # (e.g. in save_circuit via circuit.draw()) without reaching into the
        # QNN internals.
        self.qiskit_circuit = circuit

        # determine which type of QNN to utilize to get the appropriate
        # outputs
        output_mode = self.hyperparameters["quantum_output_mode"]

        if output_mode == "probs":
            # a hack to get the sampler to return the right number of qubits for the classical
            # output registers
            def identity_interpret(x: int) -> int:
                return x

            qnn = SamplerQNN(
                circuit=circuit,
                input_params=inputs,
                weight_params=self.weight_vector,
                input_gradients=True,
                interpret=identity_interpret,
                output_shape=2**circuit.num_clbits,
            )

            self.torch_model = TorchConnector(qnn)
            # logger.debug(f"parameter_list: {parameter_list}")
            # logger.debug(f"torch_model.weight: {self.torch_model.weight}")

        elif output_mode in QUANTUM_OUTPUT_MODES:
            # A recognized readout mode that only the pennylane backend builds a
            # model for. Refuse it here: leaving self.torch_model unset would
            # surface much later as an opaque AttributeError on a None model.
            raise NotImplementedError(
                f"quantum_output_mode={output_mode!r} is not implemented for the "
                "qiskit target; use 'probs', or run this genome on pennylane."
            )

        else:
            raise ValueError(f"Unknown quantum_output_mode={output_mode}")

    def metrics_tag(self) -> str:
        """Builds a short filename tag summarizing this genome's performance.

        Each task records different metrics, so the genome's own :attr:`task`
        selects what to report: a classification genome reports loss and
        accuracy, a reinforcement-learning genome reports returns, and any other
        task (e.g. quantum-teacher imitation) reports its training and
        validation loss.

        A genome that records no task, or has not been evaluated, is tagged
        ``"unevaluated"`` rather than failing -- this only names an artifact
        file, so it must never abort saving one.

        Returns:
            A filename-safe tag describing the genome's best metrics.
        """

        metadata = getattr(self, "metadata", {}) or {}
        training = metadata.get("best_training_metrics") or {}
        validation = metadata.get("best_validation_metrics") or {}
        fitness = getattr(self, "fitness", None) or {}

        try:
            if self.task == "classification":
                return (
                    f"trainloss_{training['loss']:.4f}_"
                    f"trainacc_{training['mean_class_accuracy']['mean']:.4f}_"
                    f"valloss_{validation['loss']:.4f}_"
                    f"valacc_{validation['mean_class_accuracy']['mean']:.4f}"
                )

            if self.task == "reinforcement_learning":
                return (
                    f"train_ret_{fitness['train_return_mean']:.4f}_"
                    f"val_ret_{fitness['eval_return_mean']:.4f}"
                )

            if self.task:
                # every other task trains per epoch against a loss
                return (
                    f"trainloss_{training['loss']:.4f}_"
                    f"valloss_{validation['loss']:.4f}"
                )
        except (KeyError, TypeError, ValueError):
            # a task whose metrics are missing or malformed still gets a name
            pass

        return "unevaluated"

    def draw_circuit_figure(self) -> Figure:
        """Draws this genome's quantum circuit using its target framework.

        Both targets draw with the genome's trained gate parameters bound to
        concrete values and the circuit inputs set to zero. The hybrid model is
        generated first when the genome has none yet (e.g. a genome just loaded
        with :meth:`from_dict`); an already-initialized genome is left untouched.

        Returns:
            The drawn circuit's matplotlib figure, which the caller owns and
            should close with ``plt.close``.

        Raises:
            ValueError: If ``self.target`` is neither ``"pennylane"`` nor
                ``"qiskit"``.
        """

        trained_weights = self.get_parameters_as_list()

        # Generate the hybrid model (and its circuit) exactly once, up front, so
        # the target-specific drawing below and draw_hybrid_model() both reuse
        # the same generation. Re-generating a qiskit circuit corrupts its cached
        # gate parameters ("Weight param ... not present in circuit"); an
        # already-initialized genome is left untouched.
        if getattr(self, "hybrid_model", None) is None:
            self.initialize_model()

        if self.target == "pennylane":
            # Generate the PennyLane QNode if one is not already present (e.g.
            # for a deserialized genome). self.torch_model is a
            # qml.qnn.TorchLayer wrapping the QNode; draw the underlying QNode
            # directly and pass the weights explicitly. Drawing the TorchLayer
            # would make it ALSO inject its own `weights` argument, raising "got
            # multiple values for argument 'weights'". The QNode's `inputs`
            # argument is the quantum circuit input (post-encoder), so it is
            # sized by n_quantum_inputs(), not the encoder's input size.
            if self.torch_model is None:
                self.generate_pennylane_circuit()

            weights = Tensor(trained_weights)
            x0 = torch.zeros(self.n_quantum_inputs())
            fig, ax = qml.draw_mpl(self.torch_model.qnode)(x0, weights)
            ax.set_title(f"Genome {self.genome_number}")
            return fig

        if self.target == "qiskit":
            # Generate the qiskit circuit only if one is not already present.
            # Regenerating an existing circuit is unsafe because each Gate
            # caches its qiskit Parameters, so a second generation would build
            # the circuit from the previous ParameterVector and no longer match
            # self.weight_vector.
            if getattr(self, "qiskit_circuit", None) is None:
                self.generate_qiskit_circuit()

            # Bind the trained gate weights (and zero inputs) so the drawing
            # shows concrete numbers rather than the symbolic "weights[i]" /
            # "x[i]" ParameterVector entries.
            bindings = {
                self.weight_vector[i]: float(value)
                for i, value in enumerate(trained_weights)
            }
            bindings.update({parameter: 0.0 for parameter in self.qiskit_input_vector})

            bound_circuit = self.qiskit_circuit.assign_parameters(bindings)
            fig = bound_circuit.draw(output="mpl")
            fig.suptitle(f"Genome {self.genome_number}")
            return fig

        raise ValueError(f"Cannot draw circuit for unknown target {self.target}")

    def save_circuit(
        self,
        insert_type: str,
        out_dir: str = "artifacts/",
        save_training_plot: bool = False,
    ) -> None:
        """
        Saves this genome into the specified output directory.

        Writes three artifacts for the genome: a ``genome_<n>.json`` serialized
        form (round-trippable via :meth:`from_dict`), a ``genome_<n>.txt``
        human-readable gate listing, and a ``<insert_type>_genome_<n>_<tag>.png``
        architecture diagram (the encoder/decoder stages with the genome's
        quantum circuit embedded). When ``save_training_plot`` is set, it also
        writes a ``<insert_type>_genome_<n>_<tag>_training.png`` line plot of the
        genome's per-epoch/episode training history.

        Args:
            insert_type: a tag to put at the beginning of the PNG filename, e.g.
                'best' for global_best genomes.
            out_dir: where to write the genome files.
            save_training_plot: when True, also write a training-history line
                plot (loss and mean class accuracy per epoch for classification;
                return and loss per episode for reinforcement learning), drawn
                from the genome's metadata via
                :func:`src.utils.training_plots.save_training_plot`.
        """
        os.makedirs(out_dir, exist_ok=True)

        json_path = os.path.join(out_dir, f"genome_{self.genome_number}.json")
        logger.info(f"writing genome to {json_path}")
        with open(json_path, "w") as fp:
            json.dump(self.to_dict(), fp, ensure_ascii=False, indent=4)

        # --- Text gate list ---
        txt_path = os.path.join(out_dir, f"genome_{self.genome_number}.txt")
        with open(txt_path, "w") as f:
            self.sort_gates()
            f.write(f"Genome {self.genome_number}\n")
            f.write(f"Qubits: {self.qubits}\n\n")
            for g in self.gates:
                if getattr(g, "enabled", True):
                    f.write(
                        f"{g.depth:.3f}  {g.method_name}  {g.qubits}  {g.parameters}\n"
                    )

        print("metadata:")
        print(self.metadata)

        tag = self.metrics_tag()

        # --- draw the quantum circuit using this genome's target framework ---
        try:
            fig = self.draw_circuit_figure()

            # Compose the single architecture diagram: the encoder layers, the
            # quantum input encoding, the quantum circuit drawn above embedded in
            # place, the output readout, and the decoder layers. draw_hybrid_model
            # rasterizes and embeds ``fig`` and then closes the composed figure.
            output_filename = f"{insert_type}_genome_{self.genome_number}_{tag}.png"
            draw_hybrid_model(
                out_dir,
                self,
                output_filename,
                quantum_circuit_fig=fig,
            )
            plt.close(fig)
        except Exception as e:
            logger.warning("Could not draw circuit!")
            logger.exception(e)

        # Optionally write the per-epoch/episode training-history line plot,
        # drawn from this genome's metadata. Best-effort (never raises).
        if save_training_plot:
            training_plots.save_training_plot(
                out_dir,
                self,
                f"{insert_type}_genome_{self.genome_number}_{tag}_training.png",
            )

    def clear_quantum_dropout(self) -> None:
        """Clears temporary quantum dropout masks.

        Clears the genome-level dropout state (dropped gate innovations and
        dropped qubits) and, when a hybrid model has already been built, resets
        its qubit-dropout mask so the next forward pass runs the complete
        evolved circuit.
        """
        self.dropout_gate_innovations.clear()
        self.dropout_qubits.clear()
        if hasattr(self, "hybrid_model") and hasattr(
            self.hybrid_model, "dropout_qubits"
        ):
            self.hybrid_model.dropout_qubits = set()

    def is_gate_dropped(self, gate) -> bool:
        """Returns whether a gate is dropped for the current forward pass."""
        if gate.innovation_number in self.dropout_gate_innovations:
            return True

        if not set(gate.qubits).isdisjoint(self.dropout_qubits):
            return True

        return False
