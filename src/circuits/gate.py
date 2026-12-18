from __future__ import annotations

from loguru import logger

from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import ParameterVector

import pennylane as qml

from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications
from src.circuits.pennylane_gate_specifications import pennylane_gate_specifications
from src.evolution.innovation import innovation_number_generator

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.circuits.circuit import CircuitGenome


class Gate:
    """
    Represents a gate within a quantum circuit, which could have multiple inputs
    and outputs, as well as potential paramaeters.  Contains appropriate information
    to go from this representation to adding the correct qiskit method to an existing
    circuit.
    """

    def __init__(
        self,
        depth: float,
        method_name: str,
        qubits: list[tuple[str, int]],
        parameters: dict[str, float] = {},
        innovation_number: int = None,
        target: str = "qiskit",
        enabled: bool = True,
    ):
        """
        Initializes a gate element in an evolved quantum circuit.

        Args:
            depth: is how deep in the circuit this gate appears, this will be a value
                greater than 0 and less than 1, with 0 being closest to the input and 1
                being closest to the output.
            method_name: is the method name used by qiskit to add the gate to a quantum circuit
            qubits: a list of qubits to form the arguments to the gate method name, each is a tuple with a string
                for the input register name and then the index. if the gate takes the whole register (and not
                individual qubits) then the second value will be None (e.g., for a Hadamard gate).
            parameters: is a dict where the keys are the parameter names and the values are the values
            innovation_number: is a unique number representing this gate across every evolved
                quantum circuit it appears in. if a value is not provided, a new innovation number will be generated
                for the gate.
            target: denotes whether you are adding qiskit or pennylane gates
            enabled: specifies if the gate is enabled for use or not. In the copy method this will preserve the
                enabled status from the gate being copied.
        """

        assert (depth > 0.0) and (depth < 1.0)
        self.depth = depth

        if innovation_number is None:
            self.innovation_number = innovation_number_generator()
        else:
            self.innovation_number = innovation_number

        self.method_name = method_name
        self.qubits = qubits
        self.parameters = parameters

        self.target = target
        if self.target == "qiskit":
            self.specs = qiskit_gate_specifications[self.method_name]
        else:
            self.specs = pennylane_gate_specifications[self.method_name]

        # the number of parameters and number of qubits provided need to be the
        # same as in the specifications
        assert len(self.qubits) == len(self.specs.qubits)

        assert len(self.parameters) == len(self.specs.parameters)

        self.enabled = enabled

    def get_input_circuit_indexes(self, circuit: CircuitGenome) -> list[int]:
        """
        Determines which qubit indexes in the circuit genome this gate uses as inputs, given
        the gate specification and its qubit names.

        Args:
            circuit: is the CircuitGenome to determine which qubit indexes this gate
                uses.

        Returns:
            A list of ints, where each is an index of a qubit in the circuit.
        """

        input_indexes = []

        # logger.debug(f'getting input qubits from circuit with qubits: {circuit.qubits}')

        for gate_qubit_index in self.specs.input_qubit_indexes:
            # get the qubit touple (register name and index in the register)
            # for the gate
            gate_qubit = self.qubits[gate_qubit_index]

            # figure out which index this qubit has in the circuit
            qubit_index = circuit.qubits.index(gate_qubit)

            input_indexes.append(qubit_index)

        return input_indexes

    def get_output_circuit_indexes(self, circuit: CircuitGenome) -> list[int]:
        """
        Determines which qubit indexes in the circuit genome this gate uses as outputs, given
        the gate specification and its qubit names.

        Args:
            circuit: is the CircuitGenome to determine which qubit indexes this gate
                uses.

        Returns:
            A list of ints, where each is an index of a qubit in the circuit.
        """

        output_indexes = []

        # logger.debug(f'getting output qubits from circuit with qubits: {circuit.qubits}')

        for gate_qubit_index in self.specs.output_qubit_indexes:
            # get the qubit touple (register name and index in the register)
            # for the gate
            gate_qubit = self.qubits[gate_qubit_index]

            # figure out which index this qubit has in the circuit
            qubit_index = circuit.qubits.index(gate_qubit)

            output_indexes.append(qubit_index)

        return output_indexes

    def to_dict(self) -> dict[str, any]:
        """
        Creates a dict version of this gate that can be used for MPI serialization or
        saving the gate to a JSON file.  This can be used to reconstruct the gate using
        Gate.from_dict().
        """
        serialized = {}
        serialized["depth"] = self.depth
        serialized["method_name"] = self.method_name
        serialized["qubits"] = self.qubits.copy()
        serialized["parameters"] = self.parameters.copy()
        serialized["innovation_number"] = self.innovation_number
        serialized["target"] = self.target
        serialized["enabled"] = self.enabled
        return serialized

    @classmethod
    def from_dict(cls, serialized: dict[str, any]) -> Gate:
        """
        Args:
            serialized: is a serialized Gate dict created by the to_dict method.

        Returns:
            A deserialized Gate from the serialized dict.
        """
        new_gate = Gate(
            depth=serialized["depth"],
            method_name=serialized["method_name"],
            qubits=serialized["qubits"],
            parameters=serialized["parameters"],
            innovation_number=serialized["innovation_number"],
            target=serialized["target"],
            enabled=serialized["enabled"],
        )

        return new_gate

    def retarget(self, target: str) -> None:
        """Switches this gate to a different backend, renaming its parameters.

        PennyLane and qiskit name the *same* gate angle differently -- a single
        rotation is ``phi`` on pennylane but ``theta`` on qiskit, and the U
        gate's third Euler angle is ``delta`` on pennylane but ``lam`` on
        qiskit. :meth:`add_to_qiskit_circuit` passes the parameter-dict keys
        straight through as keyword arguments to the qiskit gate method, so a
        genome evolved on one backend cannot be built on the other until its
        keys match the target's spec. The parameter *values* are unchanged; only
        the keys are renamed, positionally (``specs.parameters`` is in the same
        order on both backends), and ``self.specs`` is swapped to the target's.

        Args:
            target: The backend to switch to -- ``"qiskit"`` or ``"pennylane"``.

        Returns:
            None. Updates ``self.target``, ``self.specs`` and the keys of
            ``self.parameters`` in place. A no-op if already on ``target``.

        Raises:
            ValueError: If ``target`` is neither ``"qiskit"`` nor
                ``"pennylane"``.
            KeyError: If this gate's ``method_name`` has no specification for
                ``target``.
        """

        if target == self.target:
            return

        if target == "qiskit":
            new_specs = qiskit_gate_specifications[self.method_name]
        elif target == "pennylane":
            new_specs = pennylane_gate_specifications[self.method_name]
        else:
            raise ValueError(
                f"Unknown target {target!r}; expected 'qiskit' or 'pennylane'."
            )

        old_specs = self.specs
        self.parameters = {
            new_specs.parameters[old_specs.parameters.index(name)]: value
            for name, value in self.parameters.items()
        }
        self.target = target
        self.specs = new_specs

    def copy(self, new_innovation_number: bool = False) -> Gate:
        """
        Creates a deep copy of this Gate.

        Args:
            new_innovation_number: if True, the copied gate will have a new innovation
                number instead of this gates innovation number (useful for mutating an
                existing gate into a new one).

        Returns:
            A deep copy of this gate, potentially with a new innovation number.
        """

        innovation_number = self.innovation_number
        if new_innovation_number:
            innovation_number = None

        return Gate(
            depth=self.depth,
            method_name=self.method_name,
            qubits=self.qubits.copy(),
            parameters=self.parameters.copy(),
            innovation_number=innovation_number,
            target=self.target,
            enabled=self.enabled,
        )

    def add_to_qiskit_circuit(
        self,
        register_dict: dict[tuple[str, int], QuantumRegister],
        circuit: QuantumCircuit,
        weight_vector: ParameterVector,
        offset: int,
    ):
        """
        Adds this gate to the qiskit QuantumCircuit using reflection
        to specify the correct method along with the given parameters.

        Args:
            register_dict: is a dict of qubit tuples to the appropriate quantum register
            circuit: is the qiskit QuantumCircuit to add this gate to
            weight_vector: is the qiskit ParameterVector tracking all the weights of
                the quantum circuit so it can be trained.
            offset: is the starting offset to set parameters of this gate from
        """

        logger.debug(
            f"adding gate {self.method_name}(qubits={self.qubits}, params={self.parameters}"
        )

        gate_method = getattr(circuit, self.method_name)

        qubit_args = {}

        # Bind to the weight vector we were handed, every time. These bindings
        # must never be cached across circuit builds: each build creates a fresh
        # ParameterVector, and qiskit Parameters compare by identity rather than
        # by name, so reusing bindings from an earlier build would put stale
        # Parameter objects in the circuit while the QNN is told about the new
        # ones -- which fails with a confusing "Weight param weights[0] not
        # present in circuit". Rebuilding here is what makes
        # ``CircuitGenome.initialize_model`` safe to call more than once.
        self.qiskit_parameters = {}

        for name in self.parameters:
            self.qiskit_parameters[name] = weight_vector[offset]
            offset += 1

        for i, qubit in enumerate(self.qubits):
            qubit_name = qubit[0]
            qubit_index = qubit[1]
            argument_name = self.specs.qubits[i]
            logger.debug(
                f"\tsetting argument '{argument_name}' = '{qubit_name}[{qubit_index}]'"
            )

            # assign the values for the qubit arguments to the method
            # name
            qubit_args[argument_name] = register_dict[qubit]

        gate_method(**self.qiskit_parameters, **qubit_args)

    def add_to_pennylane_circuit(
        self,
        circuit_qubits: list[tuple[str, int]],
        weights: list[float],
        offset: int,
    ):
        """
        Adds this gate to a PennyLane circuit using the provided wire registers.

        Handles native PennyLane gates, decompositions for unsupported gates,
        multi-qubit / controlled gates, parametric gates, and adjoint (.adjoint) gates.

        Args:
            circuit_qubits: the list of all qubits in the circuit so we can map the qubit names
                to wire indexes (ints).
            registers: a dictionary mapping register names to PennyLane wires (lists of ints).
            weights: the list of parameters to set the gate values from, this is in the ordering
                provided by CircuitGenome.get_parameters_as_list()
            offset: is the starting point to pull parameters from in the parameter list
        """
        if not self.enabled:
            # logger.debug(f"Gate {self.method_name} is disabled; skipping.")
            return

        spec = pennylane_gate_specifications[self.method_name]
        n_qubits = getattr(spec, "n_qubits", len(self.qubits))

        # Build qubit wire list
        qubit_wires = []
        for i in range(n_qubits):
            qubit_wires.append(circuit_qubits.index(self.qubits[i]))

        param_values = weights[offset : offset + len(self.parameters)]

        """
        # Resolve parameters
        if params is not None:
            param_values = [
                params[f"{self.innovation_number}:{name}"] for name in self.parameters
            ]
        else:
            param_values = list(self.parameters.values())
        """

        pennylane_op_name = getattr(spec, "pennylane_op", None)

        decomposition_module = __import__(
            "src.circuits.pennylane_decompositions", fromlist=["*"]
        )

        try:
            if pennylane_op_name is not None:
                # Handle adjoint gates
                if ".adjoint" in pennylane_op_name:
                    base_op_name = pennylane_op_name.split(".")[0]
                    gate_cls = getattr(qml, base_op_name)
                    # Apply adjoint to all wires
                    gate_cls(*param_values, wires=qubit_wires).adjoint()
                    # logger.debug(
                    #     f"Added adjoint gate {self.method_name} on wires {qubit_wires}"
                    # )
                    return

                # Regular gate
                gate_cls = getattr(qml, pennylane_op_name)
                gate_cls(*param_values, wires=qubit_wires)
                # logger.debug(
                #     f"Added native gate {self.method_name} ({pennylane_op_name}) on wires {qubit_wires}"
                # )

            else:
                # Use decomposition if native gate unavailable
                decomp_func = getattr(decomposition_module, self.method_name, None)
                if decomp_func is None:
                    raise ValueError(
                        f"No decomposition found for gate '{self.method_name}'"
                    )
                decomp_func(*param_values, *qubit_wires)
                # logger.debug(
                #     f"Added decomposed gate {self.method_name} on wires {qubit_wires}"
                # )

        except Exception as e:
            logger.error(f"Failed to add gate {self.method_name}: {e}")
            raise

    def describe_pennylane_circuit(
        self,
        circuit_qubits: list[tuple[str, int]],
    ):
        """
        Print EXACTLY the same messages as add_to_pennylane_circuit(),
        but without executing any PennyLane operations.
        This should be called ONCE at circuit generation time.

        Args:
            circuit_qubits: is the list of qubit tuples so we can index the parameter
                qubit tuples to get the wire index (int).
        """
        if not self.enabled:
            logger.debug(f"Gate {self.method_name} is disabled; skipping.")
            return

        spec = pennylane_gate_specifications[self.method_name]
        n_qubits = getattr(spec, "n_qubits", len(self.qubits))

        pennylane_op_name = getattr(spec, "pennylane_op", None)

        # Build qubit wire list
        qubit_wires = []
        for i in range(n_qubits):
            qubit_wires.append(circuit_qubits.index(self.qubits[i]))

        if pennylane_op_name is not None:
            if ".adjoint" in pennylane_op_name:
                logger.debug(
                    f"Added adjoint gate {self.method_name} on wires {qubit_wires}"
                )
                return

            logger.debug(
                f"Added native gate {self.method_name} ({pennylane_op_name}) on wires {qubit_wires}"
            )
        else:
            logger.debug(
                f"Added decomposed gate {self.method_name} on wires {qubit_wires}"
            )
