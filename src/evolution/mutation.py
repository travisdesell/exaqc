import numpy as np

import math
import random

from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.circuits.gate_specifications import GateSpecification


def disable_gate(circuit: CircuitGenome) -> bool:
    """
    Selects a random enabled gate in the genome and disables it.

    Args:
        circuit: is the CircuitGenome to mutate

    Returns:
        True if the circuit was modified, False otherwise (e.g., if the
        genome had no enabled gates)
    """

    enabled_gates = [gate for gate in circuit.gates if gate.enabled]

    if len(enabled_gates) == 0:
        # there were no enabled gates
        return False

    # select a random enabled gate and disable it
    random_gate = random.choice(enabled_gates)
    random_gate.enabled = False

    return True


def enable_gate(circuit: CircuitGenome) -> bool:
    """
    Selects a random disabled gate in the genome and enables it.

    Args:
        circuit: is the CircuitGenome to mutate

    Returns:
        True if the circuit was modified, False otherwise (e.g., if the
        genome had no disabled gates)
    """

    disabled_gates = [gate for gate in circuit.gates if not gate.enabled]

    if len(disabled_gates) == 0:
        # there were no disabled gates
        return False

    # select a random disabled gate and enable it
    random_gate = random.choice(disabled_gates)
    random_gate.enabled = True

    return True


def qubit_swap(circuit: CircuitGenome, favor_enabled: bool = False) -> bool:
    """
    Selects a random gate and randomly replaces one qubit in the
    gate with a different qubit, not already in use by the gate. The
    gate being modified will be disabled and the new gate will be
    added with a different innovation number.  The depth of the new
    gate will be something randomly between the nearest gates on
    either side of the gate being mutated.

    Args:
        circuit: is the CircuitGenome to mutate
        favor_enabled: makes this mutation favored enabled gates
            when selecting a gate to apply on

    Returns:
        True if the circuit was modified, False otherwise, e.g., the
        genome had no gates using more than one qubit, or the genome
        had no gates using more than one qubit where there were spare
        qubits to swap to.
    """
    logger.debug("qubit swap mutation")

    if len(circuit.gates) == 0:
        # there were no gates
        logger.debug("no gates available")
        return False

    possible_gates = []
    for gate in circuit.gates:
        # a gate can be used if it has more than one qubit and
        # there is at least one extra qubit that in the circuit which
        # it is not using (that a gate could swap to).
        if len(gate.qubits) > 0 and len(gate.qubits) < len(circuit.qubits):
            possible_gates.append(gate)

    if len(possible_gates) == 0:
        # no possible gates to mutate
        logger.debug("no possible gates available")
        return False

    possible_enabled_gates = []
    possible_disabled_gates = []

    for gate in possible_gates:
        if gate.enabled:
            possible_enabled_gates.append(gate)
        else:
            possible_disabled_gates.append(gate)

    # select a random gate, make a copy of it for the
    # mutation and disable the original one. Select an
    # enabled gate if possible
    random_gate = None
    if favor_enabled:
        if len(possible_enabled_gates) > 0:
            random_gate = random.choice(possible_enabled_gates)
        else:
            random_gate = random.choice(possible_disabled_gates)
    else:
        random_gate = random.choice(circuit.gates)

    random_gate.enabled = False

    # create a copy of the randomly selected gate, enable it
    # and give it a new random depth
    new_gate = random_gate.copy(new_innovation_number=True)
    new_gate.enabled = True

    logger.debug(f"selected gate {new_gate.method_name} with qubits: {new_gate.qubits}")

    # select a random qubit from the gate for replacement
    replace_qubit = random.choice(new_gate.qubits)

    # select a random qubit from the circuit that was not
    # in use by the gate.
    selection_qubits = circuit.qubits.copy()
    for qubit in new_gate.qubits:
        selection_qubits.remove(qubit)

    if len(selection_qubits) == 0:
        # There are no possible qubits to swap in this gate, so we can't
        # perform this mutation.
        logger.debug("there is no qubit available to swap one of this gate's qubits to")
        return False

    new_qubit = random.choice(selection_qubits)
    logger.debug(f"replacing qubit {replace_qubit} with {new_qubit}")
    logger.debug(f"gate qubits before replace {new_gate.qubits}")

    # replace the selected qubit with the new qubit
    new_gate.qubits[new_gate.qubits.index(replace_qubit)] = new_qubit
    logger.debug(f"gate qubits after replace {new_gate.qubits}")

    # determine the new depth for the new gate, as it shouldn't be the exact same
    # as the parent gate but nearby. find the gates closest in depth on either side
    # or use 0 or 1 as the bounds if a gate isn't there and select randomly between
    # those bounds.

    min_depth = 0.0
    max_depth = 1.0

    for gate in circuit.gates:
        if gate.depth > min_depth and gate.depth < new_gate.depth:
            min_depth = gate.depth

        if gate.depth < max_depth and gate.depth > new_gate.depth:
            max_depth = gate.depth

    new_gate.depth = random.uniform(min_depth, max_depth)
    logger.debug(
        f"setting new gates depth randomly between {min_depth} and {max_depth}: {new_gate.depth}"
    )

    circuit.add_existing_gate(new_gate)
    circuit.sort_gates()

    return True


def reorder_gate(circuit: CircuitGenome, favor_enabled: bool = False) -> bool:
    """
    Selects a random gate and disables it. It then creates a copy of it
    and inserts it (enabled) into the genome at a new random depth.

    Args:
        circuit: is the CircuitGenome to mutate
        favor_enabled: makes this mutation favored enabled gates
            when selecting a gate to apply on

    Returns:
        True if the circuit was modified, False otherwise (e.g., if the
        genome had no gates)
    """

    if len(circuit.gates) == 0:
        # there were no gates
        return False

    possible_enabled_gates = []
    possible_disabled_gates = []

    for gate in circuit.gates:
        if gate.enabled:
            possible_enabled_gates.append(gate)
        else:
            possible_disabled_gates.append(gate)

    # select a random gate, make a copy of it for the
    # mutation and disable the original one. Select an
    # enabled gate if possible
    random_gate = None
    if favor_enabled:
        if len(possible_enabled_gates) > 0:
            random_gate = random.choice(possible_enabled_gates)
        else:
            random_gate = random.choice(possible_disabled_gates)
    else:
        random_gate = random.choice(circuit.gates)

    # disable the selected gate
    random_gate.enabled = False

    # create a copy of the randomly selected gate, enable it
    # and give it a new random depth
    new_gate = random_gate.copy(new_innovation_number=True)
    new_gate.enabled = True
    new_gate.depth = random.uniform(0.0, 1.0)

    circuit.add_existing_gate(new_gate)
    circuit.sort_gates()

    return True


def add_gate(
    gate_specification: GateSpecification,
    circuit: CircuitGenome,
    depth: float | None = None,
) -> bool:
    """Adds a gate to a circuit genome at a random depth.

    Each parameter is drawn from that parameter's fundamental domain. A gate
    with a parameter that has no angular period is not inserted.

    Args:
        gate_specification: The specification of the gate to add.
        circuit: The genome to mutate.
        depth: Depth in ``(0, 1)`` chosen by the caller. ``None`` draws one.

    Returns:
        ``False`` when a parameter has no angular period, or when the circuit
        does not have enough qubits. ``True`` when the gate was inserted.
    """

    # Reject a non-angle before depth and qubit selection, so those draws are
    # not consumed for a gate that cannot be initialized.
    for parameter_name in gate_specification.parameters:
        if gate_specification.get_parameter_period(parameter_name) is None:
            logger.debug(
                f"not adding {gate_specification.method_name}: parameter "
                f"'{parameter_name}' has no angular period"
            )
            return False

    # make sure there are enough qubits in the quantum circuit to
    # be able to add the gate
    if len(circuit.qubits) < len(gate_specification.qubits):
        return False

    if depth is None:
        depth = random.uniform(0.0, 1.0)

    # get the possible output qubits so we know which gates we can use for
    # outputs
    possible_input_indexes = circuit.get_possible_input_qubits(depth=depth)
    possible_output_indexes = circuit.get_possible_output_qubits(depth=depth)

    n_qubits = len(gate_specification.qubits)
    gate_qubits = [None] * n_qubits
    if n_qubits == 1:
        # this will require selecting a qubit which is both an input and an
        # output for this gate to be effective

        possible_indexes = set(possible_input_indexes).intersection(
            possible_output_indexes
        )

        if len(possible_indexes) == 0:
            # No single qubit is both reachable from the inputs and able to
            # affect the outputs, so a one-qubit gate cannot be effective here.
            # This is normal when the input and output qubits are disjoint (as
            # for teacher imitation) and the circuit does not yet connect them.
            logger.debug(
                "no qubit is both a possible input and a possible output, so a "
                "single-qubit gate cannot be added here"
            )
            return False

        # select one of these qubits for the gate parameter
        gate_qubits[0] = circuit.qubits[random.choice(list(possible_indexes))]

    elif (
        gate_specification.input_qubit_indexes
        == gate_specification.output_qubit_indexes
    ):
        # this is a gate where all qubits are both inputs and outputs. need to make
        # sure that at least one qubit is from the inputs and one is from the outputs

        input_index = random.choice(possible_input_indexes)
        possible_input_indexes.remove(input_index)
        logger.debug(f"\tselected input index: {input_index}")
        if input_index in possible_output_indexes:
            possible_output_indexes.remove(input_index)

        if len(possible_output_indexes) == 0:
            logger.error(
                "There were not enough possible input indexes to add this gate. This shouldn't happen."
            )
            return False

        output_index = random.choice(possible_output_indexes)
        possible_output_indexes.remove(output_index)
        logger.debug(f"\tselected output index: {output_index}")
        if output_index in possible_input_indexes:
            possible_input_indexes.remove(output_index)

        indexes = [input_index, output_index]

        remaining_indexes = set(possible_input_indexes).union(possible_output_indexes)

        if len(indexes) < n_qubits:
            n_to_sample = n_qubits - len(indexes)
            indexes.extend(random.sample(remaining_indexes, n_to_sample))

        random.shuffle(indexes)

        logger.debug(f"\tselected the following indexes: {indexes}")

        for i, index in enumerate(indexes):
            gate_qubits[i] = circuit.qubits[index]

    else:
        # at least one target/output qubit should take a possible output qubit
        # and at least one control/input qubit should take a possible input qubit

        first = True

        for i in range(n_qubits):
            logger.debug(
                f"\tselecting qubit {i} of {n_qubits}, inputs: {possible_input_indexes}, "
                f"outputs: {possible_output_indexes}"
            )

            if i not in gate_specification.output_qubit_indexes:
                # this argument is a control qubit and needs to come from an input qubit
                if len(possible_input_indexes) == 0:
                    # This gate needs more distinct control qubits than the
                    # circuit currently has reachable from its inputs -- e.g. a
                    # two-control gate on a circuit with a single input wire.
                    # Report failure so the caller retries with another gate.
                    logger.debug(
                        "ran out of possible input indexes while placing a control "
                        "qubit, so this gate cannot be added here"
                    )
                    return False

                index = random.choice(possible_input_indexes)
                logger.debug(
                    f"\t\tselected index {index} for an input only to be put at index {i}"
                )
                gate_qubits[i] = circuit.qubits[index]

                # remove this as a possible selection
                possible_input_indexes.remove(index)
                if index in possible_output_indexes:
                    possible_output_indexes.remove(index)
            else:
                # make sure the target gates go to possible output gates for at least
                # the first output

                index = None
                if first:
                    if len(possible_output_indexes) == 0:
                        # TODO: sometimes all the outputs get used up by the inputs by random
                        # chance, in this case we just need to try again.  there may be
                        # a smarter way to do this.
                        return False

                    index = random.choice(possible_output_indexes)
                else:
                    remaining_indexes = set(possible_input_indexes).union(
                        possible_output_indexes
                    )
                    if len(remaining_indexes) == 0:
                        # No qubits are left to fill this gate's remaining
                        # arguments; retry with another gate.
                        logger.debug(
                            "ran out of possible qubits while placing gate argument "
                            f"{i}, so this gate cannot be added here"
                        )
                        return False

                    index = random.choice(list(remaining_indexes))

                logger.debug(
                    f"\t\tselected index {index} for an output or input to be put at index {i} (first: {first})"
                )
                gate_qubits[i] = circuit.qubits[index]

                if first and index not in possible_output_indexes:
                    logger.error(
                        "There were not enough possible output indexes to add this gate. This shouldn't happen."
                    )
                    return False

                first = False

                # remove this as a possible selection
                if index in possible_output_indexes:
                    possible_output_indexes.remove(index)

                if index in possible_input_indexes:
                    possible_input_indexes.remove(index)

    gate_parameters = {}
    for parameter_name in gate_specification.parameters:
        gate_parameters[parameter_name] = gate_specification.sample_parameter(
            parameter_name
        )

    logger.debug(f"\tqubits are: {gate_qubits}")
    logger.debug(f"\tparameters are: {gate_parameters}")

    circuit.add_gate(
        depth=depth,
        method_name=gate_specification.method_name,
        qubits=gate_qubits,
        parameters=gate_parameters,
    )
    circuit.sort_gates()

    return True


def add_gate_with_selection(
    gate_specifications: list[GateSpecification],
    circuit: CircuitGenome,
) -> bool:
    """
    Adds a gate that will be effective in the quantum circuit.  This will first
    select a depth, and then given that depth determine which qubits can be
    possible inputs and possible outputs.

    Given the depth, the possible input and possible output qubits will determine
    which gates can be added. If the input and output qubits are disjoint, then
    only circuits which use multiple qubits can be added. If the input and output
    qubits overlap, then any gate could be added.

    Args:
        gate_specifications: are all the possible gate specifications for the
            gate types which could potentially be added to the circuit.
        circuit: is the CircuitGenome to mutate

    Returns:
        False if the gate method requires more qubits than are in the
        circuit, otherwise it should always return true
    """

    depth = random.uniform(0.0, 1.0)

    # get the possible input and output qubits so we know which gates we can use
    possible_input_indexes = circuit.get_possible_input_qubits(depth=depth)
    possible_output_indexes = circuit.get_possible_output_qubits(depth=depth)

    logger.debug(
        f"selecting appropriate add gates at depth {depth} with input indexes {possible_input_indexes} "
        f"and output indexes {possible_output_indexes}"
    )

    # the two sets share some qubits
    if not set(possible_input_indexes).isdisjoint(possible_output_indexes):
        logger.debug("input and output indexes share qubits, any gate allowed")
        gate_specification = random.choice(gate_specifications)

        logger.debug(f"\tattempting with selected {gate_specification}")
        return add_gate(gate_specification, circuit)

    else:
        logger.debug(
            "input and output indexes do not share qubits, use only multi-qubit gates"
        )

        possible_gate_specifications = []
        for gate in gate_specifications:
            if len(gate.qubits) > 1:
                possible_gate_specifications.append(gate)

        gate_specification = random.choice(possible_gate_specifications)

        logger.debug(f"\tattempting with selected {gate_specification}")
        return add_gate(gate_specification, circuit)


def mutate_some_weights(
    circuit: CircuitGenome,
    percentage: float = 0.2,
) -> bool:
    """Replaces a fraction of gate parameters with fresh samples.

    Each replacement is drawn from that parameter's fundamental domain. Disabled
    gates are included. At least one parameter is replaced when the circuit has
    any.

    Args:
        circuit: The genome to mutate.
        percentage: Fraction of parameters to replace. At least one is replaced
            when the circuit has a parameter.

    Returns:
        ``False`` when the circuit has no parameters. ``True`` when at least
        one parameter was replaced.

    Raises:
        ValueError: If a selected parameter name is unknown or has no angular
            period. Those checks run before any selected parameter is replaced.
    """

    gate_parameter_pairs = []

    for gate in circuit.gates:
        for parameter_name in gate.parameters.keys():
            gate_parameter_pairs.append((gate, parameter_name))

    if len(gate_parameter_pairs) == 0:
        # no weights to mutate
        return False

    random.shuffle(gate_parameter_pairs)

    # modify at least one parameter
    n_modifications = max(1, round(percentage * len(gate_parameter_pairs)))
    selected = gate_parameter_pairs[:n_modifications]
    for gate, parameter_name in selected:
        if gate.specs.get_parameter_period(parameter_name) is None:
            raise ValueError(
                f"'{gate.method_name}' parameter '{parameter_name}' has no angular period"
            )

    for gate, parameter_name in selected:
        gate.parameters[parameter_name] = gate.specs.sample_parameter(parameter_name)

    return True


def mutate_all_weights(
    circuit: CircuitGenome,
    scale: float = math.pi,
) -> bool:
    """Adds Gaussian noise to every gate parameter and wraps it by its period.

    The noise scale stays ``π`` by default. Wrapping uses the parameter's own
    period, so a controlled rotation is not folded by ``2π``. Disabled gates
    are included.

    Args:
        circuit: The genome to mutate.
        scale: Standard deviation of the normal noise added to each parameter.

    Returns:
        ``False`` when the circuit has no parameters. ``True`` when at least
        one parameter was perturbed.

    Raises:
        ValueError: If a parameter name is unknown, the parameter has no angular
            period, or the stored angle or the perturbed angle is nonfinite.
            A missing period or unknown name is rejected before any write. A
            nonfinite value fails inside the update loop, so an earlier
            parameter in that loop may already have been wrapped. The update
            is not atomic.
    """

    pairs = [
        (gate, parameter_name)
        for gate in circuit.gates
        for parameter_name in gate.parameters.keys()
    ]
    if len(pairs) == 0:
        return False

    for gate, parameter_name in pairs:
        if gate.specs.get_parameter_period(parameter_name) is None:
            raise ValueError(
                f"'{gate.method_name}' parameter '{parameter_name}' has no angular period"
            )

    for gate, parameter_name in pairs:
        perturbed = gate.parameters[parameter_name] + np.random.normal(scale=scale)
        gate.parameters[parameter_name] = gate.specs.wrap_parameter(
            parameter_name, perturbed
        )

    return True
