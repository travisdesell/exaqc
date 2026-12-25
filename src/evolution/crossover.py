import random
import torch

from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.circuits.decoder import Decoder
from src.circuits.encoder import Encoder
from src.circuits.gate import Gate


def _require_angular_parameters(gate: Gate) -> None:
    """Rejects a gate parameter that is not an angle.

    Args:
        gate: The gate whose parameters are about to be recombined.

    Returns:
        None.

    Raises:
        ValueError: If any parameter has no angular period. Call this before
            writing child parameters so a failure leaves them unchanged.
    """

    for name in gate.parameters:
        if gate.specs.get_parameter_period(name) is None:
            raise ValueError(
                f"'{gate.method_name}' parameter '{name}' has no angular period"
            )


def _periodic_line_search(
    gate: Gate, name: str, origin: float, others: list[float], r: float
) -> float:
    """Steps from ``origin`` along the mean shortest displacement, then wraps.

    This is reference-anchored mean shortest-displacement recombination, not a
    circular mean: a different ``origin`` for the same angles can produce a
    different result. ``D_T`` is the signed shortest step on that parameter's
    period. The exact half-period tie is the negative one, ``-T/2``. Float
    values extremely close to that tie can fall on opposite sides of it, so
    two equivalent stored representations need not produce the same child.

    Args:
        gate: The child gate, whose specification supplies the period.
        name: Parameter name.
        origin: The reference angle.
        others: Angles to step toward.
        r: Line-search coefficient. ``1`` is the mean of the shortest steps.

    Returns:
        ``W_T(origin + r * mean(D_T(origin, other)))``.

    Raises:
        ValueError: If ``name`` has no angular period.
    """

    displacements = [
        gate.specs.parameter_displacement(name, origin, other) for other in others
    ]
    mean_displacement = sum(displacements) / len(displacements)
    return gate.specs.wrap_parameter(name, origin + (r * mean_displacement))


def torch_simplex_crossover(
    modules: list[torch.nn.Module], r: float
) -> torch.nn.Module:
    """
    Perform simplex crossover on a list of
    Args:
        modules: is the list of torch.nn.Modules from the encoders or decoders of the
            crossover parents
        r: is the randomized line search value to use from the crossover operation
    """

    primary = modules[0]
    others = modules[1:]

    child = primary.copy()

    with torch.no_grad():
        child_state_dict = child.state_dict()
        for name in child_state_dict.keys():
            primary_tensor = primary.state_dict()[name]

            other_tensors = [other.state_dict()[name] for other in others]

            if torch.is_floating_point(primary_tensor) or torch.is_complex(
                primary_tensor
            ):
                # get the element wise mean of the other tensors
                tensor_mean = torch.stack(other_tensors).mean(dim=0)

                # copy_ into the child's parameter tensor in place. Assigning
                # child_state_dict[name] = ... would only rebind the local dict
                # entry and leave the child module's parameters unchanged.
                child_state_dict[name].copy_(
                    (r * (tensor_mean - primary_tensor)) + primary_tensor
                )

            else:
                # Integer and Boolean buffers, such as BatchNorm's
                # num_batches_tracked, cannot be averaged.
                child_state_dict[name].copy_(primary_tensor.clone())

        # child.load_state_dict(child_state_dict)

    return child


def crossover_encoder_decoder(
    parents: list[CircuitGenome], r: float
) -> tuple[Encoder | None, Decoder | None]:
    """
    Do crossover on encoders or decoders which are torch modules with
    parameters to also optimize.

    A purely quantum genome has no classical stages, in which case the
    corresponding stage is ``None`` and stays ``None`` in the child -- there is
    nothing to recombine.

    Args:
        parents: is the list of circuit genomes from the crossover operation
        r: is the randomized line search value to use from the crossover operation

    Returns:
        A tuple ``(encoder, decoder)`` for the child, where either entry is
        ``None`` when the parents carry no such stage.
    """

    encoder = None
    decoder = None

    if parents[0].encoder is None:
        encoder = None
    elif isinstance(parents[0].encoder, torch.nn.Module):
        encoders = [parent.encoder for parent in parents]
        encoder = torch_simplex_crossover(encoders, r)
    else:
        encoder = parents[0].encoder.copy()

    if parents[0].decoder is None:
        decoder = None
    elif isinstance(parents[0].decoder, torch.nn.Module):
        decoders = [parent.decoder for parent in parents]
        decoder = torch_simplex_crossover(decoders, r)
    else:
        decoder = parents[0].decoder.copy()

    return encoder, decoder


def exponential_crossover(
    child: CircuitGenome,
    p1: CircuitGenome,
    p2: CircuitGenome,
    c1: float = -2.0,
    c2: float = 0.5,
) -> None:
    """
    This recombines 2 parent genomes into a new child genome. A random depth is
    selected and all gates below that depth from p1 are added to the child genome,
    and all gates greater than or equal to that depth from p2 are added to the child.

    Args:
        child: an empty CircuitGenome to have gates added to by the parents.
        p1: The first parent to recombine.
        p2: The second parent to recombine.
        c1: Lower bound of the encoder/decoder simplex line-search draw.
        c2: Upper bound of the encoder/decoder simplex line-search draw.

    Returns:
        None. Mutates ``child`` by copying parent gates and crossing encoders
        and decoders.
    """

    crossover_depth = random.uniform(0, 1.0)

    logger.debug(f"exponential crossover at depth: {crossover_depth}")

    # add all gates in p1 with less depth than the crossover gate
    for gate in p1.gates:
        logger.debug(f"p1 gate {gate.innovation_number} at depth: {gate.depth}")
        if gate.depth < crossover_depth:
            logger.debug("\tadding!")
            child.add_existing_gate(gate.copy())
        else:
            logger.debug("\tnot adding.")

    for gate in p2.gates:
        logger.debug(f"p2 gate {gate.innovation_number} at depth: {gate.depth}")
        if gate.depth >= crossover_depth:
            logger.debug("\tadding!")
            child.add_existing_gate(gate.copy())
        else:
            logger.debug("\tnot adding.")

    child.metadata["parent_genomes"] = [p1.genome_number, p2.genome_number]
    child.metadata["generated_by"] = ["exponential_crossover"]

    # do crossover if encoder or decoders are torch modules with
    # parameters to also optimize

    # get the random value for the randomized simplex line search since
    # the rest of exponential crossover does not use one
    r = (random.uniform(0.0, 1.0) * (c2 - c1)) + c1

    child.encoder, child.decoder = crossover_encoder_decoder([p1, p2], r)

    return child


def binary_crossover(
    child: CircuitGenome,
    p1: CircuitGenome,
    p2: CircuitGenome,
    best_keep_rate: float = 0.75,
    other_keep_rate: float = 0.25,
    c1: float = -2.0,
    c2: float = 0.5,
) -> CircuitGenome:
    """Recombines two parent genomes into ``child``.

    A gate in both parents is always kept. Its parameters follow a line search
    along the signed shortest step on each parameter's period, then that result
    is wrapped into ``[-T/2, T/2)``. A gate in only one parent is kept at
    ``best_keep_rate`` or ``other_keep_rate`` and copies that parent's angle.

    Args:
        child: An empty genome that receives the recombined gates.
        p1: The primary parent. The caller decides which parent is primary;
            that is not required to be the fitter one.
        p2: The other parent.
        best_keep_rate: How often a gate only in ``p1`` is kept.
        other_keep_rate: How often a gate only in ``p2`` is kept.
        c1: Lower end of the random line-search coefficient.
        c2: Upper end of the random line-search coefficient.

    Returns:
        ``child``, with gates and classical stages filled in.

    Raises:
        ValueError: If a recombined parameter name is unknown, has no angular
            period, or an angle or the resulting displacement is nonfinite.
            A missing period is rejected before that gate's angles are written.
            A nonfinite angle fails while that gate is being recombined, and
            gates already inserted into ``child`` are not rolled back.
    """

    logger.debug("binary crossover with parents:")
    logger.debug(f"\tp1 fitness: {p1.fitness}")
    logger.debug(f"\tp2 fitness: {p2.fitness}")

    # get the random value for the randomized simplex line search
    r = (random.uniform(0.0, 1.0) * (c2 - c1)) + c1

    best_gates_by_innovation = {}
    for gate in p1.gates:
        best_gates_by_innovation[gate.innovation_number] = gate

    logger.debug(f"best parent has {len(p1.gates)}: {best_gates_by_innovation.keys()}")

    other_gates_by_innovation = {}
    for gate in p2.gates:
        other_gates_by_innovation[gate.innovation_number] = gate
    logger.debug(
        f"other parent has {len(p2.gates)}: {other_gates_by_innovation.keys()}"
    )

    # add gates from the best fit parent to the child
    for i, gate in best_gates_by_innovation.items():
        if i in other_gates_by_innovation.keys():
            logger.debug(f"adding gate innovation {i} because it is in both parents")
            # this gate is in the other circuit, always add it
            child_gate = gate.copy()

            # if the gate has parameters, recombine their
            # values
            if len(child_gate.parameters) > 0:
                other_gate = other_gates_by_innovation[i]
                _require_angular_parameters(child_gate)

                for p, v in child_gate.parameters.items():
                    line_search_value = _periodic_line_search(
                        child_gate, p, v, [other_gate.parameters[p]], r
                    )
                    child_gate.parameters[p] = line_search_value

                    logger.debug(
                        f"setting parameter {p} to {line_search_value}, p1 value: {v}, "
                        f"p2 value: {other_gate.parameters[p]}, r was: {r}"
                    )

            child.add_existing_gate(child_gate)

            # remove this gate from the other gates so we don't try to
            # re-add it
            del other_gates_by_innovation[i]

        elif random.uniform(0.0, 1.0) < best_keep_rate:
            # this gate isn't in the other parent but we're randomly
            # selecting to keep it based on the rate. parameters
            # will just be inherited from the parent
            logger.debug(
                f"adding gate innovation {i} because it is only in best parent but randomly selected"
            )
            child_gate = gate.copy()
            child.add_existing_gate(child_gate)

        # gate will not be added otherwise

    for i, gate in other_gates_by_innovation.items():
        if random.uniform(0.0, 1.0) < other_keep_rate:
            # this gate isn't in the best fit parent but we're randomly
            # selecting to keep it based on the rate. parameters
            # will just be inherited from the parent
            logger.debug(
                f"adding gate innovation {i} because it is only in other parent but randomly selected"
            )
            child_gate = gate.copy()
            child.add_existing_gate(child_gate)

    child_gate_innovations = [gate.innovation_number for gate in child.gates]

    logger.debug(f"child genome has {len(child.gates)} gates: {child_gate_innovations}")

    child.metadata["parent_genomes"] = [p1.genome_number, p2.genome_number]
    child.metadata["generated_by"] = ["binary_crossover"]

    child.encoder, child.decoder = crossover_encoder_decoder([p1, p2], r)

    return child


def n_ary_crossover(
    child: CircuitGenome,
    parents: list[CircuitGenome],
    primary_keep_rate: float = 0.75,
    other_keep_rate: float = 0.25,
    c1: float = -2.0,
    c2: float = 0.5,
) -> CircuitGenome:
    """Recombines two or more parent genomes into ``child``.

    The first parent is primary. A gate in the primary and at least one other
    parent is always kept. Its parameters follow a line search along the mean
    signed shortest step from the primary angle. A gate only in the other
    parents is kept at ``other_keep_rate``. When several of them have it, the
    child angle is the wrapped mean of the shortest steps from the first of
    those parents.

    Args:
        child: An empty genome that receives the recombined gates.
        parents: Parents ordered with the primary first.
        primary_keep_rate: How often a gate only in the primary parent is kept.
        other_keep_rate: How often a gate absent from the primary parent is kept.
        c1: Lower end of the random line-search coefficient.
        c2: Upper end of the random line-search coefficient.

    Returns:
        ``child``, with gates and classical stages filled in.

    Raises:
        ValueError: If a recombined parameter name is unknown, has no angular
            period, or an angle or the resulting displacement is nonfinite.
            A missing period is rejected before that gate's angles are written.
            A nonfinite angle fails while that gate is being recombined, and
            gates already inserted into ``child`` are not rolled back.
    """

    logger.debug("doing n-ary crossover")
    logger.debug("parent fitnesses now:")
    for parent in parents:
        logger.debug(f"\t{parent.fitness}")

    primary = parents[0]
    others = parents[1:]
    logger.debug(f"primary fitnesses: {primary.fitness}")
    for other in others:
        logger.debug(f"other fitness: {parent.fitness}")

    # get the random value for the randomized simplex line search
    r = (random.uniform(0.0, 1.0) * (c2 - c1)) + c1

    logger.debug(f"r for randomized line search: {r}")

    primary_gates_by_innovation: dict[int, Gate] = {}
    for gate in primary.gates:
        primary_gates_by_innovation[gate.innovation_number] = gate

    logger.debug(
        f"primary parent has {len(primary.gates)}: {primary_gates_by_innovation.keys()}"
    )

    # keep a list of the other gates so we can average their
    # parameter values to use in parmeter value recombinations
    other_gates_by_innovation: dict[int, list[Gate]] = {}
    for other_parent in others:
        for gate in other_parent.gates:
            if gate.innovation_number not in other_gates_by_innovation.keys():
                other_gates_by_innovation[gate.innovation_number] = []
            other_gates_by_innovation[gate.innovation_number].append(gate)

    logger.debug(
        f"other parents have {len(other_gates_by_innovation)} gates: {other_gates_by_innovation.keys()}"
    )
    logger.debug("other gate counts by innovation number:")
    for i, gate_list in other_gates_by_innovation.items():
        logger.debug(f"\t{i} - {len(gate_list)}")

    # add gates from the best fit parent to the child
    for i, gate in primary_gates_by_innovation.items():
        if i in other_gates_by_innovation.keys():
            logger.debug(f"adding gate innovation {i} because it is in both parents")
            # this gate is in the other circuit, always add it
            child_gate = gate.copy()

            # if the gate has parameters, recombine their
            # values
            if len(child_gate.parameters) > 0:
                other_gates = other_gates_by_innovation[i]
                _require_angular_parameters(child_gate)

                for p, v in child_gate.parameters.items():
                    line_search_value = _periodic_line_search(
                        child_gate,
                        p,
                        v,
                        [other_gate.parameters[p] for other_gate in other_gates],
                        r,
                    )
                    child_gate.parameters[p] = line_search_value

                    logger.debug(
                        f"setting parameter {p} to {line_search_value}, p1 value: {v}, "
                        f"r was: {r}"
                    )

            child.add_existing_gate(child_gate)

            # remove this gate from the other gates so we don't try to
            # re-add it
            del other_gates_by_innovation[i]

        elif random.uniform(0.0, 1.0) < primary_keep_rate:
            # this gate isn't in the other parent but we're randomly
            # selecting to keep it based on the rate. parameters
            # will just be inherited from the parent
            logger.debug(
                f"adding gate innovation {i} because it is only in best parent but randomly selected"
            )
            child_gate = gate.copy()
            child.add_existing_gate(child_gate)

        # gate will not be added otherwise

    for i, gate_list in other_gates_by_innovation.items():
        if random.uniform(0.0, 1.0) < other_keep_rate:
            # this gate isn't in the primary primary but we're randomly
            # selecting to keep it based on the rate.
            logger.debug(
                f"adding gate innovation {i} because it is only in other parent but randomly selected"
            )
            child_gate = gate_list[0].copy()

            # if the gate has parameters and there is more than
            # one parent in the other list, use the average of
            # the other gate parameter values. otherwise weights
            # will be directly inherited from the one parent

            # TODO: we could maybe recombine similar to above
            # by taking one as best but that's probably a bit
            # too complicated for not much benefit
            if len(gate_list) > 1 and len(child_gate.parameters) > 0:
                _require_angular_parameters(child_gate)
                for p, reference in list(child_gate.parameters.items()):
                    child_gate.parameters[p] = _periodic_line_search(
                        child_gate,
                        p,
                        reference,
                        [other_gate.parameters[p] for other_gate in gate_list],
                        1.0,
                    )
                    logger.debug(
                        f"setting parameter {p} to {child_gate.parameters[p]} "
                        f"from reference {reference}"
                    )

            child.add_existing_gate(child_gate)

    child_gate_innovations = [gate.innovation_number for gate in child.gates]

    child.metadata["parent_genomes"] = [p.genome_number for p in parents]
    child.metadata["generated_by"] = ["n_ary_crossover"]

    logger.debug(f"child genome has {len(child.gates)} gates: {child_gate_innovations}")

    child.encoder, child.decoder = crossover_encoder_decoder(parents, r)

    return child
