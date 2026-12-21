"""Tests for startup mutation ranges and the entangled initializer."""

from __future__ import annotations

import argparse
import random
from argparse import Namespace
from collections.abc import Callable

import pytest

from src.circuits.circuit import CircuitGenome
from src.circuits.gate_specifications import GateSpecifications
from src.circuits.pennylane_gate_specifications import (
    pennylane_gate_specifications,
)
from src.circuits.qiskit_gate_specifications import qiskit_gate_specifications
from src.evolution.initializer import (
    build_entangled_seed,
    circuit_wires,
    random_spanning_tree,
    require_entangled_gates,
    reserved_innovation_map,
    reserved_innovation_max,
    ry_parameter_name,
    seed_is_entangled,
)
from src.evolution.mutation import mutate_all_weights
from src.evolution.innovation import innovation_number_generator
from src.evolution.exaqc import EXAQC
from src.circuits.decoder import initialize_decoder
from src.circuits.encoder import initialize_encoder
from src.evolution.steady_state_population import SteadyStatePopulation
from src.examples.classification import build_parser as build_classification_parser
from src.examples.reinforcement_learning import (
    build_parser as build_reinforcement_learning_parser,
)
from src.examples.teacher import build_parser as build_teacher_parser
from src.utils import restart


def _compare(left: object, right: object) -> int:
    """Orders objects by ``fitness["loss"]``.

    Args:
        left: First genome-like object.
        right: Second genome-like object.

    Returns:
        Negative when ``left`` is better.
    """

    return left.fitness["loss"] - right.fitness["loss"]  # type: ignore[attr-defined]


def _search(
    initializer: str = "empty",
    startup_mutation_strategy: list[str] | None = None,
) -> EXAQC:
    """Builds a tiny search for initializer tests.

    Args:
        initializer: Startup initializer name.
        startup_mutation_strategy: Optional startup mutation strategy.

    Returns:
        A configured ``EXAQC`` instance with no archive.
    """

    innovation_number_generator.current_innovation_number = 0
    population = SteadyStatePopulation(max_population_size=4, compare=_compare)
    return EXAQC(
        gate_specifications=pennylane_gate_specifications,
        population=population,
        objective=lambda genome: None,
        initial_encoder=initialize_encoder(
            target="pennylane",
            encoding_str="linear",
            n_inputs=2,
            n_outputs=2,
            quantum_input_mode="ry",
            n_input_qubits=2,
        ),
        initial_decoder=initialize_decoder(
            target="pennylane", decoding_str="linear", n_inputs=4, n_outputs=2
        ),
        hyperparameters={
            "quantum_input_mode": "ry",
            "quantum_output_mode": "probs",
            "epochs": 1,
            "learning_rate": 0.01,
        },
        mutation_strategy=["uniform", "1", "2"],
        startup_mutation_strategy=startup_mutation_strategy,
        initializer=initializer,
        parent_strategy=["uniform", "2", "2"],
        input_qubits=[("input", 0), ("input", 1)],
        output_qubits=[("input", 0), ("input", 1)],
    )


def test_default_startup_uses_the_mutation_strategy() -> None:
    """Omitting the startup strategy keeps the historical mutation range."""

    search = _search()
    assert search.initializer == "empty"
    assert search.startup_mutation_strategy == ["uniform", "1", "2"]
    assert search.reserved_innovation_max == 0


def test_empty_initializer_rejects_zero_startup_mutations() -> None:
    """An empty seed cannot start with zero mutations."""

    with pytest.raises(SystemExit):
        _search(startup_mutation_strategy=["uniform", "0", "0"])


def test_entangled_seed_shares_homologous_innovation_ids() -> None:
    """Two seeds on the same tree share preparation and edge IDs."""

    wires = circuit_wires([("input", 0), ("input", 1)], [("input", 0), ("input", 1)])
    mapping = reserved_innovation_map(wires)
    first = build_entangled_seed(
        genome_number=1,
        target="pennylane",
        input_qubits=[("input", 0), ("input", 1)],
        output_qubits=[("input", 0), ("input", 1)],
        innovation_map=mapping,
        rng=random.Random(0),
    )
    second = build_entangled_seed(
        genome_number=2,
        target="pennylane",
        input_qubits=[("input", 0), ("input", 1)],
        output_qubits=[("input", 0), ("input", 1)],
        innovation_map=mapping,
        rng=random.Random(0),
    )
    assert first.get_gate_innovations() == second.get_gate_innovations()
    assert first.has_same_gates(second)
    assert first.metadata["seed_edges"] == second.metadata["seed_edges"]
    assert seed_is_entangled(2, [(0, 1)])


def _entangled_seed(target: str) -> CircuitGenome:
    """Builds a 2-wire entangled seed for ``target``.

    Args:
        target: Quantum backend, ``pennylane`` or ``qiskit``.

    Returns:
        The graph-state seed.
    """

    wires = circuit_wires([("input", 0), ("input", 1)], [("input", 0), ("input", 1)])
    return build_entangled_seed(
        genome_number=1,
        target=target,
        input_qubits=[("input", 0), ("input", 1)],
        output_qubits=[("input", 0), ("input", 1)],
        innovation_map=reserved_innovation_map(wires),
        rng=random.Random(0),
    )


@pytest.mark.parametrize(
    ("target", "specifications"),
    [
        ("pennylane", pennylane_gate_specifications),
        ("qiskit", qiskit_gate_specifications),
    ],
)
def test_entangled_seed_uses_the_backend_ry_parameter_name(
    target: str, specifications: GateSpecifications
) -> None:
    """RY angles use the active backend's parameter name.

    Args:
        target: Quantum backend under test.
        specifications: Gate set for ``target``.
    """

    expected = list(specifications["ry"].parameters)
    seed = _entangled_seed(target)
    ry_gates = [gate for gate in seed.gates if gate.method_name == "ry"]
    assert expected == [ry_parameter_name(target)]
    assert ry_gates
    for gate in ry_gates:
        assert list(gate.parameters) == expected
        assert gate.parameters[expected[0]] == pytest.approx(1.5707963267948966)

    seed.hyperparameters = {
        "quantum_input_mode": "ry",
        "quantum_output_mode": "probs",
    }
    seed.initialize_model()
    assert mutate_all_weights(seed)


def test_reserved_ids_are_not_reused_by_later_gates() -> None:
    """The innovation generator continues after the reserved seed range."""

    innovation_number_generator.current_innovation_number = 0
    search = _search(initializer="entangled")
    reserved = reserved_innovation_max(search.seed_innovation_map)
    assert search.reserved_innovation_max == reserved
    assert innovation_number_generator.current_innovation_number == reserved
    assert innovation_number_generator() == reserved + 1


def test_entangled_initializer_requires_ry_and_cz() -> None:
    """The entangled seed cannot be built from a gate set missing ry or cz."""

    reduced = pennylane_gate_specifications.use_only(["rx", "cx"])
    with pytest.raises(ValueError, match="ry"):
        require_entangled_gates(reduced)


def test_spanning_tree_connects_every_wire() -> None:
    """A random tree has n-1 edges and reaches every wire."""

    edges = random_spanning_tree(4, random.Random(1))
    assert len(edges) == 3
    reached = {0}
    changed = True
    while changed:
        changed = False
        for left, right in edges:
            if left in reached and right not in reached:
                reached.add(right)
                changed = True
            elif right in reached and left not in reached:
                reached.add(left)
                changed = True
    assert reached == {0, 1, 2, 3}


def test_startup_mutations_do_not_change_later_mutation_strategy() -> None:
    """A startup range of 0 is allowed for entangled seeds only."""

    search = _search(
        initializer="entangled",
        startup_mutation_strategy=["uniform", "0", "0"],
    )
    assert search.get_startup_mutation_count() == 0
    assert search.mutation_strategy == ["uniform", "1", "2"]


def _insert_generated(search: EXAQC, child: CircuitGenome, loss: float) -> None:
    """Gives a generated child a fitness and inserts it.

    Args:
        search: The search that generated ``child``.
        child: The genome to insert.
        loss: Fitness loss used by the population comparator.

    Returns:
        None. Inserts ``child`` into ``search``.
    """

    child.fitness = {"loss": loss, "target_metric": -loss}
    search.insert_genome(child)


def test_empty_startup_uses_the_startup_range() -> None:
    """Empty-seed initialization draws from the startup range only."""

    search = _search(startup_mutation_strategy=["uniform", "2", "5"])
    child = search.generate_genome()
    assert child.metadata["initializer"] == "empty"
    assert 2 <= child.metadata["startup_mutations"] <= 5
    assert search.mutation_strategy == ["uniform", "1", "2"]
    assert child.is_valid()


def test_entangled_alone_copies_the_graph_state_seed() -> None:
    """Entangled-alone initialization evaluates the seed with no mutations."""

    search = _search(
        initializer="entangled",
        startup_mutation_strategy=["uniform", "0", "0"],
    )
    child = search.generate_genome()
    methods = [gate.method_name for gate in child.gates]
    assert child.metadata["initializer"] == "entangled"
    assert child.metadata["startup_mutations"] == 0
    assert methods.count("ry") == 2
    assert methods.count("cz") == 1
    assert child.metadata["seed_edges"] == [[0, 1]]
    assert child.get_gate_innovations() == [1, 2, 3]
    assert child.is_valid()


def test_entangled_startup_then_applies_startup_mutations() -> None:
    """Entangled + mutations builds a seed, then mutates it."""

    search = _search(
        initializer="entangled",
        startup_mutation_strategy=["uniform", "2", "2"],
    )
    child = search.generate_genome()
    assert child.metadata["initializer"] == "entangled"
    assert child.metadata["startup_mutations"] == 2
    assert len(child.metadata["generated_by"]) == 2
    assert "seed_edges" in child.metadata
    assert child.is_valid()


def test_later_breeding_keeps_the_post_start_mutation_range() -> None:
    """After the population fills, mutation counts come from --mutation_strategy."""

    search = _search(startup_mutation_strategy=["uniform", "5", "5"])
    search.binary_crossover_rate = 0.0
    search.n_ary_crossover_rate = 0.0
    search.exponential_crossover_rate = 0.0
    for index in range(4):
        child = search.generate_genome()
        assert child.metadata["startup_mutations"] == 5
        _insert_generated(search, child, loss=float(index))
    assert not search.population.is_initializing()
    bred = search.generate_genome()
    assert "startup_mutations" not in bred.metadata
    assert 1 <= len(bred.metadata["generated_by"]) <= 2


@pytest.mark.parametrize(
    "build_parser",
    [
        build_classification_parser,
        build_reinforcement_learning_parser,
        build_teacher_parser,
    ],
)
def test_entry_points_default_to_the_empty_startup(
    build_parser: Callable[[], argparse.ArgumentParser],
) -> None:
    """Omitting the new flags keeps the historical empty-seed startup.

    Args:
        build_parser: Entry-point parser factory.
    """

    parser = build_parser()
    actions = {action.dest: action for action in parser._actions}
    assert actions["initializer"].default == "empty"
    assert actions["startup_mutation_strategy"].default is None


def test_older_archives_restart_with_the_empty_startup() -> None:
    """A run that never recorded the startup flags keeps the empty seed."""

    state = restart.RestartState(
        archive_path="run/genomes.sqlar",
        arguments={"mutation_strategy": ["uniform", "1", "3"], "number_genomes": 10},
        run_info={},
    )
    given = Namespace(
        initializer="entangled",
        startup_mutation_strategy=["uniform", "0", "0"],
        number_genomes=10,
    )
    arguments = restart.restart_arguments(state, given)
    assert arguments.initializer == "empty"
    assert arguments.startup_mutation_strategy is None
