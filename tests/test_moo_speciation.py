"""NSGA-II ranking inside steady-state speciation."""

from __future__ import annotations

import math
from argparse import Namespace

import pytest

from src.evolution.moo.nsga2 import (
    NSGA2,
    crowding_distances,
    nsga2_ranks_and_crowding,
    nsga2_sort,
)
from src.evolution.moo.objective_spec import ObjectiveSpec
from src.evolution.moo.speciation import MultiObjectiveSteadyStateSpeciation
from src.utils.restart import RestartState, restart_arguments
from tests.test_steady_state_speciation import MockGenome, compatible, distant

LOSS = ObjectiveSpec(name="loss", sign=1.0)
ACCURACY = ObjectiveSpec(name="accuracy", sign=-1.0)
OBJECTIVES = [LOSS, ACCURACY]


class FitGenome:
    """Genome stub with only the fields NSGA-II ranking reads.

    Args:
        genome_number: Unique genome identifier.
        fitness: Objective values keyed by name.
    """

    def __init__(self, genome_number: int, fitness: dict[str, float]) -> None:
        """Store the identifier and fitness."""

        self.genome_number = genome_number
        self.fitness = fitness
        self.metadata: dict[str, object] = {}


def scored(genome_number: int, loss: float, accuracy: float, mask: int) -> MockGenome:
    """Return a genome that can share a species with other ``scored`` genomes.

    Args:
        genome_number: Unique identity.
        loss: Minimized objective.
        accuracy: Maximized objective.
        mask: Distinguishes enabled innovations so the genome is not a
            duplicate of a different mask.

    Returns:
        A mock genome whose structural distance to another ``scored`` genome
        is 0.4.
    """

    genome = compatible(genome_number, loss, mask, target_metric=accuracy)
    genome.fitness["accuracy"] = accuracy
    return genome


def far(
    genome_number: int, loss: float, accuracy: float, pair: tuple[int, int]
) -> MockGenome:
    """Return a genome structurally far from ``scored`` genomes.

    Args:
        genome_number: Unique identity.
        loss: Minimized objective.
        accuracy: Maximized objective.
        pair: Two innovation IDs used as the history.

    Returns:
        A mock genome with that two-gene history.
    """

    genome = distant(genome_number, loss, pair)
    genome.fitness["accuracy"] = accuracy
    genome.fitness["target_metric"] = accuracy
    return genome


def make_moo(
    max_population_size: int = 10,
    species_threshold: float = 0.5,
    inter_species_parent_rate: float = 0.0,
    rng_seed: int = 0,
    **kwargs: object,
) -> MultiObjectiveSteadyStateSpeciation:
    """Build an NSGA-II speciation population for unit tests.

    Args:
        max_population_size: Global capacity.
        species_threshold: Join threshold.
        inter_species_parent_rate: Inter-species parent probability.
        rng_seed: RNG seed.
        **kwargs: Extra constructor overrides. ``max_species_size`` defaults
            to ``max_population_size``.

    Returns:
        A speciation strategy ranked by loss and accuracy.
    """

    if "max_species_size" not in kwargs:
        kwargs["max_species_size"] = max_population_size
    return MultiObjectiveSteadyStateSpeciation(
        max_population_size=max_population_size,
        objectives=OBJECTIVES,
        species_threshold=species_threshold,
        inter_species_parent_rate=inter_species_parent_rate,
        rng_seed=rng_seed,
        **kwargs,
    )


def test_crowding_distances_match_nsga2_and_skip_nonfinite_ranges() -> None:
    """The pure crowding helper matches NSGA-II and never returns NaN."""

    population = [
        FitGenome(index, {"loss": float("nan"), "accuracy": float("nan")})
        for index in range(3)
    ]
    distances = crowding_distances(population, [0, 1, 2], OBJECTIVES)
    for distance in distances.values():
        assert math.isfinite(distance) or math.isinf(distance)
        assert not math.isnan(distance)

    spread = [
        FitGenome(1, {"loss": 0.1, "accuracy": 0.5}),
        FitGenome(2, {"loss": 0.1, "accuracy": 0.7}),
        FitGenome(3, {"loss": 0.1, "accuracy": 0.9}),
    ]
    pure = crowding_distances(spread, [0, 1, 2], OBJECTIVES)
    NSGA2(4, OBJECTIVES)._assign_crowding_distance(spread, [0, 1, 2])
    for index, distance in pure.items():
        assert spread[index].metadata["crowding_distance"] == distance
    assert math.isinf(spread[0].metadata["crowding_distance"])
    assert math.isfinite(spread[1].metadata["crowding_distance"])


def test_nsga2_sort_orders_by_rank_then_crowding_and_genome_number() -> None:
    """Ties keep the newer genome only when eviction asks for that."""

    older = FitGenome(2, {"loss": 0.2, "accuracy": 0.5})
    newer = FitGenome(9, {"loss": 0.2, "accuracy": 0.5})
    assert [
        genome.genome_number for genome in nsga2_sort([newer, older], OBJECTIVES)
    ] == [
        2,
        9,
    ]
    preferred = nsga2_sort([older, newer], OBJECTIVES, prefer_newer=True)
    assert [genome.genome_number for genome in preferred] == [9, 2]

    dominated = FitGenome(3, {"loss": 0.9, "accuracy": 0.1})
    ordered = nsga2_sort([dominated, older], OBJECTIVES)
    assert ordered[0] is older
    assert nsga2_ranks_and_crowding([older, dominated], OBJECTIVES)[1][0] == 1


def test_species_eviction_keeps_the_local_front_when_globally_dominated() -> None:
    """A full niche drops its own worst member, not a global dominator."""

    pop = make_moo(max_population_size=10, max_species_size=2)
    globally_best = far(1, 0.0, 1.0, (10, 20))
    local_a = scored(2, 0.5, 0.4, 0)
    local_b = scored(5, 0.6, 0.8, 1)
    local_worst = scored(4, 0.9, 0.1, 2)
    for genome in (globally_best, local_a, local_b, local_worst):
        assert pop.insert_genome(genome)

    retained = {genome.genome_number for genome in pop._all_genomes()}
    assert retained == {1, 2, 5}
    assert local_worst.metadata["discard_reason"] == "worse_than_species"
    assert local_worst.metadata["lost_to"] == 5
    assert globally_best.metadata["pareto_rank"] == 0
    assert local_a.metadata["pareto_rank"] == 1
    assert local_b.metadata["pareto_rank"] == 1
    assert pop.get_best_genome() is globally_best
    assert pop.get_pareto_front() == [globally_best]
    before = {
        genome.genome_number: (
            genome.metadata["pareto_rank"],
            genome.metadata["crowding_distance"],
        )
        for genome in pop._all_genomes()
    }
    nsga2_sort(pop._species_of(local_a).genomes, OBJECTIVES)
    after = {
        genome.genome_number: (
            genome.metadata["pareto_rank"],
            genome.metadata["crowding_distance"],
        )
        for genome in pop._all_genomes()
    }
    assert before == after


def test_species_eviction_removes_an_older_member_for_a_better_newcomer() -> None:
    """The newcomer stays when it outranks an existing member of a full species."""

    pop = make_moo(max_species_size=2)
    kept = scored(1, 0.5, 0.2, 0)
    dropped = scored(2, 0.6, 0.1, 1)
    newcomer = scored(3, 0.1, 0.9, 2)
    for genome in (kept, dropped, newcomer):
        assert pop.insert_genome(genome)

    assert {genome.genome_number for genome in pop._all_genomes()} == {1, 3}
    removed = pop.take_removed()
    assert removed == [(2, "worse_than_species", 3)]
    assert newcomer.metadata["pareto_rank"] == 0


def test_global_eviction_protects_a_singleton_over_a_worse_global_rank() -> None:
    """Global capacity drops the worst member of a non-singleton species."""

    pop = make_moo(max_population_size=3, max_species_size=3)
    singleton = far(1, 0.9, 0.1, (10, 20))
    best = scored(2, 0.1, 0.9, 0)
    middle = scored(3, 0.2, 0.8, 1)
    newcomer = scored(4, 0.3, 0.7, 2)
    for genome in (singleton, best, middle, newcomer):
        assert pop.insert_genome(genome)

    retained = {genome.genome_number for genome in pop._all_genomes()}
    assert retained == {1, 2, 3}
    assert newcomer.metadata["discard_reason"] == "worse_than_population"
    assert newcomer.metadata["lost_to"] == 1
    assert pop.take_removed() == []
    assert [genome.genome_number for genome in pop.get_population()] == [2, 3, 1]


def test_duplicate_is_discarded_replaced_or_kept_by_pareto_dominance() -> None:
    """Same enabled gates compete by dominance, not by a scalar fitness."""

    dominated = make_moo()
    assert dominated.insert_genome(scored(1, 0.2, 0.9, 0))
    duplicate = scored(2, 0.5, 0.4, 0)
    assert dominated.insert_genome(duplicate)
    assert [genome.genome_number for genome in dominated._all_genomes()] == [1]
    assert duplicate.metadata["discard_reason"] == "duplicate_of_better"
    assert duplicate.metadata["lost_to"] == 1

    replaced = make_moo()
    assert replaced.insert_genome(scored(1, 0.5, 0.4, 0))
    better = scored(2, 0.1, 0.95, 0)
    assert replaced.insert_genome(better)
    assert [genome.genome_number for genome in replaced._all_genomes()] == [2]
    assert better.metadata["species_id"] == 0
    assert replaced.take_removed() == [(1, "duplicate_of_better", 2)]

    both = make_moo()
    assert both.insert_genome(scored(1, 0.2, 0.9, 0))
    assert both.insert_genome(scored(2, 0.1, 0.4, 0))
    assert {genome.genome_number for genome in both._all_genomes()} == {1, 2}

    many = make_moo()
    assert many.insert_genome(scored(1, 0.4, 0.9, 0))
    assert many.insert_genome(scored(2, 0.2, 0.5, 0))
    assert many.insert_genome(scored(3, 0.1, 0.95, 0))
    assert [genome.genome_number for genome in many._all_genomes()] == [3]
    assert many.take_removed() == [
        (1, "duplicate_of_better", 3),
        (2, "duplicate_of_better", 3),
    ]


def test_intra_species_parents_use_the_whole_species_ranking() -> None:
    """A sampled pair is ordered by crowding in the species, not the pair."""

    pop = make_moo(inter_species_parent_rate=0.0)
    endpoint = scored(2, 0.3, 0.4, 1)
    other_end = scored(4, 1.0, 1.0, 3)
    for genome in (
        scored(1, 0.0, 0.0, 0),
        endpoint,
        scored(3, 0.6, 0.7, 2),
        other_end,
    ):
        assert pop.insert_genome(genome)
    assert len(pop.species_list) == 1

    pop.rng.sample = lambda genomes, k: [endpoint, other_end]  # type: ignore[method-assign]
    parents, metadata = pop.get_parents(2)
    assert metadata == {"crossover_type": "intra"}
    assert parents is not None
    assert [genome.genome_number for genome in parents] == [4, 2]
    isolated = nsga2_sort([endpoint, other_end], OBJECTIVES)
    assert [genome.genome_number for genome in isolated] == [2, 4]


def test_inter_species_parent_is_the_other_species_nsga2_best() -> None:
    """The second species contributes its own NSGA-II best, then global order."""

    # 2/3 is the Jaccard distance between these histories, and 1 separates them
    # from the focal species, so 0.7 keeps the other three in one species.
    pop = make_moo(inter_species_parent_rate=1.0, species_threshold=0.7)
    focal = scored(1, 0.9, 0.1, 0)
    local_best = far(10, 0.0, 0.0, (10, 20))
    interior = far(11, 0.5, 0.5, (10, 21))
    other_end = far(12, 1.0, 1.0, (10, 22))
    for genome in (focal, local_best, interior, other_end):
        assert pop.insert_genome(genome)
    species_focal = pop._species_of(focal)
    species_other = pop._species_of(local_best)
    assert species_focal is not species_other
    assert {genome.genome_number for genome in species_other.genomes} == {10, 11, 12}

    answers = [species_focal, focal, species_other]

    def choice(seq: list[object]) -> object:
        """Return the next scripted draw, ignoring the eligible pool.

        Args:
            seq: The sequence the strategy asked to draw from.

        Returns:
            The next scripted genome or species.
        """

        del seq
        return answers.pop(0)

    pop.rng.choice = choice  # type: ignore[method-assign]
    parents, metadata = pop.get_parents(2)
    assert metadata == {"crossover_type": "inter"}
    assert parents is not None
    assert {genome.genome_number for genome in parents} == {1, 10}
    ranked = nsga2_ranks_and_crowding(pop._all_genomes(), OBJECTIVES)
    index_of = {id(genome): index for index, genome in enumerate(pop._all_genomes())}

    def sort_key(genome: MockGenome) -> tuple[int, float, int]:
        """Return the global NSGA-II key for one parent.

        Args:
            genome: A selected parent.

        Returns:
            Pareto rank, negated crowding distance, and genome number.
        """

        rank, crowding = ranked[index_of[id(genome)]]
        return (rank, -crowding, genome.genome_number)

    assert sort_key(parents[0]) <= sort_key(parents[1])


def test_restore_rebuilds_species_and_global_ranks() -> None:
    """A restarted population keeps species ids and recomputes NSGA-II metadata."""

    pop = make_moo(max_population_size=6, max_species_size=4, population_cutoff=3)
    genomes = [
        scored(1, 0.2, 0.9, 0),
        scored(2, 0.4, 0.4, 1),
        far(3, 0.1, 0.2, (30, 40)),
    ]
    for genome in genomes:
        assert pop.insert_genome(genome)
    assert pop.run_info()["speciation"]["population_cutoff"] == 3

    fresh = make_moo(max_population_size=6, max_species_size=4, population_cutoff=3)
    fresh.restore(
        RestartState(
            archive_path="run/genomes.sqlar",
            arguments={},
            run_info={},
            population=list(pop._all_genomes()),
            inserted_genomes=pop.insertions,
            max_species_id=pop.next_species_id - 1,
        )
    )
    assert fresh.insertions == pop.insertions
    assert len(fresh.species_list) == 2
    assert [genome.genome_number for genome in fresh.get_population()] == [
        genome.genome_number for genome in pop.get_population()
    ]
    assert fresh.get_best_genome() is not None
    assert fresh.get_best_genome().metadata["pareto_rank"] == 0


def test_constructor_rejects_fewer_than_two_objectives() -> None:
    """NSGA-II speciation is multi-objective only."""

    with pytest.raises(ValueError, match="at least two objectives"):
        MultiObjectiveSteadyStateSpeciation(
            max_population_size=4,
            objectives=[LOSS],
        )


def test_nsga2_speciation_parser_and_restart_defaults() -> None:
    """The classification entry point builds the strategy and restarts old caps."""

    from src.examples.classification_moo import build_parser, build_population

    parser = build_parser()
    args = parser.parse_args(
        [
            "--dataset",
            "iris",
            "--input_qubits",
            "4",
            "--output_qubits",
            "2",
            "--objectives",
            "mean_class_accuracy:-1",
            "n_parameters:1",
            "-ms",
            "uniform",
            "1",
            "1",
            "-ps",
            "uniform",
            "2",
            "2",
            "--out_dir",
            "artifacts",
            "nsga2_speciation",
            "--max_population_size",
            "6",
            "--max_species_size",
            "3",
            "--population_cutoff",
            "4",
            "--species_threshold",
            "0.4",
        ]
    )
    population = build_population(
        args,
        [
            ObjectiveSpec("mean_class_accuracy", sign=-1.0),
            ObjectiveSpec("n_parameters", sign=1.0),
        ],
    )
    assert isinstance(population, MultiObjectiveSteadyStateSpeciation)
    assert population.max_population_size == 6
    assert population.max_species_size == 3
    assert population.population_cutoff == 4
    assert population.species_threshold == 0.4

    omitted = parser.parse_args(
        [
            "--dataset",
            "iris",
            "--input_qubits",
            "4",
            "--output_qubits",
            "2",
            "--objectives",
            "loss:1",
            "n_gates:1",
            "-ms",
            "uniform",
            "1",
            "1",
            "-ps",
            "uniform",
            "2",
            "2",
            "--out_dir",
            "artifacts",
            "nsga2_speciation",
        ]
    )
    assert omitted.max_species_size is None
    assert omitted.population_cutoff is None
    defaulted = build_population(
        omitted,
        [ObjectiveSpec("loss", sign=1.0), ObjectiveSpec("n_gates", sign=1.0)],
    )
    assert defaulted.max_species_size == omitted.max_population_size
    assert defaulted.population_cutoff == omitted.max_population_size

    restored = restart_arguments(
        RestartState(
            archive_path="run/genomes.sqlar",
            arguments={
                "population_strategy": "nsga2_speciation",
                "max_population_size": 4,
                "number_genomes": 10,
            },
            run_info={},
        ),
        Namespace(max_species_size=30, population_cutoff=2, number_genomes=10),
    )
    assert restored.max_species_size == 4
    assert restored.population_cutoff == 4


def test_a_later_genome_queues_the_ranks_it_moves() -> None:
    """A dominating insertion queues earlier genomes whose global rank moved."""

    population = make_moo(max_population_size=4)
    first = scored(1, loss=0.5, accuracy=0.9, mask=1)
    second = scored(2, loss=0.4, accuracy=0.8, mask=2)
    population.insert_genome(first)
    population.insert_genome(second)
    assert population.take_selection_updates() == []
    assert first.metadata["pareto_rank"] == 0
    assert math.isinf(first.metadata["crowding_distance"])

    dominator = scored(3, loss=0.0, accuracy=1.0, mask=3)
    population.insert_genome(dominator)
    moved = {genome.genome_number for genome in population.take_selection_updates()}
    assert moved == {1, 2}
    assert first.metadata["pareto_rank"] == 1
    assert second.metadata["pareto_rank"] == 1
    assert dominator.metadata["pareto_rank"] == 0
    assert math.isinf(first.metadata["crowding_distance"])
    assert population.take_selection_updates() == []
