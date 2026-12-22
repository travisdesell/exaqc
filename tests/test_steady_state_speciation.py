"""Unit tests for compatibility-distance speciation."""

from __future__ import annotations

import argparse
import math

import pytest

from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.circuits.registers import expand_registers
from src.evolution.steady_state_speciation import Species, SteadyStateSpeciation


class MockGenome:
    """Minimal genome with innovations and optional quantum/classical params.

    Args:
        genome_number: Unique identity used as the latest-representative key.
        innovations: Innovation IDs on this genome.
        loss: Fitness loss (lower is better).
        enabled: Optional per-innovation enable flags; defaults to all True.
        target_metric: Optional target metric (unused by the strategy; kept for
            callers that still stamp fitness dicts).
        gate_parameters: Optional enabled-gate parameter vectors, keyed by
            innovation number (drives the quantum distance term).
        classical: Optional classical encoder/decoder parameter vector (drives
            the classical distance term).
    """

    def __init__(
        self,
        genome_number: int,
        innovations: list[int],
        loss: float,
        enabled: list[bool] | None = None,
        target_metric: float | None = None,
        gate_parameters: dict[int, list[float]] | None = None,
        classical: list[float] | None = None,
    ) -> None:
        self.genome_number = genome_number
        self.innovations = list(innovations)
        self.enabled = (
            [True] * len(self.innovations) if enabled is None else list(enabled)
        )
        self.fitness: dict[str, float] = {"loss": loss}
        if target_metric is not None:
            self.fitness["target_metric"] = target_metric
        self.metadata: dict[str, object] = {}
        self._gate_parameters = {
            int(innovation): list(values)
            for innovation, values in (gate_parameters or {}).items()
        }
        self._classical = list(classical or [])

    def get_historical_gate_innovations(self) -> list[int]:
        """Returns sorted unique enabled innovation IDs.

        Disabled records are omitted so the mock matches
        ``CircuitGenome.get_historical_gate_innovations``.

        Returns:
            Sorted unique IDs of enabled innovations.
        """

        return sorted(
            {
                innovation
                for innovation, is_enabled in zip(self.innovations, self.enabled)
                if is_enabled
            }
        )

    def get_historical_gate_signature(self) -> frozenset[tuple[int, bool]]:
        """Returns full ``(innovation, enabled)`` pairs for analysis helpers.

        Returns:
            Pairs of innovation number and enabled flag.
        """

        return frozenset(zip(self.innovations, self.enabled))

    def has_same_gates(self, other: "MockGenome") -> bool:
        """Reports whether ``other`` has the same enabled innovation IDs.

        Args:
            other: Genome to compare against.

        Returns:
            True when both genomes' enabled innovation lists match.
        """

        return (
            self.get_historical_gate_innovations()
            == other.get_historical_gate_innovations()
        )

    def enabled_circuit_coordinates(
        self,
    ) -> dict[int, list[tuple[str, float, float]] | None]:
        """Returns enabled innovations as angle records or a presence marker.

        A non-empty parameter vector is a list of angles on a ``2π`` period.
        Every other enabled innovation is parameter-free.

        Returns:
            Coordinates keyed by innovation number.
        """

        coordinates: dict[int, list[tuple[str, float, float]] | None] = {}
        for innovation in self.get_historical_gate_innovations():
            values = self._gate_parameters.get(innovation, [])
            if len(values) == 0:
                coordinates[innovation] = None
                continue
            coordinates[innovation] = [
                (f"p{index}", float(value), 2.0 * math.pi)
                for index, value in enumerate(values)
            ]
        return coordinates

    def encoder_parameters(self) -> list[float]:
        """Returns the mock's classical vector as encoder parameters.

        Returns:
            The classical parameter vector.
        """

        return list(self._classical)

    def decoder_parameters(self) -> list[float]:
        """Returns no decoder parameters.

        Returns:
            An empty list.
        """

        return []


def compatible(
    genome_number: int, loss: float, mask: int, target_metric: float | None = None
) -> MockGenome:
    """Returns a near-neighbor genome that can share a species under threshold 0.5.

    Enabled innovations are ``{1, 2, 3, 100 + mask}``, all parameter-free.
    Different ``mask`` values are not enabled-gate duplicates. Under the
    default ``both`` distance with equal weights the circuit distance is
    ``sqrt(2)`` and the full distance is ``sqrt(2)/3``, so they join when
    ``species_threshold >= sqrt(2)/3``.

    Args:
        genome_number: Unique identity.
        loss: Fitness loss.
        mask: Distinguishes the extra enabled innovation (``100 + mask``).
        target_metric: Optional target metric.

    Returns:
        A mock genome that can join other ``compatible`` genomes under the
        default test threshold.
    """

    return MockGenome(
        genome_number,
        [1, 2, 3, 100 + mask],
        loss,
        enabled=[True, True, True, True],
        target_metric=target_metric,
    )


def distant(genome_number: int, loss: float, pair: tuple[int, int]) -> MockGenome:
    """Returns a genome whose history is far from ``{1, 2, 3}``.

    Args:
        genome_number: Unique identity.
        loss: Fitness loss.
        pair: Two innovation IDs used as the history.

    Returns:
        A mock genome with that two-gene history.
    """

    return MockGenome(genome_number, [pair[0], pair[1]], loss)


def compare(left: MockGenome, right: MockGenome) -> int:
    """Orders mock genomes by increasing loss.

    Args:
        left: First genome.
        right: Second genome.

    Returns:
        Negative if ``left`` is better.
    """

    return left.fitness["loss"] - right.fitness["loss"]


def make_pop(
    max_population_size: int = 10,
    species_threshold: float = 0.55,
    inter_species_parent_rate: float = 0.0,
    rng_seed: int = 0,
    **kwargs: object,
) -> SteadyStateSpeciation:
    """Builds a speciation strategy for unit tests.

    The default threshold is ``0.55``, above the ``sqrt(2)/3`` distance between
    two :func:`compatible` genomes and below the distance between disjoint
    histories. Production's ``0.5`` is a different cutoff. An omitted
    ``max_species_size`` follows ``max_population_size``. Tests set the cap
    explicitly when it should differ from global capacity.

    Args:
        max_population_size: Global capacity.
        species_threshold: Join threshold.
        inter_species_parent_rate: Inter-species parent probability.
        rng_seed: RNG seed.
        **kwargs: Extra constructor overrides.

    Returns:
        A ``SteadyStateSpeciation`` with no disk side effects.
    """

    if "max_species_size" not in kwargs:
        kwargs["max_species_size"] = max_population_size

    return SteadyStateSpeciation(
        max_population_size=max_population_size,
        compare=compare,
        species_threshold=species_threshold,
        inter_species_parent_rate=inter_species_parent_rate,
        rng_seed=rng_seed,
        **kwargs,
    )


def test_latest_representative_tracks_genome_number() -> None:
    """The representative is the surviving member with the greatest number."""

    pop = make_pop()
    genomes = [
        compatible(2, 0.5, 0),
        compatible(9, 0.4, 1),
        compatible(5, 0.3, 2),
    ]
    for genome in genomes:
        assert pop.insert_genome(genome)
    species = pop.species_list[0]
    assert species.latest_genome.genome_number == 9
    pop._remove_member(genomes[1])
    assert species.latest_genome.genome_number == 5
    pop._remove_member(genomes[0])
    pop._remove_member(genomes[2])
    assert pop.species_list == []


def test_assignment_joins_compatible_and_creates_otherwise() -> None:
    """Identical histories join; fully disjoint histories form a new species."""

    pop = make_pop()
    assert pop.insert_genome(compatible(1, 0.4, 0))
    assert pop.insert_genome(compatible(2, 0.3, 1))
    assert len(pop.species_list) == 1
    assert pop.insert_genome(distant(3, 0.2, (10, 20)))
    assert len(pop.species_list) == 2


def test_max_species_size_evicts_worst_within_species() -> None:
    """Joining a full species drops its worst member, keeping the better one."""

    pop = make_pop(
        max_population_size=10,
        max_species_size=1,
        species_threshold=1.0,
    )
    # Compatible under T=1 but not identical enabled sets (those are duplicates).
    first = MockGenome(1, [1], 0.5)
    assert pop.insert_genome(first)
    assert len(pop.species_list) == 1

    better = MockGenome(2, [1, 2], 0.4)
    assert pop.insert_genome(better)
    assert len(pop.species_list) == 1
    assert {genome.genome_number for genome in pop._all_genomes()} == {2}
    assert better.metadata["insert_type"] in {"inserted", "global_best"}

    worse = MockGenome(3, [1, 3], 0.9)
    assert pop.insert_genome(worse)
    assert len(pop.species_list) == 1
    assert {genome.genome_number for genome in pop._all_genomes()} == {2}
    assert worse.metadata["insert_type"] == "discarded"
    assert worse.metadata.get("discard_reason") == "worse_than_species"
    # The resident that left keeps the insert outcome it was archived with.
    assert first.metadata["insert_type"] in {"inserted", "global_best"}
    assert first.metadata.get("removed_reason") == "worse_than_species"
    assert pop.take_removed() == [(1, "worse_than_species", 2)]


def test_same_enabled_gates_are_duplicates_despite_disabled_history() -> None:
    """Enabled-gate duplicates replace or discard before the distance runs."""

    pop = make_pop(species_threshold=0.01)
    first = MockGenome(1, [1, 2, 99], 0.4, enabled=[True, True, False])
    better = MockGenome(2, [1, 2, 100], 0.3, enabled=[True, True, False])
    assert pop.insert_genome(first)
    assert pop.insert_genome(better)
    assert len(pop.species_list) == 1
    assert {genome.genome_number for genome in pop._all_genomes()} == {2}
    assert better.metadata["species_id"] == first.metadata["species_id"]
    third = MockGenome(3, [1, 2, 100], 0.2, enabled=[True, True, True])
    assert pop.insert_genome(third)
    assert len(pop.species_list) == 2


def test_assignment_joins_at_exact_threshold() -> None:
    """A genome whose distance equals the threshold joins (non-strict)."""

    # Parameter-free gates, both mode, equal weights. One unmatched innovation
    # is 1/3. Two unmatched innovations are sqrt(2)/3.
    pop = make_pop(species_threshold=1.0 / 3.0)
    pop.insert_genome(MockGenome(1, [1, 2], 0.4))
    pop.insert_genome(MockGenome(2, [1, 2, 3], 0.3))
    assert len(pop.species_list) == 1

    pop2 = make_pop(species_threshold=math.sqrt(2.0) / 3.0)
    pop2.insert_genome(MockGenome(1, [1, 2], 0.4))
    pop2.insert_genome(MockGenome(2, [1, 3], 0.3))
    assert len(pop2.species_list) == 1


def test_assignment_joins_the_closest_compatible_species() -> None:
    """A candidate joins the closest representative, not the first compatible one."""

    # Build two species under a tight threshold, then raise it so a new genome
    # is within distance of both. The later species is closer, so first-fit
    # would have joined the earlier species.
    pop = make_pop(species_threshold=0.4, rng_seed=0)
    farther = MockGenome(1, [1], 0.5)
    closer = MockGenome(2, [1, 2, 3, 4], 0.5)
    pop.insert_genome(farther)
    pop.insert_genome(closer)
    assert len(pop.species_list) == 2
    pop.species_threshold = 0.7
    child = MockGenome(3, [1, 2, 3], 0.4)
    pop.insert_genome(child)
    assert child.metadata["species_id"] == closer.metadata["species_id"]
    assert farther.metadata["species_id"] != child.metadata["species_id"]
    assert len(pop.species_list) == 2


def test_assignment_breaks_equal_distance_ties_by_species_id() -> None:
    """Equal closest distances join the species with the smaller id."""

    pop = make_pop(species_threshold=0.4, rng_seed=0)
    first = MockGenome(1, [1], 0.5)
    second = MockGenome(2, [10], 0.5)
    pop.insert_genome(first)
    pop.insert_genome(second)
    assert first.metadata["species_id"] < second.metadata["species_id"]
    pop.species_threshold = 0.6
    child = MockGenome(3, [100, 200], 0.4)
    pop.insert_genome(child)
    assert child.metadata["species_id"] == first.metadata["species_id"]
    assert len(pop.species_list) == 2


def test_global_worst_eviction_can_remove_singletons() -> None:
    """Global overflow drops the worst genome, including a weak singleton."""

    pop = make_pop(max_population_size=3)
    a1 = compatible(1, 0.1, 0)
    a2 = compatible(2, 0.2, 1)
    singleton = distant(3, 0.9, (10, 20))
    for genome in (a1, a2, singleton):
        pop.insert_genome(genome)
    extra = compatible(4, 0.15, 2)
    assert pop.insert_genome(extra)
    retained = {genome.genome_number for genome in pop._all_genomes()}
    assert retained == {1, 2, 4}
    assert 3 not in retained
    assert len(pop.species_list) == 1
    assert singleton.metadata.get("removed_reason") == "worse_than_population"

    singles = make_pop(max_population_size=3)
    for genome_number, innov in ((1, [1]), (2, [10, 20]), (3, [30, 40])):
        singles.insert_genome(MockGenome(genome_number, innov, float(genome_number)))
    # A join into the best singleton still overflows, so the worst singleton
    # leaves and the formerly all-singleton pool can shrink.
    joined = MockGenome(4, [1, 2], 0.5)
    assert singles.insert_genome(joined)
    assert {g.genome_number for g in singles._all_genomes()} == {1, 2, 4}
    assert len(singles.species_list) == 2

    weak_founder = make_pop(max_population_size=3)
    for genome_number, innov in ((1, [1]), (2, [10, 20]), (3, [30, 40])):
        weak_founder.insert_genome(
            MockGenome(genome_number, innov, float(genome_number))
        )
    worst_new = MockGenome(4, [50, 60], 9.0)
    # Capacity discard is still recorded so EXAQC can archive it.
    assert weak_founder.insert_genome(worst_new)
    assert worst_new.metadata["insert_type"] == "discarded"
    assert worst_new.metadata["discard_reason"] == "worse_than_population"
    assert {g.genome_number for g in weak_founder._all_genomes()} == {1, 2, 3}

    # Local cap enforcement still runs first: a worse join into a full niche
    # is discarded as worse_than_species even when the pool is also full.
    capped = make_pop(max_population_size=2, max_species_size=1)
    first = distant(1, 0.1, (1, 2))
    second = distant(2, 0.2, (10, 20))
    assert capped.insert_genome(first)
    assert capped.insert_genome(second)
    worse_join = MockGenome(3, [1, 2, 3], 0.9)
    assert capped.insert_genome(worse_join)
    assert worse_join.metadata["discard_reason"] == "worse_than_species"
    assert {g.genome_number for g in capped._all_genomes()} == {1, 2}


def test_capacity_one_keeps_global_best() -> None:
    """Capacity 1 retains exactly the better genome."""

    # Incompatible histories so each genome is its own species (S=1 with P=1);
    # otherwise a join would discard via worse_than_species before global capacity.
    pop = make_pop(max_population_size=1)
    first = distant(1, 0.5, (1, 2))
    second = distant(2, 0.1, (10, 20))
    assert pop.insert_genome(first)
    assert pop.insert_genome(second)
    assert pop.get_best_genome().genome_number == 2
    worse = distant(3, 0.9, (30, 40))
    assert pop.insert_genome(worse)
    assert worse.metadata["insert_type"] == "discarded"
    assert worse.metadata["discard_reason"] == "worse_than_population"
    assert pop.get_best_genome().genome_number == 2


def test_duplicate_replace_stays_in_same_species() -> None:
    """A better enabled-gate duplicate replaces in place; a worse one is discarded."""

    messages: list[str] = []
    handler_id = logger.add(lambda record: messages.append(record.record["message"]))
    try:
        pop = make_pop()
        original = MockGenome(1, [1, 2], 0.5, enabled=[True, False])
        pop.insert_genome(original)
        species_id = original.metadata["species_id"]
        # Same enabled set {1}; different disabled history must not avoid the
        # duplicate check now that speciation matches steady state / islands.
        worse = MockGenome(2, [1, 3], 0.9, enabled=[True, False])
        assert pop.insert_genome(worse)
        assert worse.metadata["insert_type"] == "discarded"
        assert worse.metadata["discard_reason"] == "duplicate_of_better"
        assert worse.metadata["lost_to"] == 1
        better = MockGenome(3, [1, 4], 0.1, enabled=[True, False])
        assert pop.insert_genome(better)
        assert better.metadata["species_id"] == species_id
        assert pop.species_list[0].latest_genome.genome_number == 3
        assert original not in pop._all_genomes()
    finally:
        logger.remove(handler_id)

    outcome = [line for line in messages if line.startswith("speciation action=")]
    replaced = next(line for line in outcome if "action=duplicate_replaced" in line)
    assert "distance=na" in replaced


def test_capacity_discard_records_reason() -> None:
    """A capacity discard is archived with worse_than_population provenance."""

    # Separate species (see test_capacity_one_keeps_global_best) so the discard
    # is the global capacity path, not per-species eviction.
    pop = make_pop(max_population_size=1)
    pop.insert_genome(distant(1, 0.1, (1, 2)))
    worse = distant(2, 0.9, (10, 20))
    assert pop.insert_genome(worse)
    assert worse.metadata["insert_type"] == "discarded"
    assert worse.metadata["discard_reason"] == "worse_than_population"
    assert worse.metadata["lost_to"] == 1


def test_restore_rebuilds_species_from_metadata() -> None:
    """``restore`` regroups held genomes by species_id and resumes numbering."""

    from types import SimpleNamespace

    pop = make_pop(max_population_size=10, rng_seed=1)
    a = compatible(1, 0.2, 0)
    b = compatible(2, 0.3, 1)
    c = distant(3, 0.4, (10, 20))
    for genome in (a, b, c):
        pop.insert_genome(genome)

    restored = make_pop(max_population_size=10, rng_seed=99)
    restored.restore(
        SimpleNamespace(
            population=[a, b, c],
            inserted_genomes=3,
            best_genome=a,
            next_genome_number=4,
        )
    )
    assert len(restored.species_list) == 2
    assert restored.insertions == 3
    assert (
        restored.next_species_id == max(s.species_id for s in restored.species_list) + 1
    )
    by_id = {species.species_id: species for species in restored.species_list}
    assert {g.genome_number for g in by_id[a.metadata["species_id"]].genomes} == {1, 2}
    assert {g.genome_number for g in by_id[c.metadata["species_id"]].genomes} == {3}


def test_restore_rejects_population_genomes_without_species_id() -> None:
    """``restore`` refuses a held genome that never recorded its species."""

    from types import SimpleNamespace

    pop = make_pop(max_population_size=4)
    held = compatible(1, 0.2, 0)
    # no insert: metadata has no species_id
    with pytest.raises(ValueError, match="species_id"):
        pop.restore(
            SimpleNamespace(
                population=[held],
                inserted_genomes=1,
                best_genome=held,
                next_genome_number=2,
            )
        )


def test_quantum_and_classical_distance_can_split_species() -> None:
    """Near-identical enabled sets still split when weight or encoder distance is large.

    Enabled sets differ by one innovation so they are not duplicates. The
    circuit weight is zero in the classical case, and the encoder weight is
    zero in the angle case, so each term decides the join on its own.
    """

    params_zero = {1: [0.0], 2: [0.0], 3: [0.0]}

    first = MockGenome(
        1,
        [1, 2, 3, 4],
        loss=0.1,
        gate_parameters=params_zero,
        classical=[0.0, 0.0],
    )
    quantum_far = MockGenome(
        2,
        [1, 2, 3, 5],
        loss=0.2,
        gate_parameters={1: [math.pi], 2: [0.0], 3: [0.0]},
        classical=[0.0, 0.0],
    )
    classical_far = MockGenome(
        3,
        [1, 2, 3, 6],
        loss=0.3,
        gate_parameters=params_zero,
        classical=[1.0, 0.0],
    )

    quantum_pop = make_pop(
        species_threshold=0.5,
        circuit_distance="weights",
        w_encoder=0.0,
        w_circuit=1.0,
        w_decoder=0.0,
    )
    quantum_pop.insert_genome(first)
    quantum_pop.insert_genome(quantum_far)
    assert len(quantum_pop.species_list) == 2

    classical_pop = make_pop(
        species_threshold=0.5,
        circuit_distance="weights",
        w_encoder=1.0,
        w_circuit=0.0,
        w_decoder=0.0,
    )
    classical_pop.insert_genome(
        MockGenome(
            1,
            [1, 2, 3, 4],
            loss=0.1,
            gate_parameters=params_zero,
            classical=[0.0, 0.0],
        )
    )
    classical_pop.insert_genome(classical_far)
    assert len(classical_pop.species_list) == 2


def test_run_info_records_speciation_config() -> None:
    """``run_info`` exposes the fixed speciation hyperparameters."""

    pop = make_pop(
        max_population_size=12,
        max_species_size=7,
        species_threshold=0.4,
        inter_species_parent_rate=0.2,
    )
    info = pop.run_info()
    assert info["speciation"] == {
        "max_population_size": 12,
        "max_species_size": 7,
        "population_cutoff": 12,
        "species_threshold": 0.4,
        "circuit_distance": "both",
        "w_encoder": 1.0 / 3.0,
        "w_circuit": 1.0 / 3.0,
        "w_decoder": 1.0 / 3.0,
        "inter_species_parent_rate": 0.2,
    }


def test_parent_metadata_omits_species_id() -> None:
    """Parent selection stamps route metadata only; membership is set on insert."""

    pop = make_pop(inter_species_parent_rate=0.0, rng_seed=0)
    pop.insert_genome(compatible(1, 0.1, 0))
    pop.insert_genome(compatible(2, 0.2, 1))
    _, mutation_meta = pop.get_parent()
    assert mutation_meta == {"crossover_type": "mutation"}
    _, intra_meta = pop.get_parents(2)
    assert intra_meta == {"crossover_type": "intra", "route_forced": False}
    assert "species_id" not in mutation_meta
    assert "species_id" not in intra_meta


def test_parents_intra_inter_unique_and_unavailable() -> None:
    """Parent selection covers intra, inter, n>2 uniqueness, and empty requests."""

    intra = make_pop(inter_species_parent_rate=1.0, rng_seed=1)
    intra.insert_genome(compatible(1, 0.2, 0))
    intra.insert_genome(compatible(2, 0.3, 1))
    parents, metadata = intra.get_parents(2)
    assert metadata["crossover_type"] == "intra"
    assert metadata["route_forced"] is True
    assert len({id(genome) for genome in parents}) == 2
    assert parents[0].fitness["loss"] <= parents[1].fitness["loss"]

    mixed = make_pop(inter_species_parent_rate=1.0, rng_seed=1)
    for genome in (
        compatible(1, 0.1, 0),
        compatible(2, 0.2, 1),
        distant(3, 0.3, (10, 20)),
        MockGenome(4, [10, 20], 0.4, enabled=[True, False]),
        MockGenome(5, [10, 20], 0.5, enabled=[False, True]),
    ):
        mixed.insert_genome(genome)
    parents, metadata = mixed.get_parents(2)
    assert metadata["crossover_type"] == "inter"
    assert metadata["route_forced"] is False
    assert len(parents) == 2
    three, three_meta = mixed.get_parents(3)
    assert three_meta["crossover_type"] == "inter"
    assert three_meta["route_forced"] is False
    assert len({id(genome) for genome in three}) == 3

    forced_intra = make_pop(inter_species_parent_rate=0.0, rng_seed=1)
    for genome in (
        compatible(1, 0.1, 0),
        compatible(2, 0.2, 1),
        distant(3, 0.3, (10, 20)),
        MockGenome(4, [10, 20], 0.4, enabled=[True, False]),
    ):
        forced_intra.insert_genome(genome)
    _, metadata = forced_intra.get_parents(2)
    assert metadata["crossover_type"] == "intra"
    assert metadata["route_forced"] is False

    tiny = make_pop(inter_species_parent_rate=0.0)
    tiny.insert_genome(compatible(1, 0.1, 0))
    tiny.insert_genome(distant(2, 0.2, (10, 20)))
    assert tiny.get_parents(2) == (None, None)
    fragmented = make_pop(inter_species_parent_rate=1.0, rng_seed=0)
    fragmented.insert_genome(compatible(1, 0.1, 0))
    fragmented.insert_genome(distant(2, 0.2, (10, 20)))
    parents, metadata = fragmented.get_parents(2)
    assert metadata["crossover_type"] == "inter"
    assert metadata["route_forced"] is False
    assert {genome.genome_number for genome in parents} == {1, 2}

    with pytest.raises(ValueError, match="n_parents"):
        tiny.get_parents(0)


def test_mutation_parents_sample_live_species_uniformly() -> None:
    """Mutation parents are drawn across live species, not in list order."""

    pop = make_pop(inter_species_parent_rate=0.0, rng_seed=0)
    pop.insert_genome(compatible(1, 0.1, 0))
    pop.insert_genome(distant(2, 0.2, (10, 20)))
    pop.insert_genome(distant(3, 0.3, (30, 40)))
    draws = 3000
    counts = {1: 0, 2: 0, 3: 0}
    for _ in range(draws):
        parent, metadata = pop.get_parent()
        assert metadata == {"crossover_type": "mutation"}
        counts[parent.genome_number] += 1
    assert set(counts) == {1, 2, 3}
    for count in counts.values():
        assert count > draws * 0.2


def test_intra_parents_require_a_species_large_enough() -> None:
    """Within-species crossover uses only a species that can supply every parent."""

    pop = make_pop(inter_species_parent_rate=0.0, rng_seed=0)
    large_numbers = {1, 2, 3}
    for genome in (
        compatible(1, 0.3, 0),
        compatible(2, 0.1, 1),
        compatible(3, 0.2, 2),
        distant(4, 0.4, (10, 20)),
    ):
        pop.insert_genome(genome)
    assert len(pop.species_list) == 2
    for _ in range(30):
        parents, metadata = pop.get_parents(2)
        assert metadata == {"crossover_type": "intra", "route_forced": False}
        assert {genome.genome_number for genome in parents} <= large_numbers
        assert parents[0].fitness["loss"] <= parents[1].fitness["loss"]
    assert pop.get_parents(4) == (None, None)


def test_inter_focal_can_be_a_singleton() -> None:
    """Between-species crossover may start from a one-member species."""

    pop = make_pop(inter_species_parent_rate=1.0, rng_seed=0)
    for genome in (
        compatible(1, 0.1, 0),
        compatible(2, 0.2, 1),
        compatible(3, 0.3, 2),
        distant(4, 0.4, (10, 20)),
    ):
        pop.insert_genome(genome)
    assert len(pop.species_list) == 2
    focal_sizes: list[int] = []
    real_inter = pop._inter_parents

    def record_focal(
        source: Species, n_parents: int
    ) -> tuple[list[MockGenome], dict[str, object]]:
        """Records the focal species size, then builds the inter parent set.

        Args:
            source: Focal species chosen for this request.
            n_parents: Number of parents requested.

        Returns:
            The parents and metadata from the real inter-species builder.
        """

        focal_sizes.append(len(source.genomes))
        return real_inter(source, n_parents)

    pop._inter_parents = record_focal  # type: ignore[method-assign]
    for _ in range(400):
        parents, metadata = pop.get_parents(2)
        assert metadata["crossover_type"] == "inter"
        assert len({id(genome) for genome in parents}) == 2
    assert 1 in focal_sizes
    assert max(focal_sizes) >= 2


def test_one_parent_request_never_mixes_species() -> None:
    """A one-parent request returns one intra parent even with several species."""

    empty = make_pop(inter_species_parent_rate=1.0, rng_seed=0)
    assert empty.get_parents(1) == (None, None)

    pop = make_pop(inter_species_parent_rate=1.0, rng_seed=0)
    pop.insert_genome(compatible(1, 0.1, 0))
    pop.insert_genome(distant(2, 0.2, (10, 20)))
    pop.insert_genome(distant(3, 0.3, (30, 40)))
    assert len(pop.species_list) == 3
    for _ in range(50):
        parents, metadata = pop.get_parents(1)
        assert parents is not None
        assert len(parents) == 1
        assert metadata == {"crossover_type": "intra"}
        assert "route_forced" not in metadata


def test_interior_rate_samples_when_both_routes_are_feasible() -> None:
    """An interior rate draws both routes when each can supply the parents."""

    pop = make_pop(inter_species_parent_rate=0.5, rng_seed=0)
    for genome in (
        compatible(1, 0.1, 0),
        compatible(2, 0.2, 1),
        distant(3, 0.3, (10, 20)),
        MockGenome(4, [10, 20], 0.4, enabled=[True, False]),
    ):
        pop.insert_genome(genome)
    assert len(pop.species_list) == 2
    routes: set[str] = set()
    for _ in range(80):
        parents, metadata = pop.get_parents(2)
        assert parents is not None
        assert len(parents) == 2
        assert metadata["route_forced"] is False
        routes.add(str(metadata["crossover_type"]))
    assert routes == {"intra", "inter"}


def test_interior_rate_forces_the_sole_feasible_route() -> None:
    """An interior rate uses the only feasible route and marks it forced."""

    fragmented = make_pop(inter_species_parent_rate=0.1, rng_seed=0)
    fragmented.insert_genome(compatible(1, 0.1, 0))
    fragmented.insert_genome(distant(2, 0.2, (10, 20)))
    fragmented.insert_genome(distant(3, 0.3, (30, 40)))
    for n_parents in (2, 3):
        parents, metadata = fragmented.get_parents(n_parents)
        assert parents is not None
        assert len(parents) == n_parents
        assert len({id(genome) for genome in parents}) == n_parents
        assert metadata == {"crossover_type": "inter", "route_forced": True}
        losses = [genome.fitness["loss"] for genome in parents]
        assert losses == sorted(losses)

    intra_only = make_pop(inter_species_parent_rate=0.1, rng_seed=0)
    intra_only.insert_genome(compatible(1, 0.1, 0))
    intra_only.insert_genome(compatible(2, 0.2, 1))
    intra_only.insert_genome(compatible(3, 0.3, 2))
    parents, metadata = intra_only.get_parents(2)
    assert parents is not None
    assert len(parents) == 2
    assert metadata == {"crossover_type": "intra", "route_forced": True}


def test_route_coin_is_drawn_only_when_both_routes_are_feasible() -> None:
    """The inter-species coin is unused unless an interior rate has both routes."""

    class CountingRandom:
        """Counts ``random`` calls while forwarding other RNG methods.

        Args:
            rng: The strategy RNG to wrap.
        """

        def __init__(self, rng: object) -> None:
            self._rng = rng
            self.random_calls = 0

        def random(self) -> float:
            """Draws one unit-interval sample and records the call.

            Returns:
                The wrapped RNG's next ``random`` value.
            """

            self.random_calls += 1
            return self._rng.random()

        def choice(self, seq: list[object]) -> object:
            """Returns one element from ``seq``.

            Args:
                seq: Non-empty sequence to sample.

            Returns:
                One chosen element.
            """

            return self._rng.choice(seq)

        def sample(self, population: list[object], k: int) -> list[object]:
            """Returns ``k`` unique elements from ``population``.

            Args:
                population: Sequence to sample from.
                k: Number of elements to draw.

            Returns:
                A new list of sampled elements.
            """

            return self._rng.sample(population, k)

        def shuffle(self, values: list[object]) -> None:
            """Shuffles ``values`` in place.

            Args:
                values: List to shuffle.

            Returns:
                None. Mutates ``values``.
            """

            self._rng.shuffle(values)

    both = make_pop(inter_species_parent_rate=0.5, rng_seed=0)
    both.insert_genome(compatible(1, 0.1, 0))
    both.insert_genome(compatible(2, 0.2, 1))
    both.insert_genome(distant(3, 0.3, (10, 20)))
    both.insert_genome(MockGenome(4, [10, 20], 0.4, enabled=[True, False]))
    both_rng = CountingRandom(both.rng)
    both.rng = both_rng  # type: ignore[assignment]
    both.get_parents(2)
    assert both_rng.random_calls == 1

    inter_only = make_pop(inter_species_parent_rate=0.1, rng_seed=0)
    inter_only.insert_genome(compatible(1, 0.1, 0))
    inter_only.insert_genome(distant(2, 0.2, (10, 20)))
    inter_rng = CountingRandom(inter_only.rng)
    inter_only.rng = inter_rng  # type: ignore[assignment]
    parents, metadata = inter_only.get_parents(2)
    assert metadata == {"crossover_type": "inter", "route_forced": True}
    assert parents is not None
    assert inter_rng.random_calls == 0

    intra_only = make_pop(inter_species_parent_rate=0.1, rng_seed=0)
    intra_only.insert_genome(compatible(1, 0.1, 0))
    intra_only.insert_genome(compatible(2, 0.2, 1))
    intra_rng = CountingRandom(intra_only.rng)
    intra_only.rng = intra_rng  # type: ignore[assignment]
    parents, metadata = intra_only.get_parents(2)
    assert metadata == {"crossover_type": "intra", "route_forced": True}
    assert parents is not None
    assert intra_rng.random_calls == 0


def _serializable_genome(
    genome_number: int, metadata: dict[str, object]
) -> CircuitGenome:
    """Builds a minimal genome that ``to_dict`` can serialize.

    Args:
        genome_number: Unique identity for the genome.
        metadata: Parent-selection metadata to store on the genome.

    Returns:
        A pennylane genome with empty hyperparameters and fitness.
    """

    genome = CircuitGenome(
        genome_number=genome_number,
        input_qubits=expand_registers({"i": 1}),
        output_qubits=expand_registers({"i": 1}),
        target="pennylane",
        metadata=metadata,
    )
    genome.hyperparameters = {}
    genome.fitness = {"loss": 0.0}
    return genome


def test_route_forced_survives_genome_serialization() -> None:
    """``route_forced`` round-trips in genome JSON; a missing key still loads."""

    marked = _serializable_genome(1, {"crossover_type": "inter", "route_forced": True})
    restored = CircuitGenome.from_dict(marked.to_dict())
    assert restored.metadata["crossover_type"] == "inter"
    assert restored.metadata["route_forced"] is True

    unmarked = _serializable_genome(
        2, {"crossover_type": "intra", "route_forced": False}
    )
    restored_false = CircuitGenome.from_dict(unmarked.to_dict())
    assert restored_false.metadata["route_forced"] is False

    legacy = _serializable_genome(3, {"crossover_type": "intra"})
    restored_legacy = CircuitGenome.from_dict(legacy.to_dict())
    assert restored_legacy.metadata == {"crossover_type": "intra"}
    assert "route_forced" not in restored_legacy.metadata


def test_species_deletion_does_not_reuse_species_id() -> None:
    """Deleting a species does not reuse its id for a later founder."""

    pop = make_pop(inter_species_parent_rate=0.0, rng_seed=0)
    pop.insert_genome(compatible(1, 0.1, 0))
    pop.insert_genome(distant(2, 0.2, (10, 20)))
    pop.insert_genome(distant(3, 0.3, (30, 40)))
    pop._drop_species_at(0)
    deleted_id = pop.species_list[1].species_id
    pop._drop_species_at(1)
    assert deleted_id not in {species.species_id for species in pop.species_list}
    created = distant(9, 0.9, (90, 91))
    pop.insert_genome(created)
    assert created.metadata["species_id"] != deleted_id


def test_get_population_is_fitness_sorted() -> None:
    """``get_population`` is ordered by ``compare``, not species-list order."""

    pop = make_pop()
    worse = compatible(1, 0.9, 0)
    better = distant(2, 0.1, (10, 11))
    pop.insert_genome(worse)
    pop.insert_genome(better)
    population = pop.get_population()
    assert population[0] is better
    losses = [genome.fitness["loss"] for genome in population]
    assert losses == sorted(losses)
    population.append(compatible(3, 0.5, 2))
    assert len(pop._all_genomes()) == 2


def test_logging_one_outcome_record() -> None:
    """Each insert emits one structured speciation log line."""

    messages: list[str] = []
    handler_id = logger.add(lambda record: messages.append(record.record["message"]))
    try:
        pop = make_pop()
        pop.insert_genome(compatible(1, 0.4, 0))
        pop.insert_genome(compatible(2, 0.1, 1))
        pop.insert_genome(compatible(3, 0.9, 0))
    finally:
        logger.remove(handler_id)
    outcome = [line for line in messages if line.startswith("speciation action=")]
    assert len(outcome) == 3
    assert "action=created" in outcome[0]
    assert "action=joined" in outcome[1]
    assert "action=discarded" in outcome[2]
    for line in outcome:
        for field in (
            "genome=",
            "species=",
            "distance=",
            "species_size=",
            "population_size=",
            "species_count=",
        ):
            assert field in line


def test_logging_global_best() -> None:
    """New loss champions emit the same grep keys as steady state."""

    messages: list[str] = []
    handler_id = logger.add(lambda record: messages.append(record.record["message"]))
    try:
        pop = make_pop()
        pop.insert_genome(compatible(1, 0.5, 0))
        pop.insert_genome(compatible(2, 0.2, 1))
        pop.insert_genome(compatible(3, 0.3, 0))
    finally:
        logger.remove(handler_id)

    global_best = [line for line in messages if "GLOBAL best" in line]
    assert len(global_best) == 2
    assert "genome 1" in global_best[0]
    assert "genome 2" in global_best[1]
    assert not any("GLOBAL best" in line and "genome 3" in line for line in messages)


def test_constructor_and_parser_bounds() -> None:
    """Parser defaults match the contract and invalid constructors raise."""

    parser = argparse.ArgumentParser()
    SteadyStateSpeciation.initialize_parser(parser)
    args = parser.parse_args([])
    assert args.species_threshold == 0.5
    assert args.inter_species_parent_rate == 0.1
    assert args.circuit_distance == "both"
    assert args.w_encoder == pytest.approx(1.0 / 3.0)
    assert args.w_circuit == pytest.approx(1.0 / 3.0)
    assert args.w_decoder == pytest.approx(1.0 / 3.0)
    assert args.max_population_size == 30
    assert args.max_species_size is None
    assert args.population_cutoff is None

    with pytest.raises(ValueError, match="w_circuit"):
        make_pop(w_circuit=-0.1)
    with pytest.raises(ValueError, match="sum to 1"):
        make_pop(w_encoder=1.0, w_circuit=1.0, w_decoder=1.0)
    with pytest.raises(ValueError, match="circuit_distance"):
        make_pop(circuit_distance="jaccard")
    with pytest.raises(ValueError, match="max_population_size"):
        make_pop(max_population_size=0)
    with pytest.raises(ValueError, match="max_species_size"):
        make_pop(max_species_size=0)
    with pytest.raises(ValueError, match="max_species_size"):
        make_pop(max_population_size=5, max_species_size=6)
    with pytest.raises(ValueError, match="population_cutoff"):
        make_pop(population_cutoff=0)
    with pytest.raises(ValueError, match="population_cutoff"):
        make_pop(max_population_size=5, population_cutoff=6)
    with pytest.raises(ValueError, match="species_threshold"):
        make_pop(species_threshold=0.0)
    with pytest.raises(ValueError, match="inter_species_parent_rate"):
        make_pop(inter_species_parent_rate=1.5)


def test_population_cutoff_ends_initialization_before_max_population_size() -> None:
    """``population_cutoff`` ends initialization while ``max_population_size`` caps size."""

    pop = make_pop(max_population_size=5, population_cutoff=2, species_threshold=1.0)
    assert pop.is_initializing()
    pop.insert_genome(compatible(1, 0.5, 0))
    assert pop.is_initializing()
    pop.insert_genome(compatible(2, 0.4, 1))
    assert not pop.is_initializing()
    pop.insert_genome(compatible(3, 0.3, 2))
    assert len(pop.get_population()) == 3


def test_initialization_ends_after_evaluated_candidates() -> None:
    """A full species does not keep the search initializing past the budget.

    With a per-species cap of one, every later compatible genome replaces the
    resident, so the retained count stays at one. Initialization still ends
    once ``max_population_size`` candidates have been evaluated, and breeding
    uses whoever is retained.
    """

    pop = make_pop(max_population_size=4, max_species_size=1, species_threshold=1.0)
    for number in range(1, 4):
        assert pop.insert_genome(compatible(number, 0.5 - number / 100.0, number))
        assert len(pop._all_genomes()) == 1
        assert pop.is_initializing()
    assert pop.insert_genome(compatible(4, 0.1, 4))
    assert len(pop._all_genomes()) == 1
    assert pop.insertions == 4
    assert not pop.is_initializing()
    parent, metadata = pop.get_parent()
    assert parent is not None
    assert parent.genome_number == 4
    assert metadata["crossover_type"] == "mutation"


def test_restore_next_species_id_includes_extinct_species() -> None:
    """The next species id continues past species that no longer have members."""

    from types import SimpleNamespace

    pop = make_pop(max_population_size=4)
    survivor = compatible(5, 0.2, 0)
    assert pop.insert_genome(survivor)
    restored = make_pop(max_population_size=4)
    restored.restore(
        SimpleNamespace(
            population=[survivor],
            inserted_genomes=8,
            best_genome=survivor,
            next_genome_number=9,
            max_species_id=6,
        )
    )
    assert restored.next_species_id == 7
    assert not restored.is_initializing()


def test_omitted_species_cap_follows_population_capacity() -> None:
    """A population smaller than 30 is valid when no species cap is given."""

    pop = SteadyStateSpeciation(4, compare)
    assert pop.max_species_size == 4
    assert pop.max_population_size == 4


def test_is_initializing_and_get_parent_empty() -> None:
    """Initialization follows global capacity; an empty population has no parent."""

    pop = make_pop(max_population_size=2)
    assert pop.is_initializing()
    assert pop.get_parent() == (None, None)
    pop.insert_genome(compatible(1, 0.2, 0))
    assert pop.is_initializing()
    pop.insert_genome(compatible(2, 0.1, 1))
    assert not pop.is_initializing()
    parent, metadata = pop.get_parent()
    assert parent is not None
    assert metadata["crossover_type"] == "mutation"


def test_three_hundred_inserts_keep_invariants() -> None:
    """A 300-genome insert stream never exceeds capacity or leaves stale reps."""

    pop = make_pop(
        max_population_size=30,
        inter_species_parent_rate=0.1,
        rng_seed=7,
    )
    for index in range(1, 301):
        if index % 7 == 0:
            genome = MockGenome(
                index,
                [100 + (index % 11), 200 + (index % 5)],
                index / 300.0,
                enabled=[True, index % 2 == 0],
            )
        else:
            genome = MockGenome(
                index,
                [1, 2, 3, 4 + (index % 5)],
                index / 300.0,
                enabled=[True, True, bool(index & 1), bool(index & 2)],
            )
        pop.insert_genome(genome)
        retained = pop._all_genomes()
        assert len(retained) <= 30
        for species in pop.species_list:
            assert species.latest_genome in species.genomes
            assert species.latest_genome.genome_number == max(
                member.genome_number for member in species.genomes
            )
            assert len(species.genomes) >= 1
        parent, metadata = pop.get_parent()
        assert parent is not None
        assert metadata["crossover_type"] == "mutation"
        if index >= 5:
            pair, _ = pop.get_parents(2)
            if pair is not None:
                assert len(pair) == 2
                assert len({id(member) for member in pair}) == 2
            five, _ = pop.get_parents(5)
            if five is not None:
                assert len(five) == 5
                assert len({id(member) for member in five}) == 5
    assert not pop.is_initializing()
    assert pop.get_best_genome() is not None


def test_species_created_with_first_member() -> None:
    """A new species uses the first genome as its representative."""

    species = Species(0, MockGenome(4, [1], 0.5))
    assert species.latest_genome.genome_number == 4
    species.genomes.clear()
    species.recompute_latest()
    assert species.latest_genome is None
