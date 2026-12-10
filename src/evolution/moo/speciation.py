"""Speciation whose survival and parent order use NSGA-II.

Species membership is unchanged from
:class:`~src.evolution.steady_state_speciation.SteadyStateSpeciation`: a genome
joins the first species within the compatibility distance, species capacity
drops a member, and global capacity prefers to keep a singleton species.

What changes is the ordering. Inside one species, Pareto rank and crowding
distance decide which member is worst and which parent is best. Across the
whole population, the same NSGA-II order decides global eviction, the
representative best genome, and the order of an inter-species parent set.
Local ranks are computed without writing genome metadata, so a species sort
does not overwrite the global ``pareto_rank`` and ``crowding_distance`` stored
for the archive.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from src.circuits.circuit import CircuitGenome
from src.evolution.moo.nsga2 import nsga2_ranks_and_crowding, nsga2_sort
from src.evolution.moo.objective_spec import ObjectiveSpec
from src.evolution.moo.pareto import (
    genome_dominates,
    objective_vector,
    validate_genome_fitness,
)
from src.evolution.population_strategy import mark_discarded
from src.evolution.steady_state_speciation import Species, SteadyStateSpeciation

if TYPE_CHECKING:
    from src.utils.restart import RestartState

#: Sentinel for a genome that has not yet been given a global Pareto rank.
_UNRANKED = object()


class MultiObjectiveSteadyStateSpeciation(SteadyStateSpeciation):
    """Steady-state speciation ranked by NSGA-II inside and across species.

    Args:
        max_population_size: Maximum retained genomes across all species.
        objectives: Objective specifications. At least two are required.
            Maximization objectives use ``sign=-1.0``.
        species_threshold: Join when the compatibility distance is at most
            this value.
        c_s: Coefficient on the structural distance.
        c_q: Coefficient on the quantum angular distance.
        c_c: Coefficient on the classical encoder and decoder distance.
        inter_species_parent_rate: Probability a multi-parent request mixes
            species, when that path is eligible.
        max_species_size: Maximum retained genomes in any one species.
            ``None`` uses ``max_population_size``.
        population_cutoff: Retained or evaluated genomes required before
            initialization ends. ``None`` uses ``max_population_size``.
        rng_seed: Seed for shuffle and parent draws; ``None`` is unseeded.

    Raises:
        ValueError: If fewer than two objectives are supplied, or if a
            speciation constructor bound is violated.
    """

    def __init__(
        self,
        max_population_size: int,
        objectives: Sequence[ObjectiveSpec],
        species_threshold: float = 0.5,
        c_s: float = 1.0,
        c_q: float = 1.0,
        c_c: float = 1.0,
        inter_species_parent_rate: float = 0.1,
        max_species_size: int | None = None,
        population_cutoff: int | None = None,
        rng_seed: int | None = None,
    ) -> None:
        """Create a speciation population ranked by NSGA-II."""

        if len(objectives) < 2:
            raise ValueError(
                "Multi-objective optimization requires at least two objectives."
            )
        self.objectives = list(objectives)
        super().__init__(
            max_population_size=max_population_size,
            compare=self._pareto_compare,
            species_threshold=species_threshold,
            c_s=c_s,
            c_q=c_q,
            c_c=c_c,
            inter_species_parent_rate=inter_species_parent_rate,
            max_species_size=max_species_size,
            population_cutoff=population_cutoff,
            rng_seed=rng_seed,
        )

    def _pareto_compare(self, left: CircuitGenome, right: CircuitGenome) -> int:
        """Order two genomes by Pareto dominance, then the first objective.

        This is only the fallback stored for the steady-state base class.
        Eviction and parent ordering use :func:`nsga2_sort`, which also
        accounts for crowding distance.

        Args:
            left: First genome.
            right: Second genome.

        Returns:
            Negative if ``left`` is preferred, positive if ``right`` is
            preferred, or zero when neither dominates and the first
            objective is tied.
        """

        if genome_dominates(left, right, self.objectives):
            return -1
        if genome_dominates(right, left, self.objectives):
            return 1
        left_values = objective_vector(left, self.objectives)
        right_values = objective_vector(right, self.objectives)
        if left_values[0] < right_values[0]:
            return -1
        if left_values[0] > right_values[0]:
            return 1
        return 0

    def restore(self, state: "RestartState") -> None:
        """Take back the species a stopped run held and refresh NSGA-II ranks.

        Args:
            state: The stopped run's state (see :mod:`src.utils.restart`).

        Returns:
            None. Rebuilds the species, then writes global ``pareto_rank``
            and ``crowding_distance`` onto each retained genome.
        """

        super().restore(state)
        self._refresh_global_metadata()

    def get_best_genome(self) -> CircuitGenome | None:
        """Return the best retained genome under global NSGA-II order.

        Returns:
            The genome with the best Pareto rank, then the greatest crowding
            distance, then the smallest genome number. ``None`` if empty.
        """

        population = self.get_population()
        if not population:
            return None
        return population[0]

    def get_population(self) -> list[CircuitGenome]:
        """Return every retained genome, best first under global NSGA-II.

        Returns:
            A new list ordered by Pareto rank, crowding distance, and genome
            number. Modifying it does not affect the strategy.
        """

        return nsga2_sort(self._all_genomes(), self.objectives, prefer_newer=False)

    def get_pareto_front(self) -> list[CircuitGenome]:
        """Return the globally non-dominated genomes, best first.

        Returns:
            Retained genomes whose global Pareto rank is zero, in global
            NSGA-II order. Empty when the population is empty.
        """

        self._refresh_global_metadata()
        return [
            genome
            for genome in self.get_population()
            if genome.metadata.get("pareto_rank") == 0
        ]

    def get_parents(
        self, n_parents: int = 2, **kwargs: object
    ) -> tuple[list[CircuitGenome] | None, dict[str, object] | None]:
        """Return ``n_parents`` unique genomes, NSGA-II best first.

        Species are still chosen uniformly. Within the chosen species the
        sampled parents are ordered by NSGA-II computed on that whole
        species, not on the sample alone. An inter-species request orders
        the parents by the global NSGA-II ranking instead.

        Args:
            n_parents: Number of parents requested.
            **kwargs: Unused; accepted for the ``PopulationStrategy`` contract.

        Returns:
            Sorted parents and intra/inter metadata, or ``(None, None)`` when
            no eligible species can supply them.

        Raises:
            ValueError: If ``n_parents`` is less than 1.
        """

        if n_parents < 1:
            raise ValueError("n_parents must be >= 1")
        total = len(self._all_genomes())
        inter_ok = (
            len(self.species_list) >= 2
            and total >= n_parents
            and self.rng.random() < self.inter_species_parent_rate
        )
        if inter_ok:
            source = self._find_species(1)
            if source is None:
                return None, None
            return self._inter_parents(source, n_parents)
        source = self._find_species(n_parents)
        if source is None:
            return None, None
        parents = self.rng.sample(source.genomes, n_parents)
        return (
            self._sort_within(parents, source.genomes),
            {"crossover_type": "intra"},
        )

    def insert_genome(self, genome: CircuitGenome, **kwargs: object) -> bool:
        """Assign ``genome`` using speciation, and rank survivors with NSGA-II.

        An enabled-gate duplicate is dropped when a retained copy
        Pareto-dominates it. When this genome dominates one or more copies,
        it replaces the first and the other dominated copies are removed.
        Copies that do not dominate each other both stay, and this genome is
        then assigned by compatibility distance like any other newcomer.

        A species over ``max_species_size`` drops its NSGA-II-worst member,
        using ranks computed only inside that species. The global population
        then drops its NSGA-II-worst non-singleton member when it is over
        ``max_population_size``. Global Pareto rank and crowding distance are
        written onto the genomes that remain.

        ``current_genome_number`` in ``kwargs`` is accepted and ignored.

        Args:
            genome: Evaluated genome to consider for retention.
            **kwargs: Extra insert options; unused.

        Returns:
            True. Every evaluated genome is recorded, whether it was kept or
            discarded.

        Raises:
            ValueError: If ``genome`` has not been evaluated.
            KeyError: If an objective is missing from ``genome.fitness``.
            TypeError: If an objective value is not numeric.
        """

        validate_genome_fitness(genome, self.objectives)
        self.insertions += 1
        duplicates = [
            held for held in self._all_genomes() if held.has_same_gates(genome)
        ]
        dominated_by = next(
            (
                held
                for held in duplicates
                if genome_dominates(held, genome, self.objectives)
            ),
            None,
        )
        if dominated_by is not None:
            mark_discarded(genome, "duplicate_of_better", dominated_by.genome_number)
            self._refresh_global_metadata()
            self._finish(genome, False, "discarded", None, None)
            return True

        dominated = [
            held
            for held in duplicates
            if genome_dominates(genome, held, self.objectives)
        ]
        if dominated:
            species = self._replace_duplicate(dominated[0], genome)
            for extra in dominated[1:]:
                self._remove_member(extra)
                self.note_removed(extra, "duplicate_of_better", genome.genome_number)
            self._refresh_global_metadata()
            self._finish(genome, True, "duplicate_replaced", None, species)
            return True

        species, action, distance = self._assign(genome)
        retained = True
        if len(species.genomes) > self.max_species_size:
            retained = self._evict_from_species(species, genome)
            if not retained:
                action = "discarded"
                survivors = nsga2_sort(
                    species.genomes, self.objectives, prefer_newer=True
                )
                lost_to = survivors[0].genome_number if survivors else None
                mark_discarded(genome, "worse_than_species", lost_to)
        if retained and len(self._all_genomes()) > self.max_population_size:
            retained = self._evict(genome)
            if not retained:
                action = "discarded"
                kept = self.get_population()
                lost_to = kept[-1].genome_number if kept else None
                mark_discarded(genome, "worse_than_population", lost_to)
        self._refresh_global_metadata()
        self._finish(genome, retained, action, distance, species)
        return True

    def _evict_from_species(self, species: Species, candidate: CircuitGenome) -> bool:
        """Remove the NSGA-II-worst member so ``species`` fits its cap.

        Rank and crowding are computed on this species only, so a niche can
        keep its own Pareto front even when those genomes are dominated
        globally.

        Args:
            species: Species that just grew past the per-species cap.
            candidate: Genome that was just assigned to ``species``.

        Returns:
            True if ``candidate`` is still retained in ``species``.
        """

        while len(species.genomes) > self.max_species_size:
            ordered = nsga2_sort(species.genomes, self.objectives, prefer_newer=True)
            victim = ordered[-1]
            self._remove_member(victim)
            if victim is candidate:
                return False
            self.note_removed(victim, "worse_than_species", candidate.genome_number)
        return candidate in species.genomes

    def _evict(self, candidate: CircuitGenome) -> bool:
        """Remove one genome so the population fits global capacity.

        The victim is the NSGA-II-worst member of a species that still has
        another member. If every species is a singleton, the global worst is
        removed.

        Args:
            candidate: Genome that was just assigned.

        Returns:
            True if ``candidate`` is still retained.
        """

        ordered = nsga2_sort(self._all_genomes(), self.objectives, prefer_newer=True)
        victim = ordered[-1]
        for genome in reversed(ordered):
            species = self._species_of(genome)
            if species is not None and len(species.genomes) > 1:
                victim = genome
                break
        self._remove_member(victim)
        if victim is not candidate:
            self.note_removed(victim, "worse_than_population", candidate.genome_number)
        return victim is not candidate

    def _inter_parents(
        self, source: Species, n_parents: int
    ) -> tuple[list[CircuitGenome], dict[str, object]]:
        """Build an inter-species parent set of size ``n_parents``.

        The second parent is the NSGA-II best genome of the other species,
        ranked inside that species. The returned parents are then ordered by
        the global NSGA-II ranking.

        Args:
            source: Focal species supplying the first parent.
            n_parents: Exact number of unique parents to return.

        Returns:
            Globally fitness-sorted parents and inter-species metadata.
        """

        first = self.rng.choice(source.genomes)
        other = self.rng.choice(
            [species for species in self.species_list if species is not source]
        )
        other_best = nsga2_sort(other.genomes, self.objectives)[0]
        chosen: list[CircuitGenome] = [first]
        if other_best is not first:
            chosen.append(other_best)
        if len(chosen) < n_parents:
            pools = [source.genomes + other.genomes, self._all_genomes()]
            seen = {id(genome) for genome in chosen}
            for pool in pools:
                mixed = list(pool)
                self.rng.shuffle(mixed)
                for genome in mixed:
                    if id(genome) in seen:
                        continue
                    chosen.append(genome)
                    seen.add(id(genome))
                    if len(chosen) == n_parents:
                        break
                if len(chosen) == n_parents:
                    break
        return (
            self._sort_within(chosen, self._all_genomes()),
            {"crossover_type": "inter"},
        )

    def _sort_within(
        self,
        chosen: list[CircuitGenome],
        pool: Sequence[CircuitGenome],
    ) -> list[CircuitGenome]:
        """Sort ``chosen`` by NSGA-II rank computed on ``pool``.

        Args:
            chosen: Genomes to order. Each must be a member of ``pool``.
            pool: Population the Pareto ranks and crowding distances are
                computed on. Ranks are not written to genome metadata.

        Returns:
            A new list of ``chosen``, best first.
        """

        ranked = nsga2_ranks_and_crowding(pool, self.objectives)
        index_of = {id(genome): index for index, genome in enumerate(pool)}

        def sort_key(genome: CircuitGenome) -> tuple[int, float, int]:
            """Order one chosen genome by its rank inside ``pool``.

            Args:
                genome: A member of both ``chosen`` and ``pool``.

            Returns:
                Pareto rank, negated crowding distance, and genome number.
            """

            rank, crowding = ranked[index_of[id(genome)]]
            return (rank, -crowding, genome.genome_number)

        return sorted(chosen, key=sort_key)

    def _refresh_global_metadata(self) -> None:
        """Write global Pareto rank and crowding distance onto retained genomes.

        Returns:
            None. Sets ``pareto_rank`` and ``crowding_distance`` on every
            genome currently held, and queues genomes whose rank or crowding
            changed since the previous refresh in ``_selection_updates``.
            Removed genomes are left unchanged. A genome receiving its first
            rank is not queued; it is archived once, after this refresh.
        """

        genomes = self._all_genomes()
        ranked = nsga2_ranks_and_crowding(genomes, self.objectives)
        changed: list[CircuitGenome] = []
        for index, genome in enumerate(genomes):
            rank, crowding = ranked[index]
            previous_rank = genome.metadata.get("pareto_rank", _UNRANKED)
            previous_crowding = genome.metadata.get("crowding_distance", _UNRANKED)
            genome.metadata["pareto_rank"] = rank
            genome.metadata["crowding_distance"] = crowding
            # A genome archived on an earlier insertion keeps that copy of its
            # rank. Queue it when this insertion moves it, so the archive can
            # be brought up to date. The newcomer has no previous rank and is
            # archived once, after this refresh.
            if previous_rank is not _UNRANKED and (
                previous_rank != rank or previous_crowding != crowding
            ):
                changed.append(genome)
        self._selection_updates = changed

    def take_selection_updates(self) -> list[CircuitGenome]:
        """Return genomes whose global rank or crowding changed this insert.

        Returns:
            The genomes queued by the latest global refresh, then clears the
            queue. Empty when no archived genome moved.
        """

        pending = getattr(self, "_selection_updates", None) or []
        self._selection_updates = []
        return list(pending)
