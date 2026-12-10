"""NSGA-II population strategy for EXAQC."""

from __future__ import annotations

import math

from collections.abc import Sequence

from src.circuits.circuit import CircuitGenome
from src.evolution.moo.base_population import (
    MultiObjectivePopulationBase,
)
from src.evolution.moo.objective_spec import ObjectiveSpec
from src.evolution.moo.pareto import (
    assign_pareto_ranks,
    non_dominated_sort,
    objective_vector,
)


def crowding_distances(
    population: Sequence[CircuitGenome],
    front: Sequence[int],
    objectives: Sequence[ObjectiveSpec],
) -> dict[int, float]:
    """Return NSGA-II crowding distance for one Pareto front.

    Distances are keyed by index into ``population``. Boundary genomes on
    each objective, and every genome when the front has at most two members,
    receive infinite distance. Non-finite objective endpoints are skipped so
    ``inf - inf`` cannot produce NaN. Genome metadata is not modified.

    Args:
        population: Population containing the front.
        front: Genome indexes belonging to the Pareto front.
        objectives: Objective specifications used to read each genome.

    Returns:
        Crowding distance for each index in ``front``. Empty when ``front``
        is empty.
    """

    if not front:
        return {}

    distances = {index: 0.0 for index in front}
    if len(front) <= 2:
        return {index: math.inf for index in front}

    for objective_index in range(len(objectives)):
        sorted_front = sorted(
            front,
            key=lambda index: (
                objective_vector(
                    population[index],
                    objectives,
                )[objective_index]
            ),
        )
        first_index = sorted_front[0]
        last_index = sorted_front[-1]
        distances[first_index] = math.inf
        distances[last_index] = math.inf

        minimum = objective_vector(
            population[first_index],
            objectives,
        )[objective_index]
        maximum = objective_vector(
            population[last_index],
            objectives,
        )[objective_index]
        # Skip a non-finite span (both endpoints +inf after NaN fitness is
        # mapped). Otherwise ``inf - inf`` becomes NaN.
        if (not math.isfinite(float(minimum))) or (not math.isfinite(float(maximum))):
            continue

        objective_range = maximum - minimum
        if math.isclose(objective_range, 0.0):
            continue

        for position in range(1, len(sorted_front) - 1):
            index = sorted_front[position]
            if math.isinf(distances[index]):
                continue
            previous_value = objective_vector(
                population[sorted_front[position - 1]],
                objectives,
            )[objective_index]
            next_value = objective_vector(
                population[sorted_front[position + 1]],
                objectives,
            )[objective_index]
            distances[index] += (next_value - previous_value) / objective_range

    return distances


def nsga2_ranks_and_crowding(
    population: Sequence[CircuitGenome],
    objectives: Sequence[ObjectiveSpec],
) -> dict[int, tuple[int, float]]:
    """Return Pareto rank and crowding distance without writing metadata.

    Args:
        population: Genomes to rank.
        objectives: Objective specifications. All are minimization form.

    Returns:
        ``{index: (pareto_rank, crowding_distance)}`` for every genome.
        Pareto rank zero is the non-dominated front. Empty when
        ``population`` is empty.
    """

    fronts = non_dominated_sort(population, objectives)
    ranked: dict[int, tuple[int, float]] = {}
    for rank, front in enumerate(fronts):
        distances = crowding_distances(population, front, objectives)
        for index in front:
            ranked[index] = (rank, distances[index])
    return ranked


def nsga2_sort(
    population: Sequence[CircuitGenome],
    objectives: Sequence[ObjectiveSpec],
    *,
    prefer_newer: bool = False,
) -> list[CircuitGenome]:
    """Return ``population`` ordered best-first by NSGA-II.

    Order is Pareto rank, then greater crowding distance, then genome
    number. Genome metadata is not modified, so a sort of one species does
    not overwrite ranks computed on a larger population.

    Args:
        population: Genomes to order.
        objectives: Objective specifications. All are minimization form.
        prefer_newer: When True, a larger genome number sorts earlier on a
            tie (the newer genome is kept). When False, the smaller genome
            number sorts earlier, matching parent ordering.

    Returns:
        A new list of the same genomes, best first. Empty when
        ``population`` is empty.
    """

    ranked = nsga2_ranks_and_crowding(population, objectives)

    def sort_key(item: tuple[int, CircuitGenome]) -> tuple[int, float, int]:
        """Order one indexed genome by rank, crowding, then genome number.

        Args:
            item: ``(index into population, genome)``.

        Returns:
            A key that sorts better genomes first.
        """

        index, genome = item
        rank, crowding = ranked[index]
        number = -genome.genome_number if prefer_newer else genome.genome_number
        return (rank, -crowding, number)

    ordered = sorted(enumerate(population), key=sort_key)
    return [genome for _, genome in ordered]


class NSGA2(MultiObjectivePopulationBase):
    """Steady-state NSGA-II population strategy.

    NSGA-II ranks candidate solutions using Pareto dominance and maintains
    diversity within each Pareto front using crowding distance.

    All objective values are internally treated as minimization objectives.
    Maximization objectives should therefore use ``sign=-1.0`` in their
    ``ObjectiveSpec``.
    """

    @property
    def algorithm_name(self) -> str:
        """Return the optimization algorithm name.

        Returns:
            ``"nsga2"``.
        """
        return "nsga2"

    def _refresh_selection_metadata(
        self,
    ) -> None:
        """Refresh Pareto ranks and crowding distances."""
        if not self.population:
            return

        fronts = assign_pareto_ranks(
            self.population,
            self.objectives,
        )

        for front in fronts:
            self._assign_crowding_distance(
                self.population,
                front,
            )

    def _assign_crowding_distance(
        self,
        population: Sequence[CircuitGenome],
        front: list[int],
    ) -> None:
        """Calculate NSGA-II crowding distance for one Pareto front.

        Args:
            population: Population containing the front.
            front: Genome indexes belonging to the Pareto front.

        Returns:
            ``None``. Writes ``crowding_distance`` into each genome's
            metadata for the given front.
        """
        distances = crowding_distances(population, front, self.objectives)
        for index, distance in distances.items():
            population[index].metadata["crowding_distance"] = distance

    def _environmental_selection(
        self,
        population: Sequence[CircuitGenome],
        population_size: int,
    ) -> list[CircuitGenome]:
        """Perform NSGA-II environmental selection.

        Complete Pareto fronts are inserted while space remains. When only
        part of a front can fit, genomes with the greatest crowding distance
        are selected.

        Args:
            population: Candidate population.
            population_size: Maximum number of survivors.

        Returns:
            Selected survivor population.
        """
        population = list(population)

        fronts = assign_pareto_ranks(
            population,
            self.objectives,
        )

        for front in fronts:
            self._assign_crowding_distance(
                population,
                front,
            )

        survivors: list[CircuitGenome] = []

        for front in fronts:
            if len(survivors) + len(front) <= population_size:
                survivors.extend(population[index] for index in front)

                continue

            remaining = population_size - len(survivors)

            if remaining <= 0:
                break

            candidates = [population[index] for index in front]

            candidates.sort(
                key=lambda genome: (
                    genome.metadata.get(
                        "crowding_distance",
                        0.0,
                    )
                ),
                reverse=True,
            )

            survivors.extend(candidates[:remaining])

            break

        survivor_fronts = assign_pareto_ranks(
            survivors,
            self.objectives,
        )

        for front in survivor_fronts:
            self._assign_crowding_distance(
                survivors,
                front,
            )

        return survivors

    def _tournament_winner(
        self,
        left: CircuitGenome,
        right: CircuitGenome,
    ) -> CircuitGenome:
        """Choose the preferred NSGA-II tournament candidate.

        Lower Pareto rank is preferred. If both genomes have the same rank,
        the genome with greater crowding distance is preferred.

        Args:
            left: First tournament candidate.
            right: Second tournament candidate.

        Returns:
            Preferred candidate.
        """
        left_rank = left.metadata.get(
            "pareto_rank",
            math.inf,
        )

        right_rank = right.metadata.get(
            "pareto_rank",
            math.inf,
        )

        if left_rank < right_rank:
            return left

        if right_rank < left_rank:
            return right

        left_distance = left.metadata.get(
            "crowding_distance",
            0.0,
        )

        right_distance = right.metadata.get(
            "crowding_distance",
            0.0,
        )

        if left_distance > right_distance:
            return left

        if right_distance > left_distance:
            return right

        return left if left.genome_number <= right.genome_number else right

    def _representative_genome(
        self,
    ) -> CircuitGenome:
        """Return one representative Pareto-optimal genome.

        The Pareto-front genome with the largest crowding distance is used.
        Genome number provides a deterministic tie breaker.

        Returns:
            Representative Pareto-optimal genome.

        Raises:
            RuntimeError: If the Pareto front is unexpectedly empty.
        """
        front = self.get_pareto_front()

        if not front:
            raise RuntimeError(
                "Cannot choose a representative " "from an empty Pareto front."
            )

        return max(
            front,
            key=lambda genome: (
                genome.metadata.get(
                    "crowding_distance",
                    0.0,
                ),
                -genome.genome_number,
            ),
        )

    def _parent_sort_key(
        self,
        genome: CircuitGenome,
    ) -> tuple:
        """Return NSGA-II ordering for crossover parents.

        Args:
            genome: Selected parent.

        Returns:
            Tuple ordered by Pareto rank, decreasing crowding distance,
            and genome number.
        """
        return (
            genome.metadata.get(
                "pareto_rank",
                math.inf,
            ),
            -genome.metadata.get(
                "crowding_distance",
                0.0,
            ),
            genome.genome_number,
        )
