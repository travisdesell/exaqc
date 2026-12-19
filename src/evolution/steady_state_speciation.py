"""Speciation as a third EXAQC population strategy.

Species membership is decided at insertion by the Euclidean distance (join iff
that distance is at most the threshold). The distance is a weighted sum of the
encoder, the circuit, and the decoder. The circuit term is presence bits,
per-parameter angle gaps, or both, selected by ``circuit_distance``. A
``structure`` circuit ignores the encoder and decoder weights. Disabled gates
are ignored. Duplicate identity matches steady state and islands: two genomes
with the same enabled innovation IDs compete for one slot (better fitness
wins) before the distance is consulted. Species are examined in cyclic order
from a rotating assignment cursor. A species that is already at
``max_species_size`` still accepts a join, then drops its worst member; the
number of species is not capped. Parents are drawn by choosing a focal species
uniformly from those eligible for the operator (any non-empty species for
mutation, one-parent requests, and inter-species crossover; a species with at
least the requested parent count for intra-species crossover). A one-parent
request never mixes species. For two or more parents, the inter-species rate
is used only when both routes can supply the requested count; otherwise the
sole feasible allowed route is used. Rate 0 is intra-only. Rate 1 prefers
inter-species mating and falls back to intra-species mating when inter-species
mating is unavailable.
Global capacity is ``max_population_size``: after the per-species cap, overflow
drops the globally worst genome, including the newcomer. This strategy does
not subclass or modify islands.
"""

from __future__ import annotations

import argparse
import math
import random

from collections.abc import Callable
from functools import cmp_to_key
from typing import TYPE_CHECKING, Any

from loguru import logger

from src.circuits.circuit import CircuitGenome
from src.evolution.compatibility_distance import euclidean_distance
from src.evolution.population_strategy import PopulationStrategy, mark_discarded

if TYPE_CHECKING:
    from src.utils.restart import RestartState


class Species:
    """A slim species: id, members, and the latest surviving representative.

    Args:
        species_id: Stable integer identifier (never reused).
        genome: The first member; it is also the initial representative.
    """

    def __init__(self, species_id: int, genome: CircuitGenome) -> None:
        self.species_id = species_id
        self.genomes: list[CircuitGenome] = [genome]
        self.latest_genome: CircuitGenome | None = genome

    def recompute_latest(self) -> None:
        """Sets ``latest_genome`` to the member with the greatest genome number.

        Returns:
            None. Mutates ``latest_genome`` (``None`` if the species is empty).
        """

        if not self.genomes:
            self.latest_genome = None
            return
        self.latest_genome = max(self.genomes, key=lambda genome: genome.genome_number)


class SteadyStateSpeciation(PopulationStrategy):
    """Steady-state population partitioned by speciation distance."""

    @staticmethod
    def initialize_parser(parser: argparse.ArgumentParser) -> None:
        """Adds this population strategy's command-line arguments to a parser.

        Args:
            parser: The ``steady_state_speciation`` sub-parser.

        Returns:
            None. Mutates ``parser`` by adding this strategy's flags.
        """

        parser.add_argument(
            "--max_population_size",
            type=int,
            default=30,
            help="Maximum number of genomes retained across all species.",
        )
        parser.add_argument(
            "--max_species_size",
            type=int,
            default=None,
            help=(
                "Maximum genomes retained in any one species. Joining a full "
                "species removes its worst member. Must be <= "
                "--max_population_size. When omitted, equals "
                "--max_population_size. There is no cap on the number of live "
                "species."
            ),
        )
        parser.add_argument(
            "--population_cutoff",
            type=int,
            default=None,
            help=(
                "Retained or evaluated genomes required before initialization "
                "ends and crossover begins. When omitted, equals "
                "--max_population_size. Must be >= 1 and <= --max_population_size."
            ),
        )
        parser.add_argument(
            "--species_threshold",
            type=float,
            default=0.5,
            help=(
                "Join a species iff the Euclidean distance is at most this "
                "threshold (must be > 0). The number 0.5 was calibrated for "
                "the previous Jaccard distance, not for this formula."
            ),
        )
        parser.add_argument(
            "--circuit_distance",
            choices=("structure", "weights", "both"),
            default="both",
            help=(
                "Circuit vector inside the Euclidean distance. 'structure' is "
                "presence bits only and ignores the encoder and decoder "
                "weights. 'weights' compares angles on each parameter's period "
                "and a presence bit for each parameter-free gate. 'both' "
                "combines those two vectors."
            ),
        )
        parser.add_argument(
            "--w_encoder",
            type=float,
            default=1.0 / 3.0,
            help=(
                "Weight on the encoder distance. With --w_circuit and "
                "--w_decoder, must sum to 1. Ignored when --circuit_distance "
                "is structure."
            ),
        )
        parser.add_argument(
            "--w_circuit",
            type=float,
            default=1.0 / 3.0,
            help=(
                "Weight on the circuit distance. With --w_encoder and "
                "--w_decoder, must sum to 1. Ignored when --circuit_distance "
                "is structure."
            ),
        )
        parser.add_argument(
            "--w_decoder",
            type=float,
            default=1.0 / 3.0,
            help=(
                "Weight on the decoder distance. With --w_encoder and "
                "--w_circuit, must sum to 1. Ignored when --circuit_distance "
                "is structure."
            ),
        )
        parser.add_argument(
            "--inter_species_parent_rate",
            type=float,
            default=0.1,
            help=(
                "Probability a multi-parent request mixes species when both "
                "intra- and inter-species mating can supply the requested "
                "parents. 0 is intra-only. 1 prefers inter-species mating and "
                "falls back to intra-species mating when inter-species mating "
                "is unavailable. Interior rates use the sole feasible route "
                "when the other cannot supply the requested parents."
            ),
        )

    def __init__(
        self,
        max_population_size: int,
        compare: Callable[[CircuitGenome, CircuitGenome], int],
        species_threshold: float = 0.5,
        circuit_distance: str = "both",
        w_encoder: float = 1.0 / 3.0,
        w_circuit: float = 1.0 / 3.0,
        w_decoder: float = 1.0 / 3.0,
        inter_species_parent_rate: float = 0.1,
        max_species_size: int | None = None,
        population_cutoff: int | None = None,
        rng_seed: int | None = None,
    ) -> None:
        """Creates a speciation population with global and per-species capacity.

        Disk output is owned by the search's ``GenomeArchive``; this strategy
        only selects, ranks, and partitions genomes. The number of live species
        is not capped.

        Args:
            max_population_size: Maximum retained genomes across all species.
            compare: Ordering used for fitness (negative means the first genome
                is better).
            species_threshold: Join when the Euclidean distance is at most this
                value. ``0.5`` was calibrated for the previous Jaccard distance.
            circuit_distance: ``"structure"``, ``"weights"``, or ``"both"``.
            w_encoder: Weight on the encoder distance. Ignored for
                ``"structure"``.
            w_circuit: Weight on the circuit distance. Ignored for
                ``"structure"``.
            w_decoder: Weight on the decoder distance. Ignored for
                ``"structure"``.
            inter_species_parent_rate: Probability a multi-parent request mixes
                species when both intra- and inter-species mating can supply
                the requested parents. ``0`` is intra-only. ``1`` prefers
                inter-species mating and falls back to intra-species mating
                when inter-species mating is unavailable. Interior rates use
                the sole feasible route when the other cannot supply the
                requested parents.
            max_species_size: Maximum retained genomes in any one species.
                ``None`` uses ``max_population_size``. An explicit value must be
                ``<=`` ``max_population_size``.
            population_cutoff: Retained or evaluated genomes required before
                initialization ends and crossover begins. ``None`` uses
                ``max_population_size``. Must be ``>= 1`` and
                ``<=`` ``max_population_size``.
            rng_seed: Seed for shuffle and parent draws; ``None`` is unseeded.

        Returns:
            None. Initializes the strategy's configuration attributes,
            ``rng``, ``insertions``, ``species_list``, ``next_species_id``,
            and ``assignment_species``.

        Raises:
            ValueError: If a constructor bound in the strategy contract is
                violated.
        """

        if max_population_size < 1:
            raise ValueError("max_population_size must be >= 1")
        if max_species_size is None:
            max_species_size = max_population_size
        if max_species_size < 1:
            raise ValueError("max_species_size must be >= 1")
        if max_species_size > max_population_size:
            raise ValueError(
                "max_species_size must be <= max_population_size "
                f"({max_species_size} > {max_population_size})"
            )
        if population_cutoff is None:
            population_cutoff = max_population_size
        if population_cutoff < 1:
            raise ValueError("population_cutoff must be >= 1")
        if population_cutoff > max_population_size:
            raise ValueError(
                "population_cutoff must be <= max_population_size "
                f"({population_cutoff} > {max_population_size})"
            )
        if not math.isfinite(species_threshold) or species_threshold <= 0.0:
            raise ValueError("species_threshold must be a finite number > 0")
        if circuit_distance not in ("structure", "weights", "both"):
            raise ValueError(
                "circuit_distance must be 'structure', 'weights', or 'both'"
            )
        if circuit_distance != "structure":
            for name, coefficient in (
                ("w_encoder", w_encoder),
                ("w_circuit", w_circuit),
                ("w_decoder", w_decoder),
            ):
                if (
                    isinstance(coefficient, bool)
                    or not isinstance(coefficient, (int, float))
                    or not math.isfinite(float(coefficient))
                    or float(coefficient) < 0.0
                ):
                    raise ValueError(f"{name} must be a finite non-negative number")
            weight_total = float(w_encoder) + float(w_circuit) + float(w_decoder)
            if not math.isclose(weight_total, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    "w_encoder, w_circuit, and w_decoder must sum to 1, "
                    f"not {weight_total}"
                )
        if not 0.0 <= inter_species_parent_rate <= 1.0:
            raise ValueError("inter_species_parent_rate must be in [0, 1]")

        self.max_population_size = max_population_size
        self.max_species_size = max_species_size
        self.population_cutoff = population_cutoff
        self.compare = compare
        self.species_threshold = species_threshold
        self.circuit_distance = circuit_distance
        self.w_encoder = float(w_encoder)
        self.w_circuit = float(w_circuit)
        self.w_decoder = float(w_decoder)
        self.inter_species_parent_rate = inter_species_parent_rate
        self.rng = random.Random(rng_seed)
        self.insertions = 0
        self.species_list: list[Species] = []
        self.next_species_id = 0
        self.assignment_species = 0

    def restore(self, state: "RestartState") -> None:
        """Takes back the species a stopped run held, so its search continues.

        Each genome goes back to the species recorded in its ``species_id``
        metadata. Species ids are never reused, so ``next_species_id`` resumes
        after the highest species id in the archive, including species that
        no longer have a member. The assignment cursor starts over (the same
        spirit as islands resetting ``current_island``).

        Args:
            state: The stopped run's state (see :mod:`src.utils.restart`).

        Returns:
            None. Rebuilds ``species_list``, restores the insertion count, and
            resets the assignment cursor.

        Raises:
            ValueError: If any genome in ``state.population`` lacks
                ``metadata["species_id"]``, so the held population cannot be
                regrouped into species.
        """

        missing = [
            genome.genome_number
            for genome in state.population
            if genome.metadata.get("species_id") is None
        ]
        if missing:
            raise ValueError(
                "cannot restore speciation: "
                f"{len(missing)} population genome(s) lack species_id "
                f"(e.g. genome {missing[0]})"
            )

        held: dict[int, list[CircuitGenome]] = {}
        for genome in state.population:
            species_id = int(genome.metadata["species_id"])
            held.setdefault(species_id, []).append(genome)

        self.species_list = []
        for species_id in sorted(held):
            members = held[species_id]
            species = Species(species_id, members[0])
            species.genomes = list(members)
            species.recompute_latest()
            self.species_list.append(species)

        highest = max((species.species_id for species in self.species_list), default=-1)
        archived = getattr(state, "max_species_id", None)
        if archived is not None:
            highest = max(highest, int(archived))
        self.next_species_id = highest + 1
        self.insertions = state.inserted_genomes
        self.assignment_species = 0

        logger.info(
            "restored {} species holding {} genomes after {} insertions",
            len(self.species_list),
            len(self._all_genomes()),
            self.insertions,
        )

    def run_info(self) -> dict[str, Any]:
        """Describes this speciation run's fixed configuration for the archive.

        Returns:
            A ``speciation`` dict with the capacity, join threshold, distance
            coefficients and inter-species parent rate used for the run.
        """

        return {
            "speciation": {
                "max_population_size": self.max_population_size,
                "max_species_size": self.max_species_size,
                "population_cutoff": self.population_cutoff,
                "species_threshold": self.species_threshold,
                "circuit_distance": self.circuit_distance,
                "w_encoder": self.w_encoder,
                "w_circuit": self.w_circuit,
                "w_decoder": self.w_decoder,
                "inter_species_parent_rate": self.inter_species_parent_rate,
            }
        }

    def is_initializing(self) -> bool:
        """Returns whether new genomes should still be mutations of the seed.

        Initialization finishes when the retained population reaches
        ``population_cutoff``, or when that many candidates have been
        evaluated, whichever comes first. A species cap can replace its worst
        member forever, so the retained count alone would never finish.

        Returns:
            True while the search is still filling the population from the seed.
        """

        if len(self._all_genomes()) >= self.population_cutoff:
            return False
        return self.insertions < self.population_cutoff

    def get_best_genome(self) -> CircuitGenome | None:
        """Returns the globally best retained genome, or ``None`` if empty.

        Returns:
            The first genome under ``compare``, or ``None``.
        """

        genomes = self._all_genomes()
        if not genomes:
            return None
        return min(genomes, key=cmp_to_key(self.compare))

    def get_population(self) -> list[CircuitGenome]:
        """Returns every retained genome, best first.

        Returns:
            A new list sorted by ``compare``. Modifying it does not affect the
            strategy.
        """

        return sorted(self._all_genomes(), key=cmp_to_key(self.compare))

    def get_parent(
        self, **kwargs: object
    ) -> tuple[CircuitGenome | None, dict[str, object] | None]:
        """Returns one parent from a uniformly chosen non-empty species.

        Args:
            **kwargs: Unused; accepted for the ``PopulationStrategy`` contract.

        Returns:
            A genome and mutation metadata (``crossover_type`` only), or
            ``(None, None)`` if empty. Species membership is stamped on insert,
            not here.
        """

        source = self._find_species(1)
        if source is None:
            return None, None
        return self.rng.choice(source.genomes), {"crossover_type": "mutation"}

    def get_parents(
        self, n_parents: int = 2, **kwargs: object
    ) -> tuple[list[CircuitGenome] | None, dict[str, object] | None]:
        """Returns ``n_parents`` unique genomes, sorted by fitness.

        A request for one parent samples a uniformly chosen non-empty species
        and does not consult ``inter_species_parent_rate``. For two or more
        parents, intra-species mating needs a species with at least
        ``n_parents`` members, and inter-species mating needs at least two live
        species and at least ``n_parents`` genomes in total. Rate ``0`` is
        intra-only. Rate ``1`` prefers inter-species mating and falls back to
        intra-species mating when inter-species mating is unavailable. An
        interior rate samples when both routes are feasible and otherwise uses
        the sole feasible route. The route coin is drawn only when an interior
        rate has both routes available.

        Args:
            n_parents: Number of parents requested.
            **kwargs: Unused; accepted for the ``PopulationStrategy`` contract.

        Returns:
            Sorted parents and metadata, or ``(None, None)`` when no allowed
            route can supply them. One-parent metadata is
            ``{"crossover_type": "intra"}``. Multi-parent metadata also
            includes ``route_forced``: ``True`` when feasibility selected the
            sole available route for an interior rate, or when rate ``1`` fell
            back to intra-species mating; ``False`` when both routes were
            feasible or the request used the configured intra-only route at
            rate ``0``. Species membership is stamped on insert.

        Raises:
            ValueError: If ``n_parents`` is less than 1.
        """

        if n_parents < 1:
            raise ValueError("n_parents must be >= 1")
        if n_parents == 1:
            source = self._find_species(1)
            if source is None:
                return None, None
            return [self.rng.choice(source.genomes)], {"crossover_type": "intra"}

        intra_ok = any(
            len(species.genomes) >= n_parents for species in self.species_list
        )
        inter_ok = len(self.species_list) >= 2 and len(self._all_genomes()) >= n_parents
        rate = self.inter_species_parent_rate
        use_inter = False
        route_forced = False

        if rate == 0.0:
            if not intra_ok:
                return None, None
        elif rate == 1.0:
            if inter_ok:
                use_inter = True
            elif intra_ok:
                route_forced = True
            else:
                return None, None
        elif intra_ok and inter_ok:
            use_inter = self.rng.random() < rate
        elif inter_ok:
            use_inter = True
            route_forced = True
        elif intra_ok:
            route_forced = True
        else:
            return None, None

        if use_inter:
            source = self._find_species(1)
            if source is None:
                return None, None
            parents, metadata = self._inter_parents(source, n_parents)
            metadata["route_forced"] = route_forced
            return parents, metadata

        source = self._find_species(n_parents)
        if source is None:
            return None, None
        parents = self.rng.sample(source.genomes, n_parents)
        parents.sort(key=cmp_to_key(self.compare))
        return parents, {"crossover_type": "intra", "route_forced": route_forced}

    def insert_genome(self, genome: CircuitGenome, **kwargs: object) -> bool:
        """Assigns ``genome`` to a species and enforces capacity limits.

        A genome whose enabled innovation IDs match one already held
        (:meth:`~src.circuits.circuit.CircuitGenome.has_same_gates`) replaces
        it only if its fitness is better; otherwise it is discarded. That is
        the same duplicate rule as steady state and islands. After assignment,
        a species above ``max_species_size`` drops its worst member (which may
        be the newcomer). An inserted genome that still pushes the global
        population past ``max_population_size`` then drops the globally worst
        genome, including the newcomer. Every evaluated genome is recorded
        (``True``), discarded ones included, matching the steady-state contract.

        ``current_genome_number`` in ``kwargs`` is accepted and ignored.

        Args:
            genome: Evaluated genome to consider for retention.
            **kwargs: Extra insert options; unused.

        Returns:
            True: every genome is recorded as evaluated, whether it was kept or
            discarded.
        """

        self.insertions += 1
        existing = self._genome_with_same_enabled_gates(genome)
        if existing is not None:
            if self.compare(existing, genome) > 0:
                species = self._replace_duplicate(existing, genome)
                self._finish(genome, True, "duplicate_replaced", None, species)
                return True
            mark_discarded(genome, "duplicate_of_better", existing.genome_number)
            self._finish(genome, False, "discarded", None, None)
            return True

        species, action, distance = self._assign(genome)
        retained = True
        if len(species.genomes) > self.max_species_size:
            retained = self._evict_from_species(species, genome)
            if not retained:
                action = "discarded"
                lost_to = (
                    min(species.genomes, key=cmp_to_key(self.compare)).genome_number
                    if species.genomes
                    else None
                )
                mark_discarded(genome, "worse_than_species", lost_to)
        if retained and len(self._all_genomes()) > self.max_population_size:
            retained = self._evict(genome)
            if not retained:
                action = "discarded"
                kept = self.get_population()
                lost_to = kept[-1].genome_number if kept else None
                mark_discarded(genome, "worse_than_population", lost_to)
        self._finish(genome, retained, action, distance, species)
        return True

    def _all_genomes(self) -> list[CircuitGenome]:
        """Returns every retained genome.

        Returns:
            Concatenation of species member lists.
        """

        return [genome for species in self.species_list for genome in species.genomes]

    def _find_species(self, min_size: int) -> Species | None:
        """Draws one live species with at least ``min_size`` members.

        Args:
            min_size: Minimum member count.

        Returns:
            A uniformly chosen eligible species, or ``None`` if none qualify.
        """

        eligible = [
            species for species in self.species_list if len(species.genomes) >= min_size
        ]
        if not eligible:
            return None
        return self.rng.choice(eligible)

    def _species_of(self, genome: CircuitGenome) -> Species | None:
        """Returns the species that currently holds ``genome``.

        Args:
            genome: A retained or recently removed genome.

        Returns:
            The containing species, or ``None``.
        """

        for species in self.species_list:
            if genome in species.genomes:
                return species
        return None

    def _drop_species_at(self, index: int) -> None:
        """Deletes the species at ``index`` and repairs the assignment cursor.

        Args:
            index: List position of the species to remove.

        Returns:
            None. Mutates ``species_list`` and ``assignment_species``.
        """

        del self.species_list[index]
        if not self.species_list:
            self.assignment_species = 0
            return
        if index < self.assignment_species:
            self.assignment_species -= 1
        self.assignment_species %= len(self.species_list)

    def _remove_member(self, genome: CircuitGenome) -> None:
        """Removes ``genome`` and drops its species if emptied.

        Args:
            genome: Member to remove.

        Returns:
            None. Mutates species membership.
        """

        for index, species in enumerate(self.species_list):
            if genome in species.genomes:
                species.genomes.remove(genome)
                if not species.genomes:
                    self._drop_species_at(index)
                else:
                    species.recompute_latest()
                return

    def _genome_with_same_enabled_gates(
        self, genome: CircuitGenome
    ) -> CircuitGenome | None:
        """Finds a retained genome with the same enabled innovation IDs.

        Args:
            genome: Candidate whose enabled gates are compared with
                :meth:`~src.circuits.circuit.CircuitGenome.has_same_gates`.

        Returns:
            The first matching retained genome, or ``None``.
        """

        for held in self._all_genomes():
            if held.has_same_gates(genome):
                return held
        return None

    def _replace_duplicate(
        self, existing: CircuitGenome, genome: CircuitGenome
    ) -> Species:
        """Replaces ``existing`` with ``genome`` in the same species.

        Args:
            existing: Worse duplicate already in the population.
            genome: Better candidate with the same enabled innovation IDs.

        Returns:
            The species that now holds ``genome``.
        """

        species = self._species_of(existing)
        assert species is not None
        species.genomes.remove(existing)
        self.note_removed(existing, "duplicate_of_better", genome.genome_number)
        species.genomes.append(genome)
        species.recompute_latest()
        genome.metadata["species_id"] = species.species_id
        return species

    def _join_species(
        self, species: Species, genome: CircuitGenome, start: int
    ) -> None:
        """Adds ``genome`` to ``species`` and advances the assignment cursor.

        Args:
            species: Species that accepts the genome.
            genome: Candidate to retain in ``species``.
            start: Assignment cursor index used for this attempt.

        Returns:
            None. Mutates species membership, ``genome.metadata``, and
            ``assignment_species``.
        """

        species.genomes.append(genome)
        species.recompute_latest()
        genome.metadata["species_id"] = species.species_id
        self.assignment_species = (start + 1) % len(self.species_list)

    def _assign(self, genome: CircuitGenome) -> tuple[Species, str, float | None]:
        """Joins the first compatible species in cyclic order, or creates one.

        Species are examined from ``assignment_species`` onward. After the
        attempt, that cursor advances by one slot so no species keeps a
        permanent first-look advantage. Join uses a non-strict threshold.
        Overflow past ``max_species_size`` is handled after assignment by
        dropping the worst member of that species. The number of live species
        is not capped.

        Args:
            genome: Candidate that is not an enabled-gate duplicate.

        Returns:
            The species, ``joined`` or ``created``, and the accepted distance
            (``None`` when a species is created).
        """

        if not self.species_list:
            return self._new_species(genome), "created", None
        count = len(self.species_list)
        start = self.assignment_species % count
        for offset in range(count):
            species = self.species_list[(start + offset) % count]
            distance = euclidean_distance(
                species.latest_genome,
                genome,
                self.circuit_distance,
                self.w_encoder,
                self.w_circuit,
                self.w_decoder,
            )
            if distance <= self.species_threshold:
                self._join_species(species, genome, start)
                return species, "joined", distance
        created = self._new_species(genome)
        self.assignment_species = (start + 1) % len(self.species_list)
        return created, "created", None

    def _evict_from_species(self, species: Species, candidate: CircuitGenome) -> bool:
        """Removes the worst member so ``species`` fits ``max_species_size``.

        Args:
            species: Species that just grew past the per-species cap.
            candidate: Genome that was just assigned to ``species``.

        Returns:
            True if ``candidate`` is still retained in ``species``.
        """

        while len(species.genomes) > self.max_species_size:
            ordered = sorted(species.genomes, key=cmp_to_key(self._eviction_compare))
            victim = ordered[-1]
            self._remove_member(victim)
            if victim is candidate:
                return False
            self.note_removed(victim, "worse_than_species", candidate.genome_number)
        return candidate in species.genomes

    def _new_species(self, genome: CircuitGenome) -> Species:
        """Creates a species whose first member is ``genome``.

        Args:
            genome: First member.

        Returns:
            The new species, already appended to ``species_list``.
        """

        species = Species(self.next_species_id, genome)
        self.next_species_id += 1
        self.species_list.append(species)
        genome.metadata["species_id"] = species.species_id
        return species

    def _eviction_compare(self, left: CircuitGenome, right: CircuitGenome) -> int:
        """Orders genomes best-first; equal fitness prefers the newer genome.

        Args:
            left: First genome.
            right: Second genome.

        Returns:
            Negative if ``left`` should sort before ``right``.
        """

        ranked = self.compare(left, right)
        if ranked != 0:
            return ranked
        return right.genome_number - left.genome_number

    def _evict(self, candidate: CircuitGenome) -> bool:
        """Removes the globally worst genome so the population fits capacity.

        After the per-species cap has already been enforced, overflow past
        ``max_population_size`` drops the worst retained genome, including the
        newcomer. Equal fitness prefers the newer genome. A singleton can be
        the victim, so a weak niche can disappear.

        Args:
            candidate: Genome that was just assigned.

        Returns:
            True if ``candidate`` is still retained.
        """

        ordered = sorted(self._all_genomes(), key=cmp_to_key(self._eviction_compare))
        victim = ordered[-1]
        self._remove_member(victim)
        if victim is not candidate:
            self.note_removed(victim, "worse_than_population", candidate.genome_number)
        return victim is not candidate

    def _inter_parents(
        self, source: Species, n_parents: int
    ) -> tuple[list[CircuitGenome], dict[str, object]]:
        """Builds an inter-species parent set of size ``n_parents``.

        Args:
            source: Focal species supplying the first parent.
            n_parents: Exact number of unique parents to return.

        Returns:
            Fitness-sorted parents and inter-species metadata.
        """

        first = self.rng.choice(source.genomes)
        other = self.rng.choice(
            [species for species in self.species_list if species is not source]
        )
        other_best = min(other.genomes, key=cmp_to_key(self.compare))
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
        chosen.sort(key=cmp_to_key(self.compare))
        return chosen, {"crossover_type": "inter"}

    def _finish(
        self,
        genome: CircuitGenome,
        retained: bool,
        action: str,
        distance: float | None,
        species: Species | None,
    ) -> None:
        """Sets insert metadata for retained genomes and logs the outcome.

        Discarded genomes already carry ``insert_type`` / ``discard_reason``
        from :func:`~src.evolution.population_strategy.mark_discarded` when
        that path applied; this method still stamps retained genomes and
        writes the structured speciation log.

        Args:
            genome: Candidate considered for insertion.
            retained: Whether ``genome`` is in the population after this call.
            action: ``joined``, ``created``, ``duplicate_replaced``, or
                ``discarded``.
            distance: Accepted representative distance when the genome was
                scored for a join; ``None`` when it was not scored
                (``duplicate_replaced``, ``created``, or ``discarded``). The
                log prints ``na`` for ``None``.
            species: Species involved, if any.

        Returns:
            None. Mutates ``genome.metadata`` for retained genomes and logs.
        """

        population = self.get_population()
        if retained:
            genome.metadata["insert_type"] = "inserted"
            best = self.get_best_genome()
            if best is not None and genome.genome_number == best.genome_number:
                genome.metadata["insert_type"] = "global_best"
                logger.success(
                    f"🎯 New best genome {genome.genome_number} "
                    f"[insertion {self.insertions}] Population found new GLOBAL best genome "
                    f"with fitness: {genome.fitness}"
                )
        elif "insert_type" not in genome.metadata:
            genome.metadata["insert_type"] = "discarded"

        species_id = (
            species.species_id
            if species is not None
            else genome.metadata.get("species_id", "none")
        )
        species_size = len(species.genomes) if species is not None else 0
        logger.info(
            "speciation action={} genome={} species={} distance={} "
            "species_size={} population_size={} species_count={}".format(
                action,
                genome.genome_number,
                species_id if species_id is not None else "none",
                "na" if distance is None else distance,
                species_size,
                len(population),
                len(self.species_list),
            )
        )
