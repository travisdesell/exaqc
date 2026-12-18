from __future__ import annotations

import argparse

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from src.circuits.circuit import CircuitGenome

if TYPE_CHECKING:
    from src.utils.restart import RestartState

#: Why a population strategy discarded a genome, recorded as its ``discard_reason``:
#: it was worse than every genome a full population kept, it lost a full species'
#: per-niche capacity check, it had the same enabled gates as a better genome
#: already held, or it was generated for an island that was repopulated while it
#: was being evaluated.
DISCARD_REASONS = (
    "worse_than_population",
    "worse_than_species",
    "duplicate_of_better",
    "generated_before_repopulation",
)


def mark_discarded(
    genome: CircuitGenome, reason: str, lost_to: int | None = None
) -> None:
    """Records that a population strategy discarded a genome, and why.

    Args:
        genome: The discarded genome.
        reason: One of :data:`DISCARD_REASONS`.
        lost_to: The number of the genome it lost to -- the better duplicate, or
            the worst genome the full population kept -- when there is one.

    Returns:
        None. Sets the genome's ``insert_type`` metadata to ``"discarded"``, its
        ``discard_reason``, and its ``lost_to`` when given.

    Raises:
        ValueError: If ``reason`` is not one of :data:`DISCARD_REASONS`.
    """

    if reason not in DISCARD_REASONS:
        raise ValueError(
            f"Unknown discard reason {reason!r}; expected one of {DISCARD_REASONS}."
        )
    genome.metadata["insert_type"] = "discarded"
    genome.metadata["discard_reason"] = reason
    if lost_to is not None:
        genome.metadata["lost_to"] = int(lost_to)


class PopulationStrategy(ABC):
    def note_removed(
        self, genome: CircuitGenome, reason: str, lost_to: int | None = None
    ) -> None:
        """Records a genome that just left the retained population.

        The newcomer is archived with its own insert outcome. A genome that was
        already archived keeps that outcome: later removal is recorded
        separately (``removed_reason`` / ``removed_lost_to``) and queued for
        the archive. Current membership comes from population events.

        Args:
            genome: The genome removed from the retained population.
            reason: One of :data:`DISCARD_REASONS`.
            lost_to: The genome it lost to, when there is one.

        Returns:
            None. Sets removal metadata without changing ``insert_type``, and
            queues the genome for the archive.

        Raises:
            ValueError: If ``reason`` is not one of :data:`DISCARD_REASONS`.
        """

        if reason not in DISCARD_REASONS:
            raise ValueError(
                f"Unknown discard reason {reason!r}; expected one of {DISCARD_REASONS}."
            )
        genome.metadata["removed_reason"] = reason
        if lost_to is not None:
            genome.metadata["removed_lost_to"] = int(lost_to)
        pending = getattr(self, "_removed_from_population", None)
        if pending is None:
            pending = []
            self._removed_from_population = pending
        pending.append(
            (
                int(genome.genome_number),
                reason,
                None if lost_to is None else int(lost_to),
            )
        )

    def take_removed(self) -> list[tuple[int, str, int | None]]:
        """Returns and clears genomes removed from the population this insert.

        Returns:
            ``(genome_number, discard_reason, lost_to)`` for each removal since
            the previous call.
        """

        pending = getattr(self, "_removed_from_population", None) or []
        self._removed_from_population = []
        return list(pending)

    @staticmethod
    def initialize_parser(parser: argparse.ArgumentParser) -> None:
        """Adds the population-strategy sub-commands to a parser.

        Every entry point offers the same choice of how genomes are managed, as
        a required sub-command that in turn owns its own flags. This registers
        the ``steady_state``, ``islands``, and ``steady_state_speciation``
        sub-parsers and hands each to the concrete strategy's own
        ``initialize_parser`` (so each class defines its own constructor
        flags), keeping the entry points in sync.

        The concrete strategies are imported lazily because they subclass
        :class:`PopulationStrategy`; importing them at module load time would be
        circular.

        Args:
            parser: The parser to add the ``population_strategy`` sub-commands
                to.

        Returns:
            None. Mutates ``parser`` by adding a required ``population_strategy``
            sub-command with ``steady_state``, ``islands``, and
            ``steady_state_speciation`` choices, each carrying that strategy's
            own arguments.
        """

        from src.evolution.steady_state_islands import SteadyStateIslands
        from src.evolution.steady_state_population import SteadyStatePopulation
        from src.evolution.steady_state_speciation import SteadyStateSpeciation

        populations = parser.add_subparsers(
            dest="population_strategy",
            required=True,
            help="Specify how genomes will be handled.",
        )
        # Each population strategy owns the flags for its own constructor.
        SteadyStatePopulation.initialize_parser(
            populations.add_parser(
                "steady_state", help="Use a single steady state population."
            )
        )
        SteadyStateIslands.initialize_parser(
            populations.add_parser(
                "islands", help="Use multiple islands of steady state populations."
            )
        )
        SteadyStateSpeciation.initialize_parser(
            populations.add_parser(
                "steady_state_speciation",
                help="Use speciation over a global population.",
            )
        )

    @staticmethod
    def from_args(
        args: argparse.Namespace,
        compare: Callable[[CircuitGenome, CircuitGenome], int],
    ) -> "PopulationStrategy":
        """Builds the selected population strategy from parsed arguments.

        Constructs a :class:`~src.evolution.steady_state_population.SteadyStatePopulation`,
        :class:`~src.evolution.steady_state_islands.SteadyStateIslands`, or
        :class:`~src.evolution.steady_state_speciation.SteadyStateSpeciation` from
        the sub-command chosen by :meth:`initialize_parser` and its flags. A
        population strategy only selects and ranks genomes; everything written
        to disk goes through the run's
        :class:`~src.utils.genome_archive.GenomeArchive`.

        Args:
            args: Parsed arguments carrying ``population_strategy`` and the
                selected strategy's flags.
            compare: Genome comparison used to order the population (task
                specific; each entry point defines its own).

        Returns:
            The constructed :class:`PopulationStrategy`.

        Raises:
            ValueError: If ``args.population_strategy`` is not a known
                sub-command.
        """

        # Imported lazily: the concrete strategies subclass this class, so a
        # module-level import here would be circular.
        from src.evolution.steady_state_islands import SteadyStateIslands
        from src.evolution.steady_state_population import SteadyStatePopulation
        from src.evolution.steady_state_speciation import SteadyStateSpeciation

        if args.population_strategy == "steady_state":
            return SteadyStatePopulation(
                max_population_size=args.max_population_size,
                compare=compare,
            )

        if args.population_strategy == "islands":
            return SteadyStateIslands(
                n_islands=args.n_islands,
                max_island_size=args.max_island_size,
                genomes_before_extinction=args.genomes_before_extinction,
                genomes_for_next_extinction=args.genomes_for_next_extinction,
                islands_to_extinct=args.islands_to_extinct,
                primary_parent=args.primary_parent,
                intra_island_crossover_rate=args.intra_island_crossover_rate,
                compare=compare,
                topology=args.topology,
            )

        if args.population_strategy == "steady_state_speciation":
            # An omitted cap, including older archives that never recorded
            # --max_species_size, follows global capacity.
            max_species_size = getattr(args, "max_species_size", None)
            if max_species_size is None:
                max_species_size = args.max_population_size
            population_cutoff = getattr(args, "population_cutoff", None)
            return SteadyStateSpeciation(
                max_population_size=args.max_population_size,
                compare=compare,
                species_threshold=args.species_threshold,
                circuit_distance=args.circuit_distance,
                w_encoder=args.w_encoder,
                w_circuit=args.w_circuit,
                w_decoder=args.w_decoder,
                inter_species_parent_rate=args.inter_species_parent_rate,
                max_species_size=max_species_size,
                population_cutoff=population_cutoff,
            )

        raise ValueError(
            f"Unknown population strategy {args.population_strategy!r}; "
            "expected 'steady_state', 'islands', or 'steady_state_speciation'."
        )

    @abstractmethod
    def restore(self, state: "RestartState") -> None:
        """Restores the state a stopped run left, so its search can continue.

        Called when a run is restarted from its archive, before the search
        generates anything: the strategy takes back the genomes it held when the
        run stopped, along with whatever internal state it needs to behave as it
        did (see :mod:`src.utils.restart`).

        Args:
            state: The stopped run's state: the genomes its population held, the
                best genome it ever inserted, how many genomes it inserted, and
                the number the next genome will take.

        Returns:
            None. Restores the strategy in place.
        """
        pass

    @abstractmethod
    def is_initializing(self) -> bool:
        """
        Used to determine if the strategy is still initializing so EXAQC
        can continue to generate genomes from the seed genome.

        Returns:
            True if the population strategy is still initializing (i.e., its
            population or populations are not all full).
        """
        pass

    def get_best_genome(self) -> CircuitGenome | None:
        """
        Returns:
            The best genome in the strategy. Will return none if no genomes
            have been inserted yet (i.e., the very beginning of the search).
        """
        pass

    def run_info(self) -> dict[str, Any]:
        """Describes the strategy's fixed configuration, for the run's archive.

        Recorded in the archive's ``run_info`` when the search starts, so tools
        reading a run can see how its population was arranged.

        Returns:
            Extra ``run_info`` values keyed by name; none by default.
        """

        return {}

    @abstractmethod
    def get_population(self) -> list[CircuitGenome]:
        """Returns every genome the strategy currently holds, best first.

        Used to record the search's progress after each insertion.

        Returns:
            A new list of the held genomes, sorted by the strategy's compare
            function (best first). Modifying it does not affect the strategy.
        """
        pass

    @abstractmethod
    def get_parent(self, **kwargs: Any) -> tuple[CircuitGenome, dict[str, Any]]:
        """
        Used to get a single to be used in mutation or
        other operations to generate children.

        Args:
            **kwargs: is used to pass additional options to the method to get
                a parent, e.g., specifying if it is for inter or intra-island
                crossover, or to come from a particular island or species.

        Returns:
            A single CircuitGenome from the population or None if the population
            is empty or it is not possible to get a parent. The second return
            value is a dictionary of metadata (which can be empty) for the child
            to be generated from these parents.
        """
        pass

    @abstractmethod
    def get_parents(
        self, n_parents: int = 2, **kwargs: Any
    ) -> tuple[list[CircuitGenome], dict[str, Any]]:
        """
        Used to get two or more parents to be used in crossover or
        other operations to generate children.

        Args:
            n_parents: specifies how many parents to return by the method.
            **kwargs: is used to pass additional options to the method to get
                a parent, e.g., specifying if it is for inter or intra-island
                crossover, or to come from a particular island or species.

        Returns:
            A list of unique (non-duplicate) CircuitGenomes. If the size of the population
            is less than n_parents, it will return None. The second return
            value is a dictionary of metadata (which can be empty) for the child
            to be generated from these parents.
        """
        pass

    @abstractmethod
    def insert_genome(self, genome: CircuitGenome, **kwargs: Any) -> bool:
        """
        Inserts a genome back into the population.

        Args:
            genome: is the genome to insert into the population.
            **kwargs: is used to pass additional options to the method for
                inserting the genome, such as an island or species it came from.

        Returns:
            True if the genome should be recorded as evaluated -- whether it was
            kept or discarded straight away from a full population -- and False
            if it was rejected without being recorded (a duplicate of a better
            genome already held).
        """
        pass
