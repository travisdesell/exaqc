"""Restarting a stopped, canceled or crashed EXAQC search from its archive.

A run's archive records everything needed to continue it: the arguments the
search was started with, every genome it evaluated, which of them the population
held after each insertion, and the highest gate innovation number handed out.
This module reads that back -- a population strategy holding the same genomes,
the counters the search stopped at, and an innovation number generator that will
not hand out a number twice -- so a run can carry on where it left off.

Two things are deliberately not restored, because nothing records them: the
random number generators' state, and any genome that was still being evaluated
when the run stopped (its number is simply never used again). A restarted run
therefore *continues* the search rather than reproducing the run that would have
happened had it never stopped.

Archives written before runs recorded their arguments and innovation numbers
cannot be restarted; they are still listed, browsed and charted as before.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NoReturn

from loguru import logger
from mpi4py import MPI

from src.circuits.circuit import CircuitGenome
from src.evolution.innovation import innovation_number_generator
from src.evolution.population_strategy import PopulationStrategy
from src.utils.genome_archive import (
    ARCHIVE_FORMAT_VERSION,
    GenomeArchive,
    resolve_archive_path,
)

if TYPE_CHECKING:
    from src.evolution.exaqc import EXAQC

#: Arguments a restart may be given values for that differ from the run it
#: continues: how many genomes the run should end up evaluating, where its
#: outputs go, and how this process runs. Every other argument must match what
#: the archive recorded, so a restart continues the same search rather than
#: quietly becoming a different one.
OVERRIDABLE_ARGUMENTS = frozenset(
    {
        "number_genomes",
        "out_dir",
        "shared_file_system",
        "device",
        "logging_level",
        "timing_report_every",
        "restart",
        "overwrite_archive",
        "force_restart",
    }
)


@dataclass
class RestartState:
    """What a stopped run left in its archive, ready to restore into a search.

    Attributes:
        archive_path: The ``genomes.sqlar`` the state was read from.
        arguments: The arguments the original run was started with.
        run_info: Everything the archive records about the run.
        population: The genomes the population held when the run stopped. Each
            carries the metadata the search wrote, including the island it was
            inserted into.
        best_genome: The best genome the run ever inserted by the population's
            own ranking, which need not still be in the population.
        target_metric_best: The genome with the highest ``target_metric``, so a
            restarted run only rewrites that best-genome file on a genuine
            improvement.
        next_genome_number: The number the next generated genome should take.
        inserted_genomes: How many genomes the run had inserted.
        max_innovation_number: The highest gate innovation number handed out, so
            a restart never reuses one for a different gate.
        cleared_islands: The islands an extinction event emptied at least once,
            so a restart can tell an island refilling after extinction from one
            that has never filled.
        max_species_id: The highest species id stored on any genome in the
            archive, including species that no longer have a member. ``None``
            when the archive has no species column or no assigned species.
    """

    archive_path: str
    arguments: dict[str, Any]
    run_info: dict[str, Any]
    population: list[CircuitGenome] = field(default_factory=list)
    best_genome: CircuitGenome | None = None
    target_metric_best: CircuitGenome | None = None
    next_genome_number: int = 1
    inserted_genomes: int = 0
    max_innovation_number: int = 0
    cleared_islands: set[int] = field(default_factory=set)
    max_species_id: int | None = None

    @property
    def island_neighbors(self) -> list[list[int]] | None:
        """The islands each island drew parents from, as the run recorded them.

        A ``random`` topology is drawn randomly when the islands are built, so a
        restart must re-apply what the run actually used rather than drawing a
        new graph.

        Returns:
            Each island's neighbor ids, by island id, or ``None`` when the run
            recorded no island topology (it used a single population).
        """

        topology = self.run_info.get("island_topology") or {}
        neighbors = topology.get("neighbors")
        return list(neighbors) if neighbors else None


def archive_exists(out_dir: str) -> bool:
    """Reports whether a run directory already holds an archive.

    Args:
        out_dir: A run's output directory, or a ``genomes.sqlar`` file.

    Returns:
        True if an archive is there to be restarted or overwritten.
    """

    try:
        resolve_archive_path(out_dir)
    except FileNotFoundError:
        return False
    return True


def load(out_dir: str) -> RestartState:
    """Reads a stopped run's archive into the state needed to continue it.

    Args:
        out_dir: The run's output directory, or its ``genomes.sqlar``.

    Returns:
        The run's :class:`RestartState`.

    Raises:
        FileNotFoundError: If there is no archive at ``out_dir``.
        ValueError: If the archive holds no genomes, or was written before runs
            recorded what a restart needs.
    """

    archive_path = resolve_archive_path(out_dir)

    with GenomeArchive.open_readonly(archive_path) as reader:
        run_info = reader.run_info()
        version = run_info.get("format_version")

        if "arguments" not in run_info:
            raise ValueError(
                f"{archive_path} was written before runs recorded the arguments they "
                f"were started with (archive format {version}, restarting needs "
                f"{ARCHIVE_FORMAT_VERSION}), so it cannot be restarted. Start a new run "
                "instead, or point --out_dir at a directory of its own."
            )

        if not reader.has_timing_columns():
            raise ValueError(
                f"{archive_path} was written before archives recorded per-genome "
                f"timing (archive format {version}, restarting needs "
                f"{ARCHIVE_FORMAT_VERSION}), so this version cannot add genomes to "
                "it. Start a new run instead, or point --out_dir at a directory of "
                "its own."
            )

        stored, max_genome, max_insertion, max_innovation = reader.connection.execute(
            "SELECT COUNT(*), MAX(genome_number), MAX(insertion), "
            "MAX(max_innovation_number) FROM genomes"
        ).fetchone()

        if not stored:
            raise ValueError(
                f"{archive_path} holds no evaluated genomes, so there is nothing to "
                "restart from."
            )

        if max_innovation is None:
            raise ValueError(
                f"{archive_path} records no gate innovation numbers (archive format "
                f"{version}, restarting needs {ARCHIVE_FORMAT_VERSION}), so a restart "
                "could reuse one for a different gate. Start a new run instead."
            )

        population = [
            CircuitGenome.from_dict(reader.get_genome_dict(number))
            for number in reader.population_at()
        ]
        best_genome = _best_by(reader, "loss", "ASC")
        target_metric_best = _best_by(reader, "target_metric", "DESC")
        cleared_islands = _cleared_islands(reader)
        max_species_id = _max_species_id(reader)

    logger.info(
        "restarting {} from {} inserted genomes ({} in the population)",
        archive_path,
        max_insertion,
        len(population),
    )

    return RestartState(
        archive_path=archive_path,
        arguments=dict(run_info["arguments"]),
        run_info=run_info,
        population=population,
        best_genome=best_genome,
        target_metric_best=target_metric_best,
        next_genome_number=int(max_genome) + 1,
        inserted_genomes=int(max_insertion or 0),
        max_innovation_number=int(max_innovation),
        cleared_islands=cleared_islands,
        max_species_id=max_species_id,
    )


def _max_species_id(reader: GenomeArchive) -> int | None:
    """Returns the highest species id stored in the archive.

    Extinct species stay on the genomes that once belonged to them, so the
    next id has to come from every assigned species, not only the ones still
    in the population.

    Args:
        reader: The archive to read, opened for reading.

    Returns:
        The maximum ``species`` value, or ``None`` when the archive has no
        species column or no genome was assigned to a species.
    """

    if "species" not in reader.genome_columns:
        return None
    row = reader.connection.execute("SELECT MAX(species) FROM genomes").fetchone()
    if row is None or row[0] is None:
        return None
    return int(row[0])


def _cleared_islands(reader: GenomeArchive) -> set[int]:
    """Finds the islands an extinction event emptied, from how the population changed.

    An island only loses genomes when an extinction event clears it: an
    insertion that pushes a genome out of an island also puts one into it. So an
    island holding fewer genomes after a recorded step than before it was
    cleared during that step.

    Args:
        reader: The archive to read, opened for reading.

    Returns:
        The ids of the islands cleared at least once; empty for a run that was
        not an island search or never had an extinction event.
    """

    island_of: dict[int, int] = dict(
        reader.connection.execute(
            "SELECT genome_number, island FROM genomes WHERE island IS NOT NULL"
        )
    )

    cleared: set[int] = set()
    for added, removed in reader.connection.execute(
        "SELECT added, removed FROM population_events ORDER BY step"
    ):
        change: Counter[int] = Counter()
        for number in json.loads(removed or "[]"):
            if number in island_of:
                change[island_of[number]] -= 1
        for number in json.loads(added or "[]"):
            if number in island_of:
                change[island_of[number]] += 1
        cleared.update(island for island, delta in change.items() if delta < 0)
    return cleared


def _best_by(
    reader: GenomeArchive, column: str, direction: str
) -> CircuitGenome | None:
    """Loads the genome holding the best value of a generated fitness column.

    Args:
        reader: The archive to read, opened for reading.
        column: ``"loss"`` or ``"target_metric"``.
        direction: ``"ASC"`` when lower is better, ``"DESC"`` when higher is.

    Returns:
        The best genome, or None when no genome recorded that key.
    """

    row = reader.connection.execute(
        f"SELECT genome_number FROM genomes WHERE {column} IS NOT NULL "
        f"ORDER BY {column} {direction} LIMIT 1"
    ).fetchone()
    return (
        None if row is None else CircuitGenome.from_dict(reader.get_genome_dict(row[0]))
    )


def obsolete_speciation_distance(state: RestartState) -> str | None:
    """Returns why a speciation archive cannot be continued, if it cannot.

    Archives that recorded ``neat_c1``, ``neat_c2``, or ``neat_c3`` used the
    excess/disjoint distance. Archives that recorded ``c_s``, ``c_q``, or
    ``c_c`` used the Jaccard compatibility distance. Continuing either would
    assign later genomes with the Euclidean distance.

    Args:
        state: The stopped run's state.

    Returns:
        An error message when the archive uses the retired distance, otherwise
        ``None``.
    """

    if state.arguments.get("population_strategy") != "steady_state_speciation":
        return None
    neat = [
        name for name in ("neat_c1", "neat_c2", "neat_c3") if name in state.arguments
    ]
    if neat:
        listed = ", ".join(neat)
        return (
            "this run recorded the excess/disjoint speciation distance "
            f"({listed}). That distance has been replaced, so the run cannot "
            "be continued. Start a new run instead."
        )
    previous = [
        name for name in ("c_s", "c_q", "c_c") if name in state.arguments
    ]
    if not previous:
        return None
    listed = ", ".join(previous)
    return (
        "this run recorded the Jaccard compatibility distance "
        f"({listed}). That distance has been replaced by the Euclidean distance "
        "(circuit_distance, w_encoder, w_circuit, w_decoder), so the run cannot "
        "be continued. Start a new run instead."
    )


def restart_arguments(
    state: RestartState, args: argparse.Namespace
) -> argparse.Namespace:
    """Builds the arguments a restarted run uses: the original run's, plus overrides.

    The archive is authoritative, so the search continues exactly as configured;
    only :data:`OVERRIDABLE_ARGUMENTS` are taken from this invocation, and any
    argument new since the run started keeps the value given here. An archive
    with no ``initializer`` is continued as ``empty``, and one with no
    ``startup_mutation_strategy`` keeps using ``mutation_strategy`` during
    initialization.

    Args:
        state: The stopped run's state.
        args: The arguments this invocation was given.

    Returns:
        A namespace holding the run's arguments with the allowed overrides
        applied.
    """

    values = dict(state.arguments)
    # Archives written before --max_species_size follow global capacity. A
    # later default (or an explicit cap on this command) must not shrink them.
    if (
        values.get("population_strategy") == "steady_state_speciation"
        and "max_species_size" not in values
    ):
        values["max_species_size"] = values["max_population_size"]
    if (
        values.get("population_strategy") == "steady_state_speciation"
        and "population_cutoff" not in values
    ):
        values["population_cutoff"] = values["max_population_size"]
    # Archives written before the startup flags existed mutated one empty seed
    # with --mutation_strategy. A later default, or a flag on this command,
    # must not change that run's initialization.
    if "initializer" not in values:
        values["initializer"] = "empty"
    if "startup_mutation_strategy" not in values:
        values["startup_mutation_strategy"] = None
    given = vars(args)
    for name, value in given.items():
        if name in OVERRIDABLE_ARGUMENTS or name not in values:
            values[name] = value
    return argparse.Namespace(**values)


def differing_arguments(
    state: RestartState, args: argparse.Namespace
) -> dict[str, tuple[Any, Any]]:
    """Lists the arguments this invocation would change about the stopped run.

    :data:`OVERRIDABLE_ARGUMENTS` are left out, as are arguments that did not
    exist when the run started.

    Args:
        state: The stopped run's state.
        args: The arguments this invocation was given.

    Returns:
        ``(recorded value, given value)`` for each differing argument, keyed by
        argument name.
    """

    given = vars(args)
    differences = {
        name: (recorded, given[name])
        for name, recorded in state.arguments.items()
        if name not in OVERRIDABLE_ARGUMENTS
        and name in given
        and given[name] != recorded
    }
    return differences


def restored_strategy(
    state: RestartState,
    args: argparse.Namespace,
    compare: Callable[[CircuitGenome, CircuitGenome], int],
) -> PopulationStrategy:
    """Rebuilds the run's population strategy, holding what it held when it stopped.

    Args:
        state: The stopped run's state.
        args: The arguments the restarted run uses (see
            :func:`restart_arguments`).
        compare: Genome comparison used to order the population.

    Returns:
        The strategy, restored.
    """

    population = PopulationStrategy.from_args(args, compare)
    population.restore(state)
    return population


class _Refused(Exception):
    """Carries the reason rank 0 refused to start a run, so it can be shared first.

    Raised in place of calling the entry point's ``fail`` while rank 0 decides
    for an MPI job, so the refusal reaches every rank before any of them exits.
    """


def _refuse(message: str) -> NoReturn:
    """Refuses a run on rank 0 of an MPI job by raising instead of exiting.

    Args:
        message: The explanation of why the run cannot start.

    Raises:
        _Refused: Always, carrying ``message``.
    """

    raise _Refused(message)


def prepare(
    args: argparse.Namespace, fail: Callable[[str], Any]
) -> tuple[argparse.Namespace, RestartState | None, int]:
    """Decides whether this run continues the one in ``--out_dir``, and how far.

    Called by every entry point straight after parsing, on every rank, so a
    restarted run rebuilds its objective from the same configuration as its
    search. Nothing is written here: an overwritten run is discarded by
    :meth:`~src.utils.genome_archive.GenomeArchive.create`, which only the
    serial run and the MPI master reach.

    In an MPI job only rank 0 reads ``--out_dir`` and decides, then broadcasts
    the decision. Were every rank to look for itself, a worker could find the
    archive a new run's master has just created but not yet filled in, refuse
    to start (or fail reading it), and exit while the other ranks wait on it
    forever. Broadcasting also means that when the run is refused, every rank
    calls ``fail`` with the same explanation and they exit together.

    Args:
        args: The arguments this invocation was given.
        fail: Called with an explanation when the run cannot start, and expected
            not to return (``parser.error``). A speciation archive that recorded
            the retired excess/disjoint coefficients is one such case.

    Returns:
        The arguments to run with (the continued run's, for a restart), the
        state being continued (``None`` for a new run, and always ``None`` on
        MPI ranks other than 0, which never build the search that uses it), and
        how many genomes to evaluate now -- for a restart, however many of
        ``--number_genomes`` the run has left to evaluate.

    Raises:
        Exception: Whatever rank 0 raised while deciding, other than a refusal,
            re-raised on rank 0 once the other ranks have been told to fail.
    """

    comm = MPI.COMM_WORLD
    if comm.Get_size() == 1:
        return _prepare_this_rank(args, fail)

    outcome: tuple[str, Any] = ("", None)
    result: tuple[argparse.Namespace, RestartState | None, int] | None = None
    if comm.Get_rank() == 0:
        try:
            result = _prepare_this_rank(args, _refuse)
        except _Refused as refusal:
            outcome = ("refused", str(refusal))
        except Exception as error:
            # Tell the other ranks before this one exits, or they would wait on
            # the broadcast forever.
            comm.bcast(
                ("refused", f"rank 0 could not prepare the run: {error!r}"), root=0
            )
            raise
        else:
            outcome = ("ok", (result[0], result[2]))

    status, payload = comm.bcast(outcome, root=0)
    if status == "refused":
        fail(payload)
    if result is not None:
        return result
    arguments, run_for = payload
    return arguments, None, run_for


def _prepare_this_rank(
    args: argparse.Namespace, fail: Callable[[str], Any]
) -> tuple[argparse.Namespace, RestartState | None, int]:
    """Makes :func:`prepare`'s decision from what this process sees in ``--out_dir``.

    Run by the serial run, and by rank 0 alone in an MPI job.

    Args:
        args: The arguments this invocation was given.
        fail: Called with an explanation when the run cannot start, and expected
            not to return.

    Returns:
        The arguments to run with, the state being continued (``None`` for a
        new run), and how many genomes to evaluate now, as :func:`prepare`
        describes.
    """

    wanted = getattr(args, "restart", "auto")
    overwriting = getattr(args, "overwrite_archive", False)

    # Discarding the run and insisting on continuing one are contradictory; the
    # default 'auto' only asks for a restart when there is a run to continue, so
    # discarding takes precedence over it.
    if overwriting and wanted == "require":
        fail(
            f"--overwrite_archive discards the run in {args.out_dir}, so it cannot be "
            "combined with --restart require."
        )

    if overwriting or not archive_exists(args.out_dir):
        if wanted == "require":
            fail(
                f"--restart require was given, but {args.out_dir} holds no run to continue."
            )
        return args, None, args.number_genomes

    if wanted == "never":
        fail(
            f"{args.out_dir} already holds a run. Pass --restart auto to continue it, "
            "--overwrite_archive to discard it and start a new one, or give another "
            "--out_dir."
        )

    try:
        state = load(args.out_dir)
    except ValueError as error:
        fail(str(error))

    obsolete = obsolete_speciation_distance(state)
    if obsolete is not None:
        fail(obsolete)

    differences = differing_arguments(state, args)
    if differences and not getattr(args, "force_restart", False):
        listed = "; ".join(
            f"{name}: the run has {recorded!r}, this command gives {given!r}"
            for name, (recorded, given) in sorted(differences.items())
        )
        fail(
            f"this command's arguments differ from the run in {args.out_dir} ({listed}). "
            "Restart it with the arguments it was started with, pass --force_restart to "
            "continue it as it was configured, or start a new run elsewhere."
        )

    if differences:
        logger.warning(
            "continuing the run as it was configured, ignoring {} changed argument(s): {}",
            len(differences),
            ", ".join(sorted(differences)),
        )

    arguments = restart_arguments(state, args)
    remaining = max(0, int(arguments.number_genomes) - state.inserted_genomes)

    if remaining:
        logger.info(
            "continuing {}: {} of {} genomes evaluated, {} to go.",
            args.out_dir,
            state.inserted_genomes,
            arguments.number_genomes,
            remaining,
        )
    else:
        logger.warning(
            "{} has already evaluated {} genomes, which is at least the {} asked for; "
            "raise --number_genomes to evaluate more.",
            args.out_dir,
            state.inserted_genomes,
            arguments.number_genomes,
        )

    return arguments, state, remaining


def resume(
    search: EXAQC, state: RestartState, args: argparse.Namespace | None = None
) -> None:
    """Points a freshly built search at where the stopped run left off.

    The search's population is expected to have been restored already (see
    :func:`restored_strategy`); this restores the counters around it and the
    innovation numbering, so the genomes it generates continue the run's
    numbering rather than colliding with it.

    Args:
        search: The search built from the run's arguments.
        state: The stopped run's state.
        args: The arguments the restart was given. When given, and the search
            writes to an archive, the restart is recorded there -- unless the run
            has already evaluated every genome asked for, so that requeueing a
            finished run does not fill its record with restarts that did nothing.

    Returns:
        None. Sets the search's ``genome_number``, ``inserted_genomes`` and
        ``target_metric_best_genome``, advances the shared innovation number
        generator past every number the run handed out, and records the restart.
    """

    innovation_number_generator.current_innovation_number = max(
        innovation_number_generator.current_innovation_number,
        state.max_innovation_number,
        getattr(search, "reserved_innovation_max", 0),
    )
    search.genome_number = max(search.genome_number, state.next_genome_number - 1)
    search.inserted_genomes = state.inserted_genomes
    search.target_metric_best_genome = state.target_metric_best

    wanted = getattr(args, "number_genomes", None) if args is not None else None
    nothing_to_do = wanted is not None and state.inserted_genomes >= int(wanted)

    if args is not None and search.archive is not None and not nothing_to_do:
        record_restart(search.archive, state, args)


def record_restart(
    archive: GenomeArchive, state: RestartState, args: argparse.Namespace
) -> None:
    """Records that a run was restarted, without disturbing what it already recorded.

    A run's ``command_line`` and ``start_time`` describe the run that created the
    archive, so each restart is appended to a ``restarts`` list instead of
    replacing them.

    Args:
        archive: The run's archive, opened for writing.
        state: The state the restart continues from.
        args: The arguments the restart was given.

    Returns:
        None. Appends an entry to the archive's ``restarts`` run info.
    """

    restarts = list(archive.run_info().get("restarts") or [])
    restarts.append(
        {
            "restarted_at": time.time(),
            "command_line": " ".join(sys.argv),
            "from_insertion": state.inserted_genomes,
            "number_genomes": getattr(args, "number_genomes", None),
        }
    )
    archive.set_run_info(restarts=restarts)
