"""Single-file SQLite archive of the genomes an EXAQC search evaluates.

A search can evaluate tens of thousands of genomes, and writing several files
per genome overwhelms the metadata servers of HPC shared file systems. Every
evaluated genome is instead stored in one SQLite database, ``genomes.sqlar``,
inside the run's output directory.

The database uses the standard SQLite Archive (``sqlar``) layout, so the stock
``sqlite3`` shell can list and extract it (``sqlite3 genomes.sqlar -Atv`` /
``-Ax``), and the extracted ``all_genomes/genome_<n>.json`` files are identical
to the files earlier runs wrote. Alongside the archive table it keeps a summary
row and the parent links for every genome, so genomes can be sorted, filtered
and traced through their ancestry without decompressing them.

:class:`GenomeArchive` also owns the rest of a run's output directory: the
command-line arguments that locate and configure it (``--out_dir`` and
``--shared_file_system``), the record of how the population changed after every
insertion, and, for an MPI run, where the master's time went. The archive is the
run's only output: the best genomes are found by querying it (the dashboard does
this) rather than rewritten as files whenever the search improves.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import re
import sqlite3
import subprocess
import sys
import time
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from loguru import logger

if TYPE_CHECKING:
    from src.circuits.circuit import CircuitGenome
    from src.utils.phase_timer import PhaseTimer

#: File name of the archive inside a run's output directory.
ARCHIVE_FILENAME = "genomes.sqlar"

#: Metadata entries holding a genome's per-epoch or per-episode training history.
#: Which ones a genome has depends on its task, so they are matched by shape
#: rather than listed.
_METRIC_SERIES = re.compile(r"_(epoch|episode)_metrics$")

#: Version of the archive layout, recorded in ``run_info``. Version 6 added the
#: per-genome timing columns (:data:`TIMING_COLUMNS`) and the ``master_timing``
#: table. Version 7 replaced ``final_metrics`` with the training-metric
#: projections and added the inherited weights' fitness
#: (:data:`PROJECTION_COLUMNS` and :data:`INITIAL_FITNESS_COLUMNS`).
ARCHIVE_FORMAT_VERSION = 7

#: Per-genome timing summary columns, added in archive format 6: how long the
#: evaluating worker waited for the genome, how long the master took to generate
#: it, and how long it took from being generated to being taken back for
#: insertion (both on the master's clock). Archives written before them lack
#: these columns, which reads treat as "no timing recorded".
TIMING_COLUMNS: tuple[str, ...] = (
    "request_wait_seconds",
    "generation_seconds",
    "turnaround_seconds",
)

#: Training-metric summary columns, added in archive format 7. Each holds one
#: record of every per-epoch or per-episode series a genome recorded, flattened
#: and keyed ``<series>.<metric>``: ``initial_metrics`` the epoch- or episode-0
#: evaluation of the weights it inherited, before any training;
#: ``best_metrics`` the record at its ``best_epoch``/``best_episode`` -- the
#: weights it keeps, which its fitness describes; and ``last_metrics`` the last
#: record trained, which describes weights a genome that stopped improving has
#: discarded. ``initial_fitness`` is the fitness the inherited weights would have
#: had (``metadata["initial_fitness"]``).
PROJECTION_COLUMNS: tuple[str, ...] = (
    "initial_metrics",
    "best_metrics",
    "last_metrics",
    "initial_fitness",
)

#: Generated columns read from ``initial_fitness`` (archive format 7): the
#: inherited weights' ``loss`` and ``target_metric``, and ``target_gain`` -- how
#: much training changed ``target_metric`` (higher is better for every task).
INITIAL_FITNESS_COLUMNS: tuple[str, ...] = (
    "initial_loss",
    "initial_target_metric",
    "target_gain",
)

#: Summary columns an archive written by an older version may lack. Reads treat
#: a missing one as unrecorded (``NULL``) rather than failing, and reopening such
#: an archive to continue its run adds them (see :data:`_ADDED_GENOME_COLUMNS`).
OPTIONAL_COLUMNS: frozenset[str] = frozenset(
    {*TIMING_COLUMNS, *PROJECTION_COLUMNS, *INITIAL_FITNESS_COLUMNS, "species"}
)

#: Columns of the ``master_timing`` table: one row per interval of the MPI
#: master's loop (see :mod:`src.evolution.master_worker`), keyed by the
#: insertion count at its end, with its wall time, how many genomes it inserted,
#: and the ``{"seconds", "count"}`` of each loop phase and insertion part as JSON.
MASTER_TIMING_FIELDS: tuple[str, ...] = (
    "step",
    "recorded_at",
    "wall_seconds",
    "genomes",
    "phases",
    "insert_parts",
)

#: The current-best genome files runs written before archive format 6 kept
#: beside the archive (``best_<kind>.json``, ``.png`` and ``_training.png``).
#: Searches no longer write them -- the best genomes are read from the archive --
#: but discarding such a run with ``--overwrite_archive`` still removes them.
_LEGACY_BEST_KINDS = ("fitness", "target_metric")

#: How long (in seconds) a connection waits on a lock before SQLite reports
#: ``database is locked``.
BUSY_TIMEOUT_SECONDS = 60.0

#: How many times a write is retried after ``database is locked``.
WRITE_RETRIES = 5

#: Delay (in seconds) before the first retry of a locked write; it doubles on
#: every further attempt.
WRITE_RETRY_DELAY_SECONDS = 1.0

#: Fitness keys the ``genomes`` table also holds as indexed generated columns.
#: Reads of these keys name the column, so SQLite can use its index; extracting
#: the same value from the fitness JSON would scan every genome instead.
GENERATED_FITNESS_COLUMNS = ("loss", "target_metric")

#: Summary-table columns a genome listing can be sorted on directly. Any other
#: sort key is looked up in the genome's fitness.
SORTABLE_COLUMNS = frozenset(
    {
        "genome_number",
        "insertion",
        "saved_at",
        "insert_type",
        "crossover_type",
        "island",
        "species",
        "n_gates",
        "n_enabled_gates",
        "n_parameters",
        "n_cnot",
        "n_rot",
        "generated_at_insertion",
        "evaluation_seconds",
        "evaluated_host",
        "evaluated_rank",
        "discard_reason",
        *TIMING_COLUMNS,
        *INITIAL_FITNESS_COLUMNS,
    }
)

#: Summary columns a population statistic can be computed over. Identifiers and
#: text columns are left out: the mean of a genome number or an insert type says
#: nothing about the population.
_NUMERIC_COLUMNS = (
    "n_gates",
    "n_enabled_gates",
    "n_parameters",
    "n_cnot",
    "n_rot",
    "evaluation_seconds",
    *TIMING_COLUMNS,
    *INITIAL_FITNESS_COLUMNS,
)

#: Filters :meth:`GenomeArchive.list_genomes` understands.
FILTER_KEYS = frozenset(
    {
        "insert_type",
        "generated_by",
        "crossover_type",
        "island",
        "species",
        "max_genome_number",
    }
)

#: File mode recorded for archive members (a regular, world-readable file).
_SQLAR_FILE_MODE = 0o100644

#: How many genomes :meth:`GenomeArchive.iter_genome_dicts` reads per query, so a
#: long scan never holds one read transaction open.
_ITERATION_BATCH_SIZE = 200

_SUMMARY_COLUMNS = (
    "genome_number, insertion, saved_at, insert_type, generated_by, "
    "crossover_type, island, species, n_gates, n_enabled_gates, n_parameters, "
    "n_cnot, n_rot, max_innovation_number, generated_at_insertion, "
    "evaluation_seconds, evaluated_host, evaluated_rank, discard_reason, "
    "initial_metrics, best_metrics, last_metrics, fitness, initial_fitness, "
    "request_wait_seconds, generation_seconds, turnaround_seconds"
)

#: Definitions of the ``genomes`` columns added since archive format 5, so an
#: archive written before them can be brought up to date when it is reopened to
#: continue its run (its old rows read them as ``NULL``). Generated columns can
#: only be added as ``VIRTUAL``, which is how :data:`_SCHEMA` declares them too.
_ADDED_GENOME_COLUMNS: tuple[tuple[str, str], ...] = (
    ("request_wait_seconds", "request_wait_seconds REAL"),
    ("generation_seconds", "generation_seconds REAL"),
    ("turnaround_seconds", "turnaround_seconds REAL"),
    ("initial_metrics", "initial_metrics TEXT"),
    ("best_metrics", "best_metrics TEXT"),
    ("last_metrics", "last_metrics TEXT"),
    ("initial_fitness", "initial_fitness TEXT"),
    (
        "initial_loss",
        "initial_loss REAL GENERATED ALWAYS AS "
        "(json_extract(initial_fitness, '$.loss')) VIRTUAL",
    ),
    (
        "initial_target_metric",
        "initial_target_metric REAL GENERATED ALWAYS AS "
        "(json_extract(initial_fitness, '$.target_metric')) VIRTUAL",
    ),
    (
        "target_gain",
        "target_gain REAL GENERATED ALWAYS AS "
        "(json_extract(fitness, '$.target_metric') - "
        "json_extract(initial_fitness, '$.target_metric')) VIRTUAL",
    ),
    # Speciation summary column; added here so main's format-7 migrator
    # brings older archives up to date when they are reopened for writing.
    ("species", "species INTEGER"),
    # Later removal, kept apart from the original insert_type.
    ("removed_reason", "removed_reason TEXT"),
    ("removed_lost_to", "removed_lost_to INTEGER"),
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sqlar(
    name TEXT PRIMARY KEY,
    mode INT,
    mtime INT,
    sz INT,
    data BLOB
);
CREATE TABLE IF NOT EXISTS genomes(
    genome_number INTEGER PRIMARY KEY,
    insertion INTEGER,
    saved_at REAL,
    insert_type TEXT,
    generated_by TEXT,
    crossover_type TEXT,
    island INTEGER,
    species INTEGER,
    n_gates INTEGER,
    n_enabled_gates INTEGER,
    n_parameters INTEGER,
    n_cnot INTEGER,
    n_rot INTEGER,
    max_innovation_number INTEGER,
    generated_at_insertion INTEGER,
    evaluation_seconds REAL,
    evaluated_host TEXT,
    evaluated_rank INTEGER,
    discard_reason TEXT,
    removed_reason TEXT,
    removed_lost_to INTEGER,
    initial_metrics TEXT,
    best_metrics TEXT,
    last_metrics TEXT,
    fitness TEXT,
    initial_fitness TEXT,
    request_wait_seconds REAL,
    generation_seconds REAL,
    turnaround_seconds REAL,
    loss REAL GENERATED ALWAYS AS (json_extract(fitness, '$.loss')) VIRTUAL,
    target_metric REAL GENERATED ALWAYS AS
        (json_extract(fitness, '$.target_metric')) VIRTUAL,
    initial_loss REAL GENERATED ALWAYS AS
        (json_extract(initial_fitness, '$.loss')) VIRTUAL,
    initial_target_metric REAL GENERATED ALWAYS AS
        (json_extract(initial_fitness, '$.target_metric')) VIRTUAL,
    target_gain REAL GENERATED ALWAYS AS
        (json_extract(fitness, '$.target_metric')
         - json_extract(initial_fitness, '$.target_metric')) VIRTUAL
);
CREATE TABLE IF NOT EXISTS population_events(
    step INTEGER PRIMARY KEY,
    recorded_at REAL,
    added TEXT,
    removed TEXT
);
CREATE TABLE IF NOT EXISTS genome_parents(
    child INTEGER NOT NULL,
    parent INTEGER NOT NULL,
    PRIMARY KEY(child, parent)
);
CREATE INDEX IF NOT EXISTS genome_parents_parent ON genome_parents(parent);
CREATE TABLE IF NOT EXISTS run_info(
    key TEXT PRIMARY KEY,
    value TEXT
);
CREATE TABLE IF NOT EXISTS master_timing(
    step INTEGER PRIMARY KEY,
    recorded_at REAL,
    wall_seconds REAL,
    genomes INTEGER,
    phases TEXT,
    insert_parts TEXT
);
"""


def _index_genome_columns(connection: sqlite3.Connection) -> None:
    """Indexes the generated fitness columns and ``saved_at``.

    Ranking a run by ``loss`` or ``target_metric`` is by far the archive's most
    common query, so both are generated from each genome's stored fitness (see
    :data:`GENERATED_FITNESS_COLUMNS`) and indexed rather than extracted from
    JSON on every read. ``saved_at`` is indexed so a run's latest write -- which
    the run list reads for every run on every load -- is a lookup rather than a
    scan of the ``genomes`` table, whose pages lie scattered among the stored
    genomes' blobs in a large archive.

    Args:
        connection: The archive's connection, open for writing.

    Returns:
        None. Creates each column's index if it does not already exist.
    """

    for column in (*GENERATED_FITNESS_COLUMNS, "saved_at"):
        connection.execute(
            f"CREATE INDEX IF NOT EXISTS genomes_{column} ON genomes({column})"
        )


def _add_missing_genome_columns(connection: sqlite3.Connection) -> list[str]:
    """Adds the ``genomes`` columns an archive written by an older version lacks.

    ``CREATE TABLE IF NOT EXISTS`` leaves an existing table as it is, so without
    this a run reopened to continue it (``--restart``) would fail on its first
    insert of the current summary columns. Rows written before keep ``NULL`` in
    the added columns, which reads already treat as unrecorded.

    Args:
        connection: The archive's connection, open for writing.

    Returns:
        The names of the columns added, in order; empty for an up-to-date
        archive.
    """

    present = {row[1] for row in connection.execute("PRAGMA table_xinfo(genomes)")}
    added = []
    for name, definition in _ADDED_GENOME_COLUMNS:
        if name not in present:
            connection.execute(f"ALTER TABLE genomes ADD COLUMN {definition}")
            added.append(name)
    return added


def _provenance() -> dict[str, Any]:
    """Collects what produced a run, so results can be traced back to code.

    Returns:
        The git commit (when the search runs from a checkout), the host, the
        platform and the versions of Python and the quantum frameworks. Anything
        that cannot be determined is left out rather than guessed.
    """

    facts: dict[str, Any] = {
        "host": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
    }

    try:
        facts["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass

    for package in ("qiskit", "pennylane", "torch", "numpy"):
        module = sys.modules.get(package)
        version = getattr(module, "__version__", None)
        if version is not None:
            facts[f"{package}_version"] = str(version)

    return facts


def genome_member_name(genome_number: int) -> str:
    """Returns the archive member name a genome's JSON is stored under.

    Args:
        genome_number: The genome's number.

    Returns:
        The member path, e.g. ``all_genomes/genome_12.json`` -- the same
        relative path earlier runs wrote the file to.
    """

    return f"all_genomes/genome_{genome_number}.json"


def learned_checkpoint_member_name(genome_number: int) -> str:
    """Returns the archive member name of a Baldwinian learned checkpoint.

    Args:
        genome_number: The genome the checkpoint was trained from.

    Returns:
        The member path, e.g. ``learned/genome_12.json``. The heritable genome
        stays at :func:`genome_member_name`.
    """

    return f"learned/genome_{genome_number}.json"


def resolve_archive_path(path: str) -> str:
    """Resolves a run directory or an archive file to the archive's path.

    Args:
        path: Either a run output directory containing ``genomes.sqlar`` or the
            path of an archive file itself.

    Returns:
        The path of the archive file.

    Raises:
        FileNotFoundError: If ``path`` is a directory without an archive, or
            does not exist.
    """

    if os.path.isdir(path):
        candidate = os.path.join(path, ARCHIVE_FILENAME)
        if os.path.isfile(candidate):
            return candidate
        raise FileNotFoundError(
            f"{path!r} does not contain a {ARCHIVE_FILENAME} archive."
        )

    if os.path.isfile(path):
        return path

    raise FileNotFoundError(f"No genome archive found at {path!r}.")


def load_genome_dict(
    genome_path: str | None = None,
    archive: str | None = None,
    genome_number: int | None = None,
    learned_checkpoint: bool = False,
) -> dict[str, Any]:
    """Loads a serialized genome from a JSON file or from a run's archive.

    Exactly one source must be given: a ``genome_path`` to a JSON file, or an
    ``archive`` (a ``genomes.sqlar`` file or its run directory) together with
    the ``genome_number`` to read from it. ``learned_checkpoint`` loads the
    trained phenotype a Baldwinian run stored beside the heritable genome, and
    only from an archive.

    Args:
        genome_path: Path to a genome JSON file.
        archive: Path to a genome archive or the run directory holding one.
        genome_number: The genome to read from ``archive``.
        learned_checkpoint: When True, read ``learned/genome_<n>.json`` instead
            of the heritable genome.

    Returns:
        The serialized genome dict, as written by ``CircuitGenome.to_dict``.

    Raises:
        ValueError: If both or neither source is given, if ``genome_number`` is
            missing for an archive (or given with a JSON file), if a learned
            checkpoint is requested from a JSON file or the archive has none,
            or if the archive holds no such genome.
        FileNotFoundError: If the file or archive does not exist.
        json.JSONDecodeError: If a JSON file is not valid JSON.
    """

    if (genome_path is None) == (archive is None):
        raise ValueError(
            "Give either a genome JSON file or a genome archive, but not both."
        )

    if genome_path is not None:
        if learned_checkpoint:
            raise ValueError(
                "A learned checkpoint is stored in the run archive. "
                "Pass --archive and --genome_number with --learned_checkpoint."
            )
        if genome_number is not None:
            raise ValueError(
                "A genome number is only used when loading from a genome archive."
            )
        with open(genome_path, "r", encoding="utf-8") as genome_file:
            return json.load(genome_file)

    if genome_number is None:
        raise ValueError(
            "A genome number is required to load a genome from a genome archive."
        )

    with GenomeArchive.open_readonly(archive) as reader:
        try:
            if learned_checkpoint:
                return reader.get_learned_checkpoint(genome_number)
            return reader.get_genome_dict(genome_number)
        except KeyError as error:
            raise ValueError(str(error.args[0])) from error


def add_genome_source_arguments(
    parser: argparse.ArgumentParser, json_help: str
) -> None:
    """Adds the arguments that choose which saved genome a tool loads.

    The single-genome entry points (``refine_genome``, ``evaluate`` and
    ``visualize_rl``) load a genome either from a JSON file (``--genome_json``)
    or out of a run's archive (``--archive`` together with ``--genome_number``),
    and all offer the same arguments for it. Exactly one of ``--genome_json``
    and ``--archive`` is required; :func:`check_genome_source_arguments` checks
    ``--genome_number`` once the arguments are parsed.

    Args:
        parser: The parser to add the arguments to.
        json_help: Help text for ``--genome_json``, describing the genome files
            the tool expects.

    Returns:
        None. Mutates ``parser`` by adding ``--genome_json`` and ``--archive``
        (as a required, mutually exclusive pair), ``--genome_number`` and
        ``--learned_checkpoint``.
    """

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--genome_json", type=str, default=None, help=json_help)
    source.add_argument(
        "--archive",
        type=str,
        default=None,
        help=(
            f"A run's {ARCHIVE_FILENAME} archive, or the run directory holding it, to load "
            "the genome from; requires --genome_number."
        ),
    )
    parser.add_argument(
        "--genome_number",
        type=int,
        default=None,
        help="Number of the genome to load from --archive.",
    )
    parser.add_argument(
        "--learned_checkpoint",
        action="store_true",
        help=(
            "Load the trained weights a Baldwinian run stored beside the genome "
            "(learned/genome_<n>.json) instead of the birth weights kept for "
            "reproduction. Requires --archive. Lamarckian genomes have no separate "
            "checkpoint; the archived genome is already the trained one."
        ),
    )


def check_genome_source_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    """Checks that ``--genome_number`` is given with ``--archive``, and only with it.

    Args:
        parser: The parser the arguments came from, used to report the error.
        args: The parsed arguments (see :func:`add_genome_source_arguments`).

    Returns:
        None.

    Raises:
        SystemExit: Via ``parser.error``, if ``--archive`` is given without
            ``--genome_number``, or ``--genome_number`` without ``--archive``.
    """

    if args.archive is not None and args.genome_number is None:
        parser.error("--genome_number is required with --archive.")
    if args.archive is None and args.genome_number is not None:
        parser.error("--genome_number can only be used with --archive.")
    if getattr(args, "learned_checkpoint", False) and args.archive is None:
        parser.error("--learned_checkpoint requires --archive and --genome_number.")


def iter_run_genome_dicts(run_dir: str) -> Iterator[tuple[str, dict[str, Any]]]:
    """Iterates over every genome a run saved, from its archive or legacy files.

    Runs written before the archive existed kept one JSON file per genome in an
    ``all_genomes/`` subdirectory; those are read when the run directory has no
    ``genomes.sqlar``, so existing results can still be analyzed.

    Args:
        run_dir: A run output directory.

    Yields:
        ``(source, genome)`` pairs: a label naming where the genome was read
        from (for logging) and the serialized genome dict. Includes the
        unevaluated seed stub when the run archived one for genealogy.
    """

    archive_path = os.path.join(run_dir, ARCHIVE_FILENAME)
    if os.path.isfile(archive_path):
        with GenomeArchive.open_readonly(archive_path) as reader:
            for genome_number, genome in reader.iter_genome_dicts():
                yield f"{archive_path}:{genome_member_name(genome_number)}", genome
        return

    for genome_json in Path(run_dir, "all_genomes").glob("*.json"):
        with open(genome_json, "r", encoding="utf-8") as genome_file:
            yield str(genome_json), json.load(genome_file)


def is_unevaluated_seed(genome: dict[str, Any]) -> bool:
    """Reports whether ``genome`` is the unevaluated seed stub kept for ancestry.

    The search archives the initial empty circuit so parent links resolve. It
    has ``insert_type`` ``seed`` and no fitness. Analysis that reads fitness
    should skip it; genealogy and parent lookups should keep using it.

    Args:
        genome: A serialized genome dict from an archive or legacy JSON file.

    Returns:
        True when the genome is marked as the unevaluated seed.
    """

    metadata = genome.get("metadata")
    if not isinstance(metadata, dict):
        return False
    return metadata.get("insert_type") == "seed"


def _json_crowding(value: Any) -> Any:
    """Returns a crowding distance that strict JSON can store.

    Args:
        value: A crowding distance, often ``math.inf`` for a front boundary.

    Returns:
        ``None`` when ``value`` is a non-finite float, otherwise ``value``.
    """

    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json_safe_crowding(serialized: dict[str, Any]) -> None:
    """Replaces infinite crowding in a serialized genome with ``None``.

    ``to_dict`` shares the live metadata dict, so this copies that dict
    before writing. The genome kept in memory still holds ``math.inf``.

    Args:
        serialized: A genome dict about to be written as JSON.

    Returns:
        None. Replaces ``serialized["metadata"]`` when its crowding distance
        is a non-finite float.
    """

    metadata = serialized.get("metadata")
    if not isinstance(metadata, dict):
        return
    crowding = _json_crowding(metadata.get("crowding_distance"))
    if crowding is metadata.get("crowding_distance"):
        return
    metadata = dict(metadata)
    metadata["crowding_distance"] = crowding
    serialized["metadata"] = metadata


def _finite_or_none(value: Any) -> Any:
    """Replaces non-finite floats (NaN and infinities), recursively, with None.

    SQLite's JSON functions reject the ``NaN``/``Infinity`` tokens Python's
    ``json`` module writes, so summary values are stored without them.

    Args:
        value: A JSON-serializable value.

    Returns:
        The value with every non-finite float replaced by ``None``.
    """

    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_or_none(item) for item in value]
    return value


def _seconds(value: Any) -> float | None:
    """Reads a recorded duration, if it is a finite number.

    Args:
        value: A value from a genome's ``timing`` metadata.

    Returns:
        The value as a float, or ``None`` when it is missing or not finite.
    """

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _turnaround_seconds(timing: dict[str, Any]) -> float | None:
    """Computes how long a genome took from being generated to being inserted.

    Both timestamps are taken on the search's own (master) clock, so their
    difference is reliable even when the genome was evaluated on another host.

    Args:
        timing: The genome's ``timing`` metadata.

    Returns:
        ``inserted_at - generated_at`` in seconds, or ``None`` when either is
        missing.
    """

    generated = _seconds(timing.get("generated_at"))
    inserted = _seconds(timing.get("inserted_at"))
    if generated is None or inserted is None:
        return None
    return inserted - generated


def _flatten_numbers(record: dict[str, Any], prefix: str = "") -> dict[str, float]:
    """Flattens one metrics record to dotted paths holding numbers.

    Args:
        record: One recorded epoch or episode.
        prefix: The path prefix nested values are reported under.

    Returns:
        Every numeric leaf, keyed by its dotted path; booleans are not numbers
        here, and non-numeric leaves are dropped.
    """

    flattened: dict[str, float] = {}
    for name, value in (record or {}).items():
        path = f"{prefix}.{name}" if prefix else name
        if isinstance(value, dict):
            flattened.update(_flatten_numbers(value, path))
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            flattened[path] = value
    return flattened


def _metric_projections(
    metadata: dict[str, Any],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Extracts three records of every metric a genome recorded while training.

    What a genome records depends on its task, so nothing is assumed: every
    metadata entry named ``*_epoch_metrics`` or ``*_episode_metrics`` contributes
    up to three of its records, flattened and prefixed by the series they came
    from. Recording these on the summary row keeps a run's task metrics
    queryable -- and plottable against -- without reopening every genome's JSON.

    The three records differ because a genome keeps neither its first nor its
    last weights in general: trainers evaluate the inherited weights at step 0,
    keep training past the best step until improvement stalls, then restore the
    best step's weights. So:

    * the *initial* record is the series' step-0 record, when it has one (a
      training series has none: nothing was trained before step 1);
    * the *best* record is the one at the genome's ``best_epoch`` or
      ``best_episode`` -- the weights it keeps, which its fitness describes;
    * the *last* record is the series' final one, which for a genome that
      stopped improving describes weights it has discarded.

    Each series' own step counter is left out: ``epoch`` and ``episode`` number
    the records rather than measuring anything, so summarizing them across a
    population would say nothing about the search.

    Args:
        metadata: The genome's serialized metadata.

    Returns:
        The initial, best and last projections, each keyed by
        ``<series>.<metric>``; empty when the genome recorded no such record.
    """

    initial: dict[str, float] = {}
    best: dict[str, float] = {}
    last: dict[str, float] = {}

    def flatten_record(
        series: str, record: dict[str, Any], step_key: str
    ) -> dict[str, float]:
        """Flattens one record's metrics, prefixed by its series, minus its step."""
        return {
            f"{series}.{metric}": value
            for metric, value in _flatten_numbers(record).items()
            if metric != step_key
        }

    for name, records in (metadata or {}).items():
        match = _METRIC_SERIES.search(name)
        if not match or not isinstance(records, list) or not records:
            continue
        step_key = match.group(1)

        first = records[0]
        if isinstance(first, dict) and first.get(step_key) == 0:
            initial.update(flatten_record(name, first, step_key))

        best_step = (metadata or {}).get(f"best_{step_key}")
        if best_step is not None:
            for record in records:
                if isinstance(record, dict) and record.get(step_key) == best_step:
                    best.update(flatten_record(name, record, step_key))
                    break

        if isinstance(records[-1], dict):
            last.update(flatten_record(name, records[-1], step_key))

    return initial, best, last


def _encode_member(data: bytes) -> bytes:
    """Compresses member bytes the way the SQLite Archive format expects.

    Args:
        data: The uncompressed member contents.

    Returns:
        The zlib-compressed bytes when that is smaller, otherwise ``data``
        unchanged (a member whose stored size equals its original size is
        uncompressed).
    """

    compressed = zlib.compress(data)
    return compressed if len(compressed) < len(data) else data


def _decode_member(size: int, data: bytes) -> bytes:
    """Restores member bytes read from the archive.

    Args:
        size: The member's original (uncompressed) size.
        data: The stored bytes.

    Returns:
        The uncompressed member contents.
    """

    return data if len(data) == size else zlib.decompress(data)


def _chunks(values: list[int], size: int = 500) -> Iterator[list[int]]:
    """Splits a list into consecutive chunks, to keep SQL ``IN`` lists short.

    Args:
        values: The values to split.
        size: The most values per chunk.

    Yields:
        Consecutive slices of ``values``.
    """

    for start in range(0, len(values), size):
        yield values[start : start + size]


def _remove_if_exists(path: str) -> None:
    """Deletes a file if it exists.

    Args:
        path: The file to delete.

    Returns:
        None. Removes ``path`` when present.
    """

    if os.path.exists(path):
        os.remove(path)


def _connect(path: str) -> sqlite3.Connection:
    """Opens a SQLite connection in autocommit mode with a long busy timeout.

    Args:
        path: Database file path.

    Returns:
        The open connection. Transactions are managed explicitly.
    """

    return sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS, isolation_level=None)


def _sort_expression(sort_key: str) -> tuple[str, list[Any]]:
    """Builds the SQL expression a genome listing is ordered by.

    Args:
        sort_key: A summary column (see :data:`SORTABLE_COLUMNS`), a key of the
            genomes' fitness dicts, or a recorded training metric.

    Returns:
        The SQL expression and the parameters it binds. A fitness key held in
        one of the :data:`GENERATED_FITNESS_COLUMNS` is read from that column,
        so its index can be used.

    Raises:
        ValueError: If ``sort_key`` is none of those.
    """

    if sort_key in SORTABLE_COLUMNS or sort_key in GENERATED_FITNESS_COLUMNS:
        return sort_key, []
    if "." in sort_key:
        # Training metrics are always keyed ``<series>.<metric>``, so a dotted
        # key can only be one of those, read at the genome's best epoch or
        # episode (the weights its fitness describes). The path is quoted rather
        # than spliced in bare, because the key's own dots would otherwise read
        # as steps into the JSON.
        return "json_extract(best_metrics, ?)", [f'$."{sort_key}"']
    if re.fullmatch(r"[A-Za-z0-9_]+", sort_key):
        return "json_extract(fitness, ?)", [f"$.{sort_key}"]
    raise ValueError(f"Cannot sort genomes by {sort_key!r}.")


def _filter_clause(filters: dict[str, Any] | None) -> tuple[str, list[Any]]:
    """Builds the WHERE clause for genome listing filters.

    Args:
        filters: Filter values keyed by :data:`FILTER_KEYS`; ``None`` values are
            ignored. ``generated_by`` matches genomes whose list of generating
            operators contains the value, and ``max_genome_number`` matches
            genomes numbered at most the value (so a listing paged while a run
            is still adding genomes keeps to the genomes of its first page).

    Returns:
        The WHERE clause (empty when nothing is filtered) and its parameters.

    Raises:
        ValueError: If a filter key is not supported.
    """

    conditions: list[str] = []
    parameters: list[Any] = []

    for key, value in (filters or {}).items():
        if value is None:
            continue
        if key not in FILTER_KEYS:
            raise ValueError(f"Cannot filter genomes by {key!r}.")
        if key == "generated_by":
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(genomes.generated_by) WHERE json_each.value = ?)"
            )
        elif key == "max_genome_number":
            conditions.append("genome_number <= ?")
        else:
            conditions.append(f"{key} = ?")
        parameters.append(value)

    if not conditions:
        return "", []
    return "WHERE " + " AND ".join(conditions), parameters


def _discard_run(out_dir: str, archive_path: str) -> None:
    """Removes a previous run's archive, to start over.

    Only what a search wrote is removed: the archive (with any journal beside
    it) and, for a run from before archive format 6, the current-best genome
    files it kept beside it. The run's log is left to be appended
    to, and annotations someone recorded are left alone -- they are not the
    search's to delete -- but they name genomes the new run will not have, so
    finding them is worth reporting.

    Args:
        out_dir: The run's output directory.
        archive_path: The archive inside it.

    Returns:
        None. Removes the files from ``out_dir``.
    """

    # Imported here so that reading an archive does not pull in the annotations
    # sidecar's module.
    from src.utils.annotations import ANNOTATIONS_FILENAME

    for suffix in ("", "-wal", "-shm", "-journal"):
        _remove_if_exists(f"{archive_path}{suffix}")

    for kind in _LEGACY_BEST_KINDS:
        prefix = os.path.join(out_dir, f"best_{kind}")
        for name in (f"{prefix}.json", f"{prefix}.png", f"{prefix}_training.png"):
            _remove_if_exists(name)

    annotations = os.path.join(out_dir, ANNOTATIONS_FILENAME)
    if os.path.exists(annotations):
        logger.warning(
            "{} still holds notes and tags recorded about the run just discarded; they name "
            "genomes the new run will not have.",
            annotations,
        )

    logger.info("discarded the run in {}; starting a new one.", out_dir)


def _summary_from_row(row: tuple[Any, ...]) -> dict[str, Any]:
    """Converts a ``genomes`` table row into a summary dict.

    Args:
        row: The row's values, in :data:`_SUMMARY_COLUMNS` order.

    Returns:
        The summary, with the JSON columns decoded.
    """

    (
        genome_number,
        insertion,
        saved_at,
        insert_type,
        generated_by,
        crossover_type,
        island,
        species,
        n_gates,
        n_enabled_gates,
        n_parameters,
        n_cnot,
        n_rot,
        max_innovation_number,
        generated_at_insertion,
        evaluation_seconds,
        evaluated_host,
        evaluated_rank,
        discard_reason,
        initial_metrics,
        best_metrics,
        last_metrics,
        fitness,
        initial_fitness,
        request_wait_seconds,
        generation_seconds,
        turnaround_seconds,
    ) = row

    return {
        "genome_number": genome_number,
        "insertion": insertion,
        "saved_at": saved_at,
        "insert_type": insert_type,
        "generated_by": json.loads(generated_by) if generated_by else [],
        "crossover_type": crossover_type,
        "island": island,
        "species": species,
        "n_gates": n_gates,
        "n_enabled_gates": n_enabled_gates,
        "n_parameters": n_parameters,
        "n_cnot": n_cnot,
        "n_rot": n_rot,
        "max_innovation_number": max_innovation_number,
        "generated_at_insertion": generated_at_insertion,
        "evaluation_seconds": evaluation_seconds,
        "evaluated_host": evaluated_host,
        "evaluated_rank": evaluated_rank,
        "discard_reason": discard_reason,
        "initial_metrics": json.loads(initial_metrics) if initial_metrics else {},
        "best_metrics": json.loads(best_metrics) if best_metrics else {},
        "last_metrics": json.loads(last_metrics) if last_metrics else {},
        "fitness": json.loads(fitness) if fitness else None,
        "initial_fitness": json.loads(initial_fitness) if initial_fitness else None,
        "request_wait_seconds": request_wait_seconds,
        "generation_seconds": generation_seconds,
        "turnaround_seconds": turnaround_seconds,
    }


class GenomeArchive:
    """A run's output directory: every evaluated genome and the search's history.

    Open one for writing with :meth:`from_args` or :meth:`create` -- only on the
    serial run or the MPI master, so there is a single writer -- or for reading
    with :meth:`open_readonly`.

    Attributes:
        path: Path of the ``genomes.sqlar`` database.
        out_dir: The run's output directory (the directory holding ``path``).
        connection: The open SQLite connection.
        writable: Whether this archive was opened for writing.
        shared_file_system: Whether shared-file-system SQLite settings are used.
    """

    @staticmethod
    def initialize_parser(parser: argparse.ArgumentParser) -> None:
        """Adds the run-output command-line arguments to a parser.

        Every search entry point calls this so they share the same output flags
        with the same defaults and help text.

        Args:
            parser: The parser to add the arguments to.

        Returns:
            None. Mutates ``parser`` by adding ``--out_dir``,
            ``--shared_file_system``, ``--save_run_log``, ``--restart``,
            ``--overwrite_archive`` and ``--force_restart``.
        """

        parser.add_argument(
            "--out_dir",
            type=str,
            default="artifacts",
            help=(
                "Directory the run's outputs are written into: the genomes.sqlar archive of "
                "every evaluated genome and the search history, and the run log."
            ),
        )

        parser.add_argument(
            "--shared_file_system",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Use SQLite settings that are safe on a shared network file system (NFS, "
                "Lustre, GPFS): a persistent rollback journal instead of write-ahead logging."
            ),
        )

        parser.add_argument(
            "--save_run_log",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Also write the run's log to run.log in --out_dir, at --logging_level. Off by "
                "default: a search logs a line per gate below its default level, so a debug-level "
                "log of a long run grows to many gigabytes."
            ),
        )

        parser.add_argument(
            "--restart",
            type=str,
            choices=("never", "auto", "require"),
            default="auto",
            help=(
                "Whether to continue the run already in --out_dir: 'auto' (the default) continues "
                "a run when there is one and starts a new one otherwise, so the same command can "
                "be requeued; 'require' fails when there is nothing to continue; 'never' always "
                "starts a new run, and refuses to write into a directory that already holds one. "
                "A restart takes its configuration from the run it continues, evaluating genomes "
                "until the run has --number_genomes of them."
            ),
        )

        parser.add_argument(
            "--overwrite_archive",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Discard the run already in --out_dir and start a new one in its place, replacing "
                "its archive and best-genome files."
            ),
        )

        parser.add_argument(
            "--force_restart",
            action=argparse.BooleanOptionalAction,
            default=False,
            help=(
                "Restart even when this command's arguments differ from the ones the run being "
                "continued recorded. The run's own arguments are used for everything except "
                "--number_genomes and where and how this process runs."
            ),
        )

    @classmethod
    def from_args(
        cls, args: argparse.Namespace, restarting: bool = False
    ) -> GenomeArchive:
        """Creates a writable archive from parsed command-line arguments.

        The arguments are recorded with the run (see :meth:`create`), so what the
        search was configured to do is part of its own record rather than
        something a reader has to parse back out of the command line.

        Args:
            args: Parsed arguments carrying ``out_dir``, ``shared_file_system``
                and ``overwrite_archive`` (see :meth:`initialize_parser`), and
                the rest of the run's configuration.
            restarting: Whether this search continues the run the archive already
                holds, in which case the archive is appended to rather than
                discarded or warned about.

        Returns:
            The archive, opened for writing.
        """

        return cls.create(
            out_dir=args.out_dir,
            shared_file_system=args.shared_file_system,
            arguments=vars(args),
            overwrite=getattr(args, "overwrite_archive", False) and not restarting,
            expect_existing=restarting,
        )

    @classmethod
    def create(
        cls,
        out_dir: str,
        shared_file_system: bool = False,
        arguments: dict[str, Any] | None = None,
        overwrite: bool = False,
        expect_existing: bool = False,
    ) -> GenomeArchive:
        """Creates (or reopens) a run's output directory and archive for writing.

        Local disks use write-ahead logging, so readers such as the artifact
        viewer never block the search's writes. Shared network file systems do
        not support write-ahead logging, so there a persistent rollback journal
        is used instead, which also avoids creating and deleting a journal file
        on every commit.

        An archive that already holds a run keeps the format version,
        provenance and arguments that run recorded: they describe the search
        that produced the genomes in it, so restarting a run leaves them intact
        and records itself separately.

        Args:
            out_dir: The run's output directory; created if missing.
            shared_file_system: Whether to use shared-file-system settings.
            arguments: The run's parsed command-line arguments, recorded for a
                new archive so a restart can rebuild the same search.
            overwrite: Whether to discard a run already in ``out_dir`` -- its
                archive and best-genome files -- and start a new one in its
                place.
            expect_existing: Whether an archive that already holds genomes is
                expected (this run continues it), so finding one is reported as
                continuing the run rather than warned about.

        Returns:
            The archive, opened for writing.
        """

        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, ARCHIVE_FILENAME)

        if overwrite:
            _discard_run(out_dir, path)

        connection = _connect(path)
        connection.execute(
            f"PRAGMA journal_mode={'PERSIST' if shared_file_system else 'WAL'}"
        )
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.executescript(_SCHEMA)
        added_columns = _add_missing_genome_columns(connection)
        if added_columns:
            logger.info(
                "added the summary columns {} to {}, which an older version wrote; "
                "its earlier genomes leave them empty.",
                ", ".join(added_columns),
                path,
            )
        _index_genome_columns(connection)

        archive = cls(
            path,
            connection,
            writable=True,
            shared_file_system=shared_file_system,
        )

        # A reopened archive goes on appending deltas, so membership starts from
        # what its existing events describe rather than from nothing -- otherwise
        # the first delta would read as though the whole population had just
        # arrived.
        archive._population_members = set(archive.population_at())

        existing = archive.count()
        if existing and expect_existing:
            logger.info(
                "continuing the run in {}: it already holds {} genomes.", path, existing
            )
        elif existing:
            logger.warning(
                "{} already holds {} genomes; genomes with the same numbers will be replaced.",
                path,
                existing,
            )

        if not archive.run_info():
            archive.set_run_info(
                format_version=ARCHIVE_FORMAT_VERSION,
                **_provenance(),
                **({} if arguments is None else {"arguments": arguments}),
            )
        return archive

    @classmethod
    def open_readonly(cls, path: str) -> GenomeArchive:
        """Opens an existing archive for reading.

        Reads use short transactions, so they can run while a search is still
        writing to the archive.

        Args:
            path: A ``genomes.sqlar`` file or the run directory holding one.

        Returns:
            The archive, opened for reading only.

        Raises:
            FileNotFoundError: If no archive exists at ``path``.
        """

        archive_path = resolve_archive_path(path)
        connection = _connect(archive_path)
        connection.execute("PRAGMA query_only=ON")
        return cls(archive_path, connection, writable=False)

    def __init__(
        self,
        path: str,
        connection: sqlite3.Connection,
        *,
        writable: bool,
        shared_file_system: bool = False,
    ) -> None:
        """Wraps an open archive connection; use the factory methods instead.

        Args:
            path: Path of the archive database file.
            connection: The open SQLite connection to it.
            writable: Whether the archive was opened for writing.
            shared_file_system: Whether shared-file-system settings are in use.

        Returns:
            None. Sets the archive's path, connection and mode, and
            ``genome_columns`` -- the ``genomes`` columns this archive has, so
            reads of an archive written before a column existed (any of
            :data:`OPTIONAL_COLUMNS`) see it as unrecorded rather than failing.
        """

        self.path = path
        self.out_dir = os.path.dirname(path) or "."
        self.connection = connection
        self.writable = writable
        self.shared_file_system = shared_file_system
        self._population_members: set[int] = set()
        self._closed = False
        self.genome_columns: frozenset[str] = frozenset(
            row[1] for row in connection.execute("PRAGMA table_xinfo(genomes)")
        )

    def has_timing_columns(self) -> bool:
        """Reports whether this archive records per-genome timing columns.

        Returns:
            True for archives of format 6 or later, which have every one of
            :data:`TIMING_COLUMNS`.
        """

        return all(column in self.genome_columns for column in TIMING_COLUMNS)

    def _summary_select(self) -> str:
        """Returns the summary columns to select, allowing for older archives.

        Returns:
            :data:`_SUMMARY_COLUMNS` with any optional column this archive lacks
            (see :data:`OPTIONAL_COLUMNS`) selected as ``NULL`` instead, so rows
            keep the same shape.
        """

        return ", ".join(
            (
                f"NULL AS {column}"
                if column in OPTIONAL_COLUMNS and column not in self.genome_columns
                else column
            )
            for column in (name.strip() for name in _SUMMARY_COLUMNS.split(","))
        )

    def _value_expression(self, key: str) -> tuple[str, list[Any]]:
        """Builds the SQL expression reading a column, fitness key or metric.

        Args:
            key: A summary column, fitness key or recorded training metric (see
                :func:`_sort_expression`).

        Returns:
            The SQL expression and its parameters; ``NULL`` for an optional
            column (see :data:`OPTIONAL_COLUMNS`) this archive predates, and for
            a training metric when it predates ``best_metrics``.

        Raises:
            ValueError: If ``key`` is not a valid key.
        """

        if key in OPTIONAL_COLUMNS and key not in self.genome_columns:
            return "NULL", []
        if "." in key and "best_metrics" not in self.genome_columns:
            return "NULL", []
        return _sort_expression(key)

    def __enter__(self) -> GenomeArchive:
        """Enters a ``with`` block.

        Returns:
            This archive.
        """

        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Closes the archive when a ``with`` block exits.

        Args:
            exception_type: The type of the exception that ended the block, if any.
            exception: The exception that ended the block, if any.
            traceback: The exception's traceback, if any.

        Returns:
            None. Closes the archive; exceptions are not suppressed.
        """

        self.close()

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------

    def _require_writable(self) -> None:
        """Checks that this archive was opened for writing.

        Returns:
            None.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        if not self.writable:
            raise RuntimeError(f"{self.path} was opened read-only.")

    def _write(
        self, description: str, operation: Callable[[sqlite3.Connection], None]
    ) -> bool:
        """Runs a write in one transaction, retrying while the database is locked.

        A long-running reader on a shared file system can hold a lock longer
        than the busy timeout. The search must never stop because of that, so
        the write is retried with a doubling delay and, if it still cannot be
        made, skipped with an error logged.

        Args:
            description: What is being written, for log messages.
            operation: Performs the writes on the connection, inside the
                transaction.

        Returns:
            True if the write was committed, False if it was given up on.
        """

        delay = WRITE_RETRY_DELAY_SECONDS
        for attempt in range(1, WRITE_RETRIES + 2):
            try:
                self.connection.execute("BEGIN IMMEDIATE")
                try:
                    operation(self.connection)
                    self.connection.execute("COMMIT")
                except BaseException:
                    if self.connection.in_transaction:
                        self.connection.execute("ROLLBACK")
                    raise
                return True
            except sqlite3.OperationalError as error:
                message = str(error).lower()
                if "locked" not in message and "busy" not in message:
                    raise
                if attempt > WRITE_RETRIES:
                    logger.error(
                        "Could not write {} to {} after {} attempts: {}",
                        description,
                        self.path,
                        attempt,
                        error,
                    )
                    return False
                logger.warning(
                    "{} was locked while writing {} (attempt {}); retrying in {:.0f}s.",
                    self.path,
                    description,
                    attempt,
                    delay,
                )
                time.sleep(delay)
                delay *= 2
        return False

    def add_genome(
        self,
        genome: CircuitGenome,
        insertion: int,
        island: int | None = None,
        species: int | None = None,
        learned_checkpoint: dict[str, Any] | None = None,
    ) -> bool:
        """Stores an evaluated genome, its summary row and its parent links.

        The genome's JSON is stored as the ``all_genomes/genome_<n>.json``
        archive member, formatted exactly as earlier runs wrote the file. A
        non-finite crowding distance is stored as JSON ``null`` so the member
        stays strict JSON; the genome kept in memory is not changed.

        Args:
            genome: The evaluated genome.
            insertion: How many genomes had been inserted into the search when
                this one was (its position in the search's insertion order).
            island: The island the genome was inserted into, for island
                strategies.
        species: The species the genome was assigned to, for speciation
            strategies.
        learned_checkpoint: The trained phenotype of a Baldwinian evaluation,
            stored as ``learned/genome_<n>.json``. ``None`` stores only the
            heritable genome, which is the Lamarckian case and the whole genome
            for archives written before checkpoints existed.

        Returns:
            True if the genome was stored, False if the write was given up on
            because the database stayed locked.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        self._require_writable()

        serialized = genome.to_dict()
        _json_safe_crowding(serialized)
        genome_number = int(serialized["genome_number"])
        data = json.dumps(serialized, ensure_ascii=False, indent=4).encode("utf-8")
        checkpoint_data = (
            None
            if learned_checkpoint is None
            else json.dumps(learned_checkpoint, ensure_ascii=False, indent=4).encode(
                "utf-8"
            )
        )

        metadata = serialized.get("metadata") or {}
        gates = serialized.get("gates") or []

        # Imported here so that reading an archive does not load the circuit
        # package, matching how the rest of this module treats the search's own
        # dependencies.
        from src.circuits.gate_complexity import gate_counts_from_serialized

        try:
            counts = gate_counts_from_serialized(
                serialized.get("target") or "pennylane", gates
            )
        except (KeyError, ValueError) as error:
            # A gate the specifications do not know must not stop the search from
            # recording the genome; its complexity is simply not scored.
            logger.warning(
                "Could not score genome {}'s circuit complexity: {}",
                genome_number,
                error,
            )
            counts = {}

        timing = metadata.get("timing") or {}
        placement = metadata.get("evaluated_by") or {}
        initial_metrics, best_metrics, last_metrics = _metric_projections(metadata)
        initial_fitness = metadata.get("initial_fitness")

        summary = (
            genome_number,
            int(insertion),
            time.time(),
            metadata.get("insert_type"),
            json.dumps(list(metadata.get("generated_by") or [])),
            metadata.get("crossover_type"),
            island,
            species,
            len(gates),
            sum(1 for gate in gates if gate.get("enabled", True)),
            sum(len(gate.get("parameters") or {}) for gate in gates),
            int(counts["gates_cnot"]) if counts else None,
            int(counts["gates_rot"]) if counts else None,
            # the highest innovation number this genome holds, so a restarted
            # search can continue numbering gates without reusing one
            max(
                (
                    int(gate["innovation_number"])
                    for gate in gates
                    if gate.get("innovation_number") is not None
                ),
                default=None,
            ),
            metadata.get("generated_at_insertion"),
            timing.get("evaluation_seconds"),
            placement.get("host"),
            placement.get("rank"),
            metadata.get("discard_reason"),
            json.dumps(_finite_or_none(initial_metrics)),
            json.dumps(_finite_or_none(best_metrics)),
            json.dumps(_finite_or_none(last_metrics)),
            json.dumps(_finite_or_none(serialized.get("fitness"))),
            (
                json.dumps(_finite_or_none(initial_fitness))
                if initial_fitness is not None
                else None
            ),
            _seconds(timing.get("request_wait_seconds")),
            _seconds(timing.get("generation_seconds")),
            _turnaround_seconds(timing),
        )
        parents = sorted(
            {int(parent) for parent in metadata.get("parent_genomes") or []}
        )

        def store(connection: sqlite3.Connection) -> None:
            """Writes the member, summary and parent rows for the genome."""

            connection.execute(
                "INSERT OR REPLACE INTO sqlar(name, mode, mtime, sz, data) VALUES (?, ?, ?, ?, ?)",
                (
                    genome_member_name(genome_number),
                    _SQLAR_FILE_MODE,
                    int(time.time()),
                    len(data),
                    _encode_member(data),
                ),
            )
            if checkpoint_data is not None:
                connection.execute(
                    "INSERT OR REPLACE INTO sqlar(name, mode, mtime, sz, data) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (
                        learned_checkpoint_member_name(genome_number),
                        _SQLAR_FILE_MODE,
                        int(time.time()),
                        len(checkpoint_data),
                        _encode_member(checkpoint_data),
                    ),
                )
            connection.execute(
                f"INSERT OR REPLACE INTO genomes({_SUMMARY_COLUMNS}) VALUES ({', '.join('?' * len(summary))})",
                summary,
            )
            connection.execute(
                "DELETE FROM genome_parents WHERE child = ?", (genome_number,)
            )
            connection.executemany(
                "INSERT OR IGNORE INTO genome_parents(child, parent) VALUES (?, ?)",
                [(genome_number, parent) for parent in parents],
            )

        return self._write(f"genome {genome_number}", store)

    def mark_no_longer_retained(
        self,
        genome_number: int,
        reason: str,
        lost_to: int | None = None,
    ) -> bool:
        """Records that a previously archived genome left the population.

        The original ``insert_type`` stays as it was when the genome was
        accepted (including ``global_best``). Removal is stored separately as
        ``removed_reason`` and ``removed_lost_to``. Current membership is
        reconstructed from ``population_events``, not from ``insert_type``.
        The ``species`` and ``island`` columns are left as recorded.

        Args:
            genome_number: The genome that left the retained population.
            reason: Why it left (a discard reason).
            lost_to: The genome it lost to, stored with the removal.

        Returns:
            True if the summary and stored JSON were updated, False if the
            write was given up on because the database stayed locked.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        self._require_writable()
        genome_number = int(genome_number)

        def store(connection: sqlite3.Connection) -> None:
            """Updates the summary row and the stored genome JSON."""

            connection.execute(
                "UPDATE genomes SET removed_reason = ?, removed_lost_to = ? "
                "WHERE genome_number = ?",
                (reason, None if lost_to is None else int(lost_to), genome_number),
            )
            row = connection.execute(
                "SELECT sz, data FROM sqlar WHERE name = ?",
                (genome_member_name(genome_number),),
            ).fetchone()
            if row is None:
                return
            payload = json.loads(_decode_member(row[0], row[1]))
            metadata = payload.setdefault("metadata", {})
            metadata["removed_reason"] = reason
            if lost_to is not None:
                metadata["removed_lost_to"] = int(lost_to)
            data = json.dumps(payload, ensure_ascii=False, indent=4).encode("utf-8")
            connection.execute(
                "UPDATE sqlar SET mtime = ?, sz = ?, data = ? WHERE name = ?",
                (
                    int(time.time()),
                    len(data),
                    _encode_member(data),
                    genome_member_name(genome_number),
                ),
            )

        return self._write(f"evict genome {genome_number}", store)

    def update_selection_metadata(self, genome: CircuitGenome) -> bool:
        """Rewrites a stored genome's Pareto rank and crowding distance.

        Later insertions change where an already archived genome sits on the
        front. The copy written at insertion time would otherwise keep the old
        rank. Infinite crowding is stored as JSON ``null``; SQLite and the
        dashboard reject the ``Infinity`` token.

        Args:
            genome: A retained genome whose ``pareto_rank`` and
                ``crowding_distance`` metadata are current.

        Returns:
            True if the write was committed, False if it was given up on
            because the database stayed locked.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        self._require_writable()
        genome_number = int(genome.genome_number)

        def store(connection: sqlite3.Connection) -> None:
            """Updates the stored genome JSON's selection metadata."""

            row = connection.execute(
                "SELECT sz, data FROM sqlar WHERE name = ?",
                (genome_member_name(genome_number),),
            ).fetchone()
            if row is None:
                return
            payload = json.loads(_decode_member(row[0], row[1]))
            metadata = payload.setdefault("metadata", {})
            metadata["pareto_rank"] = genome.metadata.get("pareto_rank")
            metadata["crowding_distance"] = _json_crowding(
                genome.metadata.get("crowding_distance")
            )
            data = json.dumps(payload, ensure_ascii=False, indent=4).encode("utf-8")
            connection.execute(
                "UPDATE sqlar SET mtime = ?, sz = ?, data = ? WHERE name = ?",
                (
                    int(time.time()),
                    len(data),
                    _encode_member(data),
                    genome_member_name(genome_number),
                ),
            )

        return self._write(f"selection metadata for genome {genome_number}", store)

    def record_population(self, step: int, population: list[CircuitGenome]) -> None:
        """Records how the population changed at one insertion.

        Only the difference from the previous step is stored -- which genome
        numbers entered the population and which left it -- so a step costs a
        couple of numbers however large the population is. Membership at any step
        is then everything added up to it minus everything removed, which makes
        every population-level statistic recomputable for any metric a genome
        recorded rather than only for a fixed set chosen in advance.

        Membership is *observed* rather than reported by the population strategy,
        so steady-state truncation, duplicate eviction and island extinction are
        all captured the same way, and a new strategy needs no changes here.

        Args:
            step: The insertion the snapshot was taken at.
            population: The population after the insertion, sorted best first.

        Returns:
            None. Writes one ``population_events`` row when membership changed,
            and nothing at all when it did not.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        self._require_writable()

        members = {int(genome.genome_number) for genome in population}
        added = sorted(members - self._population_members)
        removed = sorted(self._population_members - members)
        if not added and not removed:
            return

        def store(connection: sqlite3.Connection) -> None:
            """Writes the population delta for this step."""

            connection.execute(
                "INSERT OR REPLACE INTO population_events(step, recorded_at, added, removed) "
                "VALUES (?, ?, ?, ?)",
                (int(step), time.time(), json.dumps(added), json.dumps(removed)),
            )

        # Only advance the remembered membership once the delta is safely stored:
        # a write given up on because the database stayed locked would otherwise
        # leave every later delta measured from a state no row describes.
        if self._write(f"population step {step}", store):
            self._population_members = members

    def record_master_timing(
        self,
        step: int,
        wall_seconds: float,
        genomes: int,
        phases: PhaseTimer,
        insert_parts: PhaseTimer,
    ) -> None:
        """Records where the MPI master's time went over one interval.

        Args:
            step: The search's insertion count at the end of the interval (so
                rows continue, rather than restart, when a run is restarted).
            wall_seconds: How long the interval took.
            genomes: How many genomes the master inserted during it.
            phases: The master loop's phases over the interval (``idle`` and the
                busy phases).
            insert_parts: The parts of insertion over the interval.

        Returns:
            None. Writes (or replaces) the ``master_timing`` row for ``step``.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        self._require_writable()

        def encode(timer: PhaseTimer) -> str:
            """Serializes a timer's phases as ``{phase: {seconds, count}}``."""

            return json.dumps(
                {
                    phase: {"seconds": seconds, "count": timer.counts.get(phase, 0)}
                    for phase, seconds in timer.seconds.items()
                }
            )

        def store(connection: sqlite3.Connection) -> None:
            """Writes the interval's row."""

            connection.execute(
                f"INSERT OR REPLACE INTO master_timing({', '.join(MASTER_TIMING_FIELDS)}) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    int(step),
                    time.time(),
                    float(wall_seconds),
                    int(genomes),
                    encode(phases),
                    encode(insert_parts),
                ),
            )

        self._write(f"master timing at step {step}", store)

    def population_at(self, step: int | None = None) -> list[int]:
        """Reconstructs which genomes the population held at a step.

        Args:
            step: The insertion to reconstruct membership at; the last recorded
                step when omitted.

        Returns:
            The genome numbers in the population then, in ascending order.
        """

        where = "" if step is None else "WHERE step <= ?"
        parameters: list[Any] = [] if step is None else [int(step)]

        members: set[int] = set()
        for added, removed in self.connection.execute(
            f"SELECT added, removed FROM population_events {where} ORDER BY step",
            parameters,
        ):
            members.difference_update(json.loads(removed or "[]"))
            members.update(json.loads(added or "[]"))
        return sorted(members)

    def metric_keys(self) -> list[str]:
        """Lists the training metrics genomes recorded at their best step.

        Returns:
            Every key stored in the genomes' ``best_metrics``, sorted; empty
            when no genome recorded a per-epoch or per-episode series, or when
            the archive predates ``best_metrics`` (format 7).
        """

        if "best_metrics" not in self.genome_columns:
            return []
        return sorted(
            row[0]
            for row in self.connection.execute(
                "SELECT DISTINCT metric.key FROM genomes, json_each(genomes.best_metrics) AS metric"
            )
        )

    def series_metrics(self) -> list[str]:
        """Lists everything a population series can be computed over.

        Returns:
            The numeric summary columns, the genomes' fitness keys and their
            training metrics at their best step, in that order.
        """

        return [
            *self._numeric_columns(),
            *self.fitness_keys(),
            *self.metric_keys(),
        ]

    def _numeric_columns(self) -> list[str]:
        """Lists the numeric summary columns this archive actually has.

        Returns:
            :data:`_NUMERIC_COLUMNS`, less any optional column (see
            :data:`OPTIONAL_COLUMNS`) the archive was written before.
        """

        return [
            column
            for column in _NUMERIC_COLUMNS
            if column not in OPTIONAL_COLUMNS or column in self.genome_columns
        ]

    def primary_series_metrics(self) -> list[str]:
        """Lists the metrics worth offering ahead of the long tail.

        A task that records a per-class breakdown contributes one key per class
        per statistic, which on a ten-class dataset buries the handful of metrics
        anyone actually charts under dozens of per-class counts. Nothing is
        hidden -- :meth:`series_metrics` still lists everything, and a query can
        ask for any of it -- this is just the shorter list to show first: the
        numeric columns, the fitness keys, and each series' own values together
        with any ``mean`` that already summarizes a breakdown.

        Returns:
            The subset of :meth:`series_metrics` to offer before the rest.
        """

        primary = [*self._numeric_columns(), *self.fitness_keys()]
        for key in self.metric_keys():
            _, _, leaf = key.partition(".")
            if "." not in leaf or (leaf.count(".") == 1 and leaf.endswith(".mean")):
                primary.append(key)
        return primary

    def _metric_values(self, metric: str) -> dict[int, float]:
        """Reads one value per genome, whatever kind of metric is asked for.

        A metric is resolved in the order :meth:`series_metrics` lists: a numeric
        summary column, then a fitness key, then a training metric recorded in
        ``best_metrics``. Fitness keys are checked before training metrics so a
        run that happens to record both under one name keeps its fitness meaning.

        Args:
            metric: The summary column, fitness key or training metric to read.

        Returns:
            Each genome's value for it, keyed by genome number, omitting genomes
            that have no numeric value.

        Raises:
            ValueError: If ``metric`` is not a column, fitness key or recorded
                training metric.
        """

        # Checked against what the run actually recorded, rather than resolved
        # permissively: charting a metric no genome has would otherwise draw an
        # empty series instead of saying so.
        if metric not in self.series_metrics():
            raise ValueError(f"{metric!r} was not recorded by this run's genomes.")
        expression, parameters = self._value_expression(metric)

        return {
            int(number): float(value)
            for number, value in self.connection.execute(
                f"SELECT genome_number, {expression} FROM genomes", parameters
            )
            if isinstance(value, (int, float))
        }

    def population_series(
        self, metric: str = "loss", higher_is_better: bool = False
    ) -> dict[str, list[Any]]:
        """Recomputes population statistics at every recorded step.

        The population's membership is replayed from the recorded deltas and the
        statistics are computed over whichever genomes were alive at each step.
        Because the values come from the genomes themselves, a run's progress can
        be plotted against any metric it recorded -- a loss, a return, a fidelity,
        a gate count -- rather than only the fixed set a profiler chose while the
        search was running.

        Args:
            metric: The summary column, fitness key or training metric to
                summarize.
            higher_is_better: Whether a larger value of ``metric`` is an
                improvement, which decides which end of the population is best.

        Returns:
            Parallel lists keyed ``step``, ``population_size``, ``best``,
            ``mean`` and ``worst``; a step whose population had no numeric value
            contributes ``None`` for the three statistics.

        Raises:
            ValueError: If ``metric`` was not recorded by this run's genomes.
        """

        values = self._metric_values(metric)
        columns: dict[str, list[Any]] = {
            "step": [],
            "population_size": [],
            "best": [],
            "mean": [],
            "worst": [],
        }

        members: set[int] = set()
        for step, added, removed in self.connection.execute(
            "SELECT step, added, removed FROM population_events ORDER BY step"
        ):
            members.difference_update(json.loads(removed or "[]"))
            members.update(json.loads(added or "[]"))

            present = [values[number] for number in members if number in values]
            columns["step"].append(step)
            columns["population_size"].append(len(members))
            if present:
                columns["best"].append(
                    max(present) if higher_is_better else min(present)
                )
                columns["mean"].append(sum(present) / len(present))
                columns["worst"].append(
                    min(present) if higher_is_better else max(present)
                )
            else:
                columns["best"].append(None)
                columns["mean"].append(None)
                columns["worst"].append(None)

        return columns

    def master_timing(self) -> list[dict[str, Any]]:
        """Returns the MPI master's recorded timing intervals, in order.

        Returns:
            One dict per ``master_timing`` row, keyed by
            :data:`MASTER_TIMING_FIELDS` with ``phases`` and ``insert_parts``
            decoded to ``{phase: {"seconds", "count"}}``. Empty when the run
            recorded none: a serial run, or an archive written before format 6.
        """

        exists = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'master_timing'"
        ).fetchone()
        if exists is None:
            return []

        rows = self.connection.execute(
            f"SELECT {', '.join(MASTER_TIMING_FIELDS)} FROM master_timing ORDER BY step"
        ).fetchall()
        return [
            {
                "step": step,
                "recorded_at": recorded_at,
                "wall_seconds": wall_seconds,
                "genomes": genomes,
                "phases": json.loads(phases or "{}"),
                "insert_parts": json.loads(insert_parts or "{}"),
            }
            for step, recorded_at, wall_seconds, genomes, phases, insert_parts in rows
        ]

    def worker_timing(self, boundaries: list[int]) -> list[dict[str, Any]]:
        """Summarizes per-genome timing over consecutive insertion intervals.

        Interval ``i`` covers the genomes inserted after ``boundaries[i - 1]``
        (after 0 for the first) up to and including ``boundaries[i]``, matching
        the intervals of :meth:`master_timing`.

        Args:
            boundaries: Ascending insertion counts, each ending one interval.

        Returns:
            One dict per interval: ``genomes`` (how many fell in it), the mean
            ``request_wait_seconds``, ``evaluation_seconds``,
            ``generation_seconds`` and ``turnaround_seconds`` of those that
            recorded each (``None`` when none did), and ``wait_fraction`` --
            total request wait over total wait plus evaluation, for genomes that
            recorded both -- the share of a worker's time spent waiting.
        """

        columns = (
            "request_wait_seconds",
            "evaluation_seconds",
            "generation_seconds",
            "turnaround_seconds",
        )
        expressions = [self._value_expression(column)[0] for column in columns]
        rows = self.connection.execute(
            f"SELECT insertion, {', '.join(expressions)} FROM genomes "
            "WHERE insertion IS NOT NULL ORDER BY insertion"
        ).fetchall()

        intervals: list[dict[str, Any]] = []
        position = 0
        for boundary in boundaries:
            totals = {column: 0.0 for column in columns}
            counts = {column: 0 for column in columns}
            waited = 0.0
            evaluated = 0.0
            genomes = 0
            while position < len(rows) and rows[position][0] <= boundary:
                values = dict(zip(columns, rows[position][1:]))
                genomes += 1
                for column, value in values.items():
                    if isinstance(value, (int, float)):
                        totals[column] += float(value)
                        counts[column] += 1
                wait = values["request_wait_seconds"]
                evaluation = values["evaluation_seconds"]
                if isinstance(wait, (int, float)) and isinstance(
                    evaluation, (int, float)
                ):
                    waited += float(wait)
                    evaluated += float(evaluation)
                position += 1

            interval: dict[str, Any] = {"step": boundary, "genomes": genomes}
            for column in columns:
                interval[column] = (
                    totals[column] / counts[column] if counts[column] else None
                )
            interval["wait_fraction"] = (
                waited / (waited + evaluated) if waited + evaluated > 0 else None
            )
            intervals.append(interval)
        return intervals

    def set_run_info(self, **values: Any) -> None:
        """Records facts about the run, such as its task and command line.

        Args:
            **values: JSON-serializable values keyed by name; existing keys are
                replaced.

        Returns:
            None. Writes the ``run_info`` rows.

        Raises:
            RuntimeError: If the archive is read-only.
        """

        self._require_writable()

        def store(connection: sqlite3.Connection) -> None:
            """Writes one ``run_info`` row per value."""

            connection.executemany(
                "INSERT OR REPLACE INTO run_info(key, value) VALUES (?, ?)",
                [
                    (key, json.dumps(_finite_or_none(value)))
                    for key, value in values.items()
                ],
            )

        self._write("run info", store)

    def close(self) -> None:
        """Closes the archive.

        A writer first switches the database back to a plain rollback journal,
        which checkpoints and removes any write-ahead log or persistent journal,
        so a finished run's archive is a single self-contained file. If another
        connection is still reading, that step is skipped (SQLite checkpoints the
        log when the last connection closes).

        Returns:
            None. Closes the connection; calling it again does nothing.
        """

        if self._closed:
            return
        self._closed = True

        if self.writable:
            try:
                self.connection.execute("PRAGMA journal_mode=DELETE")
            except sqlite3.OperationalError as error:
                logger.debug(
                    "Left {} in its journal mode on close: {}", self.path, error
                )

        self.connection.close()

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------

    def run_info(self) -> dict[str, Any]:
        """Returns the facts recorded about the run.

        Returns:
            The ``run_info`` values keyed by name.
        """

        rows = self.connection.execute("SELECT key, value FROM run_info").fetchall()
        return {key: json.loads(value) for key, value in rows}

    def unarchived_parents(self) -> list[int]:
        """Returns the parents of stored genomes that are not stored themselves.

        Older runs left the seed genome (the empty circuit initial genomes are
        mutated from) out of the archive even though children point at it.
        New runs stub-archive that seed, so this list is usually empty for them;
        ``seed_genome_number`` in ``run_info`` still names it.

        Returns:
            Those parents' genome numbers, sorted.
        """

        rows = self.connection.execute(
            "SELECT DISTINCT parent FROM genome_parents "
            "WHERE parent NOT IN (SELECT genome_number FROM genomes) ORDER BY parent"
        ).fetchall()
        return [row[0] for row in rows]

    def last_saved_at(self) -> float | None:
        """Returns when the most recently stored genome was saved.

        Returns:
            The latest save time (Unix seconds), or ``None`` for an empty archive.
        """

        return self.connection.execute("SELECT MAX(saved_at) FROM genomes").fetchone()[
            0
        ]

    def best_value(self, key: str, higher_is_better: bool) -> dict[str, Any] | None:
        """Finds the genome with the best value of a fitness key or summary column.

        Args:
            key: A fitness key or summary column (see :data:`SORTABLE_COLUMNS`).
            higher_is_better: Whether larger values are better.

        Returns:
            ``genome_number`` and ``value`` of the best genome (ties go to the
            lowest genome number), or ``None`` if no genome has a value.

        Raises:
            ValueError: If ``key`` is not a valid key.
        """

        # The best value is found first and then the lowest genome holding it:
        # for an indexed column both are index lookups, where ordering by the
        # value and then by ascending genome number cannot be read from the index
        # when larger is better, and would scan every genome.
        expression, parameters = self._value_expression(key)
        row = self.connection.execute(
            f"SELECT genome_number, {expression} FROM genomes WHERE {expression} = "
            f"(SELECT {'MAX' if higher_is_better else 'MIN'}({expression}) FROM genomes) "
            "ORDER BY genome_number LIMIT 1",
            [*parameters, *parameters, *parameters],
        ).fetchone()
        return None if row is None else {"genome_number": row[0], "value": row[1]}

    def filter_options(self) -> dict[str, list[Any]]:
        """Returns the distinct values the stored genomes can be filtered by.

        Returns:
            The sorted distinct ``insert_type``, ``generated_by`` (operators),
            ``crossover_type``, ``island`` and ``species`` values, keyed by
            filter.
        """

        def distinct(query: str) -> list[Any]:
            """Runs a single-column query and returns its values."""
            return [row[0] for row in self.connection.execute(query).fetchall()]

        return {
            "insert_type": distinct(
                "SELECT DISTINCT insert_type FROM genomes WHERE insert_type IS NOT NULL ORDER BY 1"
            ),
            "generated_by": distinct(
                "SELECT DISTINCT json_each.value FROM genomes, json_each(genomes.generated_by) ORDER BY 1"
            ),
            "crossover_type": distinct(
                "SELECT DISTINCT crossover_type FROM genomes WHERE crossover_type IS NOT NULL ORDER BY 1"
            ),
            "island": distinct(
                "SELECT DISTINCT island FROM genomes WHERE island IS NOT NULL ORDER BY 1"
            ),
            "species": (
                distinct(
                    "SELECT DISTINCT species FROM genomes WHERE species IS NOT NULL ORDER BY 1"
                )
                if "species" in self.genome_columns
                else []
            ),
        }

    def points(self, y_key: str) -> dict[str, list[Any]]:
        """Returns every stored genome as a point, in genome-number order.

        Args:
            y_key: The fitness key (or summary column) giving each point's value.

        Returns:
            Parallel lists: ``genome_number``, ``insertion``, ``y`` (``None`` when
            a genome has no value), ``insert_type``, ``generated_by`` (each
            genome's list of generating operators), ``operator`` (its first
            generating operator), ``crossover_type``, ``island``, ``species``,
            and ``in_population`` (whether the genome is in the live population
            according to ``population_events``; every genome is treated as
            retained when the archive recorded no population changes).

        Raises:
            ValueError: If ``y_key`` is not a valid key.
        """

        expression, parameters = self._value_expression(y_key)
        species_select = (
            "species" if "species" in self.genome_columns else "NULL AS species"
        )
        rows = self.connection.execute(
            f"SELECT genome_number, insertion, {expression}, insert_type, generated_by, "
            f"crossover_type, island, {species_select} "
            "FROM genomes ORDER BY genome_number",
            parameters,
        ).fetchall()
        generated_by = [json.loads(row[4]) if row[4] else [] for row in rows]
        has_events = (
            self.connection.execute(
                "SELECT 1 FROM population_events LIMIT 1"
            ).fetchone()
            is not None
        )
        if has_events:
            members = set(self.population_at())
            in_population = [int(row[0]) in members for row in rows]
        else:
            in_population = [True] * len(rows)
        return {
            "genome_number": [row[0] for row in rows],
            "insertion": [row[1] for row in rows],
            "y": [row[2] for row in rows],
            "insert_type": [row[3] for row in rows],
            "generated_by": generated_by,
            "operator": [
                operators[0] if operators else None for operators in generated_by
            ],
            "crossover_type": [row[5] for row in rows],
            "island": [row[6] for row in rows],
            "species": [row[7] for row in rows],
            "in_population": in_population,
        }

    def parent_links(self) -> dict[str, list[int]]:
        """Returns every parent link in the archive.

        Returns:
            Parallel ``child`` and ``parent`` genome-number lists, ordered by child.
        """

        rows = self.connection.execute(
            "SELECT child, parent FROM genome_parents ORDER BY child, parent"
        ).fetchall()
        return {"child": [row[0] for row in rows], "parent": [row[1] for row in rows]}

    def ancestors(
        self, genome_number: int, depth: int
    ) -> dict[str, list[dict[str, Any]]]:
        """Traces a genome's ancestry back a number of generations.

        Args:
            genome_number: The genome whose ancestors to trace.
            depth: How many generations back to go.

        Returns:
            ``nodes``: the genome and its ancestors, each with its
            ``genome_number``, ``generation`` (the fewest steps back it is
            reached in), whether it is ``in_archive`` (the seed genome never is),
            and its ``insert_type``, ``island``, ``species``, ``generated_by`` and
            ``fitness``; and
            ``edges``: the ``child``/``parent`` links among them.
        """

        rows = self.connection.execute(
            "WITH RECURSIVE lineage(genome, generation) AS ("
            "VALUES(?, 0) UNION "
            "SELECT genome_parents.parent, lineage.generation + 1 FROM genome_parents "
            "JOIN lineage ON genome_parents.child = lineage.genome WHERE lineage.generation < ?"
            ") SELECT genome, MIN(generation) FROM lineage GROUP BY genome",
            (int(genome_number), int(depth)),
        ).fetchall()
        generations = {genome: generation for genome, generation in rows}

        summaries: dict[int, dict[str, Any]] = {}
        for chunk in _chunks(sorted(generations)):
            for row in self.connection.execute(
                f"SELECT {self._summary_select()} FROM genomes WHERE genome_number IN ({', '.join('?' * len(chunk))})",
                chunk,
            ):
                summary = _summary_from_row(row)
                summaries[summary["genome_number"]] = summary

        edges = []
        inner = sorted(
            genome for genome, generation in generations.items() if generation < depth
        )
        for chunk in _chunks(inner):
            for child, parent in self.connection.execute(
                f"SELECT child, parent FROM genome_parents WHERE child IN ({', '.join('?' * len(chunk))}) ORDER BY child, parent",
                chunk,
            ):
                if parent in generations:
                    edges.append({"child": child, "parent": parent})

        nodes = []
        for genome in sorted(generations):
            summary = summaries.get(genome, {})
            nodes.append(
                {
                    "genome_number": genome,
                    "generation": generations[genome],
                    "in_archive": genome in summaries,
                    "insert_type": summary.get("insert_type"),
                    "island": summary.get("island"),
                    "species": summary.get("species"),
                    "generated_by": summary.get("generated_by", []),
                    "fitness": summary.get("fitness"),
                }
            )
        return {"nodes": nodes, "edges": edges}

    def operator_counts(self) -> dict[str, dict[str, int]]:
        """Counts how the genomes each generating operator produced were inserted.

        A genome generated by several operators counts once for each, as in
        ``src.analysis.analyze_genome_generation``.

        Returns:
            Insert-type counts keyed by operator, then by insert type.
        """

        counts: dict[str, dict[str, int]] = {}
        for operator, insert_type, count in self.connection.execute(
            "SELECT json_each.value, COALESCE(genomes.insert_type, 'unknown'), COUNT(*) "
            "FROM genomes, json_each(genomes.generated_by) GROUP BY 1, 2 ORDER BY 1, 2"
        ):
            counts.setdefault(operator, {})[insert_type] = count
        return counts

    def count(self, filters: dict[str, Any] | None = None) -> int:
        """Counts the genomes in the archive.

        Args:
            filters: Optional filters, as for :meth:`list_genomes`.

        Returns:
            How many genomes match.
        """

        where, parameters = _filter_clause(filters)
        return int(
            self.connection.execute(
                f"SELECT COUNT(*) FROM genomes {where}", parameters
            ).fetchone()[0]
        )

    def max_genome_number(self) -> int | None:
        """Returns the highest genome number stored.

        Returns:
            The highest genome number, or ``None`` for an empty archive.
        """

        return self.connection.execute(
            "SELECT MAX(genome_number) FROM genomes"
        ).fetchone()[0]

    def fitness_keys(self) -> list[str]:
        """Returns every key that appears in the stored genomes' fitness dicts.

        Returns:
            The fitness keys, sorted.
        """

        rows = self.connection.execute(
            "SELECT DISTINCT json_each.key FROM genomes, json_each(genomes.fitness) "
            "WHERE json_type(genomes.fitness) = 'object' ORDER BY json_each.key"
        ).fetchall()
        return [row[0] for row in rows]

    def list_genomes(
        self,
        sort_key: str = "loss",
        descending: bool = False,
        filters: dict[str, Any] | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Lists genome summaries, sorted, filtered and paged.

        Genomes missing the sort value are listed last; ties are broken by
        genome number.

        Args:
            sort_key: A summary column (see :data:`SORTABLE_COLUMNS`) or a key of
                the genomes' fitness dicts.
            descending: Whether to sort largest first.
            filters: Filter values keyed by :data:`FILTER_KEYS`.
            offset: How many matching genomes to skip.
            limit: The most genomes to return.

        Returns:
            One summary dict per genome (see :meth:`get_summary`), each with its
            ``parents`` list.

        Raises:
            ValueError: If the sort key or a filter is not supported.
        """

        order_expression, order_parameters = self._value_expression(sort_key)
        where, where_parameters = _filter_clause(filters)
        direction = "DESC" if descending else "ASC"

        rows = self.connection.execute(
            f"SELECT {self._summary_select()} FROM genomes {where} "
            f"ORDER BY ({order_expression}) IS NULL, {order_expression} {direction}, genome_number ASC "
            "LIMIT ? OFFSET ?",
            [
                *where_parameters,
                *order_parameters,
                *order_parameters,
                int(limit),
                int(offset),
            ],
        ).fetchall()

        summaries = [_summary_from_row(row) for row in rows]
        parents = self._parents_of([summary["genome_number"] for summary in summaries])
        for summary in summaries:
            summary["parents"] = parents.get(summary["genome_number"], [])
        return summaries

    def get_summary(self, genome_number: int) -> dict[str, Any]:
        """Returns one genome's summary row.

        Args:
            genome_number: The genome to look up.

        Returns:
            The summary: genome number, insertion, saved time, insert type,
            generating operators, crossover type, island, species,
            gate/parameter counts, fitness and ``parents``.

        Raises:
            KeyError: If the archive holds no such genome.
        """

        row = self.connection.execute(
            f"SELECT {self._summary_select()} FROM genomes WHERE genome_number = ?",
            (int(genome_number),),
        ).fetchone()
        if row is None:
            raise KeyError(f"{self.path} holds no genome {genome_number}.")
        summary = _summary_from_row(row)
        summary["parents"] = self.parents(genome_number)
        return summary

    def get_genome_dict(self, genome_number: int) -> dict[str, Any]:
        """Reads one genome's serialized dict.

        Args:
            genome_number: The genome to read.

        Returns:
            The serialized genome, as written by ``CircuitGenome.to_dict``.

        Raises:
            KeyError: If the archive holds no such genome.
        """

        row = self.connection.execute(
            "SELECT sz, data FROM sqlar WHERE name = ?",
            (genome_member_name(int(genome_number)),),
        ).fetchone()
        if row is None:
            raise KeyError(f"{self.path} holds no genome {genome_number}.")
        return json.loads(_decode_member(row[0], row[1]))

    def get_learned_checkpoint(self, genome_number: int) -> dict[str, Any]:
        """Reads the trained phenotype stored for a Baldwinian genome.

        Args:
            genome_number: The genome whose learned checkpoint to read.

        Returns:
            The serialized trained genome.

        Raises:
            KeyError: If this genome has no learned checkpoint. Lamarckian
                genomes do not have one; their archived JSON is already the
                trained state.
        """

        row = self.connection.execute(
            "SELECT sz, data FROM sqlar WHERE name = ?",
            (learned_checkpoint_member_name(int(genome_number)),),
        ).fetchone()
        if row is None:
            raise KeyError(
                f"{self.path} holds no learned checkpoint for genome {genome_number}."
            )
        return json.loads(_decode_member(row[0], row[1]))

    def has_learned_checkpoint(self, genome_number: int) -> bool:
        """Reports whether a Baldwinian learned checkpoint was stored.

        Args:
            genome_number: The genome to look up.

        Returns:
            True when ``learned/genome_<n>.json`` is in the archive. Lamarckian
            genomes do not have one.
        """

        row = self.connection.execute(
            "SELECT 1 FROM sqlar WHERE name = ?",
            (learned_checkpoint_member_name(int(genome_number)),),
        ).fetchone()
        return row is not None

    def iter_genome_dicts(self) -> Iterator[tuple[int, dict[str, Any]]]:
        """Iterates over every stored genome in genome-number order.

        Genomes are read in small batches, each in its own short read, so a scan
        of a large archive does not hold up a search still writing to it.

        Yields:
            ``(genome_number, genome)`` pairs.
        """

        last_genome_number = -1
        while True:
            rows = self.connection.execute(
                "SELECT genomes.genome_number, sqlar.sz, sqlar.data FROM genomes "
                "JOIN sqlar ON sqlar.name = 'all_genomes/genome_' || genomes.genome_number || '.json' "
                "WHERE genomes.genome_number > ? ORDER BY genomes.genome_number LIMIT ?",
                (last_genome_number, _ITERATION_BATCH_SIZE),
            ).fetchall()
            if not rows:
                return
            for genome_number, size, data in rows:
                yield genome_number, json.loads(_decode_member(size, data))
            last_genome_number = rows[-1][0]

    def parents(self, genome_number: int) -> list[int]:
        """Returns the genome numbers of a genome's parents.

        Args:
            genome_number: The child genome.

        Returns:
            Its parents' genome numbers, sorted. Parents need not be in the
            archive (the seed genome initial genomes come from never is).
        """

        rows = self.connection.execute(
            "SELECT parent FROM genome_parents WHERE child = ? ORDER BY parent",
            (int(genome_number),),
        ).fetchall()
        return [row[0] for row in rows]

    def children(self, genome_number: int) -> list[int]:
        """Returns the genome numbers of a genome's stored children.

        Args:
            genome_number: The parent genome.

        Returns:
            Its children's genome numbers, sorted.
        """

        rows = self.connection.execute(
            "SELECT child FROM genome_parents WHERE parent = ? ORDER BY child",
            (int(genome_number),),
        ).fetchall()
        return [row[0] for row in rows]

    def islands_of(self, genome_numbers: list[int]) -> list[int | None]:
        """Looks up the island each of several genomes was inserted into.

        Args:
            genome_numbers: The genomes to look up, e.g. a genome's parents.

        Returns:
            Each genome's island, in the order given: ``None`` for a genome that
            is not stored (the seed genome) or was not evolved on an island.
        """

        islands: dict[int, int | None] = {}
        for chunk in _chunks(sorted({int(number) for number in genome_numbers})):
            islands.update(
                self.connection.execute(
                    f"SELECT genome_number, island FROM genomes WHERE genome_number IN ({', '.join('?' * len(chunk))})",
                    chunk,
                ).fetchall()
            )
        return [islands.get(int(number)) for number in genome_numbers]

    def species_of(self, genome_numbers: list[int]) -> list[int | None]:
        """Looks up the species each of several genomes was assigned to.

        Args:
            genome_numbers: The genomes to look up, e.g. a genome's parents.

        Returns:
            Each genome's species, in the order given: ``None`` for a genome
            that is not stored (the seed genome), was not evolved under
            speciation, or belongs to an archive written before the ``species``
            column existed.
        """

        if "species" not in self.genome_columns:
            return [None for _ in genome_numbers]

        species: dict[int, int | None] = {}
        for chunk in _chunks(sorted({int(number) for number in genome_numbers})):
            species.update(
                self.connection.execute(
                    f"SELECT genome_number, species FROM genomes WHERE genome_number IN ({', '.join('?' * len(chunk))})",
                    chunk,
                ).fetchall()
            )
        return [species.get(int(number)) for number in genome_numbers]

    def _parents_of(self, genome_numbers: list[int]) -> dict[int, list[int]]:
        """Looks up the parents of several genomes at once.

        Args:
            genome_numbers: The child genomes.

        Returns:
            Each child's sorted parent genome numbers, keyed by child.
        """

        if not genome_numbers:
            return {}
        placeholders = ", ".join("?" * len(genome_numbers))
        rows = self.connection.execute(
            f"SELECT child, parent FROM genome_parents WHERE child IN ({placeholders}) ORDER BY parent",
            genome_numbers,
        ).fetchall()
        parents: dict[int, list[int]] = {}
        for child, parent in rows:
            parents.setdefault(child, []).append(parent)
        return parents
