from __future__ import annotations

import os
import platform
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from typing import Any

from src.circuits.circuit import CircuitGenome
from src.evolution.learning_inheritance import (
    BALDWINIAN,
    LAMARCKIAN,
    clone_complete_genome,
    learned_checkpoint_dict,
    require_inheritance_mode,
    transfer_evaluation_results,
)


class Objective(ABC):

    @abstractmethod
    def __call__(self, genome: CircuitGenome):
        """
        Uses this objective function to evaluatate the provided genome. When completed this method
        should set the `fitness` attribute of the genome to a dictionary with key value pairs
        where the key is the name of the loss, and the value is the loss value.  This allows genomes
        to have multiple loss functions for multiple objectives.
        """
        pass


def _run_objective(
    objective: Objective | Callable[[CircuitGenome], None],
    genome: CircuitGenome,
    rank: int,
) -> None:
    """Runs ``objective`` on ``genome`` and stamps timing and placement.

    Args:
        objective: The objective that trains and evaluates the genome.
        genome: The genome passed to ``objective``.
        rank: The MPI rank evaluating it (0 for a serial run).

    Returns:
        None. The objective sets fitness; this adds ``evaluation_started_at``,
        ``evaluation_finished_at`` and ``evaluation_seconds`` to ``timing``, and
        sets ``evaluated_by``.
    """

    started_at = time.time()
    started = time.perf_counter()
    objective(genome)
    seconds = time.perf_counter() - started

    # written after the objective runs, so an objective that replaces the
    # metadata cannot lose them
    timing = genome.metadata.setdefault("timing", {})
    timing["evaluation_started_at"] = started_at
    timing["evaluation_finished_at"] = time.time()
    timing["evaluation_seconds"] = seconds
    genome.metadata["evaluated_by"] = {
        "rank": int(rank),
        "host": platform.node(),
        "pid": os.getpid(),
    }


def evaluate_genome(
    objective: Objective | Callable[[CircuitGenome], None],
    genome: CircuitGenome,
    rank: int = 0,
    inheritance_mode: str = LAMARCKIAN,
) -> dict[str, Any] | None:
    """Evaluates a genome and records how long it took and where it ran.

    This is the one place a search evaluates genomes -- the serial run and every
    MPI worker call it -- so every task records the same timing and placement
    without its objective or trainer having to. Timestamps are wall-clock seconds
    on the evaluating host, so they compare reliably only with other timestamps
    from the same host; ``evaluation_seconds`` is measured with a monotonic clock
    and is reliable everywhere.

    ``lamarckian`` (the default) trains ``genome`` itself. ``baldwinian`` trains
    an independent clone, copies the learned fitness and evaluation records onto
    ``genome``, and leaves ``genome``'s parameters at their birth values.

    Args:
        objective: The objective that trains and evaluates the genome.
        genome: The genome to evaluate. Under Baldwinian mode this object keeps
            its birth parameters.
        rank: The MPI rank evaluating it (0 for a serial run).
        inheritance_mode: ``lamarckian`` or ``baldwinian``.

    Returns:
        ``None`` for Lamarckian evaluation. For Baldwinian evaluation, the
        serialized trained phenotype (a learned checkpoint). Either way the
        objective's fitness ends up on ``genome``, and ``timing`` /
        ``evaluated_by`` are recorded on ``genome``.

    Raises:
        ValueError: If ``inheritance_mode`` is not a known mode.
    """

    require_inheritance_mode(inheritance_mode)
    if inheritance_mode != BALDWINIAN:
        _run_objective(objective, genome, rank)
        return None

    phenotype = clone_complete_genome(genome)
    _run_objective(objective, phenotype, rank)
    transfer_evaluation_results(phenotype, genome)
    return learned_checkpoint_dict(phenotype)
